#!/usr/bin/env python3
"""
ImageNet-S Zero-Shot Region Classification Evaluator for PixCLIP.

Follows the official ImageNet-S / Alpha-CLIP protocol:
  - Decodes official RGB segmentation IDs: seg_id = R + 256 * G == (label + 1)
  - Applies square center crop to both image and binary foreground mask
  - Uses the 80 standard OpenAI ImageNet prompt templates (`open_clip.zero_shot_metadata`)
  - Computes L2-normalized (`normalize=True`) cosine similarity (both micro & macro Top-1 / Top-5)
"""
import argparse
import sys
import glob
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from xiaoclip import create_model
from xiaoclip.llm2vec_encoder import LLM2CLIPTextEncoder

PIXEL_MEAN = (0.48145466, 0.4578275, 0.40821073)
PIXEL_STD = (0.26862954, 0.26130258, 0.27577711)

FALLBACK_TEMPLATES = [
    lambda c: f"a photo of a {c}.",
]


def load_prompt_templates(templates_json: str = ""):
    if templates_json:
        raw = json.load(open(templates_json, encoding="utf-8"))
        return [lambda c, t=t: t.format(c) for t in raw]
    try:
        from open_clip.zero_shot_metadata import OPENAI_IMAGENET_TEMPLATES
        return list(OPENAI_IMAGENET_TEMPLATES)
    except ImportError:
        return FALLBACK_TEMPLATES


def decode_imagenet_s_mask(mk_bytes: bytes, orig_label: int) -> np.ndarray:
    m_arr = np.array(Image.open(io.BytesIO(mk_bytes)).convert("RGB"))
    seg_id = m_arr[:, :, 0].astype(np.int32) + m_arr[:, :, 1].astype(np.int32) * 256
    mask = (seg_id == (orig_label + 1)).astype(np.uint8)
    if mask.sum() == 0:
        mask = (seg_id > 0).astype(np.uint8)
    return mask


def square_center_crop(img: np.ndarray, mask: np.ndarray):
    h, w = img.shape[:2]
    s = min(h, w)
    sy = h // 2 - s // 2
    sx = w // 2 - s // 2
    return img[sy : sy + s, sx : sx + s, :], mask[sy : sy + s, sx : sx + s]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description="Evaluate PixCLIP on ImageNet-S")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model-name", default="EVA02-CLIP-B-16")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--parquet-dir", required=True, help="Directory with ImageNet-S parquet shards")
    ap.add_argument("--classnames-json", required=True, help="JSON list of class names matching label indices")
    ap.add_argument("--templates-json", default="", help="Optional JSON list of prompt template strings (defaults to 80 OpenAI templates)")
    ap.add_argument("--cache-dir", default="eval_cache")
    ap.add_argument("--no-alpha", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_alpha = not args.no_alpha
    templates = load_prompt_templates(args.templates_json)

    model = create_model(
        args.model_name, force_custom_clip=True, pretrained=None,
        use_alpha_channel=use_alpha, pre_extract_feature=True,
    )
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    model = model.to(device).eval()

    all_classnames = json.load(open(args.classnames_json, encoding="utf-8"))
    pqs = sorted(glob.glob(str(Path(args.parquet_dir) / "**" / "*.parquet"), recursive=True))
    rows = []
    present_labels = set()
    for pf in pqs:
        tbl = pq.read_table(pf, columns=["image", "mask", "label"])
        for im_d, mk_d, lb in zip(tbl["image"].to_pylist(), tbl["mask"].to_pylist(), tbl["label"].to_pylist()):
            orig_lb = int(lb)
            present_labels.add(orig_lb)
            rows.append((
                im_d["bytes"] if isinstance(im_d, dict) else im_d,
                mk_d["bytes"] if isinstance(mk_d, dict) else mk_d,
                orig_lb,
            ))

    sorted_labels = sorted(present_labels)
    orig2local = {orig: i for i, orig in enumerate(sorted_labels)}
    eval_classes = [all_classnames[orig] for orig in sorted_labels]
    n_cls = len(eval_classes)

    prompts = [tmpl(c) for c in eval_classes for tmpl in templates]
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_npy = cache_dir / f"imagenet_s_{n_cls}cls_t{len(templates)}.npy"
    if cache_npy.exists():
        t4096 = torch.from_numpy(np.load(cache_npy)).float()
    else:
        enc = LLM2CLIPTextEncoder(device=str(device), dtype=torch.bfloat16)
        t4096 = enc.encode(prompts, batch_size=128).float()
        np.save(cache_npy, t4096.half().numpy())

    t_outs = []
    for i in range(0, len(t4096), 512):
        xb = t4096[i : i + 512].to(device, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            t_outs.append(model.encode_text(xb, normalize=True).float())
    tf_all = torch.cat(t_outs, dim=0).view(n_cls, len(templates), -1)
    tf = F.normalize(tf_all.mean(dim=1), dim=-1)

    img_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((args.img_size, args.img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.Normalize(PIXEL_MEAN, PIXEL_STD),
    ])
    mask_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((args.img_size, args.img_size)),
        transforms.Normalize(0.5, 0.26),
    ])

    cat_top1 = np.zeros(n_cls, dtype=np.int64)
    cat_top5 = np.zeros(n_cls, dtype=np.int64)
    cat_tot = np.zeros(n_cls, dtype=np.int64)
    xs_buf, as_buf, ys_buf = [], [], []

    def flush():
        if not xs_buf:
            return
        x = torch.stack(xs_buf, dim=0).to(device)
        a = torch.stack(as_buf, dim=0).to(device)
        y = torch.tensor(ys_buf, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            vf = model.encode_image(x, alpha=a, normalize=True).float() if use_alpha else model.encode_image(x, normalize=True).float()
        logits = vf @ tf.T
        h1 = (logits.argmax(dim=1) == y).cpu().numpy().astype(np.int64)
        h5 = (logits.topk(5, dim=1).indices == y.unsqueeze(1)).any(dim=1).cpu().numpy().astype(np.int64)
        y_np = np.asarray(ys_buf, dtype=np.int64)
        np.add.at(cat_top1, y_np, h1)
        np.add.at(cat_top5, y_np, h5)
        np.add.at(cat_tot, y_np, 1)
        xs_buf.clear()
        as_buf.clear()
        ys_buf.clear()

    for im_b, mk_b, orig_lb in rows:
        img = np.array(Image.open(io.BytesIO(im_b)).convert("RGB"))
        mask = decode_imagenet_s_mask(mk_b, orig_lb)
        rgb, m_c = square_center_crop(img, mask)
        xs_buf.append(img_tf(rgb))
        as_buf.append(mask_tf(m_c * 255))
        ys_buf.append(orig2local[orig_lb])
        if len(xs_buf) >= 128:
            flush()
    flush()

    valid = cat_tot > 0
    total = int(cat_tot.sum())
    print(json.dumps({
        "num_samples": total,
        "num_classes": int(valid.sum()),
        "num_templates": len(templates),
        "imagenet_s_top1": round(100.0 * float(cat_top1.sum()) / max(1, total), 2),
        "imagenet_s_top5": round(100.0 * float(cat_top5.sum()) / max(1, total), 2),
        "imagenet_s_macro_top1": round(100.0 * float((cat_top1[valid] / cat_tot[valid]).mean()), 2) if valid.any() else 0.0,
        "imagenet_s_macro_top5": round(100.0 * float((cat_top5[valid] / cat_tot[valid]).mean()), 2) if valid.any() else 0.0,
    }, indent=2))


if __name__ == "__main__":
    main()
