#!/usr/bin/env python3
"""
ImageNet-S Zero-Shot Region Classification Evaluator for PixCLIP.

Uses alpha-channel segmentation masks paired with OpenAI ImageNet prompt
templates and L2-normalized (`normalize=True`) cosine similarity.
"""
import argparse
import glob
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torchvision import transforms

from xiaoclip import create_model
from xiaoclip.llm2vec_encoder import LLM2CLIPTextEncoder

PIXEL_MEAN = (0.48145466, 0.4578275, 0.40821073)
PIXEL_STD = (0.26862954, 0.26130258, 0.27577711)

TEMPLATES = [
    "a photo of a {}.",
    "a blurry photo of a {}.",
    "a photo of the {}.",
    "a good photo of a {}.",
    "a close-up photo of a {}.",
    "a rendition of a {}.",
    "a cropped photo of the {}.",
]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description="Evaluate PixCLIP on ImageNet-S")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model-name", default="EVA02-CLIP-B-16")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--parquet-dir", required=True, help="Directory with ImageNet-S parquet shards")
    ap.add_argument("--classnames-json", required=True, help="JSON list of class names matching label indices")
    ap.add_argument("--cache-dir", default="eval_cache")
    ap.add_argument("--no-alpha", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_alpha = not args.no_alpha

    model = create_model(
        args.model_name, force_custom_clip=True, pretrained=None,
        use_alpha_channel=use_alpha, pre_extract_feature=True,
    )
    sd = torch.load(args.ckpt, map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    model = model.to(device).eval()

    classnames = json.load(open(args.classnames_json, encoding="utf-8"))
    prompts = [t.format(c) for c in classnames for t in TEMPLATES]
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_npy = cache_dir / f"imagenet_s_{len(classnames)}cls_t{len(TEMPLATES)}.npy"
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
    tf_all = torch.cat(t_outs, dim=0).view(len(classnames), len(TEMPLATES), -1)
    tf = torch.nn.functional.normalize(tf_all.mean(dim=1), dim=-1)

    img_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(PIXEL_MEAN, PIXEL_STD),
    ])
    mask_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((args.img_size, args.img_size)),
        transforms.Normalize(0.5, 0.26),
    ])

    pqs = sorted(glob.glob(str(Path(args.parquet_dir) / "**" / "*.parquet"), recursive=True))
    top1, top5, total = 0, 0, 0
    xs_buf, as_buf, ys_buf = [], [], []

    def flush():
        nonlocal top1, top5, total
        if not xs_buf:
            return
        x = torch.stack(xs_buf, dim=0).to(device)
        a = torch.stack(as_buf, dim=0).to(device)
        y = torch.tensor(ys_buf, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            vf = model.encode_image(x, alpha=a, normalize=True).float() if use_alpha else model.encode_image(x, normalize=True).float()
        logits = vf @ tf.T
        top1 += (logits.argmax(dim=1) == y).sum().item()
        top5 += (logits.topk(5, dim=1).indices == y.unsqueeze(1)).any(dim=1).sum().item()
        total += len(ys_buf)
        xs_buf.clear(); as_buf.clear(); ys_buf.clear()

    for pf in pqs:
        tbl = pq.read_table(pf)
        for im_d, mk_d, lb in zip(tbl["image"].to_pylist(), tbl["mask"].to_pylist(), tbl["label"].to_pylist()):
            im_b = im_d["bytes"] if isinstance(im_d, dict) else im_d
            mk_b = mk_d["bytes"] if isinstance(mk_d, dict) else mk_d
            im = Image.open(io.BytesIO(im_b)).convert("RGB")
            mk = (np.array(Image.open(io.BytesIO(mk_b)).convert("L")) > 0).astype(np.uint8) * 255
            xs_buf.append(img_tf(im))
            as_buf.append(mask_tf(mk))
            ys_buf.append(int(lb))
            if len(xs_buf) >= 128:
                flush()
    flush()

    print(json.dumps({
        "num_samples": total,
        "imagenet_s_top1": 100.0 * top1 / max(1, total),
        "imagenet_s_top5": 100.0 * top5 / max(1, total),
    }, indent=2))


if __name__ == "__main__":
    main()
