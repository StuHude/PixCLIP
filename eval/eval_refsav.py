#!/usr/bin/env python3
"""
Ref-SAV Fine-Grained Mask-Text Retrieval Evaluator for PixCLIP.

Computes Mask-to-Text (M2T) and Text-to-Mask (T2M) Recall@1/5/10 with
explicit L2 normalization (`normalize=True`).
"""
import argparse
import sys
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_util
from torchvision import transforms

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from xiaoclip import create_model
from xiaoclip.llm2vec_encoder import LLM2CLIPTextEncoder

PIXEL_MEAN = (0.48145466, 0.4578275, 0.40821073)
PIXEL_STD = (0.26862954, 0.26130258, 0.27577711)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description="Evaluate PixCLIP on Ref-SAV")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model-name", default="EVA02-CLIP-B-16")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--manifest-jsonl", required=True, help="JSONL with image_path, mask (RLE), and caption")
    ap.add_argument("--max-samples", type=int, default=1000)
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

    records = [json.loads(l) for l in open(args.manifest_jsonl, encoding="utf-8")]
    if args.max_samples > 0:
        records = records[: args.max_samples]
    captions = [r["caption"].strip() for r in records]

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_npy = cache_dir / f"refsav_{len(captions)}.npy"
    if cache_npy.exists():
        t4096 = torch.from_numpy(np.load(cache_npy)).float()
    else:
        enc = LLM2CLIPTextEncoder(device=str(device), dtype=torch.bfloat16)
        t4096 = enc.encode(captions, batch_size=64).float()
        np.save(cache_npy, t4096.half().numpy())

    t_outs = []
    for i in range(0, len(t4096), 512):
        xb = t4096[i : i + 512].to(device, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            t_outs.append(model.encode_text(xb, normalize=True).float())
    tf = torch.cat(t_outs, dim=0)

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

    v_outs = []
    xs_buf, as_buf = [], []

    def flush():
        if not xs_buf:
            return
        x = torch.stack(xs_buf, dim=0).to(device)
        a = torch.stack(as_buf, dim=0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            vf = model.encode_image(x, alpha=a, normalize=True).float() if use_alpha else model.encode_image(x, normalize=True).float()
        v_outs.append(vf)
        xs_buf.clear(); as_buf.clear()

    for r in records:
        im = Image.open(r["image_path"]).convert("RGB")
        rle = r["mask"]
        if isinstance(rle, dict) and isinstance(rle.get("counts"), str):
            rle = {"size": rle["size"], "counts": rle["counts"].encode("utf-8")}
        m = (mask_util.decode(rle) > 0).astype(np.uint8)
        if m.ndim == 3:
            m = m[:, :, 0]
        xs_buf.append(img_tf(im))
        as_buf.append(mask_tf(m * 255))
        if len(xs_buf) >= 128:
            flush()
    flush()
    vf = torch.cat(v_outs, dim=0)

    sim = vf @ tf.T
    gt = torch.arange(len(records), device=device).unsqueeze(1)
    res = {"num_samples": len(records)}
    for k in (1, 5, 10):
        res[f"m2t_r{k}"] = (sim.topk(k, dim=1).indices == gt).any(dim=1).float().mean().item() * 100.0
        res[f"t2m_r{k}"] = (sim.T.topk(k, dim=1).indices == gt).any(dim=1).float().mean().item() * 100.0
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
