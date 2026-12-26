#!/usr/bin/env python3
"""
Winoground Compositional Reasoning Evaluator for PixCLIP.

Computes exact Text, Image, and Group scores across all 400 image-caption pairs
with explicit L2 normalization (`normalize=True`).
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
from PIL import Image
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
    ap = argparse.ArgumentParser(description="Evaluate PixCLIP on Winoground")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model-name", default="EVA02-CLIP-B-16")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--parquet-dir", required=True)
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

    pqs = sorted(glob.glob(str(Path(args.parquet_dir) / "**" / "*.parquet"), recursive=True))
    assert pqs, f"No parquet files found under {args.parquet_dir}"
    tbl = pq.read_table(pqs[0])
    i0, i1, c0, c1 = [], [], [], []
    for i in range(tbl.num_rows):
        b0, b1 = tbl["image_0"][i].as_py(), tbl["image_1"][i].as_py()
        i0.append(b0["bytes"] if isinstance(b0, dict) else b0)
        i1.append(b1["bytes"] if isinstance(b1, dict) else b1)
        c0.append(str(tbl["caption_0"][i].as_py()).strip())
        c1.append(str(tbl["caption_1"][i].as_py()).strip())

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_npy = cache_dir / "winoground_800.npy"
    if cache_npy.exists():
        t4096 = torch.from_numpy(np.load(cache_npy)).float()
    else:
        enc = LLM2CLIPTextEncoder(device=str(device), dtype=torch.bfloat16)
        t4096 = enc.encode(c0 + c1, batch_size=64).float()
        np.save(cache_npy, t4096.half().numpy())

    t_outs = []
    for i in range(0, len(t4096), 512):
        xb = t4096[i : i + 512].to(device, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            t_outs.append(model.encode_text(xb, normalize=True).float())
    tf = torch.cat(t_outs, dim=0)
    n = len(c0)
    t0, t1 = tf[:n], tf[n:]

    img_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(PIXEL_MEAN, PIXEL_STD),
    ])

    def enc_imgs(raws):
        outs = []
        for i in range(0, len(raws), 128):
            xs = torch.stack([img_tf(Image.open(io.BytesIO(b)).convert("RGB")) for b in raws[i : i + 128]], dim=0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if use_alpha:
                    a = torch.ones((xs.size(0), 1, args.img_size, args.img_size), device=device, dtype=xs.dtype)
                    vf = model.encode_image(xs, alpha=a, normalize=True)
                else:
                    vf = model.encode_image(xs, normalize=True)
            outs.append(vf.float())
        return torch.cat(outs, dim=0)

    v0, v1 = enc_imgs(i0), enc_imgs(i1)
    c0_i0, c1_i0 = (v0 * t0).sum(dim=-1), (v0 * t1).sum(dim=-1)
    c0_i1, c1_i1 = (v1 * t0).sum(dim=-1), (v1 * t1).sum(dim=-1)
    txt_ok = (c0_i0 > c1_i0) & (c1_i1 > c0_i1)
    img_ok = (c0_i0 > c0_i1) & (c1_i1 > c1_i0)
    grp_ok = txt_ok & img_ok
    print(json.dumps({
        "num_pairs": n,
        "winoground_text": txt_ok.float().mean().item() * 100.0,
        "winoground_image": img_ok.float().mean().item() * 100.0,
        "winoground_group": grp_ok.float().mean().item() * 100.0,
    }, indent=2))


if __name__ == "__main__":
    main()
