#!/usr/bin/env python3
"""
Standard DOCCI Evaluation Script for PixCLIP (EVA02-CLIP-B-16 / L-14).

Uses the official DOCCI `split == "test"` entries paired with their
corresponding `images/test_*.jpg` images (supporting both 1K and full 5K test splits).
"""
import argparse
import sys
import json
from pathlib import Path

import numpy as np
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


def load_model(ckpt_path: str, model_name: str, device: torch.device, use_alpha: bool = True):
    model = create_model(
        model_name=model_name,
        force_custom_clip=True,
        pretrained=None,
        use_alpha_channel=use_alpha,
        pre_extract_feature=True,
    )
    sd = torch.load(ckpt_path, map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    return model.to(device).eval()


@torch.no_grad()
def evaluate_docci(
    model,
    descriptions_jsonl: str,
    images_dir: str,
    img_size: int = 224,
    max_samples: int = 1000,
    batch_size: int = 128,
    use_alpha: bool = True,
    text_cache_npy: str = "",
    device: torch.device = torch.device("cuda:0"),
):
    img_dir = Path(images_dir)
    img_paths, captions = [], []
    with open(descriptions_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            if obj.get("split") != "test":
                continue
            p = img_dir / obj["image_file"]
            if p.exists():
                img_paths.append(p)
                captions.append(obj["description"].strip())

    if max_samples > 0:
        img_paths = img_paths[:max_samples]
        captions = captions[:max_samples]
    assert len(img_paths) > 0, f"No test images found under {img_dir}"

    if text_cache_npy and Path(text_cache_npy).exists():
        t4096 = torch.from_numpy(np.load(text_cache_npy)).float()[: len(captions)]
    else:
        enc = LLM2CLIPTextEncoder(device=str(device), dtype=torch.bfloat16)
        t4096 = enc.encode(captions, batch_size=64).float()
        if text_cache_npy:
            Path(text_cache_npy).parent.mkdir(parents=True, exist_ok=True)
            np.save(text_cache_npy, t4096.half().numpy())

    t_outs = []
    for i in range(0, len(t4096), 512):
        tb = t4096[i : i + 512].to(device, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            t_outs.append(model.encode_text(tb, normalize=True).float())
    text_feats = torch.cat(t_outs, dim=0)

    img_tf = transforms.Compose([
        transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(PIXEL_MEAN, PIXEL_STD),
    ])
    v_outs = []
    for i in range(0, len(img_paths), batch_size):
        xs = torch.stack([img_tf(Image.open(p).convert("RGB")) for p in img_paths[i : i + batch_size]], dim=0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if use_alpha:
                alpha = torch.ones((xs.size(0), 1, img_size, img_size), device=device, dtype=xs.dtype)
                vf = model.encode_image(xs, alpha=alpha, normalize=True)
            else:
                vf = model.encode_image(xs, normalize=True)
        v_outs.append(vf.float())
    img_feats = torch.cat(v_outs, dim=0)

    sim = img_feats @ text_feats.T
    gt = torch.arange(len(img_paths), device=device)
    i2t_r1 = (sim.argmax(dim=1) == gt).float().mean().item() * 100.0
    t2i_r1 = (sim.argmax(dim=0) == gt).float().mean().item() * 100.0
    return {"num_samples": len(img_paths), "docci_i2t_r1": i2t_r1, "docci_t2i_r1": t2i_r1}


def main():
    ap = argparse.ArgumentParser(description="Evaluate PixCLIP on DOCCI test split")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model-name", default="EVA02-CLIP-B-16")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--descriptions-jsonl", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--max-samples", type=int, default=1000, help="1000 for DOCCI-1K, 0 for full 5K test split")
    ap.add_argument("--text-cache-npy", default="")
    ap.add_argument("--no-alpha", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, args.model_name, device, use_alpha=not args.no_alpha)
    res = evaluate_docci(
        model=model,
        descriptions_jsonl=args.descriptions_jsonl,
        images_dir=args.images_dir,
        img_size=args.img_size,
        max_samples=args.max_samples,
        use_alpha=not args.no_alpha,
        text_cache_npy=args.text_cache_npy,
        device=device,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
