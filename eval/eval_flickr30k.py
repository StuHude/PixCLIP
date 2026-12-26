#!/usr/bin/env python3
"""
Standard Karpathy 1K Flickr30k Retrieval Evaluation Script for PixCLIP.

Evaluates both the standard 5-caption-per-image Karpathy 1K retrieval protocol
(I2T R@1 over 5 ground-truth captions per image, T2I R@1 over all 5,000 queries)
and the 1-caption-per-image protocol (1,000 image-caption pairs).
"""
import argparse
import sys
import csv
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


def compute_retrieval_r1(img_feats: torch.Tensor, txt_feats: torch.Tensor, caps_per_img: int):
    sim = img_feats @ txt_feats.T
    n_img = img_feats.size(0)
    if caps_per_img == 1:
        gt = torch.arange(n_img, device=sim.device)
        i2t = (sim.argmax(dim=1) == gt).float().mean().item() * 100.0
        t2i = (sim.argmax(dim=0) == gt).float().mean().item() * 100.0
        return i2t, t2i
    top_t = sim.argmax(dim=1)
    i2t = ((top_t // caps_per_img) == torch.arange(n_img, device=sim.device)).float().mean().item() * 100.0
    gt_img = torch.arange(n_img, device=sim.device).repeat_interleave(caps_per_img)
    t2i = (sim.argmax(dim=0) == gt_img).float().mean().item() * 100.0
    return i2t, t2i


def load_karpathy_test(karpathy_json: str = "", images_dir: str = "", parquet_dir: str = "", annotations_csv: str = ""):
    """Load exact 1,000 Karpathy test images + 5 captions per image."""
    imgs, caps_1, caps_5 = [], [], []
    if karpathy_json and images_dir:
        data = json.load(open(karpathy_json, "r", encoding="utf-8"))
        img_root = Path(images_dir)
        for item in data["images"]:
            if item.get("split") != "test":
                continue
            p = img_root / item["filename"]
            sents = [s["raw"].strip() for s in item["sentences"][:5]]
            while len(sents) < 5:
                sents.append(sents[-1])
            imgs.append(p)
            caps_1.append(sents[0])
            caps_5.extend(sents)
        return imgs, caps_1, caps_5

    pqs = sorted(glob.glob(str(Path(parquet_dir) / "**" / "*.parquet"), recursive=True))
    test_fnames = set()
    if annotations_csv and Path(annotations_csv).exists():
        with open(annotations_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("split") == "test":
                    test_fnames.add(row["filename"].strip())

    for pf in pqs:
        tbl = pq.read_table(pf)
        if test_fnames and "filename" in tbl.column_names:
            fnames = tbl["filename"].to_pylist()
            idxs = [i for i, fn in enumerate(fnames) if str(fn).strip() in test_fnames]
        elif "split" in tbl.column_names:
            splits = tbl["split"].to_pylist()
            idxs = [i for i, s in enumerate(splits) if str(s) == "test"]
        else:
            idxs = list(range(tbl.num_rows))
        if not idxs:
            continue
        sub = tbl.take(idxs)
        for im_d, cp in zip(sub["image"].to_pylist(), sub["caption"].to_pylist()):
            raw_b = im_d["bytes"] if isinstance(im_d, dict) else im_d
            cp_list = [cp] if isinstance(cp, str) else [str(c).strip() for c in cp]
            c5 = cp_list[:5] if len(cp_list) >= 5 else cp_list + [cp_list[-1]] * (5 - len(cp_list))
            imgs.append(raw_b)
            caps_1.append(c5[0])
            caps_5.extend(c5)
    return imgs, caps_1, caps_5


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description="Evaluate PixCLIP on Karpathy 1K Flickr30k test split")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model-name", default="EVA02-CLIP-B-16")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--karpathy-json", default="")
    ap.add_argument("--images-dir", default="")
    ap.add_argument("--parquet-dir", default="")
    ap.add_argument("--annotations-csv", default="")
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--no-alpha", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, args.model_name, device, use_alpha=not args.no_alpha)
    imgs, caps_1, caps_5 = load_karpathy_test(
        karpathy_json=args.karpathy_json,
        images_dir=args.images_dir,
        parquet_dir=args.parquet_dir,
        annotations_csv=args.annotations_csv,
    )
    assert len(imgs) == 1000, f"Expected 1000 Karpathy test images, got {len(imgs)}"

    enc = None
    def get_t4096(tag, texts):
        nonlocal enc
        if args.cache_dir:
            p = Path(args.cache_dir) / f"{tag}.npy"
            if p.exists():
                arr = np.load(p)
                if arr.shape[0] == len(texts):
                    return torch.from_numpy(arr).float()
        if enc is None:
            enc = LLM2CLIPTextEncoder(device=str(device), dtype=torch.bfloat16)
        feats = enc.encode(texts, batch_size=64).float()
        if args.cache_dir:
            Path(args.cache_dir).mkdir(parents=True, exist_ok=True)
            np.save(Path(args.cache_dir) / f"{tag}.npy", feats.half().numpy())
        return feats

    def project(t4096):
        outs = []
        for i in range(0, len(t4096), 512):
            tb = t4096[i : i + 512].to(device, dtype=torch.bfloat16)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outs.append(model.encode_text(tb, normalize=True).float())
        return torch.cat(outs, dim=0)

    tf1 = project(get_t4096("flickr30k_1cap_1000", caps_1))
    tf5 = project(get_t4096("flickr30k_5cap_1000", caps_5))

    img_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(PIXEL_MEAN, PIXEL_STD),
    ])
    v_outs = []
    for i in range(0, len(imgs), 128):
        batch = []
        for it in imgs[i : i + 128]:
            im = Image.open(io.BytesIO(it)).convert("RGB") if isinstance(it, (bytes, bytearray)) else Image.open(it).convert("RGB")
            batch.append(img_tf(im))
        xs = torch.stack(batch, dim=0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if not args.no_alpha:
                alpha = torch.ones((xs.size(0), 1, args.img_size, args.img_size), device=device, dtype=xs.dtype)
                vf = model.encode_image(xs, alpha=alpha, normalize=True)
            else:
                vf = model.encode_image(xs, normalize=True)
        v_outs.append(vf.float())
    vf = torch.cat(v_outs, dim=0)

    i2t_5, t2i_5 = compute_retrieval_r1(vf, tf5, 5)
    i2t_1, t2i_1 = compute_retrieval_r1(vf, tf1, 1)
    print(json.dumps({
        "num_images": len(imgs),
        "flickr30k_5cap_i2t_r1": i2t_5,
        "flickr30k_5cap_t2i_r1": t2i_5,
        "flickr30k_1cap_i2t_r1": i2t_1,
        "flickr30k_1cap_t2i_r1": t2i_1,
    }, indent=2))


if __name__ == "__main__":
    main()
