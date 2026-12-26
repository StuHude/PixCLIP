#!/usr/bin/env python3
"""
Unified Multi-Benchmark Evaluator for PixCLIP (EVA02-CLIP-B-16 / L-14).

Supports whole-image retrieval (Urban-1k, ShareGPT4V, COCO 5K, Flickr30k
Karpathy 1K 5-cap & 1-cap, DOCCI test split, Winoground) and region-level
recognition (Instance-COCO, ImageNet-S). All image and text embeddings are
explicitly L2-normalized (`normalize=True`) for exact cosine similarity.
"""
import argparse
import sys
import csv
import glob
import io
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from pycocotools import mask as mask_util
from pycocotools.coco import COCO
from torchvision import transforms

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from xiaoclip import create_model
from xiaoclip.llm2vec_encoder import LLM2CLIPTextEncoder

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

PIXEL_MEAN = (0.48145466, 0.4578275, 0.40821073)
PIXEL_STD = (0.26862954, 0.26130258, 0.27577711)


def make_transforms(img_size: int = 224):
    img_tf = transforms.Compose([
        transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(PIXEL_MEAN, PIXEL_STD),
    ])
    mask_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((img_size, img_size)),
        transforms.Normalize(0.5, 0.26),
    ])
    return img_tf, mask_tf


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


def get_text_4096(cache_dir: Path, cache_name: str, texts: list[str], llm_holder: dict, device: torch.device) -> torch.Tensor:
    cache_dir.mkdir(parents=True, exist_ok=True)
    f_npy = cache_dir / f"{cache_name}.npy"
    f_meta = cache_dir / f"{cache_name}.meta.json"
    if f_npy.exists() and f_meta.exists():
        meta = json.load(open(f_meta, encoding="utf-8"))
        if meta.get("count") == len(texts):
            return torch.from_numpy(np.load(f_npy)).float()
    if "enc" not in llm_holder:
        llm_holder["enc"] = LLM2CLIPTextEncoder(device=str(device), dtype=torch.bfloat16)
    feats = llm_holder["enc"].encode(texts, batch_size=64).float()
    np.save(f_npy, feats.half().numpy())
    json.dump({"count": len(texts)}, open(f_meta, "w", encoding="utf-8"))
    return feats


@torch.no_grad()
def project_text(model, t4096: torch.Tensor, device: torch.device) -> torch.Tensor:
    outs = []
    for i in range(0, len(t4096), 512):
        xb = t4096[i : i + 512].to(device, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outs.append(model.encode_text(xb, normalize=True).float())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def encode_whole_images(model, items: list, img_tf, img_size: int, device: torch.device, use_alpha: bool, batch_size: int = 128) -> torch.Tensor:
    outs = []
    for i in range(0, len(items), batch_size):
        batch = []
        for it in items[i : i + batch_size]:
            im = Image.open(io.BytesIO(it)).convert("RGB") if isinstance(it, (bytes, bytearray)) else Image.open(it).convert("RGB")
            batch.append(img_tf(im))
        xs = torch.stack(batch, dim=0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if use_alpha:
                alpha = torch.ones((xs.size(0), 1, img_size, img_size), device=device, dtype=xs.dtype)
                vf = model.encode_image(xs, alpha=alpha, normalize=True)
            else:
                vf = model.encode_image(xs, normalize=True)
        outs.append(vf.float())
    return torch.cat(outs, dim=0)


def compute_retrieval_r1(vf: torch.Tensor, tf: torch.Tensor, caps_per_img: int = 1):
    sim = vf @ tf.T
    n = vf.size(0)
    if caps_per_img == 1:
        gt = torch.arange(n, device=sim.device)
        i2t = (sim.argmax(dim=1) == gt).float().mean().item() * 100.0
        t2i = (sim.argmax(dim=0) == gt).float().mean().item() * 100.0
        return i2t, t2i
    i2t = ((sim.argmax(dim=1) // caps_per_img) == torch.arange(n, device=sim.device)).float().mean().item() * 100.0
    gt_img = torch.arange(n, device=sim.device).repeat_interleave(caps_per_img)
    t2i = (sim.argmax(dim=0) == gt_img).float().mean().item() * 100.0
    return i2t, t2i


def masked_square_crop(image_np: np.ndarray, bi_mask: np.ndarray, scale: float = 1.5, pad_val: int = 255):
    ys, xs = np.nonzero(bi_mask)
    if len(ys) == 0:
        return image_np, bi_mask
    h, w = image_np.shape[:2]
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    side = float(max(y1 - y0, x1 - x0, 1))
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    half = 0.5 * scale * side
    wx0, wx1 = int(math.floor(cx - half)), int(math.ceil(cx + half))
    wy0, wy1 = int(math.floor(cy - half)), int(math.ceil(cy + half))
    out_img = np.full((max(1, wy1 - wy0), max(1, wx1 - wx0), 3), pad_val, dtype=np.uint8)
    out_m = np.zeros((max(1, wy1 - wy0), max(1, wx1 - wx0)), dtype=np.uint8)
    sx0, sx1 = max(0, wx0), min(w, wx1)
    sy0, sy1 = max(0, wy0), min(h, wy1)
    if sx1 > sx0 and sy1 > sy0:
        out_img[sy0 - wy0 : sy1 - wy0, sx0 - wx0 : sx1 - wx0] = image_np[sy0:sy1, sx0:sx1]
        out_m[sy0 - wy0 : sy1 - wy0, sx0 - wx0 : sx1 - wx0] = bi_mask[sy0:sy1, sx0:sx1]
    return out_img, out_m


def eval_urban1k(model, data_root: Path, cache_dir: Path, img_tf, img_size: int, device, use_alpha: bool, llm_holder: dict):
    urban_root = data_root / "Urban1k"
    if not (urban_root / "caption").exists() and (urban_root / "Urban1k" / "caption").exists():
        urban_root = urban_root / "Urban1k"
    cap_dir = urban_root / "caption"
    img_dir = urban_root / "image"
    cap_files = sorted(cap_dir.glob("*.txt"))
    imgs, caps = [], []
    for cf in cap_files:
        ip = img_dir / (cf.stem + ".jpg")
        if ip.exists():
            imgs.append(ip)
            caps.append(cf.read_text(encoding="utf-8").strip())
    tf = project_text(model, get_text_4096(cache_dir, f"urban1k_{len(imgs)}", caps, llm_holder, device), device)
    vf = encode_whole_images(model, imgs, img_tf, img_size, device, use_alpha)
    i2t, t2i = compute_retrieval_r1(vf, tf, 1)
    return {"urban1k_i2t": i2t, "urban1k_t2i": t2i}


def eval_sharegpt4v(model, data_root: Path, cache_dir: Path, img_tf, img_size: int, device, use_alpha: bool, llm_holder: dict):
    ann = json.load(open(data_root / "sharegpt4v" / "share-captioner_coco_lcs_sam_1246k_1107.json", encoding="utf-8"))[:1000]
    img_root = data_root / "sharegpt4v" / "images"
    imgs, caps = [], []
    for item in ann:
        ip = img_root / Path(item["image"]).name
        if not ip.exists():
            alt = data_root / item["image"]
            ip = alt if alt.exists() else (data_root / "coco" / "train2017" / Path(item["image"]).name)
        if ip.exists():
            imgs.append(ip)
            caps.append(item["conversations"][1]["value"].strip())
    tf = project_text(model, get_text_4096(cache_dir, f"sharegpt4v_{len(imgs)}", caps, llm_holder, device), device)
    vf = encode_whole_images(model, imgs, img_tf, img_size, device, use_alpha)
    i2t, t2i = compute_retrieval_r1(vf, tf, 1)
    return {"sharegpt4v_i2t": i2t, "sharegpt4v_t2i": t2i}


def eval_coco_5k(model, data_root: Path, cache_dir: Path, img_tf, img_size: int, device, use_alpha: bool, llm_holder: dict):
    karpathy = json.load(open(data_root / "coco" / "dataset_coco.json", encoding="utf-8"))
    val_dir = data_root / "coco" / "val2017"
    train_dir = data_root / "coco" / "train2017"
    imgs, caps = [], []
    for item in karpathy["images"]:
        if item.get("split") != "test":
            continue
        fn = f"{int(item['cocoid']):012d}.jpg"
        ip = val_dir / fn if (val_dir / fn).exists() else train_dir / fn
        if ip.exists():
            sents = [s["raw"].strip() for s in item["sentences"][:5]]
            while len(sents) < 5:
                sents.append(sents[-1])
            imgs.append(ip)
            caps.extend(sents)
    tf = project_text(model, get_text_4096(cache_dir, f"coco5k_{len(imgs)}", caps, llm_holder, device), device)
    vf = encode_whole_images(model, imgs, img_tf, img_size, device, use_alpha)
    i2t, t2i = compute_retrieval_r1(vf, tf, 5)
    return {"coco_i2t": i2t, "coco_t2i": t2i}


def eval_docci(model, data_root: Path, cache_dir: Path, img_tf, img_size: int, device, use_alpha: bool, llm_holder: dict):
    desc_f = data_root / "docci_raw" / "docci_descriptions.jsonlines"
    img_dir = data_root / "docci_raw" / "images"
    imgs, caps = [], []
    with open(desc_f, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            if obj.get("split") == "test":
                p = img_dir / obj["image_file"]
                if p.exists():
                    imgs.append(p)
                    caps.append(obj["description"].strip())
    tf = project_text(model, get_text_4096(cache_dir, f"docci_{len(imgs)}", caps, llm_holder, device), device)
    vf = encode_whole_images(model, imgs, img_tf, img_size, device, use_alpha)
    i2t_5k, t2i_5k = compute_retrieval_r1(vf, tf, 1)
    n1k = min(1000, len(imgs))
    i2t_1k, t2i_1k = compute_retrieval_r1(vf[:n1k], tf[:n1k], 1)
    return {"docci_5k_i2t": i2t_5k, "docci_5k_t2i": t2i_5k, "docci_1k_i2t": i2t_1k, "docci_1k_t2i": t2i_1k}


@torch.no_grad()
def eval_instance_coco(model, data_root: Path, cache_dir: Path, img_size: int, device, use_alpha: bool, llm_holder: dict):
    coco = COCO(str(data_root / "coco" / "annotations" / "instances_val2017.json"))
    img_dir = data_root / "coco" / "val2017"
    cats = coco.loadCats(coco.getCatIds())
    cats.sort(key=lambda c: c["id"])
    cat_id_to_idx = {c["id"]: i for i, c in enumerate(cats)}
    prompts = [f"a photo of a {c['name']}." for c in cats]
    tf = project_text(model, get_text_4096(cache_dir, "instance_coco_80", prompts, llm_holder, device), device)

    img_tf_np = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.Normalize(PIXEL_MEAN, PIXEL_STD),
    ])
    _, mask_tf = make_transforms(img_size)

    ann_ids = coco.getAnnIds(iscrowd=False)
    anns = coco.loadAnns(ann_ids)
    img_lru = {}
    top1, top5, total = 0, 0, 0
    num_cats = len(cats)
    cat_top1 = np.zeros(num_cats, dtype=np.int64)
    cat_top5 = np.zeros(num_cats, dtype=np.int64)
    cat_tot = np.zeros(num_cats, dtype=np.int64)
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
        hit1 = (logits.argmax(dim=1) == y).cpu().numpy()
        hit5 = (logits.topk(5, dim=1).indices == y.unsqueeze(1)).any(dim=1).cpu().numpy()
        y_np = np.asarray(ys_buf, dtype=np.int64)
        top1 += int(hit1.sum())
        top5 += int(hit5.sum())
        total += len(ys_buf)
        np.add.at(cat_tot, y_np, 1)
        np.add.at(cat_top1, y_np, hit1.astype(np.int64))
        np.add.at(cat_top5, y_np, hit5.astype(np.int64))
        xs_buf.clear(); as_buf.clear(); ys_buf.clear()

    for ann in anns:
        if ann.get("area", 0) <= 0 or not ann.get("segmentation"):
            continue
        img_id = ann["image_id"]
        if img_id not in img_lru:
            if len(img_lru) >= 64:
                img_lru.clear()
            info = coco.loadImgs(img_id)[0]
            img_lru[img_id] = np.array(Image.open(img_dir / info["file_name"]).convert("RGB"))
        img_np = img_lru[img_id]
        m = coco.annToMask(ann).astype(np.uint8)
        if m.sum() == 0:
            continue
        c_img, c_m = masked_square_crop(img_np, m, scale=1.5, pad_val=255)
        xs_buf.append(img_tf_np(c_img))
        as_buf.append(mask_tf(c_m * 255))
        ys_buf.append(cat_id_to_idx[ann["category_id"]])
        if len(xs_buf) >= 128:
            flush()
    flush()
    valid = cat_tot > 0
    macro_top1 = 100.0 * float((cat_top1[valid] / cat_tot[valid]).mean()) if valid.any() else 0.0
    macro_top5 = 100.0 * float((cat_top5[valid] / cat_tot[valid]).mean()) if valid.any() else 0.0
    return {
        "instance_coco_macro_top1": macro_top1,
        "instance_coco_macro_top5": macro_top5,
        "instance_coco_top1": 100.0 * top1 / max(1, total),
        "instance_coco_top5": 100.0 * top5 / max(1, total),
    }


def main():
    ap = argparse.ArgumentParser(description="PixCLIP Unified Benchmark Evaluator")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model-name", default="EVA02-CLIP-B-16")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--cache-dir", default="eval_cache")
    ap.add_argument("--benches", default="urban1k,sharegpt4v,coco,docci,instance_coco")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--no-alpha", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_alpha = not args.no_alpha
    model = load_model(args.ckpt, args.model_name, device, use_alpha=use_alpha)
    img_tf, _ = make_transforms(args.img_size)
    data_root = Path(args.data_root)
    cache_dir = Path(args.cache_dir)
    llm_holder = {}

    dispatch = {
        "urban1k": lambda: eval_urban1k(model, data_root, cache_dir, img_tf, args.img_size, device, use_alpha, llm_holder),
        "sharegpt4v": lambda: eval_sharegpt4v(model, data_root, cache_dir, img_tf, args.img_size, device, use_alpha, llm_holder),
        "coco": lambda: eval_coco_5k(model, data_root, cache_dir, img_tf, args.img_size, device, use_alpha, llm_holder),
        "docci": lambda: eval_docci(model, data_root, cache_dir, img_tf, args.img_size, device, use_alpha, llm_holder),
        "instance_coco": lambda: eval_instance_coco(model, data_root, cache_dir, args.img_size, device, use_alpha, llm_holder),
    }

    out = {}
    for b in [x.strip() for x in args.benches.split(",") if x.strip()]:
        if b in dispatch:
            res = dispatch[b]()
            out.update(res)
            print(f"[{b}] -> {res}", flush=True)

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(args.out_json, "w", encoding="utf-8"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
