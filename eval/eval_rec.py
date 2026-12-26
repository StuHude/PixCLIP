#!/usr/bin/env python3
"""
PixCLIP Zero-Shot Referring Expression Comprehension (REC) Evaluator.

Evaluates PixCLIP on RefCOCO, RefCOCO+, and RefCOCOg using candidate object
masks and dependency-tree spatial parsing with dual-view (full image + blurred
background) alpha-mask scoring.
"""
import argparse
import json
import sys
import time
from argparse import Namespace
from pathlib import Path

import cv2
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

IMG_TF = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.Normalize(PIXEL_MEAN, PIXEL_STD),
])
MASK_TF = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((224, 224)),
    transforms.Normalize(0.5, 0.26),
])

SPLIT_SPECS = {
    "refcoco_val":    ("refcoco",  "refcoco_val.jsonl",   "refcoco_dets_dict.json"),
    "refcoco_testa":  ("refcoco",  "refcoco_testa.jsonl", "refcoco_dets_dict.json"),
    "refcoco_testb":  ("refcoco",  "refcoco_testb.jsonl", "refcoco_dets_dict.json"),
    "refcoco+_val":   ("refcoco+", "refcoco+_val.jsonl",  "refcoco+_dets_dict.json"),
    "refcoco+_testa": ("refcoco+", "refcoco+_testa.jsonl","refcoco+_dets_dict.json"),
    "refcoco+_testb": ("refcoco+", "refcoco+_testb.jsonl","refcoco+_dets_dict.json"),
    "refcocog_val":   ("refcocog", "refcocog_val.jsonl",  "refcocog_dets_dict.json"),
    "refcocog_test":  ("refcocog", "refcocog_test.jsonl", "refcocog_dets_dict.json"),
}


def find_coco_img(img_id: int, coco_dirs: list[Path]) -> Path:
    for d in coco_dirs:
        for cand in (f"COCO_train2014_{img_id:012d}.jpg", f"{img_id:012d}.jpg"):
            p = d / cand
            if p.exists():
                return p
    raise FileNotFoundError(f"COCO image {img_id} not found in {coco_dirs}")


def box_iou(b1, b2) -> float:
    inter = b1.intersect(b2).area
    union = b1.area + b2.area - inter
    return float(inter) / float(union) if union > 0 else 0.0


def extract_gt_bbox(rec: dict):
    if "bbox" in rec:
        return rec["bbox"]
    ann_id = rec.get("ann_id")
    for ann in rec.get("anns", []):
        if ann.get("id") == ann_id:
            return ann["bbox"]
    return rec["anns"][0]["bbox"]


class CollectorExecutor:
    def __init__(self, device):
        self.device = device
        self.captions = set()

    def __call__(self, caption, image, boxes, image_name=None):
        self.captions.add(caption.strip())
        return torch.zeros(len(boxes), device=self.device)


class CachedPixCLIPExecutor:
    def __init__(self, txt_emb_map: dict, logit_scale: float, device):
        self.txt_emb_map = txt_emb_map
        self.logit_scale = logit_scale
        self.device = device
        self.cur_box_to_emb = {}

    def set_image_embs(self, box_to_emb: dict):
        self.cur_box_to_emb = box_to_emb

    def __call__(self, caption, image, boxes, image_name=None):
        te = self.txt_emb_map[caption.strip()]
        vf_full = torch.stack([self.cur_box_to_emb[(b.x, b.y, b.w, b.h)][0] for b in boxes], dim=0)
        vf_blur = torch.stack([self.cur_box_to_emb[(b.x, b.y, b.w, b.h)][1] for b in boxes], dim=0)
        s_full = self.logit_scale * (vf_full @ te)
        s_blur = self.logit_scale * (vf_blur @ te)
        avg_prob = 0.5 * (s_full.softmax(dim=-1) + s_blur.softmax(dim=-1))
        return torch.log(avg_prob.clamp(min=1e-12))


@torch.no_grad()
def encode_image_boxes(model, img_path: Path, boxes_xywh: list, sam_masks_for_img, device, use_alpha: bool):
    img_np = np.array(Image.open(img_path).convert("RGB"))
    h, w = img_np.shape[:2]
    blur_bg = cv2.GaussianBlur(img_np, (51, 51), 0)
    x_full = IMG_TF(img_np)

    xs_full, xs_blur, alphas, keys = [], [], [], []
    for idx, (x, y, bw, bh) in enumerate(boxes_xywh):
        k = (x, y, bw, bh)
        rle = None
        if isinstance(sam_masks_for_img, list) and idx < len(sam_masks_for_img):
            rle = sam_masks_for_img[idx]
        elif isinstance(sam_masks_for_img, dict):
            m_key = f"{int(round(x))}_{int(round(y))}_{int(round(bw))}_{int(round(bh))}"
            rle = sam_masks_for_img.get(m_key)

        if rle is not None:
            rle = dict(rle)
            if isinstance(rle.get("counts"), str):
                rle["counts"] = rle["counts"].encode("utf-8")
            m = (mask_util.decode(rle) > 0).astype(np.uint8)
            if m.ndim == 3:
                m = m[:, :, 0]
            if m.shape[0] != h or m.shape[1] != w:
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            m = np.zeros((h, w), dtype=np.uint8)
            x0, y0 = max(0, int(x)), max(0, int(y))
            x1, y1 = min(w, int(x + bw)), min(h, int(y + bh))
            m[y0:y1, x0:x1] = 1

        comp = np.where(m[:, :, None] > 0, img_np, blur_bg)
        xs_full.append(x_full)
        xs_blur.append(IMG_TF(comp))
        alphas.append(MASK_TF(m * 255))
        keys.append(k)

    all_x = torch.stack(xs_full + xs_blur, dim=0).to(device)
    all_a = torch.stack(alphas + alphas, dim=0).to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        if use_alpha:
            vf = model.encode_image(all_x, alpha=all_a, normalize=True).float()
        else:
            vf = model.encode_image(all_x, normalize=True).float()
    n = len(keys)
    vf_full, vf_blur = vf[:n], vf[n:]
    return (w, h), {k: (vf_full[i], vf_blur[i]) for i, k in enumerate(keys)}


def main():
    global IMG_TF, MASK_TF
    ap = argparse.ArgumentParser(description="PixCLIP Zero-Shot REC Evaluator")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model-name", default="EVA02-CLIP-B-16")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--data-dir", required=True, help="Directory with refcoco*_val/testa/testb.jsonl, refcocog_val/test.jsonl and *_dets_dict.json")
    ap.add_argument("--coco-dirs", nargs="+", required=True, help="COCO image directories (train2014 / train2017 / val2017)")
    ap.add_argument("--parser-dir", default="eval/parser", help="Directory containing interpreter.py and methods/parse.py")
    ap.add_argument("--sam-masks-json", default="", help="Optional cached SAM mask RLE JSON")
    ap.add_argument("--cache-dir", default="eval_cache")
    ap.add_argument(
        "--splits",
        default="refcoco_val,refcoco_testa,refcoco_testb,refcoco+_val,refcoco+_testa,refcoco+_testb,refcocog_val,refcocog_test",
    )
    ap.add_argument("--out-json", default="")
    ap.add_argument("--no-alpha", action="store_true")
    args = ap.parse_args()

    IMG_TF = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((args.img_size, args.img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.Normalize(PIXEL_MEAN, PIXEL_STD),
    ])
    MASK_TF = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((args.img_size, args.img_size)),
        transforms.Normalize(0.5, 0.26),
    ])

    sys.path.insert(0, str(Path(args.parser_dir).resolve()))
    from interpreter import Box, Environment
    from methods.parse import Parse

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_alpha = not args.no_alpha
    data_dir = Path(args.data_dir)
    coco_dirs = [Path(d) for d in args.coco_dirs]
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    sam_masks = json.load(open(args.sam_masks_json, encoding="utf-8")) if args.sam_masks_json and Path(args.sam_masks_json).exists() else {}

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
    logit_scale = float(model.logit_scale.detach().float().exp().clamp(max=100.0).item())

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    parse_args = Namespace(
        box_area_threshold=0.0,
        baseline_threshold=float("inf"),
        temperature=1.0,
        superlative_head_only=False,
        expand_chunks=False,
        parse_no_branch=False,
        possessive_no_expand=False,
        no_possessive=False,
        no_rel=False,
        no_sup=False,
        no_null=False,
        ternary=True,
        sigmoid=False,
        expand_position_embedding=False,
        method="parse",
    )

    split_records = {}
    dets_cache = {}
    collector = CollectorExecutor(device)
    dry_parser = Parse(parse_args)
    dummy_img = Image.new("RGB", (640, 480))
    for sp in splits:
        _, jf, df = SPLIT_SPECS[sp]
        recs = [json.loads(l) for l in open(data_dir / jf, encoding="utf-8")]
        split_records[sp] = recs
        if df not in dets_cache:
            dets_cache[df] = json.load(open(data_dir / df, encoding="utf-8"))
        dets = dets_cache[df]
        for r in recs:
            img_id = str(r["image_id"])
            cand_raw = dets.get(img_id, [])
            boxes = [Box(x=int(b[0]), y=int(b[1]), w=int(b[2]), h=int(b[3])) for b in cand_raw]
            env = Environment(dummy_img, boxes, collector)
            for sent in r["sentences"]:
                collector.captions.add(sent["raw"].strip())
                if boxes:
                    try:
                        dry_parser.execute(sent["raw"], env)
                    except Exception:
                        pass

    all_caps = sorted(collector.captions)
    cap_npy = cache_dir / "rec_subcaptions_4096.npy"
    cap_json = cache_dir / "rec_subcaptions.json"
    if cap_npy.exists() and cap_json.exists() and json.load(open(cap_json, encoding="utf-8")) == all_caps:
        t4096 = torch.from_numpy(np.load(cap_npy)).float()
    else:
        enc = LLM2CLIPTextEncoder(device=str(device), dtype=torch.bfloat16)
        t4096 = enc.encode(all_caps, batch_size=128).float()
        np.save(cap_npy, t4096.half().numpy())
        json.dump(all_caps, open(cap_json, "w", encoding="utf-8"), ensure_ascii=False)

    t1280_chunks = []
    with torch.no_grad():
        for i in range(0, len(t4096), 1024):
            xb = t4096[i : i + 1024].to(device, dtype=torch.bfloat16)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                t1280_chunks.append(model.encode_text(xb, normalize=True).float())
    t1280 = torch.cat(t1280_chunks, dim=0)
    txt_emb_map = {c: t1280[i] for i, c in enumerate(all_caps)}

    executor = CachedPixCLIPExecutor(txt_emb_map, logit_scale, device)
    parser = Parse(parse_args)
    results = {}
    img_emb_cache = {}

    for sp in splits:
        t_sp = time.time()
        ds_name, _, df = SPLIT_SPECS[sp]
        dets = dets_cache[df]
        by_img = {}
        for r in split_records[sp]:
            by_img.setdefault(int(r["image_id"]), []).append(r)

        ok_parse, ok_direct, tot = 0, 0, 0
        for img_id, recs in by_img.items():
            cand_raw = dets.get(str(img_id), [])
            if not cand_raw:
                tot += sum(len(r["sentences"]) for r in recs)
                continue
            boxes = [Box(x=int(b[0]), y=int(b[1]), w=int(b[2]), h=int(b[3])) for b in cand_raw]
            boxes_xywh = [(b.x, b.y, b.w, b.h) for b in boxes]
            cache_key = f"{ds_name}_{img_id}"
            if cache_key not in img_emb_cache:
                img_path = find_coco_img(img_id, coco_dirs)
                m_entry = sam_masks.get(cache_key, sam_masks.get(str(img_id), {}))
                img_emb_cache[cache_key] = encode_image_boxes(model, img_path, boxes_xywh, m_entry, device, use_alpha)
            (w_im, h_im), box_to_emb = img_emb_cache[cache_key]
            executor.set_image_embs(box_to_emb)
            env = Environment(Image.new("RGB", (w_im, h_im)), boxes, executor)

            for r in recs:
                gx, gy, gw, gh = extract_gt_bbox(r)
                gt_box = Box(x=int(gx), y=int(gy), w=int(gw), h=int(gh))
                for sent in r["sentences"]:
                    cap = sent["raw"].strip()
                    if cap not in txt_emb_map:
                        continue
                    tot += 1
                    try:
                        out = parser.execute(cap, env)
                        best_idx = int(out["pred"]) if isinstance(out, dict) and "pred" in out else int(np.argmax(out["probs"]))
                    except Exception:
                        scores = executor(cap, env.image, boxes, str(img_id))
                        best_idx = int(scores.argmax().item())
                    if box_iou(boxes[best_idx], gt_box) >= 0.5:
                        ok_parse += 1
                    d_scores = executor(cap, env.image, boxes, str(img_id))
                    if box_iou(boxes[int(d_scores.argmax().item())], gt_box) >= 0.5:
                        ok_direct += 1

        acc = 100.0 * ok_parse / max(1, tot)
        acc_d = 100.0 * ok_direct / max(1, tot)
        results[sp] = round(acc, 2)
        results[sp + "_direct"] = round(acc_d, 2)
        print(f"  [{sp:14s}] PixCLIP REC={acc:.2f}% | Direct={acc_d:.2f}% ({ok_parse}/{tot}, {time.time()-t_sp:.1f}s)", flush=True)

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        json.dump(results, open(args.out_json, "w", encoding="utf-8"), indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
