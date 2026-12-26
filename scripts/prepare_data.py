#!/usr/bin/env python3
"""
Build standard PixCLIP three-branch JSONL manifests from public COCO + DAM datasets.

Supports both the native Hugging Face `nvidia/describe-anything-dataset` layout
(LVIS, PACO, COCOStuff, OpenImages, Mapillary) and any custom JSONL corpus in the
same schema:
  - train_global.jsonl:
      {"image_path": str, "short_captions": [str, ...], "long_caption": str}
  - train_regions.jsonl:
      {"image_path": str, "mask": RLE_or_polygon, "short_label": str, "long_caption": str}
      (or {"tar_path": str, "tar_member": str, ...} for webdataset tar shards)
"""
import argparse
import glob
import json
import os
import random
import re
import tarfile
from collections import defaultdict
from pathlib import Path

from pycocotools.coco import COCO


SPLIT_PAT = re.compile(
    r"(?:,\s*(?:featuring|showing|which|that|while|where|including|appearing|partially|positioned|located|placed|resting|hanging|held|seen|visible|surrounded|against|near|next|behind|beside|in front)\b"
    r"|\.\s+|\;\s+|,\s+and\s+(?:it|the|a|an|there)\b)",
    flags=re.IGNORECASE,
)


def extract_short_phrase(long_caption: str) -> str:
    """Extract a concise opening attribute phrase (2-14 words) from a long region description."""
    s = " ".join(long_caption.strip().split())
    if not s:
        return ""
    s1 = s.split(". ")[0].rstrip(".")
    p = SPLIT_PAT.split(s1)[0].strip(" ,;:")
    words = p.split()
    if len(words) > 14:
        if "," in p and len(p.split(",")[0].split()) >= 3:
            p = p.split(",")[0].strip()
            words = p.split()
        if len(words) > 14:
            p = " ".join(words[:12]).rstrip(",;:")
    if len(p.split()) < 2:
        p = " ".join(s1.split()[:10]).rstrip(",;:")
    return p.strip()


def extract_coco_id(image_field: str):
    if not image_field:
        return None
    base = os.path.basename(str(image_field))
    m = re.search(r"(\d+)(?:\.[a-zA-Z]+)?$", base)
    return int(m.group(1)) if m else None


def iter_dam_entries(ann_obj):
    if isinstance(ann_obj, dict):
        for items in ann_obj.values():
            if isinstance(items, list):
                for it in items:
                    if isinstance(it, dict):
                        yield it
            elif isinstance(items, dict):
                yield items
    elif isinstance(ann_obj, list):
        for it in ann_obj:
            if isinstance(it, dict):
                yield it


def collect_eval_coco_ids(data_root: Path) -> set:
    """Collect COCO image IDs belonging to evaluation splits so training stays strictly leak-free."""
    excl = set()
    builtin_excl = Path(__file__).resolve().parent / "eval_exclude_coco_ids.json"
    if builtin_excl.exists():
        for cid in json.load(open(builtin_excl, encoding="utf-8")):
            excl.add(int(cid))
    karpathy = data_root / "coco" / "dataset_coco.json"
    if karpathy.exists():
        for im in json.load(open(karpathy, encoding="utf-8")).get("images", []):
            if im.get("split") in ("val", "test"):
                excl.add(int(im["cocoid"]))
    val_inst = data_root / "coco" / "annotations" / "instances_val2017.json"
    if val_inst.exists():
        for im in json.load(open(val_inst, encoding="utf-8")).get("images", []):
            excl.add(int(im["id"]))
    rec_dir = data_root / "rec"
    if rec_dir.exists():
        for jf in sorted(rec_dir.glob("refcoco*.jsonl")):
            with open(jf, encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    if "image_id" in rec:
                        excl.add(int(rec["image_id"]))
    sg = data_root / "sharegpt4v" / "share-captioner_coco_lcs_sam_1246k_1107.json"
    if sg.exists():
        for item in json.load(open(sg, encoding="utf-8"))[:1000]:
            cid = extract_coco_id(item.get("image", ""))
            if cid is not None:
                excl.add(cid)
    return excl


def build_coco_global(coco_root: Path, out_jsonl: Path, exclude_ids: set = None) -> int:
    exclude_ids = exclude_ids or set()
    cap_json = coco_root / "annotations" / "captions_train2017.json"
    img_dir = coco_root / "train2017"
    if not cap_json.exists():
        print(f"[SKIP] Missing {cap_json}")
        return 0
    data = json.load(open(cap_json, encoding="utf-8"))
    id_to_file = {im["id"]: im["file_name"] for im in data["images"]}
    by_img = defaultdict(list)
    for ann in data["annotations"]:
        c = ann["caption"].strip()
        if c:
            by_img[ann["image_id"]].append(c)

    n = 0
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for img_id, caps in by_img.items():
            if int(img_id) in exclude_ids:
                continue
            ip = img_dir / id_to_file[img_id]
            if not ip.exists():
                continue
            rec = {
                "source": "coco_train2017",
                "image_path": str(ip),
                "short_captions": caps,
                "long_caption": " ".join(caps[:3]),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    print(f"[GLOBAL] Wrote {n} records -> {out_jsonl}")
    return n


def build_regions(coco_root: Path, dam_root: Path, out_jsonl: Path, max_coco_inst: int = 60000, seed: int = 42, exclude_ids: set = None) -> int:
    exclude_ids = exclude_ids or set()
    rng = random.Random(seed)
    records = []
    img_dir = coco_root / "train2017"

    # 1. COCO train2017 instance masks
    inst_json = coco_root / "annotations" / "instances_train2017.json"
    if inst_json.exists():
        coco = COCO(str(inst_json))
        cat_map = {c["id"]: c["name"] for c in coco.loadCats(coco.getCatIds())}
        img_map = {im["id"]: im["file_name"] for im in coco.loadImgs(coco.getImgIds())}
        coco_buf = []
        for ann in coco.loadAnns(coco.getAnnIds(iscrowd=False)):
            if int(ann["image_id"]) in exclude_ids:
                continue
            if ann.get("area", 0) < 256 or not ann.get("segmentation"):
                continue
            ip = img_dir / img_map[ann["image_id"]]
            if not ip.exists():
                continue
            coco_buf.append({
                "source": "coco_inst",
                "image_path": str(ip),
                "mask": ann["segmentation"],
                "short_label": cat_map[ann["category_id"]],
                "long_caption": "",
            })
        if len(coco_buf) > max_coco_inst:
            coco_buf = rng.sample(coco_buf, max_coco_inst)
        records.extend(coco_buf)
        print(f"[COCO-INST] Selected {len(coco_buf)} region masks")

    # 2. Native DAM (nvidia/describe-anything-dataset) COCO-backed subsets (LVIS, PACO, COCOStuff)
    coco_dam_specs = [
        ("dam_lvis", dam_root / "LVIS" / "annotations.json", None),
        ("dam_paco", dam_root / "PACO" / "annotations.json", 20000),
        ("dam_cocostuff", dam_root / "COCOStuff" / "annotations.json", 10000),
    ]
    for src_name, jp, max_n in coco_dam_specs:
        if not jp.exists():
            continue
        d = json.load(open(jp, encoding="utf-8"))
        buf = []
        for it in iter_dam_entries(d):
            cid = extract_coco_id(it.get("image", ""))
            if cid is None or cid in exclude_ids:
                continue
            ip = img_dir / f"{cid:012d}.jpg"
            if not ip.exists():
                continue
            cap = (it.get("caption") or "").strip()
            m = it.get("mask_rle") or it.get("segmentation") or it.get("mask")
            if not cap or not m:
                continue
            cat = str(it.get("category") or it.get("object_name") or "").strip().replace("_", " ")
            part = str(it.get("part_name") or "").strip().replace("_", " ")
            short_label = f"{cat} {part}".strip() if part and part not in cat else cat
            buf.append({
                "source": src_name,
                "image_path": str(ip),
                "mask": m,
                "short_label": short_label,
                "long_caption": cap,
            })
        if max_n is not None and len(buf) > max_n:
            buf = rng.sample(buf, max_n)
        records.extend(buf)
        print(f"[DAM] {src_name}: selected={len(buf)}")

    # 3. Native DAM tar-backed subsets (OpenImages, Mapillary)
    tar_dam_specs = [
        ("dam_openimages", dam_root / "OpenImages", None),
        ("dam_mapillary", dam_root / "Mapillary", 6456),
    ]
    for src_name, sub_root, max_n in tar_dam_specs:
        jp = sub_root / "annotations.json"
        tar_dir = sub_root / "images"
        if not jp.exists() or not tar_dir.exists():
            continue
        avail_tars = {os.path.basename(p): p for p in glob.glob(str(tar_dir / "*.tar"))}
        if not avail_tars:
            continue
        tar_index = {}
        for tname, tfp in avail_tars.items():
            idx_map = {}
            try:
                with tarfile.open(tfp, "r") as tf:
                    for m_info in tf.getmembers():
                        if m_info.isfile():
                            base_n = os.path.basename(m_info.name)
                            stem = Path(base_n).stem
                            entry = (m_info.name, m_info.offset_data, m_info.size)
                            idx_map[base_n] = entry
                            idx_map[stem] = entry
            except Exception:
                pass
            tar_index[tname] = idx_map
        d = json.load(open(jp, encoding="utf-8"))
        buf = []
        for it in iter_dam_entries(d):
            tf_name = os.path.basename(str(it.get("tar_file", "")))
            tfp = avail_tars.get(tf_name)
            if not tfp:
                continue
            im_field = str(it.get("image") or "")
            mname = os.path.basename(im_field) if im_field else f"{it.get('img_id')}.jpg"
            if not mname.endswith((".jpg", ".png", ".jpeg")):
                mname = f"{mname}.jpg"
            cap = (it.get("caption") or "").strip()
            m = it.get("mask_rle") or it.get("segmentation") or it.get("mask")
            if not cap or not m:
                continue
            cat = str(it.get("category") or "").strip().replace("_", " ").replace("--", " ")
            idx_map = tar_index.get(tf_name, {})
            hit = idx_map.get(mname) or idx_map.get(Path(mname).stem)
            if idx_map and hit is None:
                continue
            rec = {
                "source": src_name,
                "image_path": "",
                "tar_path": tfp,
                "tar_member": hit[0] if hit else mname,
                "mask": m,
                "short_label": cat,
                "long_caption": cap,
            }
            if hit:
                rec["tar_offset"] = hit[1]
                rec["tar_size"] = hit[2]
            buf.append(rec)
        if max_n is not None and len(buf) > max_n:
            buf = rng.sample(buf, max_n)
        records.extend(buf)
        print(f"[DAM] {src_name}: selected={len(buf)}")

    # 4. Generic custom JSONL datasets under dam_root (e.g., Long-GRIT or custom region corpora)
    if dam_root.exists():
        for jf in sorted(dam_root.rglob("*.jsonl")):
            cnt = 0
            with open(jf, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    if "mask" in r and (r.get("long_caption") or r.get("caption") or r.get("short_label")):
                        lc = (r.get("long_caption") or r.get("caption") or "").strip()
                        rec = {
                            "source": r.get("source", f"custom_{jf.stem}"),
                            "image_path": r.get("image_path", ""),
                            "mask": r["mask"],
                            "short_label": (r.get("short_label") or r.get("category") or "").strip(),
                            "long_caption": lc,
                        }
                        if "tar_path" in r and "tar_member" in r:
                            rec["tar_path"] = r["tar_path"]
                            rec["tar_member"] = r["tar_member"]
                        records.append(rec)
                        cnt += 1
            if cnt:
                print(f"[CUSTOM] {jf.name}: loaded={cnt}")

    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[REGIONS] Wrote {len(records)} total records -> {out_jsonl}")
    return len(records)


def main():
    ap = argparse.ArgumentParser(description="Prepare COCO + DAM manifests for PixCLIP three-branch training")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exclude_ids = collect_eval_coco_ids(data_root)
    if exclude_ids:
        print(f"[FILTER] Excluding {len(exclude_ids)} COCO eval image IDs from training manifests")
    build_coco_global(data_root / "coco", out_dir / "train_global.jsonl", exclude_ids=exclude_ids)
    build_regions(data_root / "coco", data_root / "dam", out_dir / "train_regions.jsonl", exclude_ids=exclude_ids)


if __name__ == "__main__":
    main()
