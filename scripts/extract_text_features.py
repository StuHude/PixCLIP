#!/usr/bin/env python3
"""
Distributed 4096-d text feature pre-extractor using
`microsoft/LLM2CLIP-Llama-3-8B-Instruct-CC-Finetuned`.

Supports three extraction modes:
  - captions      : Unique strings from `--field` -> `<out-prefix>.npy` & `.texts.json`
  - short-cats    : Multi-template category prompts from `short_label` -> `<out-prefix>.npy` & `.catmap.json`
  - short-phrases : Opening short phrases from `long_caption` -> `<out-prefix>.npy`, `.texts.json` & `<map-out>`
"""
import argparse
import sys
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from xiaoclip.llm2vec_encoder import LLM2CLIPTextEncoder

SHORT_TEMPLATES = [
    "a photo of a {}.",
    "a blurry photo of a {}.",
    "a photo of the {}.",
    "a good photo of a {}.",
    "a close-up photo of a {}.",
    "a rendition of a {}.",
    "a cropped photo of the {}.",
]

SPLIT_PAT = re.compile(
    r"(?:,\s*(?:featuring|showing|which|that|while|where|including|appearing|partially|positioned|located|placed|resting|hanging|held|seen|visible|surrounded|against|near|next|behind|beside|in front)\b"
    r"|\.\s+|\;\s+|,\s+and\s+(?:it|the|a|an|there)\b)",
    flags=re.IGNORECASE,
)


def extract_short_phrase(long_caption: str) -> str:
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


def load_texts(path: str, field: str):
    if path.endswith(".json"):
        obj = json.load(open(path, "r", encoding="utf-8"))
        if isinstance(obj, list):
            if obj and isinstance(obj[0], str):
                return obj
            return [str(x.get(field, "")) for x in obj]
        raise ValueError("Unsupported JSON structure")
    texts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            v = rec.get(field, "")
            if isinstance(v, list):
                texts.extend(str(s) for s in v if str(s).strip())
            elif str(v).strip():
                texts.append(str(v))
    return texts


def build_short_cats(path: str):
    cats = sorted({
        (json.loads(line).get("short_label") or "").strip().lower()
        for line in open(path, "r", encoding="utf-8")
        if (json.loads(line).get("short_label") or "").strip()
    })
    prompts = []
    cat_to_idxs = {}
    for c in cats:
        idxs = []
        for tmpl in SHORT_TEMPLATES:
            idxs.append(len(prompts))
            prompts.append(tmpl.format(c))
        cat_to_idxs[c] = idxs
    return prompts, {"cat_to_idxs": cat_to_idxs}


def build_short_phrases(path: str):
    lc_to_phrase = {}
    phrases_seen = {}
    phrases = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            lc = (json.loads(line).get("long_caption") or "").strip()
            if not lc or lc in lc_to_phrase:
                continue
            ph = extract_short_phrase(lc)
            if ph:
                lc_to_phrase[lc] = ph
                if ph not in phrases_seen:
                    phrases_seen[ph] = len(phrases)
                    phrases.append(ph)
    return phrases, lc_to_phrase


def main():
    ap = argparse.ArgumentParser(description="Pre-extract 4096-d LLM2CLIP text features")
    ap.add_argument("--input", required=True)
    ap.add_argument("--mode", choices=["captions", "short-cats", "short-phrases"], default="captions")
    ap.add_argument("--field", default="long_caption")
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--map-out", default="", help="Optional JSON path for long-to-phrase mapping in short-phrases mode")
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)

    t0 = time.time()
    catmap_meta = None
    phrase_map = None

    if args.mode == "short-cats":
        texts, catmap_meta = build_short_cats(args.input)
    elif args.mode == "short-phrases":
        texts, phrase_map = build_short_phrases(args.input)
    else:
        raw_texts = load_texts(args.input, args.field)
        seen = {}
        texts = []
        for s in raw_texts:
            s2 = s.strip()
            if s2 and s2 not in seen:
                seen[s2] = len(texts)
                texts.append(s2)

    total = len(texts)
    if rank == 0:
        print(f"[TEXT-EXTRACT] mode={args.mode} input={args.input} unique={total} world={world}", flush=True)

    enc = LLM2CLIPTextEncoder(device=f"cuda:{local_rank}", dtype=torch.bfloat16)
    sorted_order = sorted(range(total), key=lambda i: len(texts[i]))
    my_orig_idxs = sorted_order[rank::world]
    my_texts = [texts[i] for i in my_orig_idxs]
    my_feats = enc.encode(my_texts, batch_size=args.batch_size, sort_by_length=False).half().numpy()

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    shard_f = Path(f"{args.out_prefix}.rank{rank}.npy")
    np.save(shard_f, my_feats)
    dist.barrier()

    if rank == 0:
        full = np.zeros((total, 4096), dtype=np.float16)
        for r in range(world):
            sf = Path(f"{args.out_prefix}.rank{r}.npy")
            full[sorted_order[r::world]] = np.load(sf)
            sf.unlink()
        np.save(f"{args.out_prefix}.npy", full)
        with open(f"{args.out_prefix}.texts.json", "w", encoding="utf-8") as f:
            json.dump(texts, f, ensure_ascii=False)
        if catmap_meta is not None:
            with open(f"{args.out_prefix}.catmap.json", "w", encoding="utf-8") as f:
                json.dump(catmap_meta, f, ensure_ascii=False)
        if phrase_map is not None:
            mp = Path(args.map_out) if args.map_out else out_prefix.parent / "region_short_phrases.map.json"
            with open(mp, "w", encoding="utf-8") as f:
                json.dump(phrase_map, f, ensure_ascii=False)
        print(f"[SAVED] {args.out_prefix}.npy shape={full.shape} ({time.time() - t0:.1f}s)", flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
