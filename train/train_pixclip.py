#!/usr/bin/env python3
"""
PixCLIP Three-Branch Training Script.

Implements the exact three-branch alignment objective from the PixCLIP paper:
    L = L_CL + alpha * L_FC + beta * L_LG

  1. L_CL (Mask-Text Contrastive Learning, Eq. 3):
     Aligns masked region embeddings e_v = V(I, M) with region captions,
     together with all-1 mask full-image alignment for global retrieval.
  2. L_FC (Fine-Grained Cropping Alignment, Eq. 4):
     L_FC = L_CL(v_c, e_v), aligning tightly cropped region visual embeddings
     v_c = V(I_c, M_c) with full-image masked region visual embeddings e_v.
  3. L_LG (Local-Global Representation Enhancement, Eq. 6):
     Extracts dense patch features from the full image under an all-1 mask
     (I, M_1), applies mask-guided Average Pooling (RoI pooling) over patches
     with overlap |M cap P| / |P| > rho followed by the visual projection head
     to obtain f'_v, and aligns f'_v with e_v.

Standard EVA02-CLIP-B-16 + alpha_patch_embed architecture (317 state-dict keys).
"""
import argparse
import sys
import io
import json
import math
import os
import random
import tarfile
import time
from collections import OrderedDict, defaultdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import cv2
cv2.setNumThreads(0)
try:
    cv2.ocl.setUseOpenCL(False)
except Exception:
    pass

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFile
from pycocotools import mask as mask_util
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors
from torch.utils.data import DataLoader, Dataset, Sampler
from torch.utils.data.distributed import DistributedSampler

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from xiaoclip import create_model

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

PIXEL_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(3, 1, 1)
PIXEL_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(3, 1, 1)
ALPHA_NORM_ONE = (1.0 - 0.5) / 0.26


class FastTarReader:
    """O(1) pread reader when tar_offset/tar_size are indexed; falls back to tarfile."""
    def __init__(self, max_open: int = 48):
        self.max_open = max_open
        self.fds = {}
        self.tars = {}

    def read_bytes(self, rec: dict) -> bytes:
        tp = rec["tar_path"]
        if "tar_offset" in rec and "tar_size" in rec:
            fd = self.fds.get(tp)
            if fd is None:
                if len(self.fds) >= self.max_open:
                    old_k, old_fd = next(iter(self.fds.items()))
                    try:
                        os.close(old_fd)
                    except Exception:
                        pass
                    del self.fds[old_k]
                fd = os.open(tp, os.O_RDONLY)
                self.fds[tp] = fd
            return os.pread(fd, int(rec["tar_size"]), int(rec["tar_offset"]))
        tf = self.tars.get(tp)
        if tf is None:
            if len(self.tars) >= self.max_open:
                old_k, old_tf = next(iter(self.tars.items()))
                try:
                    old_tf.close()
                except Exception:
                    pass
                del self.tars[old_k]
            tf = tarfile.open(tp, "r")
            self.tars[tp] = tf
        return tf.extractfile(rec["tar_member"]).read()


def load_rgb_np(rec: dict, tar_reader: FastTarReader) -> np.ndarray:
    if rec.get("tar_path") and rec.get("tar_member"):
        raw = tar_reader.read_bytes(rec)
    else:
        with open(rec["image_path"], "rb") as f:
            raw = f.read()
    img = Image.open(io.BytesIO(raw))
    if len(raw) > 250_000:
        try:
            img.draft("RGB", (640, 640))
        except Exception:
            pass
    if img.mode != "RGB":
        img = img.convert("RGB")
    return np.asarray(img)


def decode_mask(mask_obj, h: int, w: int) -> np.ndarray:
    if isinstance(mask_obj, dict) and "counts" in mask_obj:
        rle = mask_obj
        if isinstance(rle["counts"], str):
            rle = {"size": rle["size"], "counts": rle["counts"].encode("utf-8")}
        m = mask_util.decode(rle)
        if m.ndim == 3:
            m = m[:, :, 0]
        return (m > 0).astype(np.uint8)
    if isinstance(mask_obj, list):
        if len(mask_obj) == 4 and all(isinstance(v, (int, float)) for v in mask_obj):
            x, y, bw, bh = mask_obj
            m = np.zeros((h, w), dtype=np.uint8)
            x0, y0 = max(0, int(x)), max(0, int(y))
            x1, y1 = min(w, int(x + bw)), min(h, int(y + bh))
            if x1 > x0 and y1 > y0:
                m[y0:y1, x0:x1] = 1
            return m
        rle = mask_util.merge(mask_util.frPyObjects(mask_obj, h, w))
        m = mask_util.decode(rle)
        if m.ndim == 3:
            m = m[:, :, 0]
        return (m > 0).astype(np.uint8)
    return np.ones((h, w), dtype=np.uint8)


def rgb_uint8_to_tensor(img_r: np.ndarray) -> torch.Tensor:
    t = img_r.transpose(2, 0, 1).astype(np.float32)
    t *= (1.0 / 255.0)
    t -= PIXEL_MEAN
    t /= PIXEL_STD
    return torch.from_numpy(t)


def masked_square_crop_resized(
    img_np: np.ndarray,
    bi_mask: np.ndarray,
    img_size: int = 224,
    scale: float = 1.5,
    pad_val: int = 255,
):
    mh, mw = bi_mask.shape[:2]
    ih, iw = img_np.shape[:2]
    x0, y0, bw, bh = cv2.boundingRect(bi_mask)
    if bw <= 0 or bh <= 0:
        im_r = cv2.resize(img_np, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        m_r = cv2.resize(bi_mask * 255, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        return im_r, m_r

    side = float(max(bh, bw))
    cx, cy = x0 + 0.5 * bw, y0 + 0.5 * bh
    half = 0.5 * scale * side
    wx0, wx1 = cx - half, cx + half
    wy0, wy1 = cy - half, cy + half
    win_side = max(1.0, wx1 - wx0)

    sx0, sx1 = max(0, int(math.floor(wx0))), min(mw, int(math.ceil(wx1)))
    sy0, sy1 = max(0, int(math.floor(wy0))), min(mh, int(math.ceil(wy1)))

    out_img = np.full((img_size, img_size, 3), pad_val, dtype=np.uint8)
    out_m = np.zeros((img_size, img_size), dtype=np.uint8)

    if sx1 > sx0 and sy1 > sy0:
        dx0 = max(0, int(round((sx0 - wx0) / win_side * img_size)))
        dx1 = min(img_size, int(round((sx1 - wx0) / win_side * img_size)))
        dy0 = max(0, int(round((sy0 - wy0) / win_side * img_size)))
        dy1 = min(img_size, int(round((sy1 - wy0) / win_side * img_size)))
        tw, th = dx1 - dx0, dy1 - dy0
        if tw > 0 and th > 0:
            ix0 = max(0, min(iw - 1, int(round(sx0 * iw / mw))))
            ix1 = max(ix0 + 1, min(iw, int(round(sx1 * iw / mw))))
            iy0 = max(0, min(ih - 1, int(round(sy0 * ih / mh))))
            iy1 = max(iy0 + 1, min(ih, int(round(sy1 * ih / mh))))
            out_img[dy0:dy1, dx0:dx1] = cv2.resize(img_np[iy0:iy1, ix0:ix1], (tw, th), interpolation=cv2.INTER_LINEAR)
            out_m[dy0:dy1, dx0:dx1] = cv2.resize(bi_mask[sy0:sy1, sx0:sx1] * 255, (tw, th), interpolation=cv2.INTER_LINEAR)
    return out_img, out_m


class GlobalImageDataset(Dataset):
    """Full-image dataset paired with pre-extracted 4096-d long/short caption features."""
    def __init__(self, manifest_path, long_txt_prefix, short_txt_prefix, img_size: int = 224):
        self.img_size = img_size
        raw_records = [json.loads(l) for l in open(manifest_path, encoding="utf-8")]
        txts_l = json.load(open(f"{long_txt_prefix}.texts.json", encoding="utf-8"))
        self.long_map = {t: i for i, t in enumerate(txts_l)}
        self.long_feats = np.load(f"{long_txt_prefix}.npy", mmap_mode="r")

        txts_s = json.load(open(f"{short_txt_prefix}.texts.json", encoding="utf-8"))
        self.short_map = {t: i for i, t in enumerate(txts_s)}
        self.short_feats = np.load(f"{short_txt_prefix}.npy", mmap_mode="r")

        self.records = []
        for rec in raw_records:
            lc = (rec.get("long_caption") or "").strip()
            scs = [c.strip() for c in (rec.get("short_captions") or []) if c and c.strip() in self.short_map]
            has_l = bool(lc and lc in self.long_map)
            if has_l or scs:
                rec["_lc_idx"] = self.long_map[lc] if has_l else -1
                rec["_sc_idxs"] = [self.short_map[c] for c in scs]
                self.records.append(rec)
        self.tar_reader = None

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        if self.tar_reader is None:
            self.tar_reader = FastTarReader()
        rec = self.records[i]
        try:
            img_np = load_rgb_np(rec, self.tar_reader)
            if random.random() < 0.5:
                img_np = img_np[:, ::-1, :]
            im_r = cv2.resize(img_np, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            x = rgb_uint8_to_tensor(im_r)
        except Exception:
            x = torch.zeros(3, self.img_size, self.img_size)
        alpha = torch.ones((1, self.img_size, self.img_size), dtype=torch.float32)

        lidx = rec["_lc_idx"]
        sc_idxs = rec["_sc_idxs"]
        use_long = (lidx >= 0) and (not sc_idxs or random.random() < 0.55)
        if use_long:
            txt_4096 = torch.from_numpy(np.array(self.long_feats[lidx], dtype=np.float32))
        else:
            sidx = random.choice(sc_idxs)
            txt_4096 = torch.from_numpy(np.array(self.short_feats[sidx], dtype=np.float32))
        return x, alpha, txt_4096


class RegionTriBranchDataset(Dataset):
    """Region mask-caption dataset returning full-image, mask, tightly cropped view, and 4096-d text features."""
    def __init__(
        self,
        manifest_path,
        short_cat_prefix,
        long_cap_prefix,
        phrase_prefix: str = "",
        phrase_map_path: str = "",
        phrase_prob: float = 0.55,
        crop_scale: float = 1.5,
        img_size: int = 224,
    ):
        self.img_size = img_size
        self.phrase_prob = float(phrase_prob)
        self.crop_scale = float(crop_scale)

        meta = json.load(open(f"{short_cat_prefix}.catmap.json", encoding="utf-8"))
        self.cat_to_feat_idxs = meta["cat_to_idxs"]
        self.cat_to_id = {c: i for i, c in enumerate(sorted(self.cat_to_feat_idxs.keys()))}
        self.short_feats = np.load(f"{short_cat_prefix}.npy", mmap_mode="r")

        txts = json.load(open(f"{long_cap_prefix}.texts.json", encoding="utf-8"))
        long_map = {t: i for i, t in enumerate(txts)}
        self.long_feats = np.load(f"{long_cap_prefix}.npy", mmap_mode="r")

        phrase_map = {}
        lc_to_phrase = {}
        self.phrase_feats = None
        if phrase_prefix and phrase_map_path and self.phrase_prob > 0 and os.path.exists(phrase_map_path):
            lc_to_phrase = json.load(open(phrase_map_path, encoding="utf-8"))
            ptxts = json.load(open(f"{phrase_prefix}.texts.json", encoding="utf-8"))
            phrase_map = {t: i for i, t in enumerate(ptxts)}
            self.phrase_feats = np.load(f"{phrase_prefix}.npy", mmap_mode="r")

        self.records = []
        self.img_keys = []
        with open(manifest_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                lc = (r.get("long_caption") or "").strip()
                sl = (r.get("short_label") or "").strip().lower()
                lidx = long_map.get(lc, -1) if lc else -1
                cid = self.cat_to_id.get(sl, -1) if sl else -1
                if lidx < 0 and cid < 0:
                    continue
                pidx = -1
                if lidx >= 0 and self.phrase_feats is not None:
                    ph = lc_to_phrase.get(lc, "")
                    if ph:
                        pidx = phrase_map.get(ph, -1)
                ikey = r.get("image_path") or (r.get("tar_path", "") + "::" + r.get("tar_member", ""))
                compact = {
                    "image_path": r.get("image_path", ""),
                    "mask": r["mask"],
                    "lidx": lidx,
                    "pidx": pidx,
                    "cid": cid,
                    "sl": sl if cid >= 0 else "",
                }
                if r.get("tar_path"):
                    compact["tar_path"] = r["tar_path"]
                    compact["tar_member"] = r["tar_member"]
                    if "tar_offset" in r:
                        compact["tar_offset"] = r["tar_offset"]
                        compact["tar_size"] = r["tar_size"]
                self.records.append(compact)
                self.img_keys.append(ikey)
        self.tar_reader = None
        self._img_lru = {}

    def __len__(self):
        return len(self.records)

    def _get_img_np(self, rec):
        ikey = rec["image_path"] or (rec.get("tar_path", "") + "::" + rec.get("tar_member", ""))
        cached = self._img_lru.get(ikey)
        if cached is not None:
            return cached
        if len(self._img_lru) >= 24:
            self._img_lru.clear()
        img_np = load_rgb_np(rec, self.tar_reader)
        im_r = cv2.resize(img_np, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        val = (img_np, im_r)
        self._img_lru[ikey] = val
        return val

    def __getitem__(self, idx):
        if self.tar_reader is None:
            self.tar_reader = FastTarReader()
        rec = self.records[idx]
        try:
            img_np, im_r = self._get_img_np(rec)
            ih, iw = img_np.shape[:2]
            m = decode_mask(rec["mask"], ih, iw)
            do_flip = random.random() < 0.5

            m_r_u8 = cv2.resize(m * 255, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            sc = self.crop_scale if random.random() < 0.80 else random.uniform(1.25, 1.75)
            pad_v = 255 if random.random() < 0.90 else 120
            c_img_r, c_m_r_u8 = masked_square_crop_resized(img_np, m, img_size=self.img_size, scale=sc, pad_val=pad_v)

            if do_flip:
                im_use = np.ascontiguousarray(im_r[:, ::-1, :])
                m_r_u8 = np.ascontiguousarray(m_r_u8[:, ::-1])
                c_img_r = np.ascontiguousarray(c_img_r[:, ::-1, :])
                c_m_r_u8 = np.ascontiguousarray(c_m_r_u8[:, ::-1])
            else:
                im_use = im_r

            x_full = rgb_uint8_to_tensor(im_use)
            raw_m_f = m_r_u8.astype(np.float32) * (1.0 / 255.0)
            raw_m = torch.from_numpy(raw_m_f).unsqueeze(0)
            alpha_m = torch.from_numpy((raw_m_f - 0.5) * (1.0 / 0.26)).unsqueeze(0)

            x_crop = rgb_uint8_to_tensor(c_img_r)
            c_m_f = c_m_r_u8.astype(np.float32) * (1.0 / 255.0)
            alpha_crop = torch.from_numpy((c_m_f - 0.5) * (1.0 / 0.26)).unsqueeze(0)
        except Exception:
            x_full = torch.zeros(3, self.img_size, self.img_size)
            x_crop = x_full
            raw_m = torch.ones((1, self.img_size, self.img_size), dtype=torch.float32)
            alpha_m = torch.full((1, self.img_size, self.img_size), ALPHA_NORM_ONE)
            alpha_crop = alpha_m

        lidx = rec["lidx"]
        pidx = rec["pidx"]
        cid = rec["cid"]
        if lidx >= 0:
            if pidx >= 0 and self.phrase_prob > 0 and random.random() < self.phrase_prob:
                t_reg = torch.from_numpy(np.array(self.phrase_feats[pidx], dtype=np.float32))
                tid_reg = 500000 + pidx
            else:
                t_reg = torch.from_numpy(np.array(self.long_feats[lidx], dtype=np.float32))
                tid_reg = 5000000 + lidx
        else:
            fidx = random.choice(self.cat_to_feat_idxs[rec["sl"]])
            t_reg = torch.from_numpy(np.array(self.short_feats[fidx], dtype=np.float32))
            tid_reg = cid

        if cid >= 0:
            sfidx = random.choice(self.cat_to_feat_idxs[rec["sl"]])
            t_short = torch.from_numpy(np.array(self.short_feats[sfidx], dtype=np.float32))
        else:
            t_short = t_reg

        return x_full, alpha_m, raw_m, x_crop, alpha_crop, t_reg, tid_reg, t_short, cid


class SameImageChunkedBatchSampler(Sampler):
    """Groups up to `k_per_img` regions from the same image into each batch for hard negatives."""
    def __init__(
        self,
        dataset: RegionTriBranchDataset,
        batch_size: int,
        k_per_img: int = 8,
        num_replicas: int = 1,
        rank: int = 0,
        seed: int = 42,
    ):
        self.batch_size = batch_size
        self.k_per_img = k_per_img
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0
        by_img = defaultdict(list)
        for idx, ik in enumerate(dataset.img_keys):
            by_img[ik].append(idx)
        self.img_lists = list(by_img.values())
        self.total_items = len(dataset)

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        chunks = []
        for grp in self.img_lists:
            g = list(grp)
            rng.shuffle(g)
            for i in range(0, len(g), self.k_per_img):
                chunks.append(g[i : i + self.k_per_img])
        rng.shuffle(chunks)

        all_batches = []
        cur = []
        for ch in chunks:
            if len(cur) + len(ch) > self.batch_size:
                need = self.batch_size - len(cur)
                cur.extend(ch[:need])
                all_batches.append(cur)
                cur = list(ch[need:])
            else:
                cur.extend(ch)
                if len(cur) == self.batch_size:
                    all_batches.append(cur)
                    cur = []

        n_total = (len(all_batches) // self.num_replicas) * self.num_replicas
        for bi in range(self.rank, n_total, self.num_replicas):
            yield all_batches[bi]

    def __len__(self):
        return max(1, (self.total_items // self.batch_size) // self.num_replicas)


class _AllGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ws = dist.get_world_size()
        out = [torch.empty_like(x) for _ in range(ws)]
        dist.all_gather(out, x.contiguous())
        return torch.cat(out, dim=0)

    @staticmethod
    def backward(ctx, grad_out):
        ws = dist.get_world_size()
        rk = dist.get_rank()
        return grad_out.chunk(ws, dim=0)[rk].contiguous() * ws


def symmetric_infonce(v_emb, t_emb, logit_scale, class_ids=None, gather: bool = False):
    if gather and dist.is_initialized() and dist.get_world_size() > 1:
        v_emb = _AllGather.apply(v_emb)
        t_emb = _AllGather.apply(t_emb)
        if class_ids is not None:
            ws = dist.get_world_size()
            c_list = [torch.empty_like(class_ids) for _ in range(ws)]
            dist.all_gather(c_list, class_ids.contiguous())
            class_ids = torch.cat(c_list, dim=0)
    scale = logit_scale.exp().clamp(max=100.0)
    logits = scale * (v_emb @ t_emb.T)
    n = logits.size(0)
    if class_ids is None:
        labels = torch.arange(n, device=logits.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    pos_mask = (class_ids.unsqueeze(1) == class_ids.unsqueeze(0)).float()
    row_tgt = pos_mask / pos_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    col_tgt = pos_mask / pos_mask.sum(dim=0, keepdim=True).clamp(min=1.0)
    return 0.5 * (
        -(row_tgt * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
        - (col_tgt * F.log_softmax(logits.T, dim=1)).sum(dim=1).mean()
    )


def extract_roi_pooled_features(visual, patch_map: torch.Tensor, raw_mask: torch.Tensor, rho: float = 0.25) -> torch.Tensor:
    """Mask-guided RoI Average Pooling over dense full-image patches (|M cap P| / |P| > rho)."""
    B, C, H, W = patch_map.shape
    overlap = F.adaptive_avg_pool2d(raw_mask.float(), (H, W))
    sel = (overlap > rho).float()
    empty = sel.sum(dim=(2, 3), keepdim=True) < 0.5
    if empty.any():
        ov_flat = overlap.view(B, -1)
        top_idx = ov_flat.argmax(dim=1)
        fb = torch.zeros_like(ov_flat)
        fb.scatter_(1, top_idx.unsqueeze(1), 1.0)
        fb = fb.view(B, 1, H, W)
        sel = torch.where(empty, fb, sel)

    sel_cast = sel.to(dtype=patch_map.dtype)
    denom = sel_cast.sum(dim=(2, 3)).clamp(min=1.0)
    pooled = (patch_map * sel_cast).sum(dim=(2, 3)) / denom
    if getattr(visual, "fc_norm", None) is not None:
        pooled = visual.fc_norm(pooled)
    proj_feat = visual.head(pooled)
    return F.normalize(proj_feat.float(), dim=-1)


def coalesced_all_reduce_grads(model):
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    if not grads:
        return
    flat = _flatten_dense_tensors(grads)
    dist.all_reduce(flat, op=dist.ReduceOp.AVG)
    for g, synced in zip(grads, _unflatten_dense_tensors(flat, grads)):
        g.copy_(synced)


@torch.no_grad()
def enforce_exact_zero_dc(model):
    proj = model.visual.alpha_patch_embed.proj
    if proj.bias is not None:
        proj.bias.data.copy_(-proj.weight.data.sum(dim=(1, 2, 3)))


def _worker_init(_wid):
    cv2.setNumThreads(0)
    torch.set_num_threads(1)


def infinite_loader(dl, sampler):
    epoch = 0
    while True:
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        for batch in dl:
            yield batch
        epoch += 1


def export_clean_state_dict(state_dict: dict, out_path: Path, zero_dc: bool = True):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sd = OrderedDict((k, v.detach().cpu()) for k, v in state_dict.items())
    if zero_dc and "visual.alpha_patch_embed.proj.bias" in sd:
        sd["visual.alpha_patch_embed.proj.bias"] = -sd["visual.alpha_patch_embed.proj.weight"].sum(dim=(1, 2, 3))
    torch.save(sd, out_path)
    print(f"[CKPT] Saved {out_path} ({len(sd)} keys)", flush=True)


def main():
    ap = argparse.ArgumentParser(description="PixCLIP Three-Branch Training (L = L_CL + alpha * L_FC + beta * L_LG)")
    ap.add_argument("--model-name", default="EVA02-CLIP-B-16")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--global-manifest", required=True)
    ap.add_argument("--region-manifest", required=True)
    ap.add_argument("--text-cache-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--save-name", default="PixCLIP_B16.pth")

    # Three-branch objective weights (Paper Eq. 3 / 4 / 6 / 7)
    ap.add_argument("--alpha", type=float, default=0.25, help="Weight of Fine-Grained Cropping Alignment L_FC = L_CL(v_c, e_v)")
    ap.add_argument("--beta", type=float, default=0.25, help="Weight of Local-Global RoI Enhancement L_LG")
    ap.add_argument("--rho", type=float, default=0.25, help="Patch overlap threshold rho for RoI pooling")
    ap.add_argument("--w-global", type=float, default=5.5, help="Weight of full-image all-1 mask contrastive loss inside L_CL")
    ap.add_argument("--w-short", type=float, default=0.85, help="Weight of short category text alignment inside L_CL")

    # Schedule & optimizer (Paper Table 11 defaults)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--warmup-steps", type=int, default=800)
    ap.add_argument("--bs-global", type=int, default=96)
    ap.add_argument("--bs-region", type=int, default=128)
    ap.add_argument("--k-per-img", type=int, default=8)
    ap.add_argument("--alpha-lr", type=float, default=1.0e-5, help="Mask Conv learning rate (1e-5)")
    ap.add_argument("--alpha-bias-mult", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=6.0e-8, help="Backbone learning rate (~1e-7 scale)")
    ap.add_argument("--head-lr-mult", type=float, default=22.0)
    ap.add_argument("--adaptor-lr", type=float, default=0.0)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--min-lr-ratio", type=float, default=0.01)

    # Data & saving
    ap.add_argument("--phrase-prob", type=float, default=0.55)
    ap.add_argument("--crop-scale", type=float, default=1.5)
    ap.add_argument("--zero-dc", action="store_true")
    ap.add_argument("--save-epochs", default="")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    seed = args.seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = create_model(
        args.model_name, force_custom_clip=True, pretrained=None,
        use_alpha_channel=True, pre_extract_feature=True,
    )
    init_sd = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    if isinstance(init_sd, dict) and "state_dict" in init_sd:
        init_sd = init_sd["state_dict"]
    res = model.load_state_dict(init_sd, strict=False)
    if "visual.alpha_patch_embed.proj.weight" in res.missing_keys:
        nn.init.zeros_(model.visual.alpha_patch_embed.proj.weight)
        if model.visual.alpha_patch_embed.proj.bias is not None:
            nn.init.zeros_(model.visual.alpha_patch_embed.proj.bias)
    if args.zero_dc:
        enforce_exact_zero_dc(model)
    model = model.to(device)
    for p in model.parameters():
        dist.broadcast(p.data, src=0)

    alpha_decay, alpha_nodecay = [], []
    head_decay, head_nodecay = [], []
    vis_decay, vis_nodecay = [], []
    adaptor_decay, adaptor_nodecay = [], []

    for name, p in model.named_parameters():
        is_nodecay = p.ndim < 2 or any(k in name for k in ("bias", "norm", "pos_embed", "cls_token", "gamma"))
        if name == "logit_scale":
            p.requires_grad_(False)
        elif name.startswith("text."):
            if args.adaptor_lr > 0:
                p.requires_grad_(True)
                (adaptor_nodecay if is_nodecay else adaptor_decay).append(p)
            else:
                p.requires_grad_(False)
        elif "alpha_patch_embed" in name:
            p.requires_grad_(True)
            (alpha_nodecay if is_nodecay else alpha_decay).append(p)
        elif name.startswith("visual.head") or name.startswith("visual.fc_norm"):
            p.requires_grad_(True)
            (head_nodecay if is_nodecay else head_decay).append(p)
        else:
            p.requires_grad_(True)
            (vis_nodecay if is_nodecay else vis_decay).append(p)

    param_groups = []
    if alpha_decay:
        param_groups.append({"params": alpha_decay, "lr": args.alpha_lr, "weight_decay": args.wd, "base_lr": args.alpha_lr})
    if alpha_nodecay:
        b_lr = args.alpha_lr * args.alpha_bias_mult
        param_groups.append({"params": alpha_nodecay, "lr": b_lr, "weight_decay": 0.0, "base_lr": b_lr})
    if head_decay:
        hlr = args.lr * args.head_lr_mult
        param_groups.append({"params": head_decay, "lr": hlr, "weight_decay": args.wd, "base_lr": hlr})
    if head_nodecay:
        hlr = args.lr * args.head_lr_mult
        param_groups.append({"params": head_nodecay, "lr": hlr, "weight_decay": 0.0, "base_lr": hlr})
    if vis_decay:
        param_groups.append({"params": vis_decay, "lr": args.lr, "weight_decay": args.wd, "base_lr": args.lr})
    if vis_nodecay:
        param_groups.append({"params": vis_nodecay, "lr": args.lr, "weight_decay": 0.0, "base_lr": args.lr})
    if adaptor_decay:
        param_groups.append({"params": adaptor_decay, "lr": args.adaptor_lr, "weight_decay": args.wd, "base_lr": args.adaptor_lr})
    if adaptor_nodecay:
        param_groups.append({"params": adaptor_nodecay, "lr": args.adaptor_lr, "weight_decay": 0.0, "base_lr": args.adaptor_lr})

    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-6)

    tc = Path(args.text_cache_dir)
    ds_g = GlobalImageDataset(args.global_manifest, tc / "txt_global_long", tc / "txt_global_short", img_size=args.img_size)
    ds_r = RegionTriBranchDataset(
        args.region_manifest,
        tc / "txt_region_short_cats",
        tc / "txt_region_long",
        phrase_prefix=str(tc / "txt_region_short_phrases") if args.phrase_prob > 0 else "",
        phrase_map_path=str(tc / "region_short_phrases.map.json") if args.phrase_prob > 0 else "",
        phrase_prob=args.phrase_prob,
        crop_scale=args.crop_scale,
        img_size=args.img_size,
    )

    sp_g = DistributedSampler(ds_g, num_replicas=world, rank=rank, shuffle=True, drop_last=True)
    sp_r = SameImageChunkedBatchSampler(
        ds_r, batch_size=args.bs_region, k_per_img=args.k_per_img,
        num_replicas=world, rank=rank, seed=args.seed,
    )

    steps_per_epoch = len(sp_r)
    total_steps = max(1, args.epochs * steps_per_epoch)
    save_epochs = set(int(x) for x in args.save_epochs.split(",") if x.strip())

    if rank == 0:
        print(
            f"[INIT] model={args.model_name} global={len(ds_g)} regions={len(ds_r)} "
            f"epochs={args.epochs} steps/ep={steps_per_epoch} total={total_steps} warmup={args.warmup_steps} "
            f"alpha={args.alpha} beta={args.beta} rho={args.rho} w_g={args.w_global} w_s={args.w_short} "
            f"alpha_lr={args.alpha_lr} lr={args.lr} head_mult={args.head_lr_mult} bs={args.bs_region}x{world}",
            flush=True,
        )

    dl_g = DataLoader(
        ds_g, batch_size=args.bs_global, sampler=sp_g,
        num_workers=min(2, args.num_workers), pin_memory=True, drop_last=True,
        persistent_workers=(args.num_workers > 0), worker_init_fn=_worker_init,
    )
    dl_r = DataLoader(
        ds_r, batch_sampler=sp_r, num_workers=args.num_workers,
        pin_memory=True, persistent_workers=(args.num_workers > 0), worker_init_fn=_worker_init,
    )
    it_g = infinite_loader(dl_g, sp_g)

    out_dir = Path(args.output_dir)
    t0 = time.time()
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        sp_r.set_epoch(epoch - 1)
        for batch_r in dl_r:
            global_step += 1
            if global_step <= args.warmup_steps:
                mult = global_step / max(1, args.warmup_steps)
            else:
                prog = min(1.0, (global_step - args.warmup_steps) / max(1, total_steps - args.warmup_steps))
                mult = args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * mult

            opt.zero_grad(set_to_none=True)

            gx, ga, gtxt = next(it_g)
            x_full, alpha_m, raw_m, x_crop, alpha_crop, t_reg, tid_reg, t_short, cid = batch_r

            gx = gx.to(device, non_blocking=True)
            ga = ga.to(device, non_blocking=True)
            gtxt = gtxt.to(device, non_blocking=True)

            x_full = x_full.to(device, non_blocking=True)
            alpha_m = alpha_m.to(device, non_blocking=True)
            raw_m = raw_m.to(device, non_blocking=True)
            x_crop = x_crop.to(device, non_blocking=True)
            alpha_crop = alpha_crop.to(device, non_blocking=True)
            t_reg = t_reg.to(device, non_blocking=True)
            tid_reg = tid_reg.to(device, non_blocking=True)
            t_short = t_short.to(device, non_blocking=True)
            cid = cid.to(device, non_blocking=True)
            valid_short = cid >= 0

            # Branch 1a: Full-image all-1 mask alignment inside L_CL (all-gathered across GPUs)
            if args.w_global > 0:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    gv = model.encode_image(gx, alpha=ga, normalize=True)
                    if args.adaptor_lr > 0:
                        gt = model.encode_text(gtxt, normalize=True)
                    else:
                        with torch.no_grad():
                            gt = model.encode_text(gtxt, normalize=True)
                    l_cl_glob = symmetric_infonce(gv.float(), gt.float(), model.logit_scale, gather=True)
                (args.w_global * l_cl_glob).backward()
            else:
                l_cl_glob = x_full.new_zeros((), dtype=torch.float32)

            # Branch 1b (L_CL) + Branch 2 (Eq. 4 L_FC = L_CL(v_c, e_v)) + Branch 3 (Eq. 6 L_LG)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                e_v = model.encode_image(x_full, alpha=alpha_m, normalize=True)
                if args.adaptor_lr > 0:
                    et_reg = model.encode_text(t_reg, normalize=True)
                    et_short = model.encode_text(t_short, normalize=True)
                else:
                    with torch.no_grad():
                        et_reg = model.encode_text(t_reg, normalize=True)
                        et_short = model.encode_text(t_short, normalize=True)

                l_cl_reg = symmetric_infonce(
                    e_v.float(), et_reg.float(), model.logit_scale, class_ids=tid_reg, gather=False
                )
                if args.w_short > 0 and valid_short.any():
                    l_cl_reg = l_cl_reg + args.w_short * symmetric_infonce(
                        e_v[valid_short].float(), et_short[valid_short].float(),
                        model.logit_scale, class_ids=cid[valid_short], gather=False
                    )

                if args.alpha > 0:
                    v_c = model.encode_image(x_crop, alpha=alpha_crop, normalize=True)
                    l_fc = symmetric_infonce(v_c.float(), e_v.float(), model.logit_scale, gather=False)
                else:
                    l_fc = e_v.new_zeros((), dtype=torch.float32)

                if args.beta > 0:
                    ones_m = torch.ones((x_full.size(0), 1, args.img_size, args.img_size), device=device, dtype=x_full.dtype)
                    _, patch_map = model.visual.forward_features(x_full, alpha=ones_m, return_patch_map=True)
                    f_roi = extract_roi_pooled_features(model.visual, patch_map, raw_m, rho=args.rho)
                    l_lg = symmetric_infonce(f_roi.float(), e_v.float(), model.logit_scale, gather=False)
                else:
                    l_lg = e_v.new_zeros((), dtype=torch.float32)

            loss_main = l_cl_reg + args.alpha * l_fc + args.beta * l_lg
            loss_main.backward()

            coalesced_all_reduce_grads(model)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if args.zero_dc:
                enforce_exact_zero_dc(model)

            if rank == 0 and (global_step % args.log_every == 0 or global_step == 1):
                dt = time.time() - t0
                print(
                    f"[ep {epoch}/{args.epochs} | it {global_step:4d}/{total_steps}] lr={opt.param_groups[0]['lr']:.2e} "
                    f"L_CL={l_cl_reg.item():.3f} L_G={l_cl_glob.item():.3f} "
                    f"L_FC={l_fc.item():.3f} L_LG={l_lg.item():.3f} "
                    f"({global_step / dt:.2f} it/s, {dt:.0f}s)",
                    flush=True,
                )

        if rank == 0 and epoch in save_epochs:
            export_clean_state_dict(model.state_dict(), out_dir / f"epoch_{epoch:02d}.pth", zero_dc=args.zero_dc)

    if rank == 0:
        export_clean_state_dict(model.state_dict(), out_dir / args.save_name, zero_dc=args.zero_dc)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
