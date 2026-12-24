#!/usr/bin/env bash
set -euo pipefail

# Reproducible 8xGPU three-branch training recipe for PixCLIP_B16.pth (EVA02-CLIP-B-16).
# Objective: L = L_CL + alpha * L_FC + beta * L_LG
# Uses public COCO + DAM manifests (or any open-world dataset in the same JSONL schema).

INIT_CKPT=${INIT_CKPT:-"checkpoints/LLM2CLIP-EVA02-B-16.pt"}
GLOBAL_MANIFEST=${GLOBAL_MANIFEST:-"data/manifests/train_global.jsonl"}
REGION_MANIFEST=${REGION_MANIFEST:-"data/manifests/train_regions.jsonl"}
TEXT_CACHE_DIR=${TEXT_CACHE_DIR:-"data/text_cache"}
OUTPUT_DIR=${OUTPUT_DIR:-"outputs/pixclip_b16"}
NPROC=${NPROC:-8}

if [ ! -f "${TEXT_CACHE_DIR}/txt_region_short_cats.npy" ]; then
    torchrun --nproc_per_node="${NPROC}" scripts/extract_text_features.py \
        --input "${REGION_MANIFEST}" --mode short-cats \
        --out-prefix "${TEXT_CACHE_DIR}/txt_region_short_cats"
fi
if [ ! -f "${TEXT_CACHE_DIR}/txt_region_short_phrases.npy" ]; then
    torchrun --nproc_per_node="${NPROC}" scripts/extract_text_features.py \
        --input "${REGION_MANIFEST}" --mode short-phrases \
        --out-prefix "${TEXT_CACHE_DIR}/txt_region_short_phrases"
fi

torchrun --nproc_per_node="${NPROC}" train/train_pixclip.py \
    --model-name EVA02-CLIP-B-16 \
    --img-size 224 \
    --init-ckpt "${INIT_CKPT}" \
    --global-manifest "${GLOBAL_MANIFEST}" \
    --region-manifest "${REGION_MANIFEST}" \
    --text-cache-dir "${TEXT_CACHE_DIR}" \
    --output-dir "${OUTPUT_DIR}" \
    --save-name PixCLIP_B16.pth \
    --alpha 0.40 \
    --beta 0.25 \
    --rho 0.25 \
    --w-global 1.8 \
    --w-short 1.1 \
    --w-short-fc 1.4 \
    --epochs 1 \
    --warmup-ratio 0.15 \
    --lr 3.2e-6 \
    --head-lr-mult 4.0 \
    --alpha-lr 1.3e-3 \
    --adaptor-lr 0.0 \
    --wd 0.02 \
    --sp-decay 0.016 \
    --sp-decay-head 0.003 \
    --ema-decay 0.986 \
    --bs-global 128 \
    --bs-region 128 \
    --k-per-img 6 \
    --phrase-prob 0.55 \
    --blur-prob 0.30 \
    --crop-scale 1.5 \
    --log-every 20 \
    --num-workers 4

echo "Training complete. Exported checkpoint: ${OUTPUT_DIR}/PixCLIP_B16.pth"
