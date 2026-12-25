#!/usr/bin/env bash
set -euo pipefail

# Reproducible 8xGPU three-branch training recipe for PixCLIP_B16.pth (EVA02-CLIP-B-16).
# Objective: L = L_CL + alpha * L_FC + beta * L_LG
# Usage:
#   bash scripts/train_b16.sh              # Default training recipe (8 epochs)
#   bash scripts/train_b16.sh --fast-mode  # Optional fast mode (1 epoch)

FAST_MODE=0
EXTRA_ARGS=()
for arg in "$@"; do
    if [ "${arg}" = "--fast-mode" ]; then
        FAST_MODE=1
    else
        EXTRA_ARGS+=("${arg}")
    fi
done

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

if [ "${FAST_MODE}" -eq 1 ]; then
    torchrun --nproc_per_node="${NPROC}" train/train_pixclip.py \
        --fast-mode \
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
        --warmup-steps 0 \
        --warmup-ratio 0.15 \
        --lr 3.2e-6 \
        --head-lr-mult 4.0 \
        --alpha-lr 1.3e-3 \
        --alpha-bias-mult 1.0 \
        --adaptor-lr 0.0 \
        --wd 0.02 \
        --min-lr-ratio 0.05 \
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
        --num-workers 4 \
        ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
else
    torchrun --nproc_per_node="${NPROC}" train/train_pixclip.py \
        --model-name EVA02-CLIP-B-16 \
        --img-size 224 \
        --init-ckpt "${INIT_CKPT}" \
        --global-manifest "${GLOBAL_MANIFEST}" \
        --region-manifest "${REGION_MANIFEST}" \
        --text-cache-dir "${TEXT_CACHE_DIR}" \
        --output-dir "${OUTPUT_DIR}" \
        --save-name PixCLIP_B16.pth \
        --alpha 0.25 \
        --beta 0.25 \
        --rho 0.25 \
        --w-global 5.0 \
        --w-short 0.65 \
        --w-short-fc 0.85 \
        --epochs 8 \
        --warmup-steps 800 \
        --lr 5e-8 \
        --head-lr-mult 8.0 \
        --alpha-lr 1.5e-5 \
        --alpha-bias-mult 256.0 \
        --adaptor-lr 0.0 \
        --wd 0.01 \
        --min-lr-ratio 0.01 \
        --bs-global 96 \
        --bs-region 128 \
        --k-per-img 8 \
        --phrase-prob 0.55 \
        --blur-prob 0.0 \
        --crop-scale 1.5 \
        --log-every 100 \
        --num-workers 4 \
        ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
fi

echo "Training complete. Exported checkpoint: ${OUTPUT_DIR}/PixCLIP_B16.pth"
