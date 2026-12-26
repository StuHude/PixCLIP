#!/usr/bin/env bash
set -euo pipefail

CKPT=${CKPT:-"checkpoints/PixCLIP_B16.pth"}
DATA_ROOT=${DATA_ROOT:-"data"}
CACHE_DIR=${CACHE_DIR:-"eval_cache"}
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

python eval/eval_all.py \
    --ckpt "${CKPT}" \
    --model-name EVA02-CLIP-B-16 \
    --img-size 224 \
    --data-root "${DATA_ROOT}" \
    --cache-dir "${CACHE_DIR}" \
    --benches urban1k,sharegpt4v,coco,docci,instance_coco

python eval/eval_flickr30k.py \
    --ckpt "${CKPT}" \
    --model-name EVA02-CLIP-B-16 \
    --img-size 224 \
    --karpathy-json "${DATA_ROOT}/coco/dataset_flickr30k.json" \
    --images-dir "${DATA_ROOT}/flickr30k/images" \
    --cache-dir "${CACHE_DIR}"
