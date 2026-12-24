#!/usr/bin/env bash
set -euo pipefail

# One-click download script for the public COCO + DAM training datasets.
# Any other open-world region mask-caption corpus (e.g., Long-GRIT) can also
# be used by formatting it into the same JSONL manifest schema.

DATA_ROOT=${DATA_ROOT:-"data"}
mkdir -p "${DATA_ROOT}/coco" "${DATA_ROOT}/dam"

echo "=== [1/2] Downloading COCO train2017 images & annotations ==="
if [ ! -d "${DATA_ROOT}/coco/train2017" ]; then
    wget -c http://images.cocodataset.org/zips/train2017.zip -P "${DATA_ROOT}/coco"
    unzip -q "${DATA_ROOT}/coco/train2017.zip" -d "${DATA_ROOT}/coco"
fi
if [ ! -d "${DATA_ROOT}/coco/annotations" ]; then
    wget -c http://images.cocodataset.org/annotations/annotations_trainval2017.zip -P "${DATA_ROOT}/coco"
    unzip -q "${DATA_ROOT}/coco/annotations_trainval2017.zip" -d "${DATA_ROOT}/coco"
fi

echo "=== [2/2] Downloading public DAM (Describe Anything) region dataset ==="
DATA_ROOT="${DATA_ROOT}" python - << 'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download

data_root = Path(os.environ.get("DATA_ROOT", "data"))
snapshot_download(
    repo_id="nvidia/describe-anything-dataset",
    repo_type="dataset",
    local_dir=str(data_root / "dam"),
    allow_patterns=[
        "LVIS/annotations.json",
        "PACO/annotations.json",
        "COCOStuff/annotations.json",
        "OpenImages/annotations.json",
        "OpenImages/images/*.tar",
        "Mapillary/annotations.json",
        "Mapillary/images/*.tar",
    ],
)
print("[DONE] Downloaded DAM dataset to", data_root / "dam")
PY

echo "=== Download complete. Next run: python scripts/prepare_data.py --data-root ${DATA_ROOT} --output-dir ${DATA_ROOT}/manifests ==="
