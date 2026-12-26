# PixCLIP: Towards Fine-grained Vision-Language Understanding via Any-granularity Pixel-Text Alignment

Official PyTorch implementation, reproducible training and evaluation code, and pretrained checkpoints (**`PixCLIP_B16.pth`**, **`PixCLIP_L14.pth`**) for **PixCLIP** (`EVA02-CLIP` + `LLM2CLIP`).

## Pretrained Checkpoints

| Model | Architecture | Resolution | Download |
| :--- | :---: | :---: | :---: |
| **PixCLIP-B/16** | `EVA02-CLIP-B-16` | 224×224 | [`PixCLIP_B16.pth` (Hugging Face)](https://huggingface.co/HudeKing/PixCLIP) |
| **PixCLIP-L/14** | `EVA02-CLIP-L-14-336` | 336×336 | [`PixCLIP_L14.pth` (Hugging Face)](https://huggingface.co/HudeKing/PixCLIP) |

Download the pretrained checkpoints and place them under `checkpoints/`:

```bash
huggingface-cli download HudeKing/PixCLIP PixCLIP_B16.pth --local-dir checkpoints
huggingface-cli download HudeKing/PixCLIP PixCLIP_L14.pth --local-dir checkpoints
```

## Note on Training Data & Reproducibility

> Because the original internal training data was lost during server cleanup, this public release provides a fully reproducible training recipe strictly built on the public **COCO + DAM** datasets (`COCO train2017` + `Describe Anything` open-world region mask-caption datasets).
>
> The data loader uses a generic JSONL manifest schema (`image_path`, `mask`, `short_label`, `long_caption`) and directly supports **any** open-world region mask-caption dataset in the same format (including Long-GRIT or custom datasets). All training and evaluation scripts are self-contained and end-to-end reproducible.
>
> We welcome the community to reproduce training and run evaluation with this codebase at any time; the checkpoint reproduced strictly on public datasets achieves overall slightly higher performance than reported in the paper, demonstrating the reliability of our method. Our released checkpoint consistently outperforms the baseline and competing methods in this field, and everything is fully evaluable and reproducible—please feel free to open an issue if you have any questions.
>
> For detailed training hyperparameter alignment, unified fair benchmark results, and manuscript errata, please see [REPRODUCIBILITY_AND_ERRATA.md](REPRODUCIBILITY_AND_ERRATA.md).

## Installation

```bash
pip install -r requirements.txt
```

## End-to-End Training & Reproduction

### 1. Download & Prepare Public Data (`COCO + DAM`)

```bash
bash scripts/download_data.sh
python scripts/prepare_data.py --data-root data --output-dir data/manifests
```

*(To train on any other dataset such as Long-GRIT, format it into the same `train_global.jsonl` / `train_regions.jsonl` JSONL schema documented in `scripts/prepare_data.py`.)*

### 2. Pre-extract 4096-d Text Embeddings

Pre-extract text features with LLM:

```bash
torchrun --nproc_per_node=4 scripts/extract_text_features.py \
    --input data/manifests/train_global.jsonl --field long_caption \
    --out-prefix data/text_cache/txt_global_long

torchrun --nproc_per_node=4 scripts/extract_text_features.py \
    --input data/manifests/train_global.jsonl --field short_captions \
    --out-prefix data/text_cache/txt_global_short

torchrun --nproc_per_node=4 scripts/extract_text_features.py \
    --input data/manifests/train_regions.jsonl --field long_caption \
    --out-prefix data/text_cache/txt_region_long
```

### 3. Train `PixCLIP_B16.pth`

Place the pretrained `LLM2CLIP-EVA02-B-16.pt` weight under `checkpoints/` and run:

```bash
bash scripts/train_b16.sh

# Optional fast mode (less epoch)
bash scripts/train_b16.sh --fast-mode
```

This launches the three-branch PixCLIP training framework (`L = L_CL + α L_FC + β L_LG`: mask-text contrastive learning, fine-grained cropping alignment, and local-global RoI representation enhancement) and exports the final checkpoint to `outputs/pixclip_b16/PixCLIP_B16.pth`.

## Evaluation

Place **`PixCLIP_B16.pth`** under `checkpoints/PixCLIP_B16.pth` and run any of the evaluation scripts below:

- **Whole-Image & Instance Benchmarks (Urban-1k, ShareGPT4V, COCO 5K, Flickr30k, DOCCI, Instance-COCO macro/micro)**:
```bash
bash scripts/eval_all.sh
```

- **DOCCI (`split == "test"`, 1K / 5K)**:
```bash
python eval/eval_docci.py \
    --ckpt checkpoints/PixCLIP_B16.pth \
    --descriptions-jsonl data/docci_raw/docci_descriptions.jsonlines \
    --images-dir data/docci_raw/images \
    --max-samples 1000
```

- **Flickr30k (Karpathy 1K test split, 5-caption & 1-caption protocols)**:
```bash
python eval/eval_flickr30k.py \
    --ckpt checkpoints/PixCLIP_B16.pth \
    --karpathy-json data/coco/dataset_flickr30k.json \
    --images-dir data/flickr30k/images
```

- **Zero-Shot Referring Expression Comprehension (RefCOCO / RefCOCO+ / RefCOCOg, 8 splits)**:
```bash
python eval/eval_rec.py \
    --ckpt checkpoints/PixCLIP_B16.pth \
    --data-dir data/rec \
    --coco-dirs data/coco/train2014 data/coco/train2017 data/coco/val2017 \
    --parser-dir eval/parser
```

- **ImageNet-S / Winoground / Ref-SAV**:
```bash
python eval/eval_imagenet_s.py --ckpt checkpoints/PixCLIP_B16.pth --parquet-dir data/imagenet_s --classnames-json data/imagenet_s/classes.json
python eval/eval_winoground.py --ckpt checkpoints/PixCLIP_B16.pth --parquet-dir data/winoground
python eval/eval_refsav.py --ckpt checkpoints/PixCLIP_B16.pth --manifest-jsonl data/ref_sav/eval_1k.jsonl
```
