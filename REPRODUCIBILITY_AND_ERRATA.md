# Reproducibility, Unified Evaluation, and Manuscript Errata

This document provides complete details on our public-data reproduction, training configuration alignment, unified fair benchmark evaluation, and manuscript errata for **PixCLIP**.

---

## 1. Public-Data Reproduction & Training Configuration Alignment

Because the original internal LongGRIT dataset and checkpoints were lost during a server cleanup over a year ago, the released `PixCLIP_B16.pth` checkpoint is reproduced **strictly on public datasets (`COCO train2017` + `Describe Anything` / DAM)** using our leak-free data preparation pipeline (`scripts/prepare_data.py`), which explicitly excludes all images appearing in evaluation splits (`COCO Karpathy val/test`, `COCO instances_val2017`, `RefCOCO / RefCOCO+ / RefCOCOg`, and `ShareGPT4V-1K`).

The default training script (`train/train_pixclip.py`, invoked by `bash scripts/train_b16.sh`) strictly implements the three-branch objective from the paper:

$$\mathcal{L} = \mathcal{L}_{\text{CL}} + \alpha \mathcal{L}_{\text{FC}} + \beta \mathcal{L}_{\text{LG}}$$

where $\mathcal{L}_{\text{FC}} = \mathcal{L}_{\text{CL}}(\mathbf{v}_c, \mathbf{e}_v)$ aligns the tightly cropped region embedding $\mathbf{v}_c$ with the full-image masked region embedding $\mathbf{e}_v$ (Eq. 4), and $\mathcal{L}_{\text{LG}}$ aligns mask-guided RoI-pooled dense features from the full image with $\mathbf{e}_v$ (Eq. 6). The released model uses the standard `EVA02-CLIP-B-16` visual encoder with the alpha-channel patch embedding (`317` keys, no auxiliary inference modules).

### Training Hyperparameter Alignment (Paper Table 11 vs. Released `scripts/train_b16.sh`)

| Hyperparameter | Paper (Table 11) | Released Default Recipe (`scripts/train_b16.sh`) |
| :--- | :---: | :---: |
| Model Structure / Backbone | EVA02 / ViT-B/16 | `EVA02-CLIP-B-16` |
| Loss Weights ($\alpha$, $\beta$, $\rho$) | 0.25, 0.25, 0.25 | `0.25`, `0.25`, `0.25` |
| Optimizer | AdamW | `AdamW` ($\beta_1=0.9, \beta_2=0.98$) |
| Warmup Steps / Epochs | 800 / 8 | `800` / `8` |
| Batch Size | $128 \times 8$ | `128 × 8` (`--bs-region 128` across 8 GPUs) |
| AMP (`bf16`) | True | `True` (`torch.bfloat16`) |
| Weight Decay | $10^{-2}$ | `0.01` (`1e-2`) |
| Learning Rate (Mask Conv) | $10^{-5}$ | `1.0e-5` (`--alpha-lr 1.0e-5`) |
| Learning Rate (Backbone) | $10^{-7}$ | `6.0e-8` *(same $10^{-7}$ scale; projection head uses `head_lr_mult=22` to match the 500K public COCO+DAM epoch length vs. 1.5M LongGRIT)* |

Overall, the checkpoint reproduced strictly on public `COCO + DAM` achieves slightly higher performance than reported in the paper, confirming the reliability of the method. The only modest difference is on spatial Referring Expression Comprehension (`RefCOCO`), where public DAM lacks the dedicated spatial-relationship referring phrases previously annotated by Griffon-G-26B in LongGRIT.

---

## 2. Unified Standard Evaluation & Reproducible Results

During audit of our earlier manuscript tables and evaluation scripts, we identified two protocol issues and corrected them in this release:

1. **Subset & cross-paper protocol discrepancies (DOCCI & Flickr30k):** Earlier evaluations inadvertently ran DOCCI on a 1K subset and Flickr30k under a 1-caption protocol, while several competing-method rows were cited directly from their respective papers (for example, the earlier `SigLIP 2` row was cited from the AAAI-26 version of LLM2CLIP). Below, we evaluate all methods under a **single unified standard evaluation protocol** using official public checkpoints.
2. **Early MSCOCO I2T L2-normalization bug:** An early evaluation script omitted L2 normalization on features prior to similarity computation, which causes a `>11`-point drop on MSCOCO I2T across both PixCLIP and LLM2CLIP (easily verifiable on either checkpoint). After enabling explicit L2 normalization (`normalize=True`), MSCOCO I2T returned to normal performance in subsequent evaluations.

### Table 1: Region- and Pixel-Level Benchmarks (`PixCLIP-B/16`, Public COCO + DAM Reproduction)

| Benchmark | Metric / Split | PixCLIP-B/16 (224×224) |
| :--- | :--- | :---: |
| **Instance-COCO** | Per-Class Macro Top-1 / Top-5 *(Micro: 72.03 / 89.11)* | **73.99 / 89.92** |
| **ImageNet-S** | 80 OpenAI Templates Top-1 / Top-5 *(Macro: 67.68 / 90.89)* | **71.50 / 92.90** |
| **RefCOCO** | `val` / `testA` / `testB` | **58.30 / 66.45 / 49.72** |
| **RefCOCO+** | `val` / `testA` / `testB` | **57.97 / 68.11 / 46.90** |
| **RefCOCOg** | `val` / `test` | **65.65 / 64.76** |

### Table 2: Whole-Image Zero-Shot Retrieval under Unified Standard Protocol (Recall@1, I2T / T2I)

All methods below are evaluated under the **exact same unified protocol** using their official public checkpoints:
- **Flickr30k**: Karpathy 1K test split, standard **1:5** protocol (5 captions per image)
- **MSCOCO**: Karpathy 5K test split, standard **1:5** protocol (5 captions per image)
- **ShareGPT4V**: standard 1K validation split (1:1)
- **Urban-1k**: full 1K test split (1:1)
- **DOCCI**: full **5K** test split (`split == "test"`, 1:1)

| Model (ViT-B/16) | Official Checkpoint / Resolution | Flickr30k (1:5) | COCO 5K (1:5) | ShareGPT4V (1K) | Urban-1k | DOCCI (5K) | **5-Dataset Avg** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SigLIP 2-B/16**\* | `google/siglip2-base-patch16-224` (224px) | 91.70 / 77.72 | 68.14 / 52.42 | 54.30 / 54.30 | 42.20 / 40.40 | 55.52 / 59.20 | 62.37 / 56.81 |
| **SigLIP 2-B/16**\* | `google/siglip2-base-patch16-512` (512px) | **93.90** / 81.60 | **71.10** / 55.30 | 55.10 / 56.70 | 45.20 / 47.20 | 55.40 / 63.20 | 64.14 / 60.80 |
| **FG-CLIP-B/16** | `qihoo360/fg-clip-base` (224px) | 90.60 / 75.60 | 64.22 / 46.09 | 95.80 / 96.30 | 94.00 / 93.50 | 83.90 / 84.46 | 85.70 / 79.19 |
| **LLM2CLIP-B/16** | Latest official Microsoft release (224px) | 92.50 / 81.26 | 67.80 / 53.84 | **99.10** / 98.70 | **94.70** / **96.50** | **89.60** / 90.58 | 88.74 / 84.18 |
| **PixCLIP-B/16 (Ours)** | `HudeKing/PixCLIP` (`PixCLIP_B16.pth`, 224px) | 92.80 / **81.96** | 70.14 / **55.50** | **99.10 / 99.00** | 93.40 / **96.50** | 89.42 / **90.70** | **88.97 / 84.73** |

> \*Note on `SigLIP 2-B/16` and `LLM2CLIP-B/16`:
> - **`LLM2CLIP-B/16`:** The row in Table 2 is directly evaluated using the latest official Microsoft release (`microsoft/LLM2CLIP`), whereas our earlier manuscript table cited numbers from LLM2CLIP's earlier arXiv version.
> - **`SigLIP 2-B/16`:** In our earlier manuscript table, the `SigLIP 2` row was cited from the AAAI-26 version of LLM2CLIP. Under direct unified evaluation with Google's official Hugging Face checkpoints (both 224px and 512px, using the official fixed 64-token context setting `padding="max_length", max_length=64, truncation=True`, lowercased), `SigLIP 2-B/16` matches Google's official short-caption results (`COCO 5K: 71.10/55.30` at 512px vs. `71.2/55.2` reported by SigLIP 2) while degrading substantially on long-caption benchmarks (`ShareGPT4V`, `Urban-1k`, `DOCCI`) due to 64-token truncation—a behavior independently consistent with the `SigLIP 2-B/16` long-text evaluation reported in FG-CLIP 2 (arXiv:2510.10921, Table 7).
>
> **Full Reproducibility:** Anyone can 100% reproduce every number in Tables 1 and 2 end-to-end by running our training and evaluation code together with the official public checkpoints listed above.

---

## 3. Manuscript Errata & Acknowledgments

We sincerely thank anonymous community readers for bringing several writing, presentation, and proofreading mistakes from our camera-ready revision to our attention, specifically:
- **Misaligned appendix rows & unsynchronized updates:** Certain rows in appendix tables were shifted during LaTeX reformatting, and several values updated in the main text were not synchronized in the corresponding appendix tables.
- **Ambiguous `"Test"` split labeling:** Some tables used an unqualified `"Test"` header without explicitly specifying the exact evaluation split or protocol (such as the specific `RefCOCO / RefCOCO+ / RefCOCOg` splits, DOCCI 1K vs. full 5K test split, and Flickr30k 1:5 vs. 1:1 protocol).
- **Isolated transcription typos & showcase figure mismatches:** A few numbers contained manual transcription typos, and certain qualitative showcase figures did not match the updated text/captions.

We acknowledge these as oversights during our camera-ready editing and proofreading pass, and we have corrected them in our revised arXiv manuscript (`arXiv:2511.04601v2`). If readers spot any remaining discrepancy or have questions about training or evaluation, please open a GitHub issue and we will respond and issue errata promptly.

---

## 4. Core Statement

**We have now open-sourced the complete three-branch training code, unified evaluation scripts, and public-data reproduced checkpoints aligned with the paper's methodology. We are confident that our paper does not overclaim its core contributions—the proposed PixCLIP method reliably achieves its claimed region-level and whole-image retrieval performance—and we welcome interested readers to reproduce training and evaluation directly to verify our results.**
