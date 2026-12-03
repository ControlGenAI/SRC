# Scout-Refine-Correct (SRC): Teaching Flow Models to Refine Their Own Samples

[![arXiv](https://img.shields.io/badge/arXiv-2610.41598-b31b1b.svg)](https://arxiv.org/abs/2610.41598)
[![Base Repo](https://img.shields.io/badge/Built%20on-LightningDiT-blue.svg)](https://github.com/hustvl/LightningDiT)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official implementation of **Scout-Refine-Correct (SRC)**, built on top of [LightningDiT](https://github.com/hustvl/LightningDiT) + VA-VAE.

SRC gives a flow-matching generator a genuine inference-time refinement capability without any external verifier, reward model, or architectural overhead. At each sampling step, the model takes a $K$-step **scout** rollout along its own trajectory, extrapolates a clean sample estimate $\hat{s}$, and feeds $\hat{s}$ back as a **self-conditioning** signal for $R$ refinement rounds before taking the main Euler step. During training, two **ReNoiseCorrect** losses applied at states reached by the model's own rollouts teach it to correct off-trajectory errors rather than collapsing to a suboptimal fixed point.

<p align="center">
  <img src="assets/src_method_scheme.png" width="95%" alt="SRC Method Overview"/>
</p>

## Highlights

- **Single-sample inference-time scaling (no verifier)**: On ImageNet-256, SRC improves LightningDiT-B from **FID 14.62** (NFE 50) to **FID 7.26** at NFE 550 ($K=4, R=2$), matching a privileged best-of-$N$ baseline with an oracle FID verifier.
- **Complementary with Best-of-$N$**: Combining SRC with an FID-oracle best-of-$N$ verifier improves ImageNet-256 quality further to **FID 3.81** at NFE 4400 ($K=4, R=2, N=8$).
- **Minimal architectural footprint**: Uses the standard `LightningDiT-B-SelfGuide/1` architecture (concatenated self-conditioning tokens via a separate bias-free patch embedder, no LoRA or $K$-conditioning pathway).

### Refinement Effect & Quality-Compute Frontier

<p align="center">
  <img src="assets/src_refinement_grid.png" width="95%" alt="SRC Qualitative Refinement Effect"/>
</p>

<p align="center">
  <img src="assets/src_frontier.png" width="82%" alt="SRC Quality-Compute Frontier vs Baselines"/>
</p>

## Installation

```bash
conda create -n src-dit python=3.10.12
conda activate src-dit
pip install -r requirements.txt
```

## Data & VA-VAE Setup

This codebase uses pre-extracted ImageNet-256 VA-VAE (`f16d32`) latents and the VA-VAE tokenizer from [LightningDiT](https://github.com/hustvl/LightningDiT):

1. Download the pre-trained VA-VAE weights (`vavae-imagenet256-f16d32-dinov2.pt`) from [HuggingFace](https://huggingface.co/hustvl/vavae-imagenet256-f16d32-dinov2) and place them at `ckpts/vavae-imagenet256-f16d32-dinov2.pt` (matching `tokenizer/configs/vavae_f16d32.yaml`).
2. Prepare ImageNet-256 VA-VAE latents at `data/imagenet256_latents/imagenet_train_256` (or run `bash run_extraction.sh`).
3. For FID evaluation, download `VIRTUAL_imagenet256_labeled.npz` from [ADM / guided-diffusion](https://github.com/openai/guided-diffusion) into `datasets/VIRTUAL_imagenet256_labeled.npz`.

## Checkpoints

Pre-trained LightningDiT-B SRC checkpoints (Stages 1–3) will be released soon.

## Quick Start: Sample an Image Grid

Generate a grid of ImageNet-256 samples on a single GPU at the recommended operating point ($K=4, R=2$, NFE 550):

```bash
bash run_sample_grid.sh configs/src_b/inference_src.yaml \
  --ckpt_path /path/to/src_b_stage3_0210000.pt \
  --K 4 --R 2 \
  --out demo_images/src_grid.png
```

To visualize the **SRC refinement progression** side-by-side for identical noise seeds across $(K, R)$ budgets (`(0,0) -> (0,1) -> (2,1) -> (4,2)`, NFE `50 -> 100 -> 200 -> 550`):

```bash
bash run_sample_grid.sh configs/src_b/inference_src.yaml \
  --ckpt_path /path/to/src_b_stage3_0210000.pt \
  --progression \
  --out demo_images/src_progression.png
```

## 3-Stage Training (LightningDiT-B)

SRC uses a three-stage warm-start schedule totaling 210k steps (`120k + 60k + 30k`) on `LightningDiT-B-SelfGuide/1`:

| Stage | Config | Steps | Batch Size | Loss | Purpose |
|---|---|---:|---:|---|---|
| Stage 1 | [`configs/src_b/stage1_selfcond.yaml`](configs/src_b/stage1_selfcond.yaml) | 0 -> 120k | 256 | `self_guidance` | Vanilla self-conditioning pretraining |
| Stage 2 | [`configs/src_b/stage2_selfcorr.yaml`](configs/src_b/stage2_selfcorr.yaml) | 120k -> 180k | 128 | `selfcond_evolution` | A0 self-correction warm-up (`soar_N=2`, `FM_sc` retained) |
| Stage 3 | [`configs/src_b/stage3_src.yaml`](configs/src_b/stage3_src.yaml) | 180k -> 210k | 128 | `soar_sg_v8_fixed` | Full SRC ($K \sim \mathcal{U}\{1,2,3\}$, $\delta=0.02$, `soar_N=2`) |

Launch each stage sequentially with pure bash + `accelerate`:

```bash
# Stage 1: Vanilla self-conditioning (0 -> 120k)
GPUS_PER_NODE=8 bash run_train_src.sh configs/src_b/stage1_selfcond.yaml

# Stage 2: Self-correction warm-up (120k -> 180k, resumes from Stage 1 0120000.pt)
GPUS_PER_NODE=8 bash run_train_src.sh configs/src_b/stage2_selfcorr.yaml

# Stage 3: Full SRC training (180k -> 210k, resumes from Stage 2 0180000.pt)
GPUS_PER_NODE=8 bash run_train_src.sh configs/src_b/stage3_src.yaml
```

## Inference & Evaluation

### 1. Single-Sample SRC Inference with Selected $(K, R)$

With $T=50$ main Euler steps, total compute per sample is $\mathrm{NFE} = T\,(R(K+1)+1)$ (and $\mathrm{NFE}=T$ when $R=0$).

```bash
# Recommended operating point: K=4, R=2 (NFE=550, ImageNet-256 FID=7.26)
GPUS_PER_NODE=8 bash run_inference.sh configs/src_b/inference_src.yaml \
  --ckpt_path /path/to/src_b_stage3_0210000.pt \
  --K 4 --R 2 --fid_num 10000
```

For official ADM evaluation (FID, sFID, IS, Precision, Recall), run:

```bash
bash run_fid_eval.sh /path/to/generated_samples_dir 10000
```

### 2. $K \times R$ Grid Search for Quality-Compute Frontier

Sweep $(K, R)$ cells, evaluate FID per cell, filter the deterministic clean frontier, and export `results.json`, `frontier.csv`, and `frontier.png`:

```bash
# Fast 8-point frontier sweep (NFE 50 -> 650)
GPUS_PER_NODE=8 bash run_kr_grid_search.sh configs/src_b/inference_src.yaml \
  --ckpt_path /path/to/src_b_stage3_0210000.pt \
  --preset quick --fid_num 10000

# Full 28-cell paper grid (K in 0..6, R in 0..6) with ADM evaluation
GPUS_PER_NODE=8 bash run_kr_grid_search.sh configs/src_b/inference_src.yaml \
  --ckpt_path /path/to/src_b_stage3_0210000.pt \
  --preset full --fid_num 10000 --use_adm
```

Reference LightningDiT-B clean frontier on ImageNet-256 (`fid_num=10000`, `cfg_scale=5.0`):

| NFE | $(K, R)$ | FID (10k) |
|---:|:---:|---:|
| 50 | $(0, 0)$ | 14.62 |
| 100 | $(0, 1)$ | 10.78 |
| 150 | $(1, 1)$ | 8.36 |
| 200 | $(2, 1)$ | 7.89 |
| 350 | $(2, 2)$ | 7.60 |
| 450 | $(3, 2)$ | 7.28 |
| **550** | **$(4, 2)$** | **7.26** |

### 3. FID-Oracle Best-of-$N$ Baseline & Joint Best-of-$N$ + SRC

We include `verifiers/fid_oracle.py` (`FIDOracleVerifier`) for both the privileged Best-of-$N$ baseline and the joint Best-of-$N$ + SRC setups reported in the paper:

```bash
# (a) FID-oracle Best-of-N baseline (plain LightningDiT-B/1, no self-conditioning)
GPUS_PER_NODE=8 bash run_inference.sh configs/src_b/inference_bestofn_baseline.yaml \
  --ckpt_path /path/to/lightningdit_b_base_0060000.pt \
  --n_candidates 8 --fid_num 10000

# (b) Joint Best-of-N + SRC -- Setup A (refine-then-select, K=4, R=2, N=8 -> FID 3.81 @ NFE 4400)
GPUS_PER_NODE=8 bash run_inference.sh configs/src_b/inference_src_bestofn_refine_then_select.yaml \
  --ckpt_path /path/to/src_b_stage3_0210000.pt \
  --n_candidates 8 --fid_num 10000

# (c) Joint Best-of-N + SRC -- Setup B (select-then-refine: N cheap K=1,R=1 -> refine winner K=4,R=2)
GPUS_PER_NODE=8 bash run_inference.sh configs/src_b/inference_src_bestofn_select_then_refine.yaml \
  --ckpt_path /path/to/src_b_stage3_0210000.pt \
  --n_candidates 8 --fid_num 10000
```

## Acknowledgements

This repository is built directly on [LightningDiT](https://github.com/hustvl/LightningDiT) and VA-VAE. We thank the authors for their clean open-source implementation.

## Citation

If you find this code or paper useful, please cite:

```bibtex
@article{src2026,
  title={Scout-Refine-Correct: Teaching Flow Models to Refine Their Own Samples},
  journal={arXiv preprint arXiv:2610.41598},
  year={2026}
}

@inproceedings{yao2025vavae,
  title={Reconstruction vs. generation: Taming optimization dilemma in latent diffusion models},
  author={Yao, Jingfeng and Yang, Bin and Wang, Xinggang},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2025}
}
```
