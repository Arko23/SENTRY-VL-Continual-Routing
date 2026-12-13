# SENTRY-VL (v2.5): Task-Free 3-Level Hierarchical Continual Vision-Language Routing

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![Tests: 48 Passing](https://img.shields.io/badge/Unit%20%26%20Zero--Leakage%20Tests-48%20Passing-brightgreen.svg)](#verification--zero-leakage-firewall)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official reproducibility repository for **SENTRY-VL v2.5** — a **zero-oracle, zero-forgetting** 3-level hierarchical routing framework built on frozen **CLIP ViT-B/16** and official **`yunncheng/MMRL` (MMRL++)** task specialists.

SENTRY-VL eliminates the human task-ID and Base-vs-Novel oracle assumptions across three unified continual vision-language tracks:
1. **Track 1 — Task-Free Continual Learning (`X-TAIL-10`, 10 Domains / 1,096 Union Classes, 16-Shot, 4 Task Orders × 3 Seeds)**
2. **Track 2 — Unified Generalized Base-to-Novel (`G-B2N`, 6 Diverse Benchmarks × 3 Seeds, Open Base+Novel Inference)**
3. **Track 3 — Decoupled Clean Open-World OOD Safety (`5` Vocabulary-Sanitized Near & Far OOD Benchmarks × 3 Seeds)**

<p align="center">
  <img src="results/final_v25/figures/fig01_architecture_hierarchy.png" alt="SENTRY-VL 3-Level Architecture" width="100%" />
</p>

---

## Core Technical Contributions

- **Level 1 — Exact-LOO Dual-View Conformal Gate (`src/selective_routing.py`):**
  Stores a compact **0.74 MB/task** (fp16) domain signature combining closed-form Leave-One-Out (LOO) shrunk Inverse-Wishart visual Mahalanobis geometry (View 1) and CLIP-anchored Ridge residual alignment (View 2). Activates **Top-1 sparse MMRL++ specialists** (`O(1)`, **10.16× GPU speedup**, **0.46 ms/img CPU**) using **Conformal-Gated NCM Tie-Breaking** inside the valid $(1-\alpha)$ conformal set and **Vocab-Aware Smooth Fallback** to frozen CLIP on unseen domains.
- **Level 2 — Multimodal Base-Only LCO Gate with Unsaturated Log-Odds (`src/lco_b2n_gate.py`):**
  Arbitrates Base (Fusion branch) vs. Novel (Class branch) without ever touching Novel images or test streams. Calibrates a 4-signal multimodal logistic gate (`0.943` macro AUROC across 6 datasets) and log-odds arbitration parameters strictly on Leave-Class-Out (LCO) splits of Base training support.
- **Level 3 — Decoupled Conformal-Conjunctive Open-World OOD Shield (`src/open_world_safety.py`):**
  Fuses per-domain LOO conformal visual $p$-values with zero-shot CLIP Maximum Concept Matching (`sqrt(p_spec * p_mcm)`) at pre-test locked support quantiles, decoupled from Track 1 so open-world abstention never degrades unseen-domain transfer.

---

## Verified 3-Seed Benchmark Summary

All tables below are directly backed by the verified 3-seed CSV/JSON artifacts in [`results/final_v25/`](results/final_v25/).

### Track 1: X-TAIL-10 Continual Learning (4 Canonical Orders × 3 Seeds, Zero Task ID)

| Method | Transfer (%) | Average (%) | Last (%) | HM(T, L) (%) | Memory / Task |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Zero-Shot CLIP | 59.35 | 56.83 | 56.83 | 58.06 | 0.00 MB |
| MMRL++ Naive Fusion | 0.26 | 35.32 | 59.10 | 0.51 | 0.00 MB |
| MMRL++ + NCM | 0.25 | 46.37 | 84.58 | 0.50 | 0.11 MB |
| Diagonal Conformal (v1) | 46.17 | 64.26 | 81.86 | 59.04 | 0.12 MB |
| RAIL-Dual | 59.32 | 66.85 | 77.14 | 67.07 | 15.31 MB |
| RAIL-Primal | 59.31 | 67.17 | 77.60 | 67.24 | 15.31 MB |
| **SENTRY-VL Low-Rank (r=128)** | 53.73 | 67.78 | 81.62 | 64.80 | **0.36 MB (42.1× less)** |
| **SENTRY-VL v2.5 (Ours)** | **57.08 ± 2.08** | **70.35 ± 1.42** | **83.72 ± 0.18** | **67.88** | **0.74 MB (20.8× less)** |
| *MMRL++ Oracle (Upper Bound)* | *59.35* | *72.48* | *85.37* | *70.02* | *Oracle Task ID* |

- **98.07% Oracle Retention** on Last Accuracy (**10/10 per-dataset sweep over RAIL-Primal**).
- **96.92% Step-10 Mean Diagonal Domain Routing** (1.76% Safe CLIP Pass, 1.32% Cross-Domain Error, **0.46 ms/img** CPU).
- Paired stratified bootstrap ($B=2{,}000$): SENTRY-VL v2.5 outperforms RAIL-Primal on Average by **+3.18%** ($p = 0.0000$).

### Track 2: Unified Generalized Base-to-Novel (6 Datasets × 3 Seeds, Zero Oracle)

| Method | Base (%) | Novel (%) | Unified HM (%) | Oracle Retention | Gate AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Zero-Shot CLIP | 54.52 | 59.09 | 56.26 | 67.95% | — |
| Leak-Free Phase-4 Margin | 78.65 | 59.50 | 66.00 | 81.23% | — |
| MMRL++ Naive Fusion | 84.28 | 57.53 | 66.30 | 81.34% | — |
| MMRL++ Class-Only | 78.60 | 65.57 | 70.81 | 87.47% | — |
| Calibrated Stacking (LCO-tuned) | 75.05 ± 1.70 | 69.49 ± 1.04 | 71.68 ± 0.36 | 89.30% | — |
| **SENTRY-VL LCO v2.5 (Ours)** | **74.49 ± 0.95** | **70.16 ± 0.10** | **71.92 ± 0.45** | **89.47%** | **0.9426** |
| *MMRL++ Oracle (Standard B2N)* | *86.50* | *73.90* | *79.27* | *100.00%* | *Oracle* |

### Track 3: Clean Open-World OOD Safety (5 Sanitized OOD Benchmarks × 3 Seeds)

| Method | Near-OOD AUROC | Far-OOD AUROC | All-OOD AUROC | All-OOD FPR95 (↓) | Open-World AURC (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Phase-4 Cosine (Leak-Free) | 0.5187 | 0.1116 | 0.2303 | 97.50% | 0.6362 |
| Zero-Shot Energy | 0.7164 | 0.9513 | 0.8828 | 50.07% | 0.2551 |
| MCM (Ming et al.) | 0.7720 | 0.9613 | 0.9061 | 48.39% | 0.2337 |
| SENTRY-VL Conformal Only | 0.9633 | 0.9029 | 0.9205 | 39.30% | 0.2182 |
| SENTRY-VL Disjunctive ($t=5$ top: `0.9185`) | 0.9138 | 0.9548 | 0.9429 | 26.35% | — |
| **SENTRY-VL Conjunctive (Ours)** | **0.9231** | **0.9797** | **0.9632** | **22.39%** | **0.2049** |

---

## Quickstart & Local Verification

### 1. Install Dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Verification & Zero-Leakage Firewall

Run the full **48-test unit and zero-leakage firewall suite** (verifies exact closed-form LOO parity, strict single-sample inductive invariance, zero state mutation during test inference, vocabulary contamination blocking, and Track 1/2/3 upgrades):

```bash
pytest -q
```

### 3. Reproduce All 14 Publication Figures Locally (< 15 seconds)

```bash
python -m src.plotting \
  --results-dir results/final_v25 \
  --output-dir results/final_v25/figures

# Optional: re-render icon-rich Architecture Figure 01 (requires librsvg / rsvg-convert)
python scripts/build_fig01_architecture.py
```

---

## End-to-End 4-Stage Cloud / GPU Reproduction

All four standalone notebooks in [`notebooks/`](notebooks/) run cleanly on **Google Colab (T4)**, **Kaggle (GPU T4 x2)**, or a local GPU machine. Each notebook embeds the verified `src/`, `configs/`, and `tests/` bundle and supports crash-proof checkpoint/cache resumption:

| Stage | Notebook | Purpose | Key Outputs |
| :---: | :--- | :--- | :--- |
| **1** | [`notebooks/01_stage1_env_and_mmrlpp_verify.ipynb`](notebooks/01_stage1_env_and_mmrlpp_verify.ipynb) | Clone pinned `yunncheng/MMRL`, `RAIL`, & `Dassl.pytorch`; run 48-test firewall; verify dataset connectivity | Environment & MMRL++ Gate-1 check |
| **2** | [`notebooks/02_stage2_clip_cache_and_gates.ipynb`](notebooks/02_stage2_clip_cache_and_gates.ipynb) | Extract & cache L2-normalized `fp16` frozen CLIP ViT-B/16 features for all **10 ID** + **5 Clean OOD** datasets | `sentry_cache/*.pt` + 4 Go/No-Go gates |
| **3** | [`notebooks/03_stage3_xtail10_v25.ipynb`](notebooks/03_stage3_xtail10_v25.ipynb) | Train all 30 official MMRL++ specialists (10 domains × 3 seeds), run shared-prefix inference, evaluate full Track 1 | `stage3_logits_cache/*.pt` + Table 1 / Figs 02–06, 08 |
| **4** | [`notebooks/04_stage4_gb2n_ood_v25.ipynb`](notebooks/04_stage4_gb2n_ood_v25.ipynb) | Train/load 63 Base+LCO MMRL++ G-B2N checkpoints; evaluate Track 2, Track 3 OOD/AURC, 14-Row Ablations, Memory Pareto & Latency | Tables 2–4 / Figs 07, 09–14 |

If you edit any file under `src/`, `configs/`, or `tests/`, re-sync the embedded bundle across all 4 notebooks with:

```bash
python scripts/sync_notebooks_bundle.py
```

---

## Repository Structure

```text
SENTRY-VL/
├── configs/                 # Locked YAML configs for Track 1 (xtail10), Track 2 (gb2n), Track 3 (ood_safety)
├── notebooks/               # Complete 4-stage standalone reproducible notebooks (01 -> 04)
├── results/final_v25/       # Verified 3-seed benchmark tables (CSV/JSON) + all 14 300-DPI figures
├── scripts/                 # Architecture SVG/PNG builder & notebook bundle sync utility
├── src/                     # Modular SENTRY-VL v2.5 library (routing, LCO gate, OOD safety, evaluators, plotting)
├── tests/                   # 48-test automated unit + strict zero-leakage firewall suite
├── pyproject.toml           # Package & pytest configuration
├── requirements.txt         # Reproducible dependency specification
└── LICENSE                  # MIT License
```

---

## Citation

If you find SENTRY-VL useful in your research, please cite:

```bibtex
@article{sentryvl2026,
  title   = {SENTRY-VL: Task-Free Hierarchical Continual Vision-Language Learning via Exact-LOO Conformal Routing},
  author  = {SENTRY-VL Authors},
  year    = {2026}
}
```

## Acknowledgements

This repository builds on frozen CLIP ViT-B/16 ([OpenCLIP](https://github.com/mlfoundations/open_clip)), the official [MMRL / MMRL++](https://github.com/yunncheng/MMRL) implementation, [Dassl.pytorch](https://github.com/KaiyangZhou/Dassl.pytorch), and the [RAIL](https://github.com/linghan1997/RAIL) X-TAIL continual benchmark protocol.
