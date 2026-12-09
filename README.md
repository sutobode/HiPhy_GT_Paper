# HiPhy-GT: A Kinematics-Aware Hierarchical Graph Transformer for Size Extrapolation in Multi-Bay Container Retrieval

Official source code, benchmark generators, training logs, and processed evaluation data accompanying the manuscript submitted to *Machine Learning* (Springer Nature):

> **HiPhy-GT: A Kinematics-Aware Hierarchical Graph Transformer for Size Extrapolation in Multi-Bay Container Retrieval**  
> Minh Thuong Nguyen¹, Lan Luong Thi Hong²\*, Hai Van Pham¹\*  
> ¹ School of Information Technology and Communication, Hanoi University of Science and Technology, Hanoi, Vietnam  
> ² School of Information and Communications Technology, Hanoi University of Industry, Hanoi, Vietnam  
> \* Corresponding authors: `lanlhbk@haui.edu.vn`, `haipv@soict.hust.edu.vn`

---

## Repository Structure

```text
HiPhy_GT_Paper/
├── hiphy_gt/                       # Core PyTorch implementation of HiPhy-GT
│   ├── config.py                   # CraneParams, ModelConfig (1,573,698 params), AblationConfig, TrainConfig
│   ├── env.py                      # GPU-vectorized multi-bay CRP simulator, LB_MC, closed-form one-step regret
│   ├── features.py                 # FP32 scale-stable tensors & Online CRP anti-leakage masking
│   ├── model.py                    # 3-level Hierarchical Graph Transformer + Pairwise Decoder + Detached Critic
│   ├── train.py                    # Scale-bucketed GRPO + PPO-Clip + warm-up PBRS-GAE training loop
│   ├── eval.py                     # Standardized evaluation across Suites 1-5
│   ├── vgbs.py                     # Optional Cached Selective Value-Guided Beam Search (VGBS)
│   ├── baselines.py                # Analytical dispatching rules (Greedy-Regret, Leveling) & heuristic wrappers
│   ├── shin_baseline.py            # Re-evaluation harness for Shin et al. (2026) pretrained weights
│   ├── extra_audits.py             # Independent exact A* optimality audit & 60%-90% occupancy sweep
│   ├── mlj_extra_checks.py         # Verification checks (attention entropy, latest.pt, GR-Beam, departure, clustered online)
│   ├── run_baselines.py            # CPU baseline benchmark runner
│   └── run_gate2d.py               # Consolidated evaluation runner
├── benchmarks/
│   ├── generate_suites.py          # Deterministic synthetic benchmark suite generator (Suites 1-5 & validation)
│   ├── kinematics_profiles.json    # Crane kinematic profiles A-D (RMG, Standard, Heavy RTG, Slow Trolley)
│   └── published_baselines.json    # Published baseline reference metrics cited in the manuscript
├── outputs/
│   ├── checkpoints/                # Per-epoch training & validation logs (metrics.csv) for all 12 runs
│   ├── paper_bundle/raw_evals/     # Per-instance evaluation JSONs (Fair 3-seed, Ext, Online, Abl-1..6, VGBS)
│   ├── exp_cvs/                    # External Caserta CVS (840 instances) evaluation script & results
│   ├── shin2026_fair_eval.json     # Re-evaluated Shin et al. (2026) baseline results on identical L4 GPU
│   ├── baselines_cpu.json          # CPU baseline results (Lin, Greedy-Regret, Leveling)
│   ├── extra_audits.json           # Exact A* optimality audit (n=20) & occupancy sweep (n=100)
│   └── mlj_extra_checks.json       # Outputs of all five verification checks
├── tests/
│   └── test_hiphy_gt.py            # Unit tests for simulator, LB_MC theorems, regret, and model shapes
├── requirements.txt
└── README.md
```

*(Pretrained binary `.pt` weight files are omitted from this lightweight repository; all training configurations, seeds, and per-epoch logs are included to reproduce every model from scratch, and trained weights are available from the corresponding authors upon reasonable request.)*

---

## Installation

Python 3.10+ with PyTorch (CUDA 12.x recommended for GPU training/inference; CPU supported for unit tests and audits):

```bash
pip install -r requirements.txt
```

Verify installation, theoretical invariants ($\mathrm{LB}_{\mathrm{MC}}$ admissibility/consistency and closed-form one-step regret), and exact model parameter counts (`1,573,698` total; `1,516,097` actor; `57,601` critic):

```bash
pytest tests/test_hiphy_gt.py
```

---

## Reproducing Experiments

### 1. Generate Synthetic Benchmark Suites

```bash
python benchmarks/generate_suites.py
```

Benchmark instances taken from prior literature are obtained from their original public sources cited in the manuscript:
- Multi-bay `R`/`U` instances & pretrained baseline weights of Shin et al. (2026): place the official `CRP_RL` repository under `external/CRP_RL/` when re-running baseline cross-checks (`hiphy_gt.shin_baseline` or the Shin-2026 comparison inside `mlj_extra_checks.py`).
- External single-bay Caserta `CVS` instances (840 instances) and exact IP optima follow Caserta et al. (2011) and Galle et al. (2018).

### 2. Training HiPhy-GT

**Fair-Scale Offline CRP ($N \in [35, 70]$, 3 seeds: `42`, `123`, `2026`):**

```bash
python -m hiphy_gt.train \
  --scale-mode fair \
  --epochs 100 \
  --steps-per-epoch 40 \
  --d-inst 64 --m-rollouts 8 --b-mb 4096 \
  --seed 42 \
  --patience 7 --min-delta 0.03 --min-epochs 35 \
  --out-dir outputs/checkpoints/repro-fair-s42
```

- **Extended-Scale ($N \in [35, 180]$):** set `--scale-mode ext`.
- **Online CRP:** add `--online-H 20` (fixed horizon `H=20`) or `--horizon-diverse` ($H \sim \{1, 5, 10, 20\}$).
- **Bundled Single-Seed Ablations (50 epochs, seed 42):** set `--epochs 50` with:
  - `--no-tau0-delta-rel` (`Abl-1`)
  - `--pure-raw-order` (`Abl-2`)
  - `--no-coupling` (`Abl-3`)
  - `--use-lstm-level0` (`Abl-4`)
  - `--use-flat-mha` (`Abl-5`)
  - `--eta-max 0.0` (`Abl-6`)

### 3. Evaluation, Audits, and Verification Checks

```bash
python -m hiphy_gt.eval --help
python -m hiphy_gt.extra_audits --help
python -m hiphy_gt.mlj_extra_checks --help
python outputs/exp_cvs/run_cvs_eval.py --help
```

All per-instance evaluation records underlying every table, figure, and statistical test in the manuscript are provided directly in `outputs/`.

---

## Citation

If you use this code or benchmark data, please cite the accompanying manuscript (*Machine Learning*, Springer Nature, under review).
