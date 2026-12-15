# Physics-Informed GPR for Dynamic VRAM Profiling and Pareto-Optimal QLoRA Tuning

**Author:** Chongyi Wang (MDSAI Program, University of Waterloo)

**Course:** MDSAI Final Project — Track 3 (A Novel Algorithm to Address a Need in ML)

## 1. Project Overview

This repository accompanies the final report presenting a **Physics-Informed Gaussian Process Regression (GPR)** framework for pre-flight VRAM profiling, multi-threshold Out-of-Memory (OOM) risk estimation, and Pareto-optimal QLoRA configuration selection on `Phi-3-mini-4k-instruct` (4-bit NF4 quantization, batch size $B=8$). By anchoring on the static base model footprint and modeling residual peak allocated memory over physical scaling features $[N_{\text{trainable}},\, B \cdot L,\, B \cdot L^2]^T$, the framework achieves strong Leave-One-Out Cross-Validation (LOOCV) accuracy (`ARD-Matern-5/2`: $\text{RMSE} = 70.41\text{ MB}$, $R^2 = 0.9910$, $95\%$ $\text{PICP} = 94.44\%$) and identifies **ID 5** (`Attn-Only`, $r=8$) as the Pareto-optimal configuration on GSM8k.

## 2. Directory Structure

```text
.
├── Project Report.pdf                           # Compiled final project report (with 36-run Appendix)
├── README.md                                    # Project documentation and reproduction guide
├── Proposal/
│   └── CS_680_Proposal_Chongyi_Wang.pdf         # Initial project proposal
├── figures/                                     # Generated figures included in the report
│   ├── fig1_loocv_parity_and_residuals.png
│   ├── fig2_kernel_benchmark_and_ard.png
│   ├── fig3_memory_response_curves.png
│   ├── fig4_oom_risk_heatmap.png
│   └── fig5_pareto_frontier_gsm8k.png
└── code/
    ├── Gaussian_Process.ipynb                   # GPR modeling, 36-fold LOOCV, OOM risk & figure generation
    ├── Full_Fine_Tuning_(ID_5).ipynb            # Full-trajectory run & GSM8k eval (Attn-Only, r=8, L=256)
    ├── Full_Fine_Tuning_(ID_8).ipynb            # Full-trajectory run & GSM8k eval (Attn-Only, r=16, L=256)
    ├── Full_Fine_Tuning_(ID_17).ipynb           # Full-trajectory run & GSM8k eval (MLP-Only, r=8, L=256)
    ├── Full_Fine_Tuning_(ID_20).ipynb           # Full-trajectory run & GSM8k eval (MLP-Only, r=16, L=256)
    ├── Full_Fine_Tuning_(ID_29).ipynb           # Full-trajectory run & GSM8k eval (All-Linear, r=8, L=256)
    ├── Full_Fine_Tuning_(ID_32).ipynb           # Full-trajectory run & GSM8k eval (All-Linear, r=16, L=256)
    ├── Partial_(30_steps)_Fine_Tuning_(ID_1_12).ipynb   # 30-step profiling: Attn-Only (IDs 1–12)
    ├── Partial_(30_steps)_Fine_Tuning_(ID_13_24).ipynb  # 30-step profiling: MLP-Only (IDs 13–24)
    ├── Partial_(30_steps)_Fine_Tuning_(ID_25_36).ipynb  # 30-step profiling: All-Linear (IDs 25–36)
    ├── partial_(30_steps)_fine_tuning_*.py      # Profiling helper script
    └── Fine_Tune_Phi_3_Test.ipynb               # Initial exploratory testing notebook
```

## 3. Key Experimental Specifications

* **Static Base Memory:** $M_{\text{base}} = 2651.07\text{ MB}$ (4-bit NF4 `Phi-3-mini-4k-instruct` at $B=8$).
* **30-Step Isolated Profiling:** 36 runs spanning LoRA rank $r \in \{4, 8, 16, 32\}$, target modules $\{\text{Attn-Only}, \text{MLP-Only}, \text{All-Linear}\}$, and sequence length $L \in \{128, 256, 512\}$.
* **GSM8k Anchor Training:** 6 factorial anchors (IDs 5, 8, 17, 20, 29, 32) trained at $B=8, L=256$ for **1 epoch / 250 steps** on `train[:2000]`.
* **Downstream Evaluation:** GSM8k Exact Match accuracy and format compliance evaluated on $N=200$ test samples.
* **Reproducibility Seed:** In-domain random interpolation test configurations in the GPR risk analysis are generated with fixed random seed `seed=42`.

## 4. Reproduction Workflow

1. **Profile the 36-Configuration Grid:** Run the three 30-step profiling notebooks under `code/` (`Partial_(30_steps)_Fine_Tuning_(ID_1_12).ipynb`, `Partial_(30_steps)_Fine_Tuning_(ID_13_24).ipynb`, and `Partial_(30_steps)_Fine_Tuning_(ID_25_36).ipynb`) to collect peak allocated/reserved VRAM and timing telemetry for IDs 1–36.
2. **Run Full-Trajectory Anchors & GSM8k Evaluation:** Execute the 6 anchor notebooks (`code/Full_Fine_Tuning_(ID_5/8/17/20/29/32).ipynb`) to fine-tune for 1 epoch (250 steps) on `train[:2000]` and evaluate Exact Match accuracy on GSM8k ($N=200$).
3. **Fit GPR & Generate Figures:** Run `code/Gaussian_Process.ipynb` to perform 36-fold LOOCV across candidate ARD kernels, compute multi-threshold OOM probabilities ($4\text{GB}$–$8\text{GB}$), and export the 5 figures into `figures/`.

## 5. Environment & Hardware Notes

* **Model & Quantization:** `Phi-3-mini-4k-instruct` loaded in 4-bit NormalFloat (NF4) via QLoRA.
* **Hardware / Software:** Executed on CUDA-enabled GPU environments with PyTorch and standard Hugging Face / PEFT / scikit-learn libraries.
* **Report References:** Bibliographic references are embedded directly inside the LaTeX source (`thebibliography`) rather than an external `.bib` file.
* **VRAM Measurement Discrepancy Note:** Peak allocated VRAM recorded during 30-step isolated profiling differs from the full-trajectory (250-step) anchor runs ($\Delta = 0.24\text{--}0.26\text{ MB}$ for IDs 5, 8, 17, and 20; $\Delta = 59.85\text{ MB}$ for ID 29 and $83.94\text{ MB}$ for ID 32). These minor-to-moderate differences arise from distinct step counts, sample batch distributions, and PyTorch caching allocator peak high-water-mark tracking (`torch.cuda.max_memory_allocated()`) across separate runs.
