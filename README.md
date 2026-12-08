# CoR-GraNet_Pytorch

PyTorch implementation of **CoR-GraNet: A Chain-of-Representation Multi-Granularity Graph Learning Network for Sample-Limited ASD Diagnosis with Multimodal Data**.

## Repository Structure

```text
CoR-GraNet_Pytorch/
├── LICENSE               # Software license (non-commercial academic research)
├── README.md             # Usage guide and command-to-table reproduction map
├── configs.json          # Active Table 1 hyperparameters, seed protocol, and dataset paths
├── dataset.py            # Dataset loaders and zero-leakage fold-local calibration
├── main.py               # Unified CLI entrypoint for CoR-GraNet training and evaluation
├── metrics.py            # Imbalance-robust metrics (BA, MCC, AUC) and statistical tests
├── model.py              # CoR-GraNet modules (Signed-GATE, ConnectomeTangentEncoder, LIGEncoder, GranuleAwareFusion)
├── requirements.txt      # Python package dependencies
├── utils.py              # Split loader, deterministic fold trainer, and interpretability helpers
└── data/
    ├── README.md             # Upstream dataset sources, versions, authors, DOIs, and licenses
    ├── openneuro.npz         # Derived OpenNeuro ds005234 16-ROI sMRI+MEG archive (N=74)
    ├── abide.npz             # Derived 7-site ABIDE-I DiFuMo-128 rs-fMRI + FreeSurfer 6 archive (N=256)
    └── splits_10seeds.json   # Active 10-split stratified 5-fold indices (seeds 0-4 dev, 10-14 confirm)
```

## Installation

```bash
pip install -r requirements.txt
```

## Prepared Datasets and Runtime Configuration

At runtime, `main.py` directly loads and applies both [`configs.json`](configs.json) (all **Table 1** architectural dimensions, regularization weights, optimization schedule, and file paths) and [`data/splits_10seeds.json`](data/splits_10seeds.json) (the exact pre-fixed train/test fold indices for `seeds 0–4` and `seeds 10–14`, falling back to `StratifiedKFold` only if custom unlisted seeds are requested).

Both school-age (6–12 years) multimodal cohorts are bundled as de-identified NumPy archives under `data/` (see [`data/README.md`](data/README.md) for full upstream provenance, DOIs, and licenses):

1. **OpenNeuro `ds005234` sMRI + MEG (`data/openneuro.npz`, $N=74$, 16 auditory–language ROIs)** — derived from OpenNeuro `ds005234` `v2.2.0` (`CC0` with requested attribution and DOI citation).
2. **Multi-Site School-Age ABIDE-I sMRI + rs-fMRI (`data/abide.npz`, $N=256$ across 7 sites, 128 DiFuMo ROIs)** — derived from ABIDE-I PCP/CPAC, DiFuMo-128, and Zenodo FreeSurfer 6 derivatives (`CC BY-NC-SA 3.0` and ABIDE-I non-commercial research terms).

## Running CoR-GraNet and Exact Reproduction Scope

The paper results use the default CPU configuration. Use `--device` to select `cuda`, `mps`, or `auto`. The output filenames below are relative to `results/`. Use `--output-dir` to choose another directory.

1. **Primary 10-split evaluation (Tables 2–4)**

   ```bash
   python main.py --dataset all --mode main
   ```

   Table 2 reports two rows from this command, “CoR-GraNet (imaging only)” and “CoR-GraNet (Ours)”. The 25 external baselines are outside its scope. The table below gives the expected results for “CoR-GraNet (Ours)”.

   <div align="center">
   <table align="center">
     <thead>
       <tr>
         <th align="center">Cohort</th>
         <th align="center">Balanced accuracy</th>
         <th align="center">MCC</th>
         <th align="center">AUC</th>
       </tr>
     </thead>
     <tbody>
       <tr>
         <td align="center">OpenNeuro</td>
         <td align="center">0.694 ± 0.035</td>
         <td align="center">0.403 ± 0.075</td>
         <td align="center">0.728 ± 0.044</td>
       </tr>
       <tr>
         <td align="center">ABIDE-I</td>
         <td align="center">0.642 ± 0.022</td>
         <td align="center">0.293 ± 0.045</td>
         <td align="center">0.687 ± 0.031</td>
       </tr>
     </tbody>
   </table>
   </div>

   - **Table 2** — Per-seed metrics for both CoR-GraNet rows. See `cor_granet_per_seed.csv`.
   - **Table 3** — Bootstrap 95% confidence intervals from pooled out-of-fold predictions and p-values from 5,000 label permutations. See `statistical_validation_table3.csv`.
   - **Table 4** — ABIDE-I metrics by site and by minimum site size (20, 30, 40, or 50 participants). See `abide_per_site_summary.csv` and `abide_site_threshold_table4.csv`.

2. **Number of granules (Table 5 and Figure 6)**

   Vary the number of granules from 1 to 10. See `k_sweep_per_seed.csv`.

   ```bash
   python main.py --dataset all --mode k_sweep
   ```

3. **Input modalities and covariates (Tables 6 and 14)**

   Evaluate input-modality contributions (Table 6) and sensitivity to demographic covariates and IQ (Table 14). See `cor_granet_per_seed.csv`.

   ```bash
   python main.py --dataset all --mode modality_ablation
   ```

4. **Architectural ablations (Table 7 and Figure 7)**

   Leave out one model component at a time. See `arch_ablation_per_seed.csv`.

   ```bash
   python main.py --dataset all --mode arch_ablation
   ```

5. **Cross-dataset transfer (Table 13)**

   Transfer selected module parameters from OpenNeuro to ABIDE-I. See `partial_transfer_per_seed.csv`.

   ```bash
   python main.py --dataset abide --mode transfer
   ```

6. **ROI saliency, connectivity differences, and clinical-scale analysis (Tables 8–10 and 12)**

   Estimate ROI contributions in each cohort and test held-out LIG assignments against behavioral and clinical scales.

   ```bash
   python main.py --dataset all --mode saliency
   ```

   - **ROI contributions (Tables 8 and 10)** — `openneuro_roi_saliency_table8.csv` and `abide_roi_contribution_table10.csv`.
   - **Connectivity differences (Table 9)** — `connectivity_edges_table9.csv` lists the eight highest-ranked connections per cohort by absolute Cohen’s *d*. Signed values use ASD minus TD. ROI IDs start at 1.
   - **Clinical-scale analysis (Table 12)** — `lig_clinical_audit_openneuro_table12.csv` and `lig_clinical_audit_abide_table12.csv`.

7. **Perturbation faithfulness (Table 11)**

   Compare subject-level ROI and connectome perturbations with 20 random controls. This command writes `faithfulness_per_seed_table11.csv` and the five outputs for Tables 8–10 and 12 listed above.

   ```bash
   python main.py --dataset all --mode faithfulness
   ```

## Software License and Data Attribution

- **Source Code**: Released under the **Academic and Non-Commercial Research License** (see [`LICENSE`](LICENSE)). For commercial licensing inquiries or modification notices regarding the software, contact `llei34097@gmail.com`.
- **Bundled Derived Data**: Governed by the respective upstream dataset licenses and attribution terms documented in [`data/README.md`](data/README.md) (`CC0` with requested attribution/DOI citation for OpenNeuro `ds005234`; `CC BY-NC-SA 3.0` and ABIDE-I non-commercial data-use terms for `abide.npz`).
