# v81 provenance and verification

This manifest is pinned to OtiteNet_v81_figure4_configs_20261130. It lists all 20 outputs and the 32 Table 3 model/support combinations. Run the read-only audit from a clean checkout, with the original results available under --root. No patient identifiers or predictions are written to Git.

```bash
python3 reproducibility/audit_v81.py --root /home/simon/otitenet --out /tmp/v81_factorial_audit.json
# Optional Nextflow entry point (verification only, not retraining):
nextflow run reproducibility/main.nf --root /home/simon/otitenet --outdir ./reproducibility_results
```

The audit uses the stored ResNet decision (kNN ties assigned Normal) and score >= 0.5 for transformer predictions, requires 243 unique images per split (215 Normal, 28 NotNormal), checks matching cohort labels, ten folds, computes MCC/AUROC/Brier/confusion matrices, and records SHA256 of original inputs. Tolerance 0.0002 accommodates rounding differences in manuscript values. A mismatch or missing file fails the audit. The full patient-group leakage audit requires authorized split manifests and is not implemented here.

## Re-running the factorial trainers

Use the original CUDA environment and a separate output tree. DINOv2-S commands from dinov2_cv10 (do not overwrite original results):
```bash
./env/bin/python convergence/v48/ce2_clean.py 2 0p0 0p8
./env/bin/python convergence/v48/ce2_fgsm.py 2 0p0 0p8
./env/bin/python convergence/triplet2_no_fgsm.py 2 0p0 0p8
./env/bin/python convergence/triplet2.py 2 0p0 0p8
```
For AF factorial use the original convergence/run_arcface2_factorial_20261127.py launcher; inspect runtime settings first. For ResNet18 use run_resnet18_ce224_baseline_20261127.py, run_resnet18_ce224_factorial_20261130.py --recipe CE_IT / CE_FGSM / CE_IT_FGSM, run_arcface224_factorial_20261126.py and run_fixed2pct08_resolution_ablation_20261111.py under scripts/paper. These still depend on original frozen manifests/configuration and absolute paths. Do not launch from the live working tree.

## Unresolved lineage

Table 1 ResNet reproduction is identified by paper_outputs/otitenet_historical_arcface224_reproduction_20261130/reproduction_comparison.json. The other historical rows in v81 used 2,026 historical images; newer historical_factorial224_20261130 runs report 1,999, and are not replacements. Figure 3 and S1/S2/S7/S9 and Tables 2/S4 need frozen architecture selections and exact plotting/statistics code. Figure S2 lacks DINOv2-B local0 in v81; new results must be a separate revision. Figure 1/2 design, clinical errors Table S3, and original figure builders remain unresolved. Grad-CAM is optional and retained. The Nextflow file verifies existing factorial artifacts only; full training, figure generation and data preparation are not yet wired or tested.


## Verified outputs
All 32 Table 3 entries match within 0.0002; the frozen audit is v81_factorial_verified.json. Table 1 ResNet aggregate matches v81; see v81_historical_resnet_verified.json. current_split_hashes.json freezes the currently accessible split files, not proof that all original experiments used those exact bytes.

New figure builders (not recovered original artwork) generate Figure 4 and supplementary S3, S4, S5, S6 and S8 threshold panels from the identified predictions:

```bash
python3 reproducibility/selected_model_analysis.py --root /home/simon/otitenet --outdir /tmp/otitenet_v81_recomputed
```

Matplotlib is required. The confusion matrices, Brier scores and operating-point metrics agree with the manuscript. S4 uses ten equal-width bins as a new explicit choice; original bin count and styling are not verified. The S8 threshold plot does not yet reproduce all four original panels. Full figure/table provenance remains partial; no training was launched. Nextflow is not installed on vm1, so only the direct Python commands were executed.
