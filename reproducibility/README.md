# OtiteNet manuscript reproduction (working snapshot, 2026-12-02)

This is an inventory and command trajectory, not yet an independently validated end-to-end pipeline. Run in a separate checkout and output directory, never over ongoing production runs. Several original scripts use absolute paths (/home/simon/otitenet or /home/simonp/otitenet); adapt those paths before running. Use the original CUDA/PyTorch environments; requirements.txt is the main dependency list but is not a complete lockfile.

## 1. Data and split preparation
Obtain authorized historical and Quebec data through the project data custodian; no patient manifests, images or predictions are included. DVC metadata is in the repository; access to the corresponding remote is required. Preserve label harmonization, exact duplicate exclusions and patient grouping. Inspect the following scripts in order; the original inputs and corrected manifests are required, and the stratified preparation script has a 29-positive assertion from an earlier label snapshot, so do not silently regenerate the final 28-positive splits with it.

```bash
python scripts/paper/deduplicate_deeporl_prepare_manifest_20261102.py
python scripts/paper/prepare_v2_hpo10fold_20261103.py
python scripts/paper/prepare_v2_cv10_stratified_pooled_20261103.py
```

## 2. ResNet18 local adaptation and HPO
```bash
python scripts/paper/run_v2_hpo10fold_stratified_pooled_20261103.py --dry_run
python scripts/paper/run_v2_hpo10fold_stratified_pooled_20261103.py --trials 20
python scripts/paper/run_siamese_cv10_supports_10trials_20261105_balanced.py --dry_run
python scripts/paper/run_siamese_cv10_supports_10trials_20261105_balanced.py --trials 10
```
The balanced launcher consumes earlier winner records; retain these as authorized artifacts. The archived trial08 configuration is in configs/resnet18_trial08.json; restore it to the original paper_outputs/otitenet_siamese_support_cv10_optuna10_20261105/binary/0p02/configs/trial08.json when needed. It is not a historical-only HPO winner.

## 3. Historical source-held-out experiments
```bash
python scripts/paper/run_historical_arcface224_20261126.py
python scripts/paper/run_historical_arcface224_reproduction_20261130.py
```
The second command requires the original run predictions/protocols for comparison. Historical validation and Quebec external test are distinct. Independent historical-only HPO is not included as a completed experiment.

## 4. Foundation models and factorial experiments
The original vision workspace is dinov2_cv10. Restore authorized image_index.csv, images, 0p0/fold*.csv and 0p8/fold*.csv and the original environment. Clone upstream DINOv3 into sota2026/dinov3 and check out 6876159a11b4df116f30f667f8c9888617df0751. Obtain licensed pretrained weights separately. Example matched DINOv2-B commands (run from dinov2_cv10):
```bash
export PYTHONPATH="$PWD/sota2026/envpkgs:$PWD/sota2026/dinov3"
for protocol in local80 local0; do
  ./env/bin/python -u sota2026/train_convergence_pilot.py --arch dinov2_base --protocol "$protocol" --blocks 4 --folds 10 --batch-size 16 --epochs 1000 --patience 20 --device cuda:0 --inverse-triplet --fgsm --output-tag convergence1000_pat20
done
```
The local0 fit is pending as of this snapshot. This trainer selects checkpoints by validation AUROC, not MCC. Other original launchers are in sota2026 and convergence; inspect their prerequisites and GPU assignments before use. Do not execute all queues concurrently.

## 5. Analysis
Original analysis utilities are in scripts/paper, scripts/analysis and archived_analysis. The latter are copied from generated output directories and may need to be restored to their original paths. The final manuscript figure/table generation workflow, frozen split hashes and complete artifact-to-figure mapping still need to be recovered and validated. Do not treat this snapshot as proof of exact reproducibility.

## Optional Grad-CAM and development archives
Grad-CAM is deliberately retained for future manuscripts, not a required step of the current paper. Original exporters remain in scripts/paper (export_cv10_*gradcam*.py); the application Grad-CAM service and existing analysis tools remain available. Run these only after the corresponding trained checkpoints and authorized image manifests exist. The full local archival snapshot is 11d339f7cc72f871ec1a15592d4cc5df238a0683. Operational launchers and app-only changes are kept in that snapshot rather than in the publication-specific diff. Some older experiments and trainer variants remain pending exact figure/table lineage verification.
