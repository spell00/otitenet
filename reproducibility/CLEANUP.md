# Publication cleanup

The local full snapshot is 11d339f7cc72f871ec1a15592d4cc5df238a0683. No working files or existing jobs were changed. The publication commit is based on main, not on the archival snapshot, to avoid carrying removed additions in the new branch history.

## Archived operational/provisional additions
- `dinov2_cv10/sota2026/audit_unconverged_35epoch.py`
- `dinov2_cv10/sota2026/retry_dinov3_arcface_fp32_20261128.py`
- `dinov2_cv10/sota2026/run_1000_convergence_queue.py`
- `dinov2_cv10/sota2026/run_crossprotocol_queue.sh`
- `dinov2_cv10/sota2026/run_dinov3_ablation_queue.sh`
- `dinov2_cv10/sota2026/run_dinov3_domain_ablation_queue.sh`
- `dinov2_cv10/sota2026/run_dinov3_queue.sh`
- `dinov2_cv10/sota2026/run_inductive_triplet_fgsm_queue.sh`
- `dinov2_cv10/sota2026/run_matched_resnet_queue.sh`
- `dinov2_cv10/sota2026/run_queue.sh`
- `scripts/paper/export_otitenet_review.before_provisional_20261017.py`
- `scripts/paper/make_crop_review_gallery.py`
- `scripts/paper/make_crop_v2_gallery.py`
- `scripts/paper/make_error_gallery_trial01_folds1-3.py`
- `scripts/paper/make_error_gallery_trial01_folds1-4.py`
- `scripts/paper/pause_cv10_main_studies_20261105.py`
- `scripts/paper/quebec_crop_v3_roi_preview.py`
- `scripts/paper/queue_v3_rotating5fold_20261019.py`
- `scripts/paper/report_live_grids_20261022.py`
- `scripts/paper/reset_initial_hpo_and_patch_20261103.sh`
- `scripts/paper/retire_pre153_corrected_training_20261103.py`
- `scripts/paper/run_ce_factorial_after_historical_repro_20261130.py`
- `scripts/paper/run_ce_factorial_queue_20261130.py`
- `scripts/paper/run_corrected153_priority_queue_20261103.py`
- `scripts/paper/run_detached_quebec_fullgrid_queue_20261022.py`
- `scripts/paper/run_joint_history_quebec_queue_20261022.py`
- `scripts/paper/run_priority80_queue_20261103.py`
- `src/otitenet/train/train_triplet_new_before_k5_20_20261103.py`

## Application-only changes deferred to archive
- `src/otitenet/app/analysis.py`
- `src/otitenet/app/args.py`
- `src/otitenet/app/artifact_registry.py`
- `src/otitenet/app/bootstrap.py`
- `src/otitenet/app/components/experiment_comparison.py`
- `src/otitenet/app/components/fraction_charts.py`
- `src/otitenet/app/image_processing.py`
- `src/otitenet/app/inference.py`
- `src/otitenet/app/model_loading.py`
- `src/otitenet/app/pages/confidence_cutoff_audit.py`
- `src/otitenet/app/pages/ensemble.py`
- `src/otitenet/app/pages/fourclass_patient_scores.py`
- `src/otitenet/app/pages/inference_results.py`
- `src/otitenet/app/pages/leaderboard.py`
- `src/otitenet/app/pages/learned_embedding.py`
- `src/otitenet/app/pages/new_analysis.py`
- `src/otitenet/app/services/experiment_comparison.py`
- `src/otitenet/app/services/inference_results_service.py`
- `src/otitenet/app/services/repeat_ensemble.py`
- `src/otitenet/app/services/repeat_recommendations.py`
- `src/otitenet/app/utils.py`

Grad-CAM is retained. Older experiments, label corrections, statistical code and trainers with references remain pending manuscript lineage verification.
