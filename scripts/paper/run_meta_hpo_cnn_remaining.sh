#!/usr/bin/env bash
set -euo pipefail

cd /home/simon/otitenet

run_fraction() {
  local label="$1"
  local calibration="$2"
  local log_file="logs/cnn_mlp_r1_holdout_${label}.log"
  .conda/bin/python -m otitenet.train.train_cnn_mlp_compare \
    --path "/home/simon/otitenet/data/otite_ds_64/USA_Turquie_Chili_GMFUNL_inference_fraction_r5_r1_cv1_train${label}_seed42" \
    --task meta-hpo-bank-20-r5 \
    --train_datasets from_infos_csv \
    --valid_dataset from_infos_csv \
    --test_dataset from_infos_csv \
    --groupkfold 1 \
    --n_calibration "$calibration" \
    --seed 42 \
    --n_trials 20 \
    --n_epochs 1000 \
    --early_stop 20 \
    --num_workers 8 \
    --run_tag "four_classes_090526-2_CNN_MLP_P${label}_S42" \
    --reset_opt_state 1 \
    --repeat_manifest /home/simon/otitenet/data/otite_ds_64/USA_Turquie_Chili_GMFUNL_inference_fraction_r5_seed42_repeats5_scenarios.csv \
    --repeat_label "$label" \
    --n_repeats 5 \
    --exp_id four_classes_090526-2_cnn_mlp \
    --new_size 64 \
    --bs 64 \
    --compare_all 1 \
    --amp 1 \
    --amp_dtype bf16 \
    --log_mlflow 0 \
    --verbose 1 2>&1 | tee "$log_file"
}

run_fraction 0p1 24
run_fraction 0p05 12
run_fraction 0p02 5
run_fraction 0p0 0
