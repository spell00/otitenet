#!/usr/bin/env bash
set -euo pipefail
cd /home/simonp/otitenet/dinov2_cv10
export PYTHONPATH="$PWD/sota2026/envpkgs:$PWD/sota2026/dinov3"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
root=sota2026/results
queue="$root/dinov3_full_convergence_queue.log"
echo "QUEUE_CREATED $(date -Is) | 100 epochs cap, patience 20, 10 folds, validation-AUC checkpoint, batch16, same 80% Quebec splits" | tee -a "$queue"
# Do not compete for GPU memory with the pilot; reuse its verified folds.
while pgrep -f '^bash sota2026/run_convergence_pilot.sh$' >/dev/null; do
  if ! pgrep -f '^./env/bin/python -u sota2026/train_convergence_pilot.py' >/dev/null; then
    echo "PILOT_STOPPED_NO_TRAINER $(date -Is)" | tee -a "$queue"
    break
  fi
  sleep 15
done
echo "START_FULL $(date -Is)" | tee -a "$queue"
# Most relevant FGSM comparisons first, then remaining clean ablations.
combos=(
  "dinov3_vits16 2 inverseTriplet FGSM"
  "dinov3_vits16 2 CE FGSM"
  "dinov3_vitb16 2 CE FGSM"
  "dinov3_vitb16 2 inverseTriplet FGSM"
  "dinov3_vits16 4 inverseTriplet FGSM"
  "dinov3_vits16 4 CE FGSM"
  "dinov3_vitb16 4 inverseTriplet FGSM"
  "dinov3_vitb16 4 CE FGSM"
  "dinov3_vits16 2 inverseTriplet clean"
  "dinov3_vits16 2 CE clean"
  "dinov3_vitb16 2 inverseTriplet clean"
  "dinov3_vitb16 2 CE clean"
  "dinov3_vits16 4 inverseTriplet clean"
  "dinov3_vits16 4 CE clean"
  "dinov3_vitb16 4 inverseTriplet clean"
  "dinov3_vitb16 4 CE clean"
)
for entry in "${combos[@]}"; do
  read -r arch blocks loss adv <<< "$entry"
  tag="${arch}_local80_last${blocks}_${loss}_${adv}_convergence100_pat20"
  opts=()
  if [[ "$loss" == "inverseTriplet" ]]; then opts+=(--inverse-triplet); fi
  if [[ "$adv" == "FGSM" ]]; then opts+=(--fgsm); fi
  if [[ -f "$root/$tag/summary.json" ]] && [[ $(find "$root/$tag" -maxdepth 1 -name 'local80_fold??.csv' | wc -l) -eq 10 ]]; then
    echo "SKIP_COMPLETED $tag $(date -Is)" | tee -a "$queue";continue
  fi
  echo "START $tag $(date -Is)" | tee -a "$queue"
  # fold-level resumes are safe: paths carry the exact same protocol and configuration.
  if ./env/bin/python -u sota2026/train_convergence_pilot.py --arch "$arch" --protocol local80 --blocks "$blocks" --folds 10 --epochs 100 --patience 20 --batch-size 16 --device cuda:1 --output-tag convergence100_pat20 "${opts[@]}" > "$root/$tag.full.log" 2>&1; then
    echo "DONE $tag $(date -Is)" | tee -a "$queue"
  else
    rc=$?
    echo "FAILED $tag exitcode=$rc $(date -Is)" | tee -a "$queue"
    exit "$rc"
  fi
done
echo "ALL_COMPLETE $(date -Is)" | tee -a "$queue"
