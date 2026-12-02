#!/usr/bin/env bash
set -u
cd /home/simonp/otitenet/dinov2_cv10 || exit 2
export PYTHONPATH="$PWD/sota2026/envpkgs:$PWD/sota2026/dinov3"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
log=sota2026/results/convergence_pilot_queue.log
echo "PILOT_START $(date -Is)" | tee -a "$log"
# Selection of folds uses validation trajectory only; test cannot influence run choices.
for entry in 'dinov3_vits16|inv_fgsm|6 7' 'dinov3_vits16|ce_fgsm|7' 'dinov3_vitb16|ce_fgsm|4'; do
 IFS='|' read -r arch variant folds <<<"$entry"
 opts=()
 case "$variant" in
    inv_fgsm) opts=(--inverse-triplet --fgsm);;
    ce_fgsm) opts=(--fgsm);;
 esac
 tag="${arch}_local80_last2_${variant}"
 echo "START $tag folds=$folds $(date -Is)" | tee -a "$log"
 ./env/bin/python -u sota2026/train_convergence_pilot.py --arch "$arch" --protocol local80 --blocks 2 --batch-size 16 --folds 10 --epochs 100 --patience 20 --device cuda:1 --fold-list $folds --output-tag convergence100_pat20 "${opts[@]}" > "sota2026/results/${tag}_convergence100_pat20.log" 2>&1
 rc=$?
 echo "END $tag code=$rc $(date -Is)" | tee -a "$log"
done
echo "PILOT_ALL_DONE $(date -Is)" | tee -a "$log"
