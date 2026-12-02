#!/usr/bin/env bash
set -u
cd /home/simonp/otitenet/dinov2_cv10 || exit 2
export PYTHONPATH=$PWD/sota2026/envpkgs:$PWD/sota2026/dinov3
export CUDA_VISIBLE_DEVICES=0
log=sota2026/results/dinov2_base_comparison_queue.log
echo "WAIT_MATCHED_CE $(date -Is)" | tee -a "$log"
while ! grep -q '^ALL_DONE ' sota2026/results/dinov3_matched_ce_queue.log 2>/dev/null; do sleep 30; done
for variant in clean inv_fgsm; do
 if [ "$variant" = clean ]; then
  suffix="CE_clean"; options=""
 else
  suffix="inverseTriplet_FGSM"; options="--inverse-triplet --fgsm"
 fi
 tag="dinov2_base_local80_last4_${suffix}"
 echo "START $tag $(date -Is)" | tee -a "$log"
 ./env/bin/python -u sota2026/train_dinov3_ablation.py --arch dinov2_base --protocol local80 --blocks 4 --folds 10 --batch-size 16 --epochs 35 --patience 9 $options > "sota2026/results/${tag}.log" 2>&1
 ec=$?
 echo "END $tag code=$ec $(date -Is)" | tee -a "$log"
done
echo "ALL_DONE $(date -Is)" | tee -a "$log"
