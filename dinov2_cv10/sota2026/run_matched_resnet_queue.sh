#!/usr/bin/env bash
set -u
cd /home/simonp/otitenet/dinov2_cv10 || exit 2
export PYTHONPATH="$PWD/sota2026/envpkgs:$PWD/sota2026/dinov3"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
log=sota2026/results/matched_resnet_queue.log
echo "QUEUE_START $(date -Is)" | tee -a "$log"
for depth in 2 4; do
 for arch in resnet18 resnet50; do
  for variant in CE_clean CE_FGSM inverseTriplet_clean inverseTriplet_FGSM; do
   tag="${arch}_local80_last${depth}_${variant}"
   opts=()
   case "$variant" in
     inverseTriplet*)opts+=(--inverse-triplet);;
   esac
   case "$variant" in
     *_FGSM)opts+=(--fgsm);;
   esac
   echo "START $tag $(date -Is)" | tee -a "$log"
   ./env/bin/python -u sota2026/train_matched_resnet_ablation.py --arch "$arch" --protocol local80 --blocks "$depth" --folds 10 --batch-size 16 --epochs 35 --patience 9 --device cuda:1 "${opts[@]}" > "sota2026/results/${tag}.log" 2>&1
   rc=$?
   echo "END $tag code=$rc $(date -Is)" | tee -a "$log"
  done
 done
done
echo "ALL_DONE $(date -Is)" | tee -a "$log"
