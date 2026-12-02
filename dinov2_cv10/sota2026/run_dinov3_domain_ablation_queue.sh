#!/usr/bin/env bash
set -u
cd /home/simonp/otitenet/dinov2_cv10 || exit 2
export PYTHONPATH=$PWD/sota2026/envpkgs:$PWD/sota2026/dinov3
export CUDA_VISIBLE_DEVICES=0
log=sota2026/results/dinov3_domain_ablation_queue.log
echo "WAIT_ABLATION_80 $(date -Is)" | tee -a "$log"
while ! grep -q '^FINISHED_ALL ' sota2026/results/dinov3_ablation_queue.log 2>/dev/null; do sleep 30; done
# Extend the strongest DINOv2-style configuration to the two other domain-adaptation protocols.
for proto in local0 historical_source; do
 if [ "$proto" = historical_source ]; then nfolds=3; else nfolds=10; fi
 for arch in dinov3_vitb16 dinov3_vits16; do
  for blocks in 4 2; do
   tag="${arch}_${proto}_last${blocks}_inverseTriplet_FGSM"
   echo "START $tag $(date -Is)" | tee -a "$log"
   ./env/bin/python -u sota2026/train_dinov3_ablation.py --arch "$arch" --protocol "$proto" --blocks "$blocks" --inverse-triplet --fgsm --folds "$nfolds" --batch-size 16 --epochs 35 --patience 9 > "sota2026/results/${tag}.log" 2>&1
   result=$?
   echo "END $tag code=$result $(date -Is)" | tee -a "$log"
  done
 done
done
echo "FINISHED_DOMAIN_ABLATIONS $(date -Is)" | tee -a "$log"
