#!/usr/bin/env bash
set -u
cd /home/simonp/otitenet/dinov2_cv10 || exit 2
export PYTHONPATH=$PWD/sota2026/envpkgs:$PWD/sota2026/dinov3
export CUDA_VISIBLE_DEVICES=0
mkdir -p sota2026/results
echo "WAIT_PRIMARY_QUEUE $(date -Is)" | tee -a sota2026/results/invtriplet_fgsm_queue.log
# Do not compete with 0% and historical-validation jobs, including DINOv2 follow-up.
while ! grep -q '^END dinov2_historical_source ' sota2026/results/crossprotocol_dinov2.log 2>/dev/null; do
  sleep 30
done
for arch in dinov3_vitb16 biomedclip dinov3_vits16 swin siglip2 dinov3_convnext_tiny convnextv2; do
  echo "START $arch $(date -Is)" | tee -a sota2026/results/invtriplet_fgsm_queue.log
  ./env/bin/python -u sota2026/train_inductive_triplet_fgsm.py --arch "$arch" --protocol local80 --folds 10 --batch-size 16 --epochs 35 --patience 9 > "sota2026/results/${arch}_local80_invtriplet_fgsm.log" 2>&1
  code=$?
  echo "END $arch code=$code $(date -Is)" | tee -a sota2026/results/invtriplet_fgsm_queue.log
done
