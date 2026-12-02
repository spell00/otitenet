#!/usr/bin/env bash
set -u
cd /home/simonp/otitenet/dinov2_cv10 || exit 2
export PYTHONPATH=$PWD/sota2026/envpkgs:$PWD/sota2026/dinov3
export CUDA_VISIBLE_DEVICES=0
while ! grep -q '^END convnextv2 historical_source' sota2026/results/crossprotocol_queue.log 2>/dev/null && ! grep -q '^END convnextv2_historical_source' sota2026/results/crossprotocol_queue.log 2>/dev/null; do sleep 30; done
for proto in local0 historical_source; do
  if [ "$proto" = historical_source ]; then folds=3; else folds=10; fi
  echo "START dinov2_$proto $(date -Is)" | tee -a sota2026/results/crossprotocol_dinov2.log
  ./env/bin/python -u sota2026/train_crossprotocol.py --arch dinov2 --protocol "$proto" --folds "$folds" --epochs 35 --patience 9 > "sota2026/results/dinov2_$proto.log" 2>&1
  code=$?
  echo "END dinov2_$proto rc=$code $(date -Is)" | tee -a sota2026/results/crossprotocol_dinov2.log
done
