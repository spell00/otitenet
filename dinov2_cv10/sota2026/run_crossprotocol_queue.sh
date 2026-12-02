#!/usr/bin/env bash
set -u
cd /home/simonp/otitenet/dinov2_cv10 || exit 2
export PYTHONPATH=$PWD/sota2026/envpkgs:$PWD/sota2026/dinov3
export CUDA_VISIBLE_DEVICES=0
mkdir -p sota2026/results
for arch in dinov3_vitb16 dinov3_vits16 dinov3_convnext_tiny biomedclip swin siglip2 convnextv2; do
  for proto in local0 historical_source; do
    if [ "$proto" = historical_source ]; then folds=3; else folds=10; fi
    tag="${arch}_${proto}"
    echo "START $tag $(date -Is)" | tee -a sota2026/results/crossprotocol_queue.log
    ./env/bin/python -u sota2026/train_crossprotocol.py --arch "$arch" --protocol "$proto" --folds "$folds" --epochs 35 --patience 9 > "sota2026/results/${tag}.log" 2>&1
    rc=$?
    echo "END $tag rc=$rc $(date -Is)" | tee -a sota2026/results/crossprotocol_queue.log
  done
done
