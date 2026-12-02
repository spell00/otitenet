#!/usr/bin/env bash
set -u
cd /home/simonp/otitenet/dinov2_cv10
export PYTHONPATH=$PWD/sota2026/envpkgs:$PWD/sota2026/dinov3
export CUDA_VISIBLE_DEVICES=0
mkdir -p sota2026/results
for entry in   dinov3_vits16:dinov3_vits16_pretrain_lvd1689m-08c60483.pth   dinov3_vitb16:dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth   dinov3_convnext_tiny:dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth
do
  model=${entry%%:*}
  filename=${entry#*:}
  path=sota2026/weights/"$filename"
  echo "WAIT_CHECKPOINT $model $(date -Is)" | tee -a sota2026/results/dinov3_queue.log
  for n in $(seq 1 180); do
    if [ -f "$path" ] && [ "$(stat -c '%s' "$path")" -gt 10000000 ]; then break; fi
    sleep 10
  done
  if [ ! -f "$path" ]; then
    echo "NO_CHECKPOINT $model $(date -Is)" | tee -a sota2026/results/dinov3_queue.log
    continue
  fi
  echo "START $model $(date -Is)" | tee -a sota2026/results/dinov3_queue.log
  ./env/bin/python -u sota2026/train_vision_cv10.py --arch "$model" --epochs 35 --patience 9 > "sota2026/results/${model}_finetune.log" 2>&1
  code=$?
  echo "END $model exit=$code $(date -Is)" | tee -a sota2026/results/dinov3_queue.log
done
