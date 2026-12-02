#!/usr/bin/env bash
set -u
cd /home/simonp/otitenet/dinov2_cv10
export PYTHONPATH=$PWD/sota2026/envpkgs
export CUDA_VISIBLE_DEVICES=0
for model in siglip2 swin convnextv2 biomedclip; do
  echo "START $model $(date -Is)" | tee -a sota2026/results/queue_status.log
  ./env/bin/python -u sota2026/train_vision_cv10.py --arch "$model" --epochs 35 --patience 9 >> "sota2026/results/${model}_finetune.log" 2>&1
  exitcode=$?
  echo "END $model exit=$exitcode $(date -Is)" | tee -a sota2026/results/queue_status.log
done
