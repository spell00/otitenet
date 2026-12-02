#!/usr/bin/env bash
set -u
cd /home/simonp/otitenet/dinov2_cv10
export PYTHONPATH=$PWD/sota2026/envpkgs
export CUDA_VISIBLE_DEVICES=0
# Original queue already parsed model list before BiomedCLIP was appended.
# Wait for the second (corrected) run of ConvNeXt V2 to finish.
while [ "$(grep -c '^END convnextv2 ' sota2026/results/queue_status.log 2>/dev/null)" -lt 2 ]; do sleep 30; done
echo "START biomedclip $(date -Is)" | tee -a sota2026/results/queue_status.log
./env/bin/python -u sota2026/train_vision_cv10.py --arch biomedclip --epochs 35 --patience 9 >> sota2026/results/biomedclip_finetune.log 2>&1
ec=$?
echo "END biomedclip exit=$ec $(date -Is)" | tee -a sota2026/results/queue_status.log
