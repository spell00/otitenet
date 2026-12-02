#!/usr/bin/env bash
set -u
cd /home/simonp/otitenet/dinov2_cv10 || exit 2
export PYTHONPATH=$PWD/sota2026/envpkgs:$PWD/sota2026/dinov3
export CUDA_VISIBLE_DEVICES=0
log=sota2026/results/dinov3_matched_ce_queue.log
echo "WAIT_DOMAIN_QUEUE $(date -Is)" | tee -a "$log"
while ! grep -q '^FINISHED_DOMAIN_ABLATIONS' sota2026/results/dinov3_domain_ablation_queue.log 2>/dev/null; do sleep 30; done
# CE/4 blocks/clean already exists at batch size 24.
# Rerun with batch size 16 so factorial effects are not confounded by batch size.
for arch in dinov3_vitb16 dinov3_vits16 dinov2; do
 tag="${arch}_local80_last4_CE_clean"
 echo "START $tag $(date -Is)" | tee -a "$log"
 ./env/bin/python -u sota2026/train_dinov3_ablation.py --arch "$arch" --protocol local80 --blocks 4 --folds 10 --batch-size 16 --epochs 35 --patience 9 > "sota2026/results/${tag}.log" 2>&1
 rc=$?
 echo "END $tag code=$rc $(date -Is)" | tee -a "$log"
done
echo "START dinov2_local80_last4_inverseTriplet_FGSM $(date -Is)" | tee -a "$log"
./env/bin/python -u sota2026/train_dinov3_ablation.py --arch dinov2 --protocol local80 --blocks 4 --inverse-triplet --fgsm --folds 10 --batch-size 16 --epochs 35 --patience 9 > sota2026/results/dinov2_local80_last4_inverseTriplet_FGSM.log 2>&1
rc=$?
echo "END dinov2_local80_last4_inverseTriplet_FGSM code=$rc $(date -Is)" | tee -a "$log"
echo "ALL_DONE $(date -Is)" | tee -a "$log"
