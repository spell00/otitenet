#!/usr/bin/env bash
set -u
cd /home/simonp/otitenet/dinov2_cv10 || exit 2
export PYTHONPATH=$PWD/sota2026/envpkgs:$PWD/sota2026/dinov3
export CUDA_VISIBLE_DEVICES=0
log=sota2026/results/dinov3_ablation_queue.log
mkdir -p sota2026/results
echo "WAIT_EXISTING_INVERSETRIPLET_QUEUE $(date -Is)" | tee -a "$log"
while ! grep -q '^END convnextv2 code=' sota2026/results/invtriplet_fgsm_queue.log 2>/dev/null; do sleep 30; done
echo "PRIMARY_INVERSETRIPLET_QUEUE_FINISHED $(date -Is)" | tee -a "$log"
# First reproduce the strongest DINOv2 ablations (2 and 4 blocks, inverseTriplet with/without FGSM).
# Follow up with the cross-entropy and FGSM controls. ViT-S and ViT-B use identical folds.
for spec in  dinov3_vitb16:2:inv:fgsm  dinov3_vits16:2:inv:fgsm  dinov3_vitb16:4:inv:clean  dinov3_vits16:4:inv:clean  dinov3_vitb16:2:inv:clean  dinov3_vits16:2:inv:clean  dinov3_vitb16:2:ce:fgsm  dinov3_vits16:2:ce:fgsm  dinov3_vitb16:2:ce:clean  dinov3_vits16:2:ce:clean  dinov3_vitb16:4:ce:fgsm  dinov3_vits16:4:ce:fgsm
do
 IFS=: read -r arch blocks objective aug <<< "$spec"
 name="${arch}_local80_last${blocks}_${objective}_${aug}"
 outfile="sota2026/results/${name}.log"
 flag_triplet=""
 flag_fgsm=""
 if [ "$objective" = "inv" ]; then flag_triplet="--inverse-triplet"; fi
 if [ "$aug" = "fgsm" ]; then flag_fgsm="--fgsm"; fi
 echo "START $name $(date -Is)" | tee -a "$log"
 ./env/bin/python -u sota2026/train_dinov3_ablation.py --arch "$arch" --protocol local80 --blocks "$blocks" --folds 10 --batch-size 16 --epochs 35 --patience 9 $flag_triplet $flag_fgsm > "$outfile" 2>&1
 ec=$?
 echo "END $name code=$ec $(date -Is)" | tee -a "$log"
done
echo "FINISHED_ALL $(date -Is)" | tee -a "$log"
