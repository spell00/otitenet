#!/usr/bin/env bash
# Launch all three OtiteNet fixed-best studies sequentially on vm1.
set -Eeuo pipefail
ROOT=/home/simon/otitenet
OUT="$ROOT/paper_outputs/otitenet_perforation_all3_20261102"
PYTHON="$ROOT/.conda/bin/python"
mkdir -p "$OUT"
cd "$ROOT"
exec 9>"$OUT/launcher.lock"
flock -n 9 || { echo "Another all3 launcher is already running."; exit 12; }
export PYTHONPATH="$ROOT/src:$ROOT" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 DVC_STUDIO_OFFLINE=true
printf '%s\n' "START $(date -Is)" > "$OUT/state.txt"
trap 'rc=$?; echo "ERROR exit=$rc $(date -Is)" >> "$OUT/state.txt"; exit $rc' ERR
check_disk(){
  local available_kb
  available_kb=$(df -Pk "$ROOT" | awk 'NR==2 {print $4}')
  if [ "$available_kb" -lt 20971520 ]; then
    echo "BLOCKED: free disk below 20 GiB ($available_kb KiB)" | tee -a "$OUT/state.txt"
    exit 20
  fi
}
check_disk
for MODE in binary three five; do
  check_disk
  echo "START $MODE $(date -Is)" | tee -a "$OUT/state.txt"
  if [ "$MODE" = binary ]; then
    "$PYTHON" scripts/paper/prepare_perforation_binary_fixedbest_20261102.py --execute > "$OUT/binary.log" 2>&1
  else
    "$PYTHON" scripts/paper/prepare_softmax_fixedbest_queues_20261102.py --task "$MODE" --execute > "$OUT/$MODE.log" 2>&1
  fi
  echo "COMPLETE $MODE $(date -Is)" | tee -a "$OUT/state.txt"
done
echo "COMPLETE_ALL $(date -Is)" | tee -a "$OUT/state.txt"
