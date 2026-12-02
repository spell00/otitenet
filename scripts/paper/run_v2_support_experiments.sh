#!/usr/bin/env bash
# Preflight-verified sequential support reruns, 2026-11-03.
set -Eeuo pipefail
cd /home/simon/otitenet
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
for task in otitenet_crop_binary_benignwax_tube_20261103 otitenet_crop_4classes_curated_20261103; do
  /home/simon/otitenet/.conda/bin/python - "$task" <<'PY'
import json,sys
from pathlib import Path
p=Path('paper_outputs')/sys.argv[1]/'status.json'
s=json.loads(p.read_text())
assert s['state'] in ('prepared','blocked','running'),s
assert s['crop_version']=='v2_20261103',s
print('VERIFIED',sys.argv[1],s,flush=True)
PY
  echo "BEGIN_TASK=$task $(date -Is)"
  /home/simon/otitenet/.conda/bin/python -u "scripts/paper/prepare_${task}.py" --execute > "paper_outputs/${task}/supervisor_training.log" 2>&1
  echo "END_TASK=$task $(date -Is)"
done
echo "ALL_V2_SUPPORT_TASKS_COMPLETED $(date -Is)"
