#!/usr/bin/env bash
set -Eeuo pipefail
cd /home/simon/otitenet
p="$(cat paper_outputs/otitenet_v2_hpo_cv10_20261103/supervisor.pid)"
test "$(ps -o pgid= -p "$p" | tr -d ' ')" = "$p"
kill -TERM -- "-$p" || true
sleep 2
echo STOPPED_OLD_SUPERVISOR
.conda/bin/python - <<'PY'
from pathlib import Path
p=Path('scripts/paper/run_v2_hpo10fold_20261103.py')
s=p.read_text()
old='n_left=max(0,trials-len(study.trials))'
new='n_left=max(0,trials-sum(t.state.name != "WAITING" for t in study.trials))'
assert s.count(old)==1
p.write_text(s.replace(old,new))
print('FIXED_BASELINE_QUEUED_TRIAL_COUNT')
q=Path('src/otitenet/train/train_triplet_new.py')
t=q.read_text()
old='requested_k = min(25, max(1, train_encs.shape[0]))'
new='requested_k = min(5 if self.args.auto_select_k else 25, max(1, train_encs.shape[0]))'
assert t.count(old)==1
q.write_text(t.replace(old,new))
print('INITIAL_K_IS_5_WHEN_AUTO_SELECT_IS_ENABLED')
PY
.conda/bin/python -m py_compile scripts/paper/run_v2_hpo10fold_20261103.py src/otitenet/train/train_triplet_new.py
d=paper_outputs/otitenet_v2_hpo_cv10_20261103/binary/0p1
test -d "$d"
test ! -d "${d}_interrupted_preflight_20261103"
mv "$d" "${d}_interrupted_preflight_20261103"
for x in logs/progresses/otitenet_v2_hpo_cv10_binary_20261103 logs/otitenet_v2_hpo_cv10_binary_20261103; do
  if [ -e "$x" ]; then
    mv "$x" "${x}_interrupted_preflight_20261103"
  fi
done
echo ARCHIVED_INITIAL_INTERRUPTED_HPO_RUN_FOR_PROVENANCE
