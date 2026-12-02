import psutil,signal,time,json
from pathlib import Path
ROOT=Path('/home/simon/otitenet')
OUT=ROOT/'paper_outputs/otitenet_label_review_20261103';OUT.mkdir(parents=True,exist_ok=True)
roots=[483289,1837899,2834014]
allprocs=[]
for root in roots:
 try:
  p=psutil.Process(root)
  allprocs.extend(p.children(recursive=True)+[p])
 except psutil.Error:pass
allprocs=list({p.pid:p for p in allprocs}.values())
records=[]
for p in allprocs:
 try:records.append({'pid':p.pid,'cmd':' '.join(p.cmdline())[:400],'status':p.status(),'created':p.create_time()})
 except psutil.Error:pass
(OUT/'retired_old_label_processes.json').write_text(json.dumps(records,indent=2)+'\n')
# SIGKILL ensures that old in-memory labels are never used after correction.
for p in allprocs:
 try:p.kill()
 except psutil.Error:pass
print('RETIRED',len(records),'legacy-running/paused processes, archived metadata',flush=True)
