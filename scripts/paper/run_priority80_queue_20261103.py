#!/usr/bin/env python3
"""Pause two live studies, prioritize both 80%-support baseline trials and all 80%-support HPO, then resume. Does not kill jobs."""
import json,os,signal,subprocess,sys,time,traceback
from pathlib import Path
import psutil
ROOT=Path('/home/simon/otitenet')
OUT=ROOT/'paper_outputs/otitenet_v2_hpo_cv10_priority80_queue_20261103'
OUT.mkdir(parents=True,exist_ok=True)
STATE=OUT/'queue_status.json'
MAIN=[
 'run_v2_hpo10fold_stratified_pooled_20261103.py',
 'run_v2_hpo10fold_history_then_quebec50_20261103.py'
]
JOBS=[
 ('80_joint_baseline','run_v2_hpo10fold_joint80_priority_20261103.py',True),
 ('80_two_stage_baseline','run_v2_hpo10fold_history_then_quebec80_priority_20261103.py',True),
 ('80_joint_remaining','run_v2_hpo10fold_joint80_priority_20261103.py',False),
 ('80_two_stage_remaining','run_v2_hpo10fold_history_then_quebec80_priority_20261103.py',False),
]
paused=[]
def save(status,**kw):
 obj={'status':status,'updated_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'paused_processes':paused,**kw}
 STATE.write_text(json.dumps(obj,indent=2)+'\n')
 print('STATUS',status,kw,flush=True)

def originals():
 roots=[]
 for p in psutil.process_iter(['pid','cmdline']):
  try:
   cmd=' '.join(p.info['cmdline'] or [])
   if (p.pid!=os.getpid() and any(s in cmd for s in MAIN) and
       'python' in Path(p.info['cmdline'][0]).name and
       'run_priority80_queue_20261103.py' not in cmd):roots.append(p)
  except (psutil.NoSuchProcess,IndexError):pass
 return roots

def resume():
 for info in reversed(paused):
  try:
   p=psutil.Process(info['pid'])
   if abs(p.create_time()-info['created'])<1:
    p.send_signal(signal.SIGCONT)
  except psutil.Error:pass
 save('original_studies_resumed')

try:
 roots=originals()
 if len(roots)!=2:raise RuntimeError('Expected exactly two existing supervisors; got '+str([(p.pid,p.cmdline()) for p in roots]))
 # Record process identity, pause descendants first, then original supervisors.
 for root in roots:
  processes=root.children(recursive=True)+[root]
  for p in processes:
   try:paused.append({'pid':p.pid,'created':p.create_time(),'parent_root':root.pid})
   except psutil.Error:pass
 save('pausing_originals',original_roots=[p.pid for p in roots])
 for info in paused:
  try:
   p=psutil.Process(info['pid'])
   if abs(p.create_time()-info['created'])<1:p.send_signal(signal.SIGSTOP)
  except psutil.Error:pass
 save('original_studies_paused',original_roots=[p.pid for p in roots])
 for i,(label,driver,baseline) in enumerate(JOBS):
  cmd=[sys.executable,'-u',str(ROOT/'scripts/paper'/driver),'--kind','binary','--support','0p8','--trials','20']
  if baseline:cmd.append('--baseline_only')
  save('running_80',phase=label,phase_index=i+1,total_phases=len(JOBS),command=cmd)
  log=OUT/(label+'.log')
  with log.open('a') as f:
   f.write('\nQUEUE_START '+time.strftime('%Y-%m-%dT%H:%M:%S%z')+'\n');f.flush()
   result=subprocess.run(cmd,cwd=ROOT,env={**os.environ,'PYTHONPATH':str(ROOT/'src')+':'+str(ROOT)},stdout=f,stderr=subprocess.STDOUT)
  if result.returncode!=0:
   raise RuntimeError(f'{label} returned {result.returncode}; see {log}')
  print('PHASE_DONE',label,flush=True)
 save('all_80_finished')
except BaseException as ex:
 save('priority_queue_failed',error=str(ex),traceback=traceback.format_exc())
 raise
finally:
 if paused:resume()
