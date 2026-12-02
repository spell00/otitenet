#!/usr/bin/env python3
"""Resumable serialized low-impact queue of 8 joint objectives x 5 patient splits."""
import csv,hashlib,json,os,subprocess,time,sys
from pathlib import Path
ROOT=Path('/home/simon/otitenet')
TASK='joint_history_quebec_embeddings_20261022'
OUT=ROOT/'paper_outputs'/TASK
GRID=json.loads((OUT/'grid.json').read_text())
PYTHON=ROOT/'.conda/bin/python'
SOURCE=ROOT/'scripts/paper/train_joint_history_quebec_20261022.py'
order=['binary_joint1','four_class_joint1','binary_frozen','four_class_frozen',
       'binary_joint025','four_class_joint025','binary_joint3','four_class_joint3']
sha=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
alljobs=[(cfg,rep) for name in order for cfg in GRID if cfg['name']==name for rep in range(1,6)]
assert len(alljobs)==40
env={**os.environ,'PYTHONPATH':str(ROOT/'src')+':'+str(ROOT),'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','PYTHONUNBUFFERED':'1'}
logfile=OUT/'queue.log'
def summarize():
 rows=[]
 for cfg,rep in alljobs:
  f=OUT/'jobs'/cfg['name']/f'fold{rep}'/'DONE.json'
  if f.is_file():
   try:rows.append(json.loads(f.read_text()))
   except Exception:pass
 if rows:
  d=__import__('pandas').DataFrame(rows); d.to_csv(OUT/'per_fold_results.csv',index=False)
  means=d.groupby('config').agg(folds=('repeat','nunique'),valid_mcc=('best_valid_mcc','mean'),
                                valid_sd=('best_valid_mcc','std'),test_mcc=('best_test_mcc','mean'),
                                test_sd=('best_test_mcc','std'),test_acc=('best_test_acc','mean')).reset_index()
  means.sort_values('valid_mcc',ascending=False).to_csv(OUT/'leaderboard_VALIDATION_FIRST.csv',index=False)
 return len(rows)
for j,(cfg,rep) in enumerate(alljobs,1):
 done=OUT/'jobs'/cfg['name']/f'fold{rep}'/'DONE.json'
 if done.is_file():
  summarize();continue
 if hashlib.sha256(SOURCE.read_bytes()).hexdigest()!=sha:
  (OUT/'status.json').write_text(json.dumps({'state':'blocked','reason':'source_changed','job':j},indent=2));sys.exit(7)
 status={'state':'running','job':j,'total':40,'config':cfg['name'],'repeat':rep,'completed':summarize(),'time':time.time()}
 (OUT/'status.json').write_text(json.dumps(status,indent=2))
 cmd=[str(PYTHON),str(SOURCE),'--config',cfg['name'],'--repeat',str(rep)]
 joblog=OUT/'jobs'/cfg['name']/f'fold{rep}'/'train.log'
 joblog.parent.mkdir(parents=True,exist_ok=True)
 print('LAUNCH',j,len(alljobs),cfg['name'],rep,flush=True)
 with joblog.open('a') as f:
  result=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
 if result.returncode!=0 or not done.is_file():
  status.update(state='blocked',return_code=result.returncode,log=str(joblog))
  (OUT/'status.json').write_text(json.dumps(status,indent=2))
  print('BLOCKED',status,flush=True);sys.exit(3)
 print('COMPLETE',j, cfg['name'],rep,'completed',summarize(),flush=True)
(OUT/'status.json').write_text(json.dumps({'state':'done','jobs':40,'completed':40},indent=2))
print('QUEUE_FINISHED',flush=True)
