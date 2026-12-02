#!/usr/bin/env python3
"""Resumable bounded-impact 1710x5 queued screening: validation ranking, never test ranking."""
import sys,json,os,time,hashlib,subprocess
from pathlib import Path
import pandas as pd
ROOT=Path('/home/simon/otitenet')
OUT=ROOT/'paper_outputs/source_encoder_detached_quebec_head_1710_20261022'
SRC=ROOT/'scripts/paper/source_encoder_detached_quebec_head_grid_20261022.py'
CONFIGS=json.loads((OUT/'grid.json').read_text())
assert len(CONFIGS)==1710
SRC_SHA=hashlib.sha256(SRC.read_bytes()).hexdigest()
PY=ROOT/'.conda/bin/python'
env=dict(os.environ,PYTHONPATH=str(ROOT/'src')+':'+str(ROOT),PYTHONUNBUFFERED='1',
 OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2')
priority=['C02_arcface_fgsm_inverse_triplet_P0p1','C02_arcface_vanilla_P0p1',
'C02_arcface_fgsm_P0p1','C02_support_any_fgsm_inverse_triplet_P0p5',
'C02_arcface_fgsm_inverse_triplet_P0p02','C02_cnn_ce_vanilla_P0p1',
'C01_arcface_vanilla_P0p25','C01_matching_dann_P0p0',
'C01_support_anchor_vanilla_P0p1','C01_contrastive_vanilla_P0p02']
byname={j['name']:j for j in CONFIGS}
assert set(priority)<=set(byname)
order=[byname[n] for n in priority]+[j for j in CONFIGS if j['name'] not in priority]
assert len(order)==1710
def write_summaries():
 rows=[]
 for j in order:
  for fold in range(1,6):
   f=OUT/'jobs'/j['name']/f'fold{fold}'/'DONE.json'
   if f.exists():
    try:rows.append(json.loads(f.read_text()))
    except Exception:continue
 if not rows:return 0,0
 df=pd.DataFrame(rows)
 df.to_csv(OUT/'per_fold_results.csv',index=False)
 by=df.groupby(['config','family','condition','fraction']).agg(folds=('fold','nunique'),
  valid_mcc=('valid_mcc','mean'),valid_sd=('valid_mcc','std'),test_mcc=('test_mcc','mean'),
  test_sd=('test_mcc','std'),valid_accuracy=('valid_accuracy','mean'),test_accuracy=('test_accuracy','mean'),
  valid_brier=('valid_brier','mean'),test_brier=('test_brier','mean')).reset_index()
 by[by.folds==5].sort_values(['valid_mcc','valid_brier'],ascending=[False,True]).to_csv(OUT/'completed_5fold_ranked_by_VALIDATION_MCC.csv',index=False)
 by[by.folds==5].sort_values(['valid_brier','valid_mcc'],ascending=[True,False]).to_csv(OUT/'completed_5fold_ranked_by_VALIDATION_BRIER.csv',index=False)
 return len(rows),sum(by.folds==5)
 print()
for j,job in enumerate(order,1):
 for fold in range(1,6):
  done=OUT/'jobs'/job['name']/f'fold{fold}'/'DONE.json'
  if done.exists():continue
  if hashlib.sha256(SRC.read_bytes()).hexdigest()!=SRC_SHA:
   (OUT/'status.json').write_text(json.dumps(dict(state='blocked',reason='training_code_changed',config=job['name'],fold=fold),indent=2));sys.exit(5)
  folds,configs=write_summaries()
  st=dict(state='running',config_index=j,total_configs=1710,fold=fold,fit_index=(j-1)*5+fold,total_fits=8550,
    completed_fits=folds,completed_configs=configs,config=job['name'],time=time.time())
  (OUT/'status.json').write_text(json.dumps(st,indent=2))
  logfile=OUT/'jobs'/job['name']/f'fold{fold}'/'runner.log'
  logfile.parent.mkdir(parents=True,exist_ok=True)
  cmd=[str(PY),str(SRC),'--config',job['name'],'--fold',str(fold)]
  with logfile.open('a') as fp:
   code=subprocess.run(cmd,cwd=ROOT,env=env,stdout=fp,stderr=subprocess.STDOUT).returncode
  if code or not done.is_file():
   st.update(state='blocked',returncode=code,log=str(logfile))
   (OUT/'status.json').write_text(json.dumps(st,indent=2))
   print('BLOCKED',st,flush=True);sys.exit(1)
  folds,configs=write_summaries()
  print('DONE',j,'/1710',job['name'],'fold',fold,'fits',folds,'configs',configs,flush=True)
(OUT/'status.json').write_text(json.dumps(dict(state='done',completed_fits=8550,completed_configs=1710,time=time.time()),indent=2))
print('ALL DONE',flush=True)
