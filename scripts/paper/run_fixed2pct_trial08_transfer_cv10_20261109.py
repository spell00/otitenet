#!/usr/bin/env python3
import sys,os,json,time,subprocess,traceback
from pathlib import Path
import pandas as pd
from sklearn.metrics import matthews_corrcoef
R=Path('/home/simon/otitenet')
sys.path.insert(0,str(R/'scripts/paper'))
import run_siamese_cv10_supports_10trials_20261105_balanced as base
order=['0p8','0p5','0p25','0p1','0p0']
root=R/'paper_outputs/otitenet_fixed2pct_trial08_transfer_cv10_20261109'
source=R/'paper_outputs/otitenet_siamese_support_cv10_optuna10_20261105/binary/0p02/configs/trial08.json'
choice=base.prior_winners()['0p02']['choice']
assert (base.fget(choice['command'],'model_name'),base.fget(choice['command'],'classif_loss'),base.fget(choice['command'],'dloss'),base.fget(choice['command'],'fgsm'))==('resnet18','arcface','inverseTriplet','1')
def status(d,state,**kw):
 (d/'status.json').write_text(json.dumps(dict(status=state,updated=time.time(),**kw),indent=2)+'\n')
def main():
 root.mkdir(parents=True,exist_ok=True)
 (root/'protocol.json').write_text(json.dumps(dict(order=order,source=str(source),config=json.loads(source.read_text()),folds=10,selection='fixed 2% trial08; test never used to select',seed=45),indent=2)+'\n')
 for level in order:
  d=root/'binary'/level
  d.mkdir(parents=True,exist_ok=True)
  if (d/'pooled_valid_predictions.csv').exists() and (d/'pooled_test_predictions.csv').exists():
   print('SKIP_COMPLETE',level,flush=True);continue
  manifest=base.assert_complete_10fold('binary',level)
  cmd=list(choice['command'])
  updates={'task':base.NEW_TASK['binary'],'exp_id':'FIXED2PCT08_20261109_'+level,'run_tag':'FIX2PCT08_20261109_'+level+'_S45','path':str(manifest.iloc[0].dataset_path),'repeat_manifest':str(base.D/'binary'/('manifest_'+level+'.csv')),'repeat_label':level,'n_repeats':10,'n_trials':1,'seed':45,'n_calibration':int(manifest.iloc[0].inference_train),'fixed_hparams':str(source),'optuna_pruner':'none','num_workers':4,'amp':1,'amp_dtype':'bf16','log_mlflow':0,'auto_select_k':1,'n_neighbors':5}
  for k,v in updates.items():base.fs(cmd,k,v)
  status(d,'running',folds_complete=0)
  print('START',level,repr(cmd),flush=True)
  with (d/'training.log').open('a') as log:
   log.write('COMMAND='+repr(cmd)+'\n')
   log.flush()
   run=subprocess.run(cmd,cwd=R,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONPATH':str(R/'src')+':'+str(R)})
  if run.returncode:
   status(d,'failed',exit_code=run.returncode)
   print('FAILED',level,run.returncode,flush=True)
   return 1
  matches=list((R/'logs/progresses'/base.NEW_TASK['binary']/'csv').glob('*'+updates['run_tag']+'*repeat_progress.csv'))
  if len(matches)!=1:
   status(d,'failed',error='progress ledger not unique',matches=[str(x) for x in matches]);return 2
  frame=pd.read_csv(matches[0]);reps=frame[frame.event=='repeat_completed']
  if len(reps)!=10:
   status(d,'failed',error='incomplete folds',folds_complete=len(reps));return 3
  valid=base.pool_saved_predictions(reps,manifest,'valid',d/'pooled_valid_predictions.csv')
  test=base.pool_saved_predictions(reps,manifest,'test',d/'pooled_test_predictions.csv')
  scores={}
  for group in ('valid','test'):
   scores[group]=[float(matthews_corrcoef(f.label,f.pred)) for row in reps.sort_values('repeat_index').itertuples() for f in [pd.read_csv(base.prediction_file(row.run_dir,group))]]
  (d/'metrics.json').write_text(json.dumps(dict(pooled_valid=valid,pooled_test=test,fold_mcc=scores),indent=2)+'\n')
  status(d,'complete',folds_complete=10,pooled_valid_mcc=valid['pooled_mcc'],pooled_test_mcc=test['pooled_mcc'])
  print('COMPLETE',level,valid['pooled_mcc'],test['pooled_mcc'],flush=True)
 print('ALL_DONE',flush=True)
 return 0
if __name__=='__main__':
 try:sys.exit(main())
 except Exception:traceback.print_exc();sys.exit(10)
