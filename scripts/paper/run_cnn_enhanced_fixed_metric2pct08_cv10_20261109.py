#!/usr/bin/env python3
"""Matched CNN enhanced CE + inverseTriplet 10-CV with frozen ArcFace 2% trial08 hyperparameters."""
import sys, os, json, time, subprocess, traceback
from pathlib import Path
import pandas as pd
from sklearn.metrics import matthews_corrcoef
R=Path('/home/simon/otitenet')
sys.path.insert(0,str(R/'scripts/paper'))
import run_cnn_enhanced_cv10_corrected153_20261104_fixed as base
ROOT=R/'paper_outputs/otitenet_cnn_enhanced_fixed_metric2pct08_cv10_20261109'
SOURCE=R/'paper_outputs/otitenet_siamese_support_cv10_optuna10_20261105/binary/0p02/configs/trial08.json'
LEVELS=['0p8','0p02','0p1','0p25','0p5','0p0']
def status(d,state,**kw):
 (d/'status.json').write_text(json.dumps(dict(status=state,updated=time.time(),**kw),indent=2)+'\n')
def main():
 ROOT.mkdir(parents=True,exist_ok=True)
 hp=json.loads(SOURCE.read_text())
 hp['classif_loss']='ce'
 hp['label_smoothing']=0.05
 # Keep model, learning rate, regularization, optimizer, augmentation, normalization, FGSM.
 # Cross-entropy classification plus inverseTriplet domain regularizer, matched to ArcFace trial08.
 config=ROOT/'fixed_enhanced_hparams.json'
 config.write_text(json.dumps(hp,indent=2)+'\n')
 (ROOT/'protocol.json').write_text(json.dumps(dict(source=str(SOURCE),hyperparameters=str(config),loss='cross_entropy',domain_loss='inverseTriplet',variant='cnn_transfer',folds=10,levels=LEVELS,selection='pooled validation MCC or maximin validation MCC, test for reporting only',notes='One frozen hyperparameter setting across supports; no new Optuna optimization.'),indent=2)+'\n')
 cmd0=list(base.prior_winners()['0p5']['choice']['command'])
 assert base.fget(cmd0,'variant')=='cnn_transfer'
 for level in LEVELS:
  d=ROOT/'binary'/level;d.mkdir(parents=True,exist_ok=True)
  if (d/'metrics.json').exists():
   print('SKIP_COMPLETE',level,flush=True);continue
  manifest=base.assert_complete_10fold('binary',level)
  cmd=list(cmd0)
  updates=dict(task=base.NEW_TASK['binary'],exp_id='CNNENH_FIX2P08_20261109_'+level,run_tag='CNNENH_FIX2P08_20261109_'+level+'_S45',path=str(manifest.iloc[0].dataset_path),repeat_manifest=str(base.D/'binary'/('manifest_'+level+'.csv')),repeat_label=level,n_repeats=10,n_trials=1,seed=45,n_calibration=int(manifest.iloc[0].inference_train),fixed_hparams=str(config),optuna_pruner='none',num_workers=4,amp=1,amp_dtype='bf16',log_mlflow=0,classif_loss='ce',dloss='inverseTriplet',optimize_dloss=0,fgsm=1,optimize_fgsm=0,variant='cnn_transfer',compare_all=0,model_name='resnet18',new_size=64,bs=32,n_epochs=1000,early_stop=20)
  for k,v in updates.items():base.fs(cmd,k,v)
  status(d,'running',folds_complete=0)
  print('START',level,' '.join(map(str,cmd)),flush=True)
  with (d/'training.log').open('a') as log:
   log.write('COMMAND='+repr(cmd)+'\n');log.flush()
   run=subprocess.run(cmd,cwd=R,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONPATH':str(R/'src')+':'+str(R)})
  if run.returncode:
   status(d,'failed',exit_code=run.returncode);print('FAILED',level,run.returncode,flush=True);return 1
  matches=list((R/'logs/progresses'/base.NEW_TASK['binary']/'csv').glob('*'+updates['run_tag']+'*repeat_progress.csv'))
  if len(matches)!=1:
   status(d,'failed',error='progress ledger not unique',matches=[str(x) for x in matches]);return 2
  frame=pd.read_csv(matches[0]);reps=frame[frame.event=='repeat_completed']
  if len(reps)!=10:
   status(d,'failed',error='incomplete folds',folds_complete=len(reps));return 3
  valid=base.pool_saved_predictions(reps,manifest,'valid',d/'pooled_valid_predictions.csv')
  test=base.pool_saved_predictions(reps,manifest,'test',d/'pooled_test_predictions.csv')
  scores={}
  for split in ('valid','test'):
   scores[split]=[float(matthews_corrcoef(g.label,g.pred)) for _,g in pd.read_csv(d/("pooled_"+split+"_predictions.csv")).groupby("fold",sort=True)]
  (d/'metrics.json').write_text(json.dumps(dict(pooled_valid=valid,pooled_test=test,fold_mcc=scores),indent=2)+'\n')
  status(d,'complete',folds_complete=10,pooled_valid_mcc=valid['pooled_mcc'],pooled_test_mcc=test['pooled_mcc'])
  print('COMPLETE',level,valid['pooled_mcc'],test['pooled_mcc'],flush=True)
 print('ALL_DONE',flush=True);return 0
if __name__=='__main__':
 try:sys.exit(main())
 except Exception:traceback.print_exc();sys.exit(10)
