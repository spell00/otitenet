#!/usr/bin/env python3
"""Run matched zero-FGSM zero-domain-reg metric/CNN controls on frozen CV10 manifests."""
import os,sys,json,time,subprocess,traceback
from pathlib import Path
import pandas as pd
from sklearn.metrics import matthews_corrcoef
R=Path('/home/simon/otitenet')
sys.path.insert(0,str(R/'scripts/paper'))
import run_siamese_cv10_supports_10trials_20261105_balanced as mb
import run_cnn_enhanced_cv10_corrected153_20261104_fixed as cb
ROOT=R/'paper_outputs/otitenet_cv10_matched_vanilla_0_80_20261116'
HP=R/'paper_outputs/otitenet_siamese_support_cv10_optuna10_20261105/binary/0p02/configs/trial08.json'
ORDER=[('metric','0p8'),('metric','0p0'),('cnn','0p8'),('cnn','0p0')]
def write_state(d,state,**kwargs):
 (d/'status.json').write_text(json.dumps({'status':state,'updated_unix':time.time(),**kwargs},indent=2)+'\n')
def main():
 ROOT.mkdir(parents=True,exist_ok=True)
 h=json.loads(HP.read_text())
 for family in ('metric','cnn'):
  h2=dict(h)
  h2['classif_loss']='arcface' if family=='metric' else 'ce'
  h2['label_smoothing']=0.05
  (ROOT/(family+'_vanilla_fixed_hparams.json')).write_text(json.dumps(h2,indent=2)+'\n')
 (ROOT/'protocol.json').write_text(json.dumps({
  'question':'Metric vanilla, Metric+, CNN vanilla, CNN+ at 0% and 80% under corrected-label matched CV10',
  'only_missing_vanilla_runs_launched':ORDER,
  'variant_definition':{'vanilla':'fgsm=0, dloss=no', 'plus':'fgsm=1, dloss=inverseTriplet'},
  'backbones':'ResNet18', 'metric_loss':'arcface', 'cnn_loss':'ce',
  'source_fixed_hyperparameters':str(HP),
  'fixed_hyperparameters_note':'Matched ablations use shared previously optimized 2% trial08 HP; no test-based selection',
  'seed':45,'folds':10,'cohort_images':243,'notnormal':28,
  'historical_training':'from existing frozen manifests',
  'validated_same_manifest_as_completed_plus':True,
  'selection':'No new HPO; all predictions reported at fixed threshold as archived'
 },indent=2)+'\n')
 for family,level in ORDER:
  base=mb if family=='metric' else cb
  d=ROOT/family/level
  d.mkdir(parents=True,exist_ok=True)
  if (d/'pooled_valid_predictions.csv').exists() and (d/'pooled_test_predictions.csv').exists() and (d/'metrics.json').exists():
   print('SKIP_COMPLETE',family,level,flush=True);continue
  manifest=base.assert_complete_10fold('binary',level)
  sourcecmd=(mb.prior_winners()['0p02']['choice']['command'] if family=='metric'
             else cb.prior_winners()['0p5']['choice']['command'])
  cmd=list(sourcecmd)
  exp='FIG3_VANILLA_'+family.upper()+'_'+level.upper()+'_20261116'
  tag='FIG3_VANILLA_'+family.upper()+'_'+level.upper()+'_20261116_S45'
  updates={
   'task':base.NEW_TASK['binary'],'exp_id':exp,'run_tag':tag,
   'path':str(manifest.iloc[0].dataset_path),
   'repeat_manifest':str(base.D/'binary'/('manifest_'+level+'.csv')),
   'repeat_label':level,'n_repeats':10,'n_trials':1,'seed':45,
   'n_calibration':int(manifest.iloc[0].inference_train),
   'fixed_hparams':str(ROOT/(family+'_vanilla_fixed_hparams.json')),
   'optuna_pruner':'none','num_workers':2,'amp':1,'amp_dtype':'bf16',
   'log_mlflow':0,'fgsm':0,'dloss':'no','normalize':'yes',
   'model_name':'resnet18','new_size':64,'bs':32,'n_epochs':1000,'early_stop':20
  }
  if family=='metric':
   updates.update(classif_loss='arcface',siamese_inference='knn',prototypes_to_use='no',
      n_positives=1,n_negatives=1,auto_select_k=1,n_neighbors=5,
      calibration_preassigned_train=1,support_final_epochs=0,
      log_comet=0,log_dvclive=0,heavy_best_analysis=0,run_explainability=0,epoch_progress=0)
  else:
   updates.update(classif_loss='ce',optimize_dloss=0,optimize_fgsm=0,
      variant='cnn_transfer',compare_all=0)
  for k,v in updates.items():base.fs(cmd,k,v)
  write_state(d,'running',folds_complete=0,command=cmd)
  print('START',family,level,' '.join(map(str,cmd)),flush=True)
  with (d/'training.log').open('a') as log:
   log.write('COMMAND='+repr(cmd)+'\n');log.flush()
   result=subprocess.run(cmd,cwd=R,stdout=log,stderr=subprocess.STDOUT,
              env={**os.environ,'PYTHONPATH':str(R/'src')+':'+str(R)})
  if result.returncode:
   write_state(d,'failed',exit_code=result.returncode)
   print('FAILED',family,level,result.returncode,flush=True)
   return 2
  matches=list((R/'logs/progresses'/base.NEW_TASK['binary']/'csv').glob('*'+tag+'*repeat_progress.csv'))
  if len(matches)!=1:
   write_state(d,'failed',error='progress ledger not unique',matches=[str(x) for x in matches])
   print('LEDGER_ERROR',family,level,len(matches),flush=True);return 3
  f=pd.read_csv(matches[0]);reps=f[f.event=='repeat_completed']
  if len(reps)!=10:
   write_state(d,'failed',error='10 folds not complete',folds_complete=len(reps))
   print('INCOMPLETE',family,level,len(reps),flush=True);return 4
  valid=base.pool_saved_predictions(reps,manifest,'valid',d/'pooled_valid_predictions.csv')
  test=base.pool_saved_predictions(reps,manifest,'test',d/'pooled_test_predictions.csv')
  folds={}
  for split in ('valid','test'):
   df=pd.read_csv(d/('pooled_'+split+'_predictions.csv'))
   folds[split]=[float(matthews_corrcoef(g.label,g.pred)) for _,g in df.groupby('fold',sort=True)]
   assert len(df)==243 and df.name.nunique()==243 and (df.label=='NotNormal').sum()==28,(family,level,split)
  (d/'metrics.json').write_text(json.dumps({'pooled_valid':valid,'pooled_test':test,
       'fold_mcc':folds,'model':family,'level':level,'variant':'vanilla'},indent=2)+'\n')
  write_state(d,'complete',folds_complete=10,
     pooled_valid_mcc=valid['pooled_mcc'],pooled_test_mcc=test['pooled_mcc'])
  print('COMPLETE',family,level,valid['pooled_mcc'],test['pooled_mcc'],flush=True)
 print('ALL_DONE',flush=True)
 return 0
if __name__=='__main__':
 try:sys.exit(main())
 except Exception:traceback.print_exc();sys.exit(10)
