#!/usr/bin/env python3
"""Queued 2x2x2 matched ablations: FGSM-only and inverseTriplet-only vs vanilla.
Waits for historical random CV10 completion before starting GPU experiments.
"""
from pathlib import Path
import os,sys,json,time,subprocess,traceback
import pandas as pd
from sklearn.metrics import matthews_corrcoef
R=Path('/home/simon/otitenet')
sys.path.insert(0,str(R/'scripts/paper'))
import run_siamese_cv10_supports_10trials_20261105_balanced as mb
import run_cnn_enhanced_cv10_corrected153_20261104_fixed as cb
HIST=R/'paper_outputs/otitenet_historical_random_cv10_quebec243_20261117'
VAN=R/'paper_outputs/otitenet_cv10_matched_vanilla_0_80_20261116'
OUT=R/'paper_outputs/otitenet_cv10_single_component_ablations_20261117'
ORDER=[(variant,family,level) for variant in ('fgsm_only','inverseTriplet_only') for family in ('metric','cnn') for level in ('0p8','0p0')]
def save(p,data):
 p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(data,indent=2)+'\n')
def wait_historical():
 while True:
  status=HIST/'status.json'
  if status.exists():
   data=json.loads(status.read_text())
   state=data.get('status')
   if state=='complete':
    assert (HIST/'metrics.json').exists()
    print('HISTORICAL_CV10_COMPLETE',flush=True);return
   if state and state.startswith('failed'):
    raise RuntimeError('Historical CV10 failed: '+repr(data))
  print('WAITING_HISTORICAL_CV10',time.strftime('%Y-%m-%d %H:%M:%S'),flush=True)
  time.sleep(90)
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 save(OUT/'protocol.json',dict(question='Disentangle FGSM and inverseTriplet effects, matched to vanilla and full enhanced models',
  variants={'fgsm_only':{'fgsm':1,'dloss':'no'},'inverseTriplet_only':{'fgsm':0,'dloss':'inverseTriplet'}},
  families={'metric':'ArcFace+kNN','cnn':'ResNet18 cross-entropy'},
  support=['0p0','0p8'],n_folds=10,seed=45,quebec_images=243,
  fixed_hparams={'metric':str(VAN/'metric_vanilla_fixed_hparams.json'),'cnn':str(VAN/'cnn_vanilla_fixed_hparams.json')},
  comparison='Same corrected labels, same 10-fold patient-grouped manifests, same fixed hyperparameters as matched vanilla',
  test_use='Evaluation only; no test-based selection'))
 wait_historical()
 for variant,family,level in ORDER:
  d=OUT/variant/family/level
  d.mkdir(parents=True,exist_ok=True)
  if all((d/f).exists() for f in ['metrics.json','pooled_valid_predictions.csv','pooled_test_predictions.csv']):
   print('SKIP_COMPLETE',variant,family,level,flush=True);continue
  base=mb if family=='metric' else cb
  manifest=base.assert_complete_10fold('binary',level)
  sourcecmd=(mb.prior_winners()['0p02']['choice']['command'] if family=='metric'
             else cb.prior_winners()['0p5']['choice']['command'])
  cmd=list(sourcecmd)
  tag=f'FIG3_ABL_{variant.upper()}_{family.upper()}_{level.upper()}_20261117_S45'
  exp=f'FIG3_ABL_{variant.upper()}_{family.upper()}_{level.upper()}_20261117'
  flags={'fgsm':1 if variant=='fgsm_only' else 0,
         'dloss':'no' if variant=='fgsm_only' else 'inverseTriplet'}
  updates=dict(task=base.NEW_TASK['binary'],exp_id=exp,run_tag=tag,
   path=str(manifest.iloc[0].dataset_path),
   repeat_manifest=str(base.D/'binary'/('manifest_'+level+'.csv')),
   repeat_label=level,n_repeats=10,n_trials=1,seed=45,
   n_calibration=int(manifest.iloc[0].inference_train),
   fixed_hparams=str(VAN/(family+'_vanilla_fixed_hparams.json')),
   optuna_pruner='none',num_workers=2,amp=1,amp_dtype='bf16',
   log_mlflow=0,fgsm=flags['fgsm'],dloss=flags['dloss'],normalize='yes',
   model_name='resnet18',new_size=64,bs=32,n_epochs=1000,early_stop=20,
   train_datasets='from_infos_csv',valid_dataset='from_infos_csv',test_dataset='from_infos_csv',
   groupkfold=1)
  if family=='metric':
   updates.update(classif_loss='arcface',siamese_inference='knn',prototypes_to_use='no',
    n_positives=1,n_negatives=1,auto_select_k=1,n_neighbors=5,
    calibration_preassigned_train=1,support_final_epochs=0,log_comet=0,log_dvclive=0,
    heavy_best_analysis=0,run_explainability=0,epoch_progress=0)
  else:
   updates.update(classif_loss='ce',optimize_dloss=0,optimize_fgsm=0,
    variant='cnn_transfer',compare_all=0)
  for k,v in updates.items():mb.fs(cmd,k,v)
  assert mb.fget(cmd,'fgsm')==str(flags['fgsm'])
  assert mb.fget(cmd,'dloss')==flags['dloss']
  save(d/'protocol.json',dict(command=cmd,variant=variant,family=family,support=level))
  progress=list((R/'logs/progresses'/base.NEW_TASK['binary']/'csv').glob('*'+tag+'*repeat_progress.csv'))
  recovered=False
  if len(progress)==1:
   existing=pd.read_csv(progress[0])
   previous_reps=existing[existing.event=='repeat_completed']
   if len(previous_reps)==10 and set(previous_reps.repeat_index.astype(int))==set(range(1,11)):
    recovered=all(mb.prediction_file(row.run_dir,group).is_file() for row in previous_reps.itertuples() for group in ('valid','test'))
  save(d/'status.json',dict(status='reusing_saved_predictions' if recovered else 'running',started=time.time(),folds_planned=10))
  print('RECOVER_EXISTING_FOLDS' if recovered else 'START',variant,family,level,flush=True)
  if not recovered:
   with (d/'training.log').open('a') as log:
    log.write('COMMAND='+repr(cmd)+'\n');log.flush()
    result=subprocess.run(cmd,cwd=R,stdout=log,stderr=subprocess.STDOUT,
      env={**os.environ,'PYTHONPATH':str(R/'src')+':'+str(R)})
   if result.returncode:
    save(d/'status.json',dict(status='failed_training',returncode=result.returncode,updated=time.time()))
    raise RuntimeError(f'Failed training {variant} {family} {level}')
   progress=list((R/'logs/progresses'/base.NEW_TASK['binary']/'csv').glob('*'+tag+'*repeat_progress.csv'))
  assert len(progress)==1,progress
  f=pd.read_csv(progress[0]);reps=f[f.event=='repeat_completed']
  assert len(reps)==10 and set(reps.repeat_index.astype(int))==set(range(1,11))
  valid=mb.pool_saved_predictions(reps,manifest,'valid',d/'pooled_valid_predictions.csv')
  test=mb.pool_saved_predictions(reps,manifest,'test',d/'pooled_test_predictions.csv')
  folds={}
  for split in ['valid','test']:
   df=pd.read_csv(d/f'pooled_{split}_predictions.csv')
   folds[split]=[float(matthews_corrcoef(g.label,g.pred)) for _,g in df.groupby('fold',sort=True)]
   assert len(df)==243 and df.name.nunique()==243
  save(d/'metrics.json',dict(pooled_valid=valid,pooled_test=test,fold_mcc=folds,
   family=family,level=level,variant=variant))
  save(d/'status.json',dict(status='complete',folds_complete=10,
   pooled_valid_mcc=valid['pooled_mcc'],pooled_test_mcc=test['pooled_mcc'],updated=time.time()))
  print('COMPLETE',variant,family,level,valid['pooled_mcc'],test['pooled_mcc'],flush=True)
 print('ALL_ABLATIONS_COMPLETE',flush=True)
if __name__=='__main__':
 try:main()
 except Exception:
  traceback.print_exc()
  save(OUT/'queue_status.json',dict(status='failed',updated=time.time(),traceback=traceback.format_exc()))
  sys.exit(10)
