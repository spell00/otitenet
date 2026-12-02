#!/usr/bin/env python3
"""Historical-only random CV10: out-of-fold historical validation, same Quebec243 external test each fold."""
from pathlib import Path
import os,sys,json,time,subprocess,traceback,hashlib
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import matthews_corrcoef,accuracy_score,confusion_matrix
R=Path('/home/simon/otitenet')
sys.path.insert(0,str(R/'scripts/paper'))
import run_siamese_cv10_supports_10trials_20261105_balanced as base
OLD=R/'data/otitenet_historical_only_quebec243_controls_20261111/random_all'
OUT=R/'paper_outputs/otitenet_historical_random_cv10_quebec243_20261117'
DATA=R/'data/otitenet_historical_random_cv10_quebec243_20261117'
HP=R/'paper_outputs/otitenet_siamese_support_cv10_optuna10_20261105/binary/0p02/configs/trial08.json'
TAG='HIST_RANDOM_CV10_QC243_20261117_S45'
LABEL='hist_random_cv10'
TASK=base.NEW_TASK['binary']
def save_json(p,x):
 p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(x,indent=2)+'\n')
def prepare():
 DATA.mkdir(parents=True,exist_ok=True)
 OUT.mkdir(parents=True,exist_ok=True)
 f=pd.read_csv(OLD/'infos.csv',dtype=str,keep_default_na=False)
 q=f[f.group=='test'].copy()
 h=f[f.group!='test'].copy()
 assert len(q)==243 and q.name.nunique()==243 and q.label.value_counts().to_dict()=={'Normal':215,'NotNormal':28}
 assert len(h)==1999 and h.name.is_unique
 assert 'inference' not in set(h.dataset) and set(q.dataset)=={'inference'}
 # Union connected images by exact content and known patient identifier, where present.
 parent=list(range(len(h)))
 def root(x):
  while parent[x]!=x:
   parent[x]=parent[parent[x]]
   x=parent[x]
  return x
 def union(a,b):
  parent[root(a)]=root(b)
 seen={}
 source=Path(json.loads((OLD/'audit.json').read_text())['source'])
 for i,r in enumerate(h.itertuples(index=False)):
  sha=hashlib.sha256((source/r.name).read_bytes()).hexdigest()
  keys=['sha:'+sha]
  if r.subject_id: keys.append('subject:'+r.dataset+':'+r.subject_id)
  for key in keys:
   if key in seen:union(i,seen[key])
   else:seen[key]=i
 groups=[root(i) for i in range(len(h))]
 sg=StratifiedGroupKFold(n_splits=10,shuffle=True,random_state=45)
 manifests=[]
 audits=[]
 all_valid=[]
 for fold,(train_idx,valid_idx) in enumerate(sg.split(h,h.label,groups),start=1):
  z=h.copy()
  z['group']='train'
  z.iloc[valid_idx,z.columns.get_loc('group')]='valid'
  v=z[z.group=='valid']
  t=z[z.group=='train']
  assert v.label.nunique()==2 and t.label.nunique()==2
  assert not set(np.array(groups)[train_idx])&set(np.array(groups)[valid_idx])
  assert not set(v.name)&set(all_valid)
  all_valid.extend(v.name.tolist())
  qq=q.copy()
  qq['group']='test'
  s=pd.concat([z,qq],ignore_index=True)
  assert len(s)==2242 and (s[s.dataset=='inference'].group=='test').all()
  path=DATA/f'fold{fold:02d}'
  path.mkdir(parents=True,exist_ok=True)
  s.to_csv(path/'infos.csv',index=False)
  for name in s.name:
   dest=path/name
   orig=(source/name).resolve()
   if dest.exists() or dest.is_symlink():
    assert dest.resolve()==orig
   else:dest.symlink_to(orig)
  manifests.append(dict(scenario_label=LABEL,cv_run=fold,repeat_seed=45,dataset_path=str(path),inference_train=0))
  audits.append(dict(fold=fold,n_train=len(t),n_valid=len(v),n_test=len(qq),
     n_valid_notnormal=int((v.label=='NotNormal').sum()),n_train_notnormal=int((t.label=='NotNormal').sum()),
     valid_source_counts=v.dataset.value_counts().to_dict()))
 assert len(all_valid)==1999 and len(set(all_valid))==1999
 pd.DataFrame(manifests).to_csv(DATA/'manifest.csv',index=False)
 save_json(DATA/'audit.json',dict(folds=audits,historical_n=1999,quebec_test_n=243,
   historical_unique_valid_predictions=1999,split='StratifiedGroupKFold_10_shuffle_seed45',
   grouping='exact SHA256 and known dataset-scoped subject_id',gmfunl_excluded=True,
   source_historical_control=str(OLD),note='Near-duplicate and historical patient identity metadata incomplete'))
 print('DATA_READY',len(h),'historical',len(q),'quebec','fold valid sizes',[a['n_valid'] for a in audits],flush=True)
 return pd.DataFrame(manifests)
def aggregate(manifest):
 paths=list((R/'logs/progresses'/TASK/'csv').glob('*'+TAG+'*repeat_progress.csv'))
 assert len(paths)==1,paths
 progress=pd.read_csv(paths[0])
 reps=progress[progress.event=='repeat_completed'].copy()
 assert len(reps)==10 and set(reps.repeat_index.astype(int))==set(range(1,11)),reps[['repeat_index','run_dir']].to_string()
 all_frames={}
 metrics={}
 for split in ['valid','test']:
  frames=[]
  for row in reps.itertuples():
   fold=int(row.repeat_index)
   p=base.prediction_file(row.run_dir,split)
   x=pd.read_csv(p,dtype={'name':str,'label':str,'pred':str},keep_default_na=False)
   expected=pd.read_csv(DATA/f'fold{fold:02d}'/'infos.csv',dtype=str,keep_default_na=False)
   expected=expected[expected.group==split]
   assert len(x)==len(expected) and x.name.is_unique and set(x.name)==set(expected.name),(fold,split,len(x),len(expected))
   labels=expected.set_index('name').label.to_dict()
   assert all(labels[n]==y for n,y in zip(x.name,x.label))
   x['fold']=fold
   x['source_prediction_csv']=str(p)
   frames.append(x)
  a=pd.concat(frames,ignore_index=True).sort_values(['fold','name'])
  a.to_csv(OUT/f'{split}_predictions.csv',index=False)
  assert len(a)==(1999 if split=='valid' else 2430)
  if split=='valid':assert a.name.is_unique
  else:assert a.groupby('name').fold.nunique().eq(10).all() and a.name.nunique()==243
  fm=[]
  for fold,g in a.groupby('fold',sort=True):
   fm.append(dict(fold=int(fold),n=len(g),mcc=float(matthews_corrcoef(g.label,g.pred)),
    acc=float(accuracy_score(g.label,g.pred)),confusion=confusion_matrix(g.label,g.pred,labels=['Normal','NotNormal']).tolist()))
  pooled=dict(n=len(a),mcc=float(matthews_corrcoef(a.label,a.pred)),
   acc=float(accuracy_score(a.label,a.pred)),confusion=confusion_matrix(a.label,a.pred,labels=['Normal','NotNormal']).tolist(),
   fold_mean_mcc=float(np.mean([x['mcc'] for x in fm])),
   fold_sd_mcc=float(np.std([x['mcc'] for x in fm],ddof=1)),folds=fm)
  metrics[split]=pooled
  all_frames[split]=a
 save_json(OUT/'metrics.json',dict(validation=metrics['valid'],test=metrics['test'],
  test_pooled_note='2430 repeated Quebec predictions, same 243 samples each fold; not 243 unique OOF predictions',
  validation_pooled_note='1999 unique historical out-of-fold predictions'))
 save_json(OUT/'status.json',dict(status='complete',updated=time.time(),
  pooled_valid_mcc=metrics['valid']['mcc'],mean_test_mcc=metrics['test']['fold_mean_mcc'],
  repeated_test_pooled_mcc=metrics['test']['mcc']))
 print('COMPLETE valid pooled',metrics['valid']['mcc'],'test mean',metrics['test']['fold_mean_mcc'],'test repeated pooled',metrics['test']['mcc'],flush=True)
def main():
 if (OUT/'metrics.json').exists():
  print('ALREADY_COMPLETE');return
 manifest=prepare()
 choice=base.prior_winners()['0p02']['choice']
 cmd=list(choice['command'])
 changes=dict(task=TASK,exp_id='HIST_RANDOM_CV10_QC243_20261117',run_tag=TAG,
  path=str(DATA/'fold01'),repeat_manifest=str(DATA/'manifest.csv'),
  repeat_label=LABEL,n_repeats=10,n_trials=1,seed=45,n_calibration=0,
  train_datasets='from_infos_csv',valid_dataset='from_infos_csv',test_dataset='from_infos_csv',
  groupkfold=1,new_size=64,base_resize_size=0,fixed_hparams=str(HP),
  n_epochs=1000,early_stop=20,num_workers=2,amp=1,amp_dtype='bf16',log_mlflow=0,
  classif_loss='arcface',fgsm=1,dloss='inverseTriplet',normalize='yes',
  siamese_inference='knn',prototypes_to_use='no',n_positives=1,n_negatives=1,
  auto_select_k=1,n_neighbors=5,calibration_preassigned_train=1,
  support_final_epochs=0,log_comet=0,log_dvclive=0,heavy_best_analysis=0,
  run_explainability=0,epoch_progress=0,optuna_pruner='none')
 for k,v in changes.items():base.fs(cmd,k,v)
 assert base.fget(cmd,'classif_loss')=='arcface' and base.fget(cmd,'dloss')=='inverseTriplet'
 save_json(OUT/'protocol.json',dict(command=cmd,hyperparameters=str(HP),
  validation='historical-only 10-fold stratified grouped CV; each historical image valid exactly once',
  test='all same 243 Quebec images each fold, never trained/validated',no_test_tuning=True,
  previous_control='otitenet_historical_only_quebec243_controls_20261111/random_all'))
 save_json(OUT/'status.json',dict(status='running',started=time.time(),folds_planned=10))
 print('START_TRAINING',TAG,flush=True)
 with (OUT/'training.log').open('a') as log:
  log.write('COMMAND='+repr(cmd)+'\n')
  log.flush()
  result=subprocess.run(cmd,cwd=R,stdout=log,stderr=subprocess.STDOUT,
    env={**os.environ,'PYTHONPATH':str(R/'src')+':'+str(R)})
 if result.returncode:
  save_json(OUT/'status.json',dict(status='failed',exit_code=result.returncode,updated=time.time()))
  print('TRAIN_FAILED',result.returncode,flush=True);return
 aggregate(manifest)
if __name__=='__main__':
 try:main()
 except Exception:
  traceback.print_exc()
  save_json(OUT/'status.json',dict(status='failed_exception',updated=time.time(),traceback=traceback.format_exc()))
  sys.exit(10)
