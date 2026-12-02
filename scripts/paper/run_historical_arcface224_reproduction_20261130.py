#!/usr/bin/env python3
"""Historical-only OtiteNet controls: one stratified historical split + three leave-one-source-out validations.
All 243 corrected Quebec images are external test only. GMFUNL entirely excluded.
Six conflicting-label exact-duplicate clusters excluded, remaining exact duplicates kept in same random split.
"""
from pathlib import Path
import hashlib,json,os,sys,time,subprocess,traceback
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef,accuracy_score,confusion_matrix
R=Path('/home/simon/otitenet')
sys.path.insert(0,str(R/'scripts/paper'))
import run_siamese_cv10_supports_10trials_20261105_balanced as base
SOURCE=R/'data/otitenet_v2_hpo_cv10_stratified_20261103/binary/support_0p8/fold01'
OUT=R/'paper_outputs/otitenet_historical_arcface224_reproduction_20261130'
ORIGINAL=R/'paper_outputs/otitenet_historical_arcface224_20261126'
DATA=R/'data/otitenet_historical_only_quebec243_controls_20261111'
HIST={'usa':'Banque_Calaman_USA_2020_trie_CM','turkey':'Banque_Comert_Turquie_2020_jpg','chile':'Banque_Viscaino_Chili_2020'}
EXTRAS={'DeepORL','perforation-CSOM'}
HP=R/'paper_outputs/otitenet_siamese_support_cv10_optuna10_20261105/binary/0p02/configs/trial08.json'
SCENARIOS=['valid_usa','valid_turkey','valid_chile']
TASK=base.NEW_TASK['binary']
def atomic_json(p,v):
 p.parent.mkdir(parents=True,exist_ok=True)
 t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)

def prepare():
 DATA.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
 f=pd.read_csv(SOURCE/'infos.csv',dtype=str,keep_default_na=False)
 assert f.name.is_unique
 assert set(f.dataset)==set(HIST.values())|EXTRAS|{'GMFUNL_jan2023','inference'}
 q=f[f.dataset=='inference'].copy()
 assert len(q)==243 and q.name.nunique()==243 and q.label.value_counts().to_dict()=={'Normal':215,'NotNormal':28}
 q['group']='test'
 h=f[f.dataset.isin(set(HIST.values())|EXTRAS)].copy()
 h['sha256']=[hashlib.sha256((SOURCE/n).read_bytes()).hexdigest() for n in h.name]
 groups=h.groupby('sha256')
 conflict=set(g for g,part in groups if part.label.nunique()>1)
 rejected=h[h.sha256.isin(conflict)]
 h=h[~h.sha256.isin(conflict)].copy()
 assert len(conflict)==6 and len(rejected)>=12, (len(conflict),len(rejected))
 assert not any(x in h.dataset.values for x in ('GMFUNL_jan2023','inference'))
 cross=h.groupby('sha256').dataset.nunique()
 assert cross.max()==1, 'Cross-source duplicates require a separate holdout policy'
 rng=np.random.default_rng(45)
 random_valid=set()
 for (dataset,label),sub in h.groupby(['dataset','label']):
  keys=sorted(sub.sha256.unique())
  if len(keys)<5:continue
  count=max(1,round(len(keys)*0.2))
  random_valid.update(rng.choice(keys,size=count,replace=False).tolist())
 manifests=[]
 for scenario in SCENARIOS:
  if scenario=='random_all':
   h['group']=np.where(h.sha256.isin(random_valid),'valid','train')
  else:
   held=HIST[scenario.replace('valid_','')]
   h['group']=np.where(h.dataset.eq(held),'valid','train')
  s=pd.concat([h.drop(columns=['sha256']),q],ignore_index=True)
  assert len(s)==len(h)+243
  assert (s[s.group=='test'].dataset=='inference').all()
  assert not s.dataset.isin(['GMFUNL_jan2023']).any()
  assert (s[s.dataset=='inference'].group=='test').all()
  assert s.name.is_unique
  assert all(s[s.group==g].label.nunique()==2 for g in ('train','valid','test'))
  # Exact duplicate groups never cross splits.
  hash_group=h.groupby('sha256').group.nunique()
  assert hash_group.max()==1
  if scenario!='random_all':
   assert set(s[s.group=='valid'].dataset)=={held}
   assert not (s[s.group=='train'].dataset==held).any()
   assert set(s[s.group=='train'].dataset)&EXTRAS==EXTRAS
  d=DATA/scenario;d.mkdir(parents=True,exist_ok=True)
  s.to_csv(d/'infos.csv',index=False)
  for name in s.name:
   dst=d/name
   if dst.exists() or dst.is_symlink():
    assert dst.resolve()==(SOURCE/name).resolve()
   else:dst.symlink_to((SOURCE/name).resolve())
  counts=pd.crosstab(s.dataset,s.group).to_dict()
  atomic_json(d/'audit.json',dict(scenario=scenario,total=len(s),train=int((s.group=='train').sum()),
   valid=int((s.group=='valid').sum()),test=int((s.group=='test').sum()),source_counts=counts,
   excluded_conflicting_sha_groups=len(conflict),excluded_conflicting_images=len(rejected),
   rejected_names=rejected.name.tolist(),source=str(SOURCE),
   test_label_counts=q.label.value_counts().to_dict(),seed=45))
  manifests.append(dict(scenario_label=scenario,cv_run=1,repeat_seed=45,dataset_path=str(d),inference_train=0))
 pd.DataFrame(manifests).to_csv(DATA/'manifest.csv',index=False)
 atomic_json(DATA/'dataset_audit.json',dict(source=str(SOURCE),historical_images_original=int(len(f[f.dataset.isin(set(HIST.values())|EXTRAS)])),
 historical_images_after_conflict_removal=len(h),conflicting_exact_duplicate_groups=len(conflict),
 conflicting_images_excluded=len(rejected),test_images=243,gmfunl_images_excluded=15,
 note='Exact duplicate groups not split across train/valid; near-duplicate and patient-identity audit for historical sources remains limited by metadata.'))
 print('DATASETS_READY',len(h),'historical images +',len(q),'external Quebec test images',flush=True)
 for s in SCENARIOS:
  print('SCENARIO',s,(DATA/s/'audit.json').read_text()[:270],flush=True)

def predictions_path(row,split):
 p=Path(row.run_dir)
 if not p.is_absolute():p=R/p
 return base.prediction_file(p,split)

def analyze(scenario):
 d=OUT/scenario
 progress=list((R/'logs/progresses'/TASK/'csv').glob(f'*HISTAF224REPRO_20261130_{scenario}_S45*repeat_progress.csv'))
 assert len(progress)==1,progress
 frame=pd.read_csv(progress[0])
 reps=frame[frame.event=='repeat_completed']
 assert len(reps)==1,reps
 row=next(reps.itertuples())
 m={}
 for split in ('valid','test'):
  p=predictions_path(row,split)
  x=pd.read_csv(p).rename(columns={'true_label':'label','pred_label':'pred'})
  expected=pd.read_csv(DATA/scenario/'infos.csv',dtype=str,keep_default_na=False)
  expected=expected[expected.group==split]
  assert len(x)==len(expected) and x.name.is_unique and set(x.name)==set(expected.name)
  assert all(expected.set_index('name').loc[n,'label']==label for n,label in zip(x.name,x.label))
  x.to_csv(d/f'{split}_predictions.csv',index=False)
  m[split]=dict(n=len(x),mcc=float(matthews_corrcoef(x.label,x.pred)),
   acc=float(accuracy_score(x.label,x.pred)),confusion=confusion_matrix(x.label,x.pred,labels=['Normal','NotNormal']).tolist())
 atomic_json(d/'metrics.json',m)
 atomic_json(d/'status.json',dict(status='complete',updated=time.time(),metrics=m))
 print('COMPLETE',scenario,'valid_mcc',m['valid']['mcc'],'test_mcc',m['test']['mcc'],flush=True)

def ensemble():
 xs=[]
 for s in SCENARIOS:
  d=OUT/s/'test_predictions.csv'
  if not d.exists():return
  f=pd.read_csv(d).set_index('name')
  assert len(f)==243
  xs.append(f)
 assert all(set(x.index)==set(xs[0].index) for x in xs)
 assert all(xs[0].loc[n,'label']==x.loc[n,'label'] for x in xs for n in xs[0].index)
 names=sorted(xs[0].index)
 p=np.mean([x.loc[names,'probs_NotNormal'].to_numpy(dtype=float) for x in xs],axis=0)
 y=xs[0].loc[names,'label'].to_numpy()
 pred=np.where(p>=0.5,'NotNormal','Normal')
 f=pd.DataFrame(dict(name=names,label=y,probs_NotNormal=p,probs_Normal=1-p,pred=pred))
 f.to_csv(OUT/'ensemble_three_lodo_test_predictions.csv',index=False)
 metrics=dict(test_mcc=float(matthews_corrcoef(y,pred)),test_acc=float(accuracy_score(y,pred)),
  confusion=confusion_matrix(y,pred,labels=['Normal','NotNormal']).tolist(),
  n=len(f),method='equal-weight mean of 3 independently trained LODO model probabilities; fixed 0.5 threshold; no test tuning')
 atomic_json(OUT/'ensemble_three_lodo_metrics.json',metrics)
 print('ENSEMBLE_COMPLETE',metrics,flush=True)

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 assert (DATA/'manifest.csv').is_file()
 for scenario in SCENARIOS:
  assert (DATA/scenario/'infos.csv').is_file()

 for s in SCENARIOS:
  d=OUT/s;d.mkdir(parents=True,exist_ok=True)
  if (d/'metrics.json').exists():
   print('SKIP_COMPLETE',s,flush=True);continue
  cmd=list(json.loads((ORIGINAL/s/'protocol.json').read_text())['command'])
  for k,v in dict(exp_id='HISTAF224REPRO_20261130_'+s,run_tag='HISTAF224REPRO_20261130_'+s+'_S45').items():base.fs(cmd,k,v)
  assert base.fget(cmd,'classif_loss')=='arcface' and base.fget(cmd,'dloss')=='inverseTriplet'
  atomic_json(d/'protocol.json',dict(scenario=s,source_hparams=str(HP),command=cmd,
   selection='fixed pre-existing trial08; no Quebec test used for model selection',
   validation='historical-only',test='all 243 Quebec images; never trained or validated'))
  atomic_json(d/'status.json',dict(status='running',started=time.time()))
  print('START',s,flush=True)
  with (d/'training.log').open('a') as log:
   log.write('COMMAND='+repr(cmd)+'\n');log.flush()
   result=subprocess.run(cmd,cwd=R,stdout=log,stderr=subprocess.STDOUT,
     env={**os.environ,'PYTHONPATH':str(R/'src')+':'+str(R)})
  if result.returncode:
   atomic_json(d/'status.json',dict(status='failed',exit_code=result.returncode,updated=time.time()))
   print('FAILED',s,result.returncode,flush=True)
   continue
  try:analyze(s)
  except Exception as e:
   atomic_json(d/'status.json',dict(status='failed_analysis',error=str(e)))
   traceback.print_exc()
 ensemble()
 from sklearn.metrics import roc_auc_score
 rows={}
 for scenario in SCENARIOS:
  rows[scenario]={}
  for split in ('valid','test'):
   a=pd.read_csv(ORIGINAL/scenario/f'{split}_predictions.csv').set_index('name').sort_index()
   b=pd.read_csv(OUT/scenario/f'{split}_predictions.csv').set_index('name').sort_index()
   assert a.index.equals(b.index) and a.label.equals(b.label)
   rows[scenario][split]={'original_mcc':float(matthews_corrcoef(a.label,a.pred)),'retrain_mcc':float(matthews_corrcoef(b.label,b.pred)),'original_auc':float(roc_auc_score(a.label.eq('NotNormal'),a.probs_NotNormal)),'retrain_auc':float(roc_auc_score(b.label.eq('NotNormal'),b.probs_NotNormal)),'changed_predictions':int((a.pred!=b.pred).sum()),'max_abs_probability_delta':float(np.max(np.abs(a.probs_NotNormal-b.probs_NotNormal)))}
 a=pd.read_csv(ORIGINAL/'ensemble_three_lodo_test_predictions.csv').set_index('name').sort_index()
 b=pd.read_csv(OUT/'ensemble_three_lodo_test_predictions.csv').set_index('name').sort_index()
 assert a.index.equals(b.index) and a.label.equals(b.label)
 rows['ensemble']={'original_mcc':float(matthews_corrcoef(a.label,a.pred)),'retrain_mcc':float(matthews_corrcoef(b.label,b.pred)),'original_auc':float(roc_auc_score(a.label.eq('NotNormal'),a.probs_NotNormal)),'retrain_auc':float(roc_auc_score(b.label.eq('NotNormal'),b.probs_NotNormal)),'changed_predictions':int((a.pred!=b.pred).sum()),'max_abs_probability_delta':float(np.max(np.abs(a.probs_NotNormal-b.probs_NotNormal)))}
 atomic_json(OUT/'reproduction_comparison.json',rows)
 print('REPRODUCTION',json.dumps(rows),flush=True)
 print('HISTORICAL_CONTROL_RUNNER_FINISHED',flush=True)
if __name__=='__main__':
 try:main()
 except Exception:traceback.print_exc();sys.exit(10)
