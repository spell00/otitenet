#!/usr/bin/env python3
"""High-confidence 10%-coverage, fixed >=0.90 threshold and calibration
for complete five-repeat OtiteNet grid entries. Scores and ranking use VALID only.
WARNING: rank-top-10 within each split is an exploratory selective-risk summary;
test ranks depend on test confidence distribution, not test labels.
"""
from pathlib import Path
import pandas as pd,numpy as np,csv,json,math
from sklearn.metrics import matthews_corrcoef,accuracy_score,roc_auc_score,brier_score_loss
ROOT=Path('/home/simon/otitenet')
OUT=ROOT/'paper_outputs/selective_top10_calibration_20261022';OUT.mkdir(exist_ok=True)
TASKS=['four_classes_full_20261019','binary_wax_normal_exhaustive_20261020','four_classes_table1_20261017','binary_wax_normal_full_20261019']

def pred_path(directory,split):
 a=directory/(split+'_predictions.csv')
 if a.exists():return a
 b=directory/'cnn_transfer'/(split+'_predictions.csv')
 if b.exists():return b
 raise FileNotFoundError(str(directory)+' split '+split)

def metric(y,hat):
 y=np.asarray(y).astype(int);hat=np.asarray(hat).astype(int)
 return float(matthews_corrcoef(y,hat)),float(accuracy_score(y,hat))

def ece(y,prob,bins=10):
 # binary-class probability calibration: fixed [0,1] bins
 y=np.asarray(y);prob=np.asarray(prob)
 edges=np.linspace(0,1,bins+1)
 value=0.
 for k in range(bins):
  take=(prob>=edges[k])&(prob<(edges[k+1]) if k<bins-1 else prob<=1)
  if take.sum():value+=take.mean()*abs(y[take].mean()-prob[take].mean())
 return float(value)

allrows=[];details=[]
for task in TASKS:
 files=sorted((ROOT/'logs/progresses'/task/'csv').glob('*repeat_progress.csv'))
 for file in files:
  progress=list(csv.DictReader(file.open()))
  complete=[r for r in progress if r.get('event')=='trial_aggregate' and r.get('status')=='completed']
  reps=[r for r in progress if r.get('event')=='repeat_completed' and r.get('status')=='completed']
  if not complete or len(reps)!=5:continue
  configuration=complete[-1]['run_tag'].split('_',1)[1].rsplit('_S42',1)[0]
  try:
   for rep in reps:
    run=ROOT/rep['run_dir']
    for split in ['valid','test']:
     d=pd.read_csv(pred_path(run,split))
     assert 'probs_NotNormal' in d and 'label' in d and 'name' in d
     assert d.name.is_unique
     y=(d.label.astype(str)=='NotNormal').astype(int).to_numpy()
     if set(d.label.astype(str).unique())-{'Normal','NotNormal'}:
      raise ValueError('Unexpected target label')
     if 'pred' in d:
      hat=(d.pred.astype(str)=='NotNormal').astype(int).to_numpy()
     else:hat=(d.probs_NotNormal>=.5).astype(int).to_numpy()
     pnn=d.probs_NotNormal.to_numpy(dtype=float)
     pcols=[c for c in d if c.startswith('probs_')]
     pfull=d[pcols].to_numpy(dtype=float)
     assert np.isfinite(pfull).all() and np.all((pfull>=-1e-3)&(pfull<=1+1e-3))
     # proper predicted-category confidence on output; fixed policy
     confidence=pfull.max(axis=1)
     n=len(y)
     sort=np.lexsort((d.name.astype(str).to_numpy(),-confidence))
     k=int(np.ceil(n*0.1)); chosen=sort[:k]
     direct=np.flatnonzero(confidence>=.9-1e-9)
     bm,ba=metric(y,hat)
     for policy,ii in [('all',np.arange(n)),('top10_ranked',chosen),('confidence_ge_090',direct)]:
      if len(ii):
       m,a=metric(y[ii],hat[ii])
       positives=int(y[ii].sum())
       nc=int(np.unique(y[ii]).size)
      else:m=a=float('nan');positives=nc=0
      allrows.append(dict(task=task,configuration=configuration,repeat=int(rep['repeat_index']),split=split,
        policy=policy,n_total=n,n_selected=len(ii),coverage=len(ii)/n,
        n_true_notnormal=positives,n_classes_in_selection=nc,
        mcc=m,accuracy=a,raw_mcc=bm,raw_accuracy=ba,
        brier=float(brier_score_loss(y,pnn)),ece10=float(ece(y,pnn)),
        class_notnormal_count=int(y.sum()),
        threshold_min=float(confidence[ii].min()) if len(ii) else np.nan,
        threshold_max=float(confidence[ii].max()) if len(ii) else np.nan))
      if policy!='all':
       for j in ii:
        details.append(dict(task=task,configuration=configuration,repeat=int(rep['repeat_index']),
        split=split,policy=policy,image=d.name.iloc[j],true_notnormal=int(y[j]),
        pred_notnormal=int(hat[j]),confidence=float(confidence[j]),p_notnormal=float(pnn[j])))
  except Exception as e:
   print('SKIP',task,configuration,repr(e),flush=True)
   # discard incomplete experiment (must 5 repeats and both splits)
   allrows=[a for a in allrows if not (a['task']==task and a['configuration']==configuration)]
   details=[a for a in details if not (a['task']==task and a['configuration']==configuration)]
   continue

raw=pd.DataFrame(allrows);raw.to_csv(OUT/'all_five_repeat_calibration_policies.csv',index=False)
pd.DataFrame(details).to_csv(OUT/'selected_image_predictions_RESTRICTED.csv',index=False)
s=raw.groupby(['task','configuration','split','policy']).agg(
 repeats=('repeat','nunique'),mcc_mean=('mcc','mean'),mcc_sd=('mcc','std'),
 accuracy_mean=('accuracy','mean'),accuracy_sd=('accuracy','std'),
 coverage_mean=('coverage','mean'),coverage_sd=('coverage','std'),
 accepted_notnormal_mean=('n_true_notnormal','mean'),
 folds_with_both_classes=('n_classes_in_selection',lambda x:int((x==2).sum())),
 brier_mean=('brier','mean'),ece_mean=('ece10','mean')).reset_index()
s.to_csv(OUT/'full_calibration_summary.csv',index=False)
for task in TASKS:
 for policy in ['all','top10_ranked','confidence_ge_090']:
  tmp=s[(s.task==task)&(s.policy==policy)&(s.split=='valid')&(s.repeats==5)].copy()
  tmp=tmp.sort_values(['mcc_mean','configuration'],ascending=[False,True])
  tt=s[(s.task==task)&(s.policy==policy)&(s.split=='test')].set_index('configuration')
  print('TASK',task,'POLICY',policy,'CANDIDATES',len(tmp),flush=True)
  top=tmp.head(12)
  for _,v in top.iterrows():
   t=tt.loc[v.configuration]
   print('RANK',v.configuration,
      'VAL_MCC',round(v.mcc_mean,4),'VALID_ACC',round(v.accuracy_mean,4),
      'VAL_COVERAGE',round(v.coverage_mean,4),'VAL_BOTH_FOLDS',v.folds_with_both_classes,
      'TEST_MCC',round(t.mcc_mean,4),'TEST_ACC',round(t.accuracy_mean,4),
      'TEST_COVERAGE',round(t.coverage_mean,4),
      'TEST_BOTH_FOLDS',t.folds_with_both_classes,'ECE',round(v.ece_mean,4),flush=True)
 # baseline selection from validation all coverage vs valid top10
for task in TASKS:
 tt=s[(s.task==task)&(s.split=='valid')&(s.policy=='top10_ranked')]
 print('TOP10 MCC ZERO',task,(tt.mcc_mean==0).sum(),'total',len(tt),'both5',sum(tt.folds_with_both_classes==5),flush=True)
