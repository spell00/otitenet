#!/usr/bin/env python3
"""Selective predictions for validation-Brier-ranked OtiteNet models.
Never selects model or cutoff on TEST. Both split-specific metrics are calculated
after selection; abstentions are not counted as normal predictions.
"""
import csv,json,numpy as np,pandas as pd,math
from pathlib import Path
from sklearn.metrics import matthews_corrcoef,accuracy_score,brier_score_loss
ROOT=Path('/home/simon/otitenet')
OUT=ROOT/'paper_outputs/selective_top10_calibration_20261022'
ranks=pd.read_csv(OUT/'VALIDATION_BRIER_TOP10pct_then_MCC_selection.csv')
allsummary=pd.read_csv(OUT/'full_calibration_summary.csv')
allgroups={'4class_new':'four_classes_full_20261019','4class_table1':'four_classes_table1_20261017',
'binary_wax_new':'binary_wax_normal_exhaustive_20261020','binary_wax_table1':'binary_wax_normal_full_20261019'}
groups=[]
for short,task in allgroups.items():
 v=allsummary[(allsummary.task==task)&(allsummary.split=='valid')&(allsummary.policy=='all')&(allsummary.repeats==5)]
 n=max(1,int(np.ceil(len(v)*.10)))
 groups += [dict(group=short,config=z) for z in v.sort_values('brier_mean').head(n).configuration]
choices=pd.DataFrame(groups)
tasks={'4class_new':'four_classes_full_20261019','4class_table1':'four_classes_table1_20261017',
'binary_wax_new':'binary_wax_normal_exhaustive_20261020','binary_wax_table1':'binary_wax_normal_full_20261019'}
thresholds=np.round(np.arange(.5,.951,.05),2)
rows=[];fail=[]
for _,choice in choices.iterrows():
 task=tasks[choice.group];name=choice.config
 reps=[]
 for manifest in (ROOT/'logs/progresses'/task/'csv').glob('*repeat_progress.csv'):
  with manifest.open() as f:events=list(csv.DictReader(f))
  done=[e for e in events if e.get('event')=='trial_aggregate' and e.get('status')=='completed']
  if done and done[-1]['run_tag'].split('_',1)[1].rsplit('_S42',1)[0]==name:
   reps=[e for e in events if e.get('event')=='repeat_completed' and e.get('status')=='completed']
   break
 if len(reps)!=5:raise ValueError((task,name,len(reps)))
 for rr in reps:
  repeat=int(rr['repeat_index'])
  run=ROOT/rr['run_dir']
  for split in ['valid','test']:
   f=run/(split+'_predictions.csv')
   if not f.exists():f=run/'cnn_transfer'/(split+'_predictions.csv')
   d=pd.read_csv(f)
   y=d.label.astype(str).eq('NotNormal').astype(int).to_numpy()
   prob=d.probs_NotNormal.to_numpy(dtype=float)
   orig_pred=d.pred.astype(str).eq('NotNormal').astype(int).to_numpy()
   probs=d[[col for col in d if col.startswith('probs_')]].to_numpy(dtype=float)
   classes=list(d[[col for col in d if col.startswith('probs_')]].columns)
   policies={'reported_pred_conf':(np.max(probs,axis=1),orig_pred),
             'binary_conf':(np.maximum(prob,1-prob),(prob>=.5).astype(int))}
   for kind,(conf,hat) in policies.items():
    for t in thresholds:
     ids=np.flatnonzero(conf>=t-1e-9)
     n=len(ids);ny=int(y[ids].sum());nneg=n-ny
     # MCC of a one-class selected cohort is not interpretable.
     m=float(matthews_corrcoef(y[ids],hat[ids])) if ny>0 and nneg>0 else float('nan')
     a=float(accuracy_score(y[ids],hat[ids])) if n else float('nan')
     rows.append(dict(group=choice.group,config=name,split=split,repeat=repeat,
        confidence_definition=kind,threshold=t,coverage=n/len(y),n=n,notnormal=ny,
        mcc=m,accuracy=a,brier_full=float(brier_score_loss(y,prob)),
        brier_selected=float(brier_score_loss(y[ids],prob[ids])) if n else float('nan'),
        both_classes=bool(ny>0 and nneg>0)))
d=pd.DataFrame(rows)
d.to_csv(OUT/'Brier_ALL_TOPDECILE_confidence_sweep_5repeats.csv',index=False)
g=d.groupby(['group','config','confidence_definition','threshold','split'],dropna=False).agg(
 mean_mcc=('mcc','mean'),sd_mcc=('mcc','std'),mcc_defined_repeats=('mcc','count'),
 accuracy=('accuracy','mean'),coverage=('coverage','mean'),coverage_sd=('coverage','std'),
 min_coverage=('coverage','min'),brier_selected=('brier_selected','mean'),
 n=('n','mean'),notnormal=('notnormal','mean'),folds_both=('both_classes','sum')).reset_index()
g.to_csv(OUT/'Brier_ALL_TOPDECILE_confidence_sweep_summary.csv',index=False)
selection=[]
for (grp,conf,kind),subset in g.groupby(['group','config','confidence_definition']):
 valid=subset[subset.split=='valid']
 test=subset[subset.split=='test']
 # Require enough coverage AND both classes in every VALID fold.
 eligible=valid[(valid.coverage>=.5)&(valid.min_coverage>=.3)&(valid.folds_both==5)]
 if len(eligible)==0:continue
 chosen=eligible.sort_values(['mean_mcc','coverage','threshold'],ascending=[False,False,True]).iloc[0]
 z=test[np.isclose(test.threshold,chosen.threshold)].iloc[0]
 basev=valid[np.isclose(valid.threshold,.5)].iloc[0]
 baset=test[np.isclose(test.threshold,.5)].iloc[0]
 selection.append(dict(group=grp,config=conf,confidence_definition=kind,
   chosen_threshold=float(chosen.threshold),val_mcc_base=float(basev.mean_mcc),
   val_mcc_selected=float(chosen.mean_mcc),test_mcc_base=float(baset.mean_mcc),
   test_mcc_selected=float(z.mean_mcc),test_mcc_sd=float(z.sd_mcc),
   test_mcc_defined_folds=int(z.mcc_defined_repeats),
   test_acc_base=float(baset.accuracy),test_acc_selected=float(z.accuracy),
   val_coverage=float(chosen.coverage),test_coverage=float(z.coverage),
   test_min_coverage=float(z.min_coverage),test_n_mean=float(z.n),
   test_n_notnormal=float(z.notnormal),test_brier_on_selected=float(z.brier_selected),
   val_brier_on_selected=float(chosen.brier_selected)))
selected=pd.DataFrame(selection)
selected.to_csv(OUT/'VALIDATION_SELECTED_confidence_abstention_ALL_Brier_decile.csv',index=False)
print('=== VALIDATION-SELECTED cutoffs among all Brier-top-decile models ===')
print(selected.round(4).to_string(index=False))
print('=== Top config per group after joint VALIDATION selection (model and threshold) ===')
print(selected[selected.confidence_definition=='binary_conf'].sort_values(['group','val_mcc_selected'],ascending=[True,False]).groupby('group').head(1).round(4).to_string(index=False))
print('\n=== FIXED CUTOFFS on TEST for all Brier decile models ===')
for grp,config in choices[['group','config']].itertuples(index=False):
 print('MODEL',grp,config)
 for kind in ['binary_conf','reported_pred_conf']:
  z=g[(g.group==grp)&(g.config==config)&(g.confidence_definition==kind)&(g.split=='test')]
  print(kind,z[z.threshold.isin([.5,.6,.7,.8,.85,.9,.95])][['threshold','mean_mcc','sd_mcc','accuracy','coverage','mcc_defined_repeats','brier_selected']].round(4).to_string(index=False))
