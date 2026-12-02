from pathlib import Path
import hashlib,sys
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
R=Path('/home/simon/otitenet')
sys.path[:0]=[str(R),str(R/'src')]
from otitenet.data.labels import normalize_label
src=R/'data/patient_inductive_v2/patient_inductive_v2_r1_cv1_train0p5_seed42'
base=pd.read_csv(src/'infos.csv')
inf=base[base.dataset.eq('inference')].copy()
folds={}
for fold,role in [(1,'valid'),(2,'test')]:
 for p in inf.loc[inf.group.eq(role),'subject_id'].unique():folds[p]=fold
remaining=inf[~inf.subject_id.isin(folds)]
sgkf=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42)
for fold,(_,idx) in enumerate(sgkf.split(remaining,remaining.label,remaining.subject_id),start=3):
 for p in remaining.iloc[idx].subject_id.unique():folds[p]=fold
assert len(folds)==inf.subject_id.nunique()
print('Existing R1 valid/test preserved; fold composition:')
print(inf.assign(fold=inf.subject_id.map(folds)).groupby(['fold','label']).size())
for task in ['patient_inductive_v3_rotating5fold_binary','patient_inductive_v3_rotating5fold_4classes']:
 dest=R/'data'/task
 if dest.exists():raise RuntimeError('Existing directory: '+str(dest))
 dest.mkdir()
 rows=[]
 for repeat in range(1,6):
  vf=repeat;tf=repeat%5+1
  pool=inf[~inf.subject_id.map(folds).isin([vf,tf])]
  patients=sorted(pool.subject_id.unique(),key=lambda p:(not(pool.loc[pool.subject_id.eq(p),'label']=='NotNormal').any(),hashlib.sha256(f'{repeat}:{p}'.encode()).hexdigest()))
  for label in ['0p0','0p02','0p05','0p1','0p25','0p5']:
   target=round(len(inf)*float(label.replace('p','.')))
   selected=set();n=0
   for patient in patients:
    size=int(pool.subject_id.eq(patient).sum())
    if abs(n-target)<=abs(n+size-target):break
    selected.add(patient);n+=size
   d=base.copy();isinf=d.dataset.eq('inference')
   d.loc[isinf,'group']='unused'
   d.loc[isinf & d.subject_id.isin(selected),'group']='train'
   d.loc[isinf & d.subject_id.map(folds).eq(vf),'group']='valid'
   d.loc[isinf & d.subject_id.map(folds).eq(tf),'group']='test'
   if task.endswith('4classes'):d['label']=d.raw_label.map(lambda v:normalize_label(v,scheme='four_class'))
   active=d[isinf & d.group.isin(['train','valid','test'])]
   assert not active.groupby('subject_id').group.nunique().gt(1).any()
   folder=dest/f'{task}_r{repeat}_train{label}_seed42';folder.mkdir()
   d.to_csv(folder/'infos.csv',index=False)
   for name in d.name:(folder/name).symlink_to((src/name).resolve())
   counts=d[isinf].group.value_counts()
   rows.append(dict(evaluation_protocol=task,repeat=repeat,repeat_seed=42,fold_in_repeat=repeat,cv_run=repeat,valid_fold=vf,test_fold=tf,scenario_fraction=float(label.replace('p','.')),scenario_label=label,seed=42,group_column='subject_id',dataset_path=str(folder),total_inference=len(inf),target_inference_train=target,inference_train=int(counts.get('train',0)),inference_valid=int(counts.get('valid',0)),inference_test=int(counts.get('test',0)),inference_unused=int(counts.get('unused',0)),historical_train=int((~isinf).sum())))
 pd.DataFrame(rows).to_csv(dest/'scenarios.csv',index=False)
 pd.DataFrame([dict(subject_id=p,fold=f) for p,f in folds.items()]).to_csv(dest/'patient_folds.csv',index=False)
 print('CREATED',dest,'scenarios',len(rows))
