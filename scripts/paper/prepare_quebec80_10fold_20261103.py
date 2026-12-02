#!/usr/bin/env python3
"""10-fold patient grouped 80/10/10 QC splits for binary and four-class experiments.
Each patient contributes once to test and once to validation across 10 rotations.
The four-class Quebec-only target has no Wax or Tube evidence; this limitation
is recorded rather than inventing cases. Use historical data in 4-class training.
"""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT=Path('/home/simon/otitenet')
CLIN=ROOT/'data/perforation_v4_20261101'
QC=CLIN/'quebec_targets_binary_benignwax_tube_20261102.csv'
OLD=ROOT/'data/patient_inductive_v3_rotating5fold_binary/scenarios.csv'
CROP=ROOT/'data/quebec_circle_square_20261102/images_512'
OUT=ROOT/'data/otitenet_quebec80_10fold_20261103'
REPORT=ROOT/'paper_outputs/otitenet_quebec80_10fold_20261103'
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def build():
 assert not OUT.exists() and not REPORT.exists(),'Refusing overwrite'
 q=pd.read_csv(QC,dtype=str,keep_default_na=False).set_index('image',verify_integrity=True)
 assert len(q)==243 and q.target_binary.value_counts().to_dict()=={'Normal':214,'NotNormal':29}
 assert q.perforation_confirmed.eq('1').sum()==9
 m=pd.read_csv(OLD)
 src=pd.read_csv(Path(m.iloc[0].dataset_path)/'infos.csv',dtype=str,keep_default_na=False)
 src=src[src.dataset=='inference'].copy().reset_index(drop=True)
 assert len(src)==243 and src.name.is_unique and src.subject_id.ne('').all()
 assert src.subject_id.nunique()>100
 assert set(src.name)==set(q.index)
 src['label']=src.name.map(q.target_binary)
 y=(src.label=='NotNormal').astype(int).values
 ids=src.subject_id.to_numpy()
 best=None
 for seed in range(42,650):
  splitter=StratifiedGroupKFold(n_splits=10,shuffle=True,random_state=seed)
  folds=[test for _,test in splitter.split(np.zeros(len(src)),y,groups=ids)]
  sizes=np.array([len(f) for f in folds])
  positives=np.array([int(y[f].sum()) for f in folds])
  num_zero=int((positives==0).sum())
  cost=1000*num_zero+4*float(np.abs(positives-2.9).sum())+float(np.abs(sizes-24.3).sum())
  cand=(cost,seed,folds,sizes.tolist(),positives.tolist())
  if best is None or (cost,seed)<(best[0],best[1]):best=cand
  if num_zero==0 and cost<75:break
 score,seed,folds,sizes,positive=best
 print('CHOSEN_SEED',seed,'SCORE',score,'SIZES',sizes,'POSITIVES',positive,flush=True)
 assert sum(sizes)==243 and sum(positive)==29
 # No patient can be in more than one of the 10 individual folds.
 group_folds={}
 for fold,indices in enumerate(folds):
  for i in indices:
   person=ids[i]
   assert person not in group_folds or group_folds[person]==fold,person
   group_folds[person]=fold
 assert len(group_folds)==src.subject_id.nunique()
 OUT.mkdir();REPORT.mkdir()
 all_rows=[]; summaries=[]
 for part in ('binary','four_classes'):
  root=OUT/part;root.mkdir()
  for k in range(10):
   # 80 train, 10 valid (k+1), 10 test (k).
   test=k;valid=(k+1)%10
   train=[z for z in range(10) if z not in {test,valid}]
   dataset=root/f'fold{k+1:02d}'
   dataset.mkdir()
   mapfold={i:f for f,group in enumerate(folds) for i in group}
   tmp=src.copy()
   tmp['group']=[('test' if mapfold[i]==test else 'valid' if mapfold[i]==valid else 'train') for i in range(len(tmp))]
   if part=='four_classes':
    # True Quebec 4class labels are Normal/NotNormal only (no verified Wax/Tube).
    tmp['label']=tmp['label'].astype(str)
   assert tmp.groupby('subject_id').group.nunique().max()==1
   for _,x in tmp.iterrows():
    img=CROP/x['name']
    assert img.is_file(),img
    (dataset/x['name']).symlink_to(img.resolve())
   tmp.to_csv(dataset/'infos.csv',index=False)
   row={'task':part,'fold':k+1,'dataset_path':str(dataset),'training_source':'quebec_only',
        'seed':seed,'train_n':int((tmp.group=='train').sum()),
        'valid_n':int((tmp.group=='valid').sum()),
        'test_n':int((tmp.group=='test').sum()),
        'train_positive':int(((tmp.group=='train')&(tmp.label=='NotNormal')).sum()),
        'valid_positive':int(((tmp.group=='valid')&(tmp.label=='NotNormal')).sum()),
        'test_positive':int(((tmp.group=='test')&(tmp.label=='NotNormal')).sum()),
        'target_types_present':';'.join(sorted(set(tmp.label)))}
   all_rows.append(row);summaries.append(row)
   assert row['train_positive']>0
   print('FOLD',part,k+1,row['train_n'],row['valid_n'],row['test_n'],row['valid_positive'],row['test_positive'],flush=True)
  pd.DataFrame([r for r in all_rows if r['task']==part]).to_csv(root/'scenarios.csv',index=False)
 pd.DataFrame(all_rows).to_csv(OUT/'scenarios.csv',index=False)
 out={
  'state':'prepared','name':'otitenet_quebec80_10fold_20261103',
  'n_images':243,'n_patients':src.subject_id.nunique(),
  'n_group_folds':10,'group_seed':seed,
  'fractions':'patient grouped, approx 80/10/10 by images (not exact)',
  'cross_test':'each patient in test once, validation once, training eight times',
  'positive_per_test_fold':positive,'images_per_test_fold':sizes,
  'quebec_four_classes_present':['Normal','NotNormal'],
  'quebec_four_classes_missing':['Wax','Tube'],
  'binary_target_sha256':sha(QC),
  'crop_metadata_sha256':sha(CROP.parent/'summary.json'),
  'prior_split_source':str(OLD),
  'all_scenarios_sha256':sha(OUT/'scenarios.csv'),
  'clinical_review_pending':True,
 }
 (REPORT/'status.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
 print('DONE',json.dumps(out),flush=True)
if __name__=='__main__':build()
