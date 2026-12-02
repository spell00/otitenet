#!/usr/bin/env python3
"""Zero-support binary source-head control on the exact new five Quebec patient splits."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import matthews_corrcoef,accuracy_score,roc_auc_score
ROOT=Path('/home/simon/otitenet')
EXP=ROOT/'paper_outputs/frozen_embedding_target_heads_20261022'
MAN=pd.read_csv(ROOT/'data/quebec_only_patient5fold_20261022/scenarios.csv')
old=ROOT/'logs/patient-v2-full-20260916'
pmap={}
for f in old.glob('*/run_metadata.json'):
 try:a=json.loads(f.read_text())['args'];s=a.get('run_tag','')
 except Exception:continue
 import re
 m=re.search(r'C02_arcface_fgsm_inverse_triplet_R([1-5])_CV1_P0p0_',s)
 if m:pmap[int(m.group(1))]=f.parent
assert len(pmap)==5
out=[]
for rep in range(1,6):
 p=pmap[rep]
 z=np.load(p/'train_encodings.npz',allow_pickle=True)
 feats=np.asarray(z['embeddings'],dtype=np.float32)
 cats=np.asarray(z['cats'],dtype=int)
 labs=np.asarray(z['labels']).astype(str)
 ids={int(c):set(labs[cats==c]) for c in np.unique(cats)}
 assert all(len(v)==1 for v in ids.values())
 names=[]
 stored=np.load(EXP/f'embeddings_historical_binary_repeat{rep}.npz',allow_pickle=True)
 X=stored['embeddings']; names=stored['names'].astype(str)
 roles=pd.read_csv(Path(MAN.loc[MAN.repeat.eq(rep),'dataset_path'].iloc[0])/'infos.csv').set_index('name').loc[names]
 assert roles.dataset.eq('inference').all()
 labels=np.array([next(iter(ids[int(i)])) for i in cats])
 assert set(labels)=={'Normal','NotNormal'}
 clf=KNeighborsClassifier(n_neighbors=5).fit(feats,labels)
 for split in ('valid','test'):
  ix=np.where(roles.group.to_numpy()==split)[0]
  yy=(roles.iloc[ix].label.to_numpy()=='NotNormal').astype(int)
  pnn=clf.predict_proba(X[ix])[:,list(clf.classes_).index('NotNormal')]
  yh=(pnn>=.5).astype(int)
  out.append(dict(repeat=rep,split=split,n=len(ix),mcc=matthews_corrcoef(yy,yh),accuracy=accuracy_score(yy,yh),auc=roc_auc_score(yy,pnn)))
res=pd.DataFrame(out);res.to_csv(EXP/'historical_knn_zero_shot_same_quebec_splits.csv',index=False)
print(res.groupby('split').agg({'mcc':['mean','std'],'accuracy':['mean','std'],'auc':['mean','std']}).to_string())
print('PER-REPEAT',res.to_string(index=False))
