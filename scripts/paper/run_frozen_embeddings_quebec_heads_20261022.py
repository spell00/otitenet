#!/usr/bin/env python3
"""Frozen historical binary/four-class embeddings + Quebec-only binary heads.
Never train or select using target test labels. No Quebec images train encoder.
Only binary Quebec ground truth is available (Normal vs NotNormal).
"""
from __future__ import annotations
import os,sys,json,hashlib,time,re
from pathlib import Path
from argparse import Namespace
import numpy as np,pandas as pd,torch
from PIL import Image
from sklearn.metrics import matthews_corrcoef,accuracy_score,roc_auc_score,confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT=Path('/home/simon/otitenet');sys.path.insert(0,str(ROOT/'src'))
from otitenet.models.cnn import Net
from otitenet.utils.encoding_utils import get_base_transform
EXP='frozen_embedding_target_heads_20261022'
OUT=ROOT/'paper_outputs'/EXP; OUT.mkdir(exist_ok=True)
device='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(2)
manifest=pd.read_csv(ROOT/'data/quebec_only_patient5fold_20261022/scenarios.csv')
target_ref=pd.read_csv(ROOT/'data/patient_inductive_v2/patient_inductive_v2_r1_cv1_train0p5_seed42/infos.csv')
target=target_ref[target_ref.dataset.eq('inference')].copy().sort_values('name').reset_index(drop=True)
assert len(target)==243 and set(target.label)=={'Normal','NotNormal'} and target.subject_id.nunique()==138
assert target.name.nunique()==243
names=target.name.to_numpy()
y=(target.label=='NotNormal').astype(int).to_numpy()
dirs={'historical_binary':ROOT/'logs/patient-v2-full-20260916',
      'historical_four_class':ROOT/'logs/four_classes_table1_20261017'}
tags={'historical_binary':'C02_arcface_fgsm_inverse_triplet',
      'historical_four_class':'Rank08_C02_arcface_fgsm'}
checkpoints={}
for family,root in dirs.items():
 matches={}
 for metafile in root.glob('*/run_metadata.json'):
  try:args=json.loads(metafile.read_text())['args']
  except Exception:continue
  tag=args.get('run_tag','')
  if tags[family] in tag and '_P0p0_' in tag:
   rep=int(re.search(r'_R([1-5])_CV',tag).group(1))
   assert rep not in matches,(family,rep)
   matches[rep]=(metafile.parent,args)
 assert set(matches)==set(range(1,6)),(family,list(matches))
 for rep,(p,a) in matches.items():
  original=pd.read_csv(Path(a['path'])/'infos.csv')
  assert not ((original.dataset=='inference') & (original.group=='train')).any(),(family,rep)
  assert a['model_name']=='resnet18' and a['embedding_version']=='penultimate_v2'
  assert (p/'model.pth').is_file()
  checkpoints[(family,rep)]=(p,a)
print('AUDIT 10 checkpoints: trained with 0 Quebec support, 5 per encoder; Quebec has exactly 2 validated labels.',flush=True)

# Build dataset once per preprocessing (matching each archived model).
images={}
for mode in sorted({a['normalize'] for p,a in checkpoints.values()}):
 trans=get_base_transform(mode)
 arr=[]
 for name in names:
  with Image.open(ROOT/'data/datasets/inference'/name) as im:
   im=im.convert('RGB').resize((64,64))
   inp=np.asarray(im,dtype=np.float32)/255.
   arr.append(trans(inp).squeeze().cpu())
 images[mode]=torch.stack(arr)
 print('INPUT',mode,images[mode].shape,flush=True)

def head_variants():
 for C in [0.01,0.1,1,10]:
  yield f'logreg_C{C:g}',lambda C=C:Pipeline([
   ('scaler',StandardScaler()),('classifier',LogisticRegression(C=C,max_iter=2000,class_weight='balanced',random_state=42))])
 for depth in [1,2,3]:
  for n in [50,150]:
   yield f'xgboost_depth{depth}_trees{n}',lambda depth=depth,n=n:XGBClassifier(n_estimators=n,max_depth=depth,
        learning_rate=0.05,subsample=1,colsample_bytree=1,reg_lambda=10,
        min_child_weight=3,objective='binary:logistic',eval_metric='logloss',random_state=42,
        tree_method='hist',n_jobs=2)
heads=list(head_variants())
rows=[]
predrows=[]
for family in dirs:
 for rep in range(1,6):
  folder,args=checkpoints[(family,rep)]
  state=torch.load(folder/'model.pth',map_location='cpu',weights_only=False)
  n_classes=state['linear.weight'].shape[0];nbatches=state['dann.weight'].shape[0];nsub=state['subcenters'].shape[1]
  assert n_classes==(2 if family=='historical_binary' else 4)
  net=Net('cpu',int(n_classes),int(nbatches),model_name='resnet18',is_stn=int(args['is_stn']),
          n_subcenters=int(nsub),embedding_version=args['embedding_version'])
  net.load_state_dict(state,strict=True)
  net.to(device).eval()
  features=[]
  with torch.inference_mode():
   for start in range(0,len(names),32):
    inp=images[args['normalize']][start:start+32].to(device)
    with torch.autocast(device_type='cuda',dtype=torch.bfloat16,
                        enabled=device=='cuda' and bool(int(args.get('amp',0)))):
     v,_=net(inp)
    features.append(v.float().cpu().numpy().reshape(len(inp),-1))
  X=np.concatenate(features)
  assert X.shape[0]==243 and np.isfinite(X).all()
  cksha=hashlib.sha256((folder/'model.pth').read_bytes()).hexdigest()
  np.savez_compressed(OUT/f'embeddings_{family}_repeat{rep}.npz',
                      embeddings=X, names=names, encoder_sha256=cksha)
  del net,state
  if device=='cuda':torch.cuda.empty_cache()
  row=manifest.loc[manifest.repeat.eq(rep)].iloc[0]
  assignments=pd.read_csv(Path(row.dataset_path)/'infos.csv')
  assignments=assignments.set_index('name').loc[names]
  assert assignments.dataset.eq('inference').all()
  assert assignments.groupby('subject_id').group.nunique().max()==1
  idx={role:np.flatnonzero(assignments.group.to_numpy()==role) for role in ('train','valid','test')}
  assert set(np.concatenate(list(idx.values())))==set(range(len(names)))
  assert all(len(np.unique(y[z]))==2 for z in idx.values())
  print('ENCODER',family,'repeat',rep,'dim',X.shape[1],
        'train/val/test',[len(idx[z]) for z in idx],'positives',[int(y[idx[z]].sum()) for z in idx],flush=True)
  for head_name,construct in heads:
   try:
    clf=construct()
    clf.fit(X[idx['train']],y[idx['train']])
    for split in ('valid','test'):
     ii=idx[split];pr=clf.predict_proba(X[ii])[:,1]
     yh=(pr>=.5).astype(int)
     tn,fp,fn,tp=confusion_matrix(y[ii],yh,labels=[0,1]).ravel()
     rows.append(dict(encoder=family,repeat=rep,head=head_name,split=split,n=len(ii),n_positive=int(y[ii].sum()),
        mcc=float(matthews_corrcoef(y[ii],yh)),accuracy=float(accuracy_score(y[ii],yh)),
        sensitivity=float(tp/(tp+fn)),specificity=float(tn/(tn+fp)),
        auc=float(roc_auc_score(y[ii],pr)),checkpoint_sha256=cksha))
     for j,v in enumerate(ii):
      predrows.append(dict(encoder=family,repeat=rep,head=head_name,split=split,
        image_name=names[v],subject_id=assignments.iloc[v].subject_id,
        true_notnormal=int(y[v]),p_notnormal=float(pr[j]),pred_notnormal=int(yh[j])))
   except Exception as e:
    print('HEAD_FAILURE',family,rep,head_name,repr(e),flush=True)
  pd.DataFrame(rows).to_csv(OUT/'all_candidate_metrics.csv',index=False)
  pd.DataFrame(predrows).to_csv(OUT/'patient_level_predictions_RESTRICTED.csv',index=False)
  print('PROGRESS',family,rep,len(rows),flush=True)

metrics=pd.DataFrame(rows)
aggreg=metrics.groupby(['encoder','head','split']).agg(
 n_repeats=('repeat','nunique'),mcc_mean=('mcc','mean'),mcc_sd=('mcc','std'),
 accuracy_mean=('accuracy','mean'),accuracy_sd=('accuracy','std'),
 sensitivity_mean=('sensitivity','mean'),specificity_mean=('specificity','mean'),
 auc_mean=('auc','mean')).reset_index()
aggreg.to_csv(OUT/'all_candidate_summary.csv',index=False)
valid=aggreg[(aggreg.split=='valid') & aggreg.n_repeats.eq(5)]
winners=valid.sort_values(['encoder','mcc_mean','head'],ascending=[True,False,True]).groupby('encoder').head(1)
print('HEADS_SELECTED_BY_5_REPEAT_MEAN_VALID_MCC',winners.to_string(index=False),flush=True)
selected=aggreg.merge(winners[['encoder','head']],on=['encoder','head'])
selected.to_csv(OUT/'validation_selected_heads_results.csv',index=False)
print('RESULTS',selected.to_string(index=False),flush=True)
(OUT/'COMPLETE.json').write_text(json.dumps({'complete':True,'timestamp':time.time(),'task':'binary_notnormal_vs_rest','four_class_target_label_status':'not available: Quebec only Normal and NotNormal','encoder_source':'historical only','selection':'mean of five validation MCCs, no test-driven head selection'},indent=2))
