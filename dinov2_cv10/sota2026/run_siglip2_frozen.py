"""Image-only SigLIP2 frozen-feature linear-probe baseline on existing Québec patient-grouped 10 folds."""
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef, roc_auc_score
import torch
from transformers import AutoModel, AutoImageProcessor

root=Path(__file__).resolve().parents[1]
out=root/'sota2026/results/siglip2_base_frozen'
out.mkdir(parents=True,exist_ok=True)
name='google/siglip2-base-patch16-224'
print('Loading',name,flush=True)
processor=AutoImageProcessor.from_pretrained(name)
model=AutoModel.from_pretrained(name,dtype=torch.float16).vision_model.cuda().eval().requires_grad_(False)
idx=pd.read_csv(root/'image_index.csv').query("variant=='direct224'").reset_index(drop=True)
assert idx.name.is_unique
names=idx.name.tolist()
cache=out/'features.npz'
if cache.exists():
    x=np.load(cache)['x']
    print('Loaded features',x.shape,flush=True)
else:
    batches=[]
    for k in range(0,len(idx),32):
        ims=[]
        for p in idx.cache_path.iloc[k:k+32]:
            with Image.open(root/'images'/Path(p).name) as im:
                ims.append(im.convert('RGB').copy())
        pixels=processor(images=ims,return_tensors='pt')['pixel_values'].cuda().half()
        with torch.no_grad():
            z=model(pixel_values=pixels)
            features=z.pooler_output
        batches.append(features.float().cpu().numpy())
        if k%320==0: print('Extracted',min(k+32,len(idx)), '/',len(idx),flush=True)
    x=np.concatenate(batches)
    np.savez_compressed(cache,x=x)
    print('Saved image features',x.shape,flush=True)
del model
index=pd.Index(names)
results=[]
for fold in range(1,11):
    df=pd.read_csv(root/f'0p8/fold{fold:02}.csv')
    assert df.name.is_unique
    ids=index.get_indexer(df.name)
    assert (ids>=0).all(), 'Missing indexed image'
    y=df.label.eq('NotNormal').astype(int).to_numpy()
    features=x[ids]
    group=df.group.to_numpy()
    local=df.dataset.eq('inference')
    assert (local & (df.group=='test')).sum()>0
    assert df.loc[local].dropna(subset=['subject_id']).groupby('subject_id').group.nunique().max()==1
    train=group=='train'; valid=group=='valid'; test=group=='test'
    assert y[valid].sum()>0 and y[test].sum()>0
    scaler=StandardScaler().fit(features[train])
    zz=scaler.transform(features)
    best=None
    for weighted in [False,True]:
        for c in [0.001,0.01,0.1,1.,10.,100.]:
            clf=LogisticRegression(C=c,class_weight='balanced' if weighted else None, max_iter=2000)
            clf.fit(zz[train],y[train])
            vp=clf.predict_proba(zz[valid])[:,1]
            auc=roc_auc_score(y[valid],vp)
            candidate=(auc,-float(weighted),-abs(np.log10(c)))
            if best is None or candidate>best[0]:
                best=(candidate,clf,c,weighted)
    _,clf,c,weighted=best
    result=df.loc[valid|test].copy()
    result['score']=clf.predict_proba(zz[valid|test])[:,1]
    result['fold']=fold
    result['backbone']='siglip2-base-patch16-224-frozen'
    result['C']=c
    result['class_weight_balanced']=weighted
    result.to_csv(out/f'0p8_fold{fold:02}.csv',index=False)
    results.append(result)
    print('fold',fold,'valid AUC',round(best[0][0],4),'C',c,'balanced',weighted,flush=True)
pooled=pd.concat(results)
metrics={}
for g in ['valid','test']:
    rows=pooled.query('group==@g')
    assert len(rows)==243 and rows.name.nunique()==243,(g,len(rows),rows.name.nunique())
    yy=rows.label.eq('NotNormal').astype(int)
    pp=rows.score
    metrics[g]={'n':len(rows),'auc':roc_auc_score(yy,pp),'mcc_at_0p5':matthews_corrcoef(yy,pp>=.5),'n_positive':int(yy.sum())}
print('POOLED',json.dumps(metrics,indent=2),flush=True)
(out/'summary.json').write_text(json.dumps({'model':name,'protocol':'frozen vision backbone, fold-wise linear probe selected by valid AUC','metrics':metrics},indent=2))
