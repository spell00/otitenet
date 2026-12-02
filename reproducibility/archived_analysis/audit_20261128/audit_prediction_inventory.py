from pathlib import Path
import pandas as pd,numpy as np,json,hashlib,re
from sklearn.metrics import matthews_corrcoef as m,roc_auc_score
from collections import Counter
from PIL import Image
root=Path.cwd();d=root/'dinov2_cv10';out=root/'paper_outputs/audit_20261128'
def identity(x):return Counter(zip(x.name.astype(str),x.label.astype(str)))
def keys(x):return set(zip(x.name.astype(str),x.label.astype(str),x.group.astype(str)))
refs={}
for s in ['0p0','0p8']:
 for i in range(1,11):
  f=root/f'data/otitenet_v2_hpo_cv10_stratified_20261103/binary/support_{s}/fold{i:02}/infos.csv'
  x=pd.read_csv(f,keep_default_na=False)
  y=pd.read_csv(d/s/f'fold{i:02}.csv',keep_default_na=False)
  assert keys(x)==keys(y)
  assert x.name.is_unique
  q=x[x.dataset=='inference'];assert q.subject_id.ne('').all()
  assert q.groupby('subject_id').group.nunique().max()==1
  refs[s,i]=x
  if s=='0p8':
   assert keys(x[x.group.isin(['valid','test'])])==keys(refs['0p0',i][refs['0p0',i].group.isin(['valid','test'])])
print('20 canonical manifests verified',flush=True)
# Hash resized pixels, not only filenames, for exact image-level duplicates.
cache={}
for (s,i),x in refs.items():
 f=root/f'data/otitenet_v2_hpo_cv10_stratified_20261103/binary/support_{s}/fold{i:02}'
 for n in x.name:
  p=(f/n).resolve()
  if p not in cache:
   with Image.open(p) as im: cache[p]=hashlib.sha256(np.asarray(im.convert('RGB').resize((224,224))).tobytes()).hexdigest()
 x['pixel_sha']=[cache[(f/n).resolve()] for n in x.name]
 overlaps={g:len(set(x.loc[x.group=='train','pixel_sha'])&set(x.loc[x.group==g,'pixel_sha'])) for g in ['valid','test']}
 if any(overlaps.values()):print('PIXEL_DUPLICATE',s,i,overlaps,flush=True)
print('Pixel hash audit complete; unique source paths',len(cache),flush=True)
report=[]
# Complete transformer prediction sets, including exploratory variants; score archived files only, do not infer missing configurations.
dirs=sorted(set(p.parent for p in d.glob('convergence/**/*_fold01.csv'))|set(p.parent for p in d.glob('sota2026/results/**/*_fold01.csv')))
for folder in dirs:
 for pre in ('0p0','0p8','local0','local80'):
  s='0p0' if pre in ('0p0','local0') else '0p8'
  files=[folder/f'{pre}_fold{i:02}.csv' for i in range(1,11)]
  if not all(f.exists() for f in files):continue
  try:
   frames=[];ckpts=0
   for i,f in enumerate(files,1):
    x=pd.read_csv(f,keep_default_na=False);r=refs[s,i]; r=r[r.group.isin(['valid','test'])]
    assert len(x)==len(r) and x.name.is_unique and keys(x)==keys(r)
    assert np.isfinite(x.score).all() and x.score.between(0,1).all()
    assert set(x.fold)=={i}
    ckpts+=int(f.with_suffix('.pt').is_file())
    frames.append(x)
   x=pd.concat(frames)
   z={'path':str(folder.relative_to(d)),'support':s,'checkpoints_present':ckpts,'status':'pass'}
   for g in ['valid','test']:
    a=x[x.group==g];assert len(a)==243 and a.name.is_unique
    z[g+'_mcc']=float(m(a.label.eq('NotNormal'),a.score>=.5));z[g+'_auc']=float(roc_auc_score(a.label.eq('NotNormal'),a.score));z[g+'_ties']=int(a.score.eq(.5).sum())
   report.append(z)
  except Exception as e: report.append({'path':str(folder.relative_to(d)),'support':s,'status':'fail','error':repr(e)})
# ResNet paper baseline and factorial source rows
p=root/'paper_outputs';b=p/'otitenet_arcface224_factorial_20261126'
for folder in [b/'AF',b/'AF_IT',b/'AF_FGSM',p/'otitenet_fixed2pct08_resolution_ablation_20261111/direct224',p/'otitenet_resnet18_ce224_baseline_20261127']:
 for s in ['0p0','0p8']:
  z={'path':str(folder.relative_to(p)),'support':s,'status':'pass'}
  try:
   ckpts=set()
   for g in ['valid','test']:
    a=pd.read_csv(folder/'binary'/s/f'pooled_{g}_predictions.csv');assert len(a)==243 and a.name.is_unique
    for i,x in a.groupby('fold'):
     r=refs[s,i];assert identity(x)==identity(r[r.group==g])
     assert len(x.source_prediction_csv.unique())==1
     f=Path(x.source_prediction_csv.iloc[0]);v=pd.read_csv(f).rename(columns={'true_label':'label','pred_label':'pred'})
     assert x.set_index('name').pred.to_dict()==v.set_index('name').pred.to_dict()
     assert np.allclose(x.set_index('name').probs_NotNormal.sort_index(),v.set_index('name').probs_NotNormal.sort_index(),rtol=0,atol=1e-12)
     ckpt=f.parent/'model.pth' if (f.parent/'model.pth').exists() else f.parent/'best_model.pth'
     if ckpt.exists():ckpts.add(str(ckpt))
    z[g+'_mcc']=float(m(a.label,a.pred));z[g+'_auc']=float(roc_auc_score(a.label.eq('NotNormal'),a.probs_NotNormal));z[g+'_ties']=int(a.probs_NotNormal.eq(.5).sum())
   z['checkpoints_present']=len(ckpts)
  except Exception as e:z.update(status='fail',error=repr(e))
  report.append(z)
(out/'prediction_inventory.json').write_text(json.dumps(report,indent=2))
pd.DataFrame(report).to_csv(out/'prediction_inventory.csv',index=False)
print('CONFIGURATIONS',len(report),'pass',sum(z['status']=='pass' for z in report),'fail',sum(z['status']=='fail' for z in report))
for z in report:
 if z['status']=='fail':print('FAIL',z)
print('missing checkpoint counts',Counter(z.get('checkpoints_present') for z in report if z['status']=='pass'))
print('ties in passing transformer sets',sum(z.get('valid_ties',0)+z.get('test_ties',0) for z in report if z['status']=='pass' and 'path' in z and z['path'].startswith(('convergence','sota2026'))))
