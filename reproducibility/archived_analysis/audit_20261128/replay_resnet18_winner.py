import os,json,hashlib
from pathlib import Path
from collections import Counter
from PIL import Image
import pandas as pd,numpy as np,torch
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import matthews_corrcoef as m,roc_auc_score
from otitenet.models.cnn import Net
from otitenet.utils.encoding_utils import get_base_transform
torch.set_num_threads(2);torch.set_num_interop_threads(1)
root=Path.cwd()
base=root/'paper_outputs/otitenet_fixed2pct08_resolution_ablation_20261111/direct224/binary'
out=root/'paper_outputs/audit_20261128'
cache={}
def getimg(path,name):
 f=(Path(path)/name).resolve()
 if f not in cache:
  im=Image.open(f).convert('RGB').resize((224,224))
  cache[f]=np.array(im,dtype=np.uint8)
 return cache[f]
results=[]
for s in ['0p0','0p8']:
 pooled=pd.read_csv(base/s/'pooled_valid_predictions.csv')
 for i,row in pooled.groupby('fold'):
  d=Path(row.source_prediction_csv.iloc[0]).parent
  meta=json.loads((d/'run_metadata.json').read_text());a=meta['args']
  ct=json.loads((d/'evaluation_contract.json').read_text())
  assert hashlib.sha256((Path(a['path'])/'infos.csv').read_bytes()).hexdigest()==ct['infos_sha256']
  state=torch.load(d/'model.pth',map_location='cpu',weights_only=True)
  model=Net('cuda:0',int(state['linear.weight'].shape[0]),int(state['dann.weight'].shape[0]),model_name=a['model_name'],is_stn=a['is_stn'],n_subcenters=int(state['subcenters'].shape[1]),embedding_version=a['embedding_version'])
  model.load_state_dict(state,strict=True);model.eval()
  trans=get_base_transform(a['normalize'])
  zz={}; y={}; nnames={}
  for g in ['train','valid','test']:
   z=np.load(d/f'{g}_encodings.npz',allow_pickle=True);names=z['names'].astype(str);nnames[g]=names;y[g]=z['labels'].astype(str)
   chunks=[]
   with torch.inference_mode():
    for j in range(0,len(names),int(a['bs'])):
     t=torch.stack([trans(getimg(a['path'],n).astype(np.float32)/255.) for n in names[j:j+int(a['bs'])]]).cuda()
     with torch.autocast('cuda',dtype=torch.bfloat16,enabled=(g!='train')):
      enc,_=model(t)
     chunks.append(enc.float().cpu().numpy())
   zz[g]=np.concatenate(chunks)
  # Reconstruct exact k using checkpoint epoch's validation only. The same train reference bank is used for both evaluation splits.
  ks=list(range(5,21));scores=[];heads=[]
  for k in ks:
   h=KNeighborsClassifier(n_neighbors=k,n_jobs=1).fit(zz['train'],y['train']);heads.append(h);scores.append(m(y['valid'],h.predict(zz['valid'])))
  ix=int(np.argmax(scores));k=ks[ix];h=heads[ix]
  record={'support':s,'fold':int(i),'run':d.name,'k_replayed':k,'k_summary':json.loads((d/'run_summary.json').read_text())['params']['n_neighbors']}
  for g in ['valid','test']:
   old=pd.read_csv(d/f'{g}_predictions.csv').set_index('name').loc[nnames[g]]
   pp=h.predict_proba(zz[g])[:,list(h.classes_).index('NotNormal')]
   pred=h.predict(zz[g])
   record[g]={'mcc':float(m(y[g],pred)),'original_mcc':float(m(old.label,old.pred)),'probability_max_error':float(np.max(abs(pp-old.probs_NotNormal))),'label_mismatches':int((pred!=old.pred).sum()),'auc':float(roc_auc_score(y[g]=='NotNormal',pp))}
   pd.DataFrame({'name':nnames[g],'label':y[g],'pred':pred,'score':pp,'fold':i}).to_csv(out/f'replay_{s}_fold{i:02}_{g}.csv',index=False)
  results.append(record);(out/'replay_results.json').write_text(json.dumps(results,indent=2));print(json.dumps(record),flush=True)
  del model,state,zz
print('COMPLETE',flush=True)
