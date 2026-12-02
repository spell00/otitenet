#!/usr/bin/env python3
"""Read-only export of Grad-CAM embedding-contrast for every held-out valid image."""
from pathlib import Path
from argparse import Namespace
import csv, json, math, hashlib, html
import numpy as np
import torch
from PIL import Image,ImageDraw
from matplotlib import colormaps
from otitenet.models.cnn import Net
from otitenet.utils.encoding_utils import get_base_transform

ROOT=Path('/home/simon/otitenet')
RUNS=ROOT/'logs/otitenet_v2_hpo_cv10_binary_corrected153_20261103'
OUT=ROOT/'paper_outputs/otitenet_v2_hpo_cv10_stratified_pooled_20261103/gradcam_all_valid_trial02_joint80_layer3'
OUT.mkdir(parents=True,exist_ok=True)
(OUT/'images').mkdir(exist_ok=True)
torch.set_num_threads(2)
device='cpu'  # Avoid interfering with an ongoing training GPU job.

def metrics(rs):
 tp=sum(x['label']==x['pred']=='NotNormal' for x in rs)
 tn=sum(x['label']==x['pred']=='Normal' for x in rs)
 fp=sum(x['label']=='Normal' and x['pred']=='NotNormal' for x in rs)
 fn=sum(x['label']=='NotNormal' and x['pred']=='Normal' for x in rs)
 den=math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
 return (tp*tn-fp*fn)/den if den else 0

runs=[]
for d in RUNS.iterdir():
 if not (d/'run_summary.json').exists() or not (d/'valid_predictions.csv').exists():continue
 meta=json.loads((d/'run_metadata.json').read_text())
 if meta.get('run_status')!='completed' or 'trial02.json' not in str(meta['args'].get('fixed_hparams','')):continue
 fold=int(Path(meta['args']['path']).name.replace('fold',''))
 runs.append((fold,d,meta))
runs.sort()
# Match the checkpoint for each fold EXACTLY to the existing test gallery.
review_csv=ROOT/'paper_outputs/otitenet_v2_hpo_cv10_stratified_pooled_20261103/gradcam_all_test_trial02_joint80_layer3/gradcam_index.csv'
checkpoints={}
for record in csv.DictReader(review_csv.open()):
    fold=int(record['fold'])
    if fold in checkpoints:
        assert checkpoints[fold]==record['checkpoint']
    checkpoints[fold]=record['checkpoint']
runs=[(fold,path,meta) for fold,path,meta in runs if str(path/'model.pth')==checkpoints.get(fold)]
assert len(runs)==10 and set(f for f,_,_ in runs)==set(range(1,11)),[(f,str(path)) for f,path,_ in runs]
print('RUNS',[(f,str(d.name)) for f,d,_ in runs],flush=True)
results=[]
for fold,d,meta in runs:
 args=Namespace(**meta['args'])
 preds=list(csv.DictReader((d/'valid_predictions.csv').open()))
 misses=preds
 print('FOLD',fold,'n_test',len(preds),'samples',len(misses),'mcc',round(metrics(preds),3),flush=True)
 if not misses:continue
 state=torch.load(d/'model.pth',map_location='cpu',weights_only=False)
 z=np.load(d/'train_encodings.npz',allow_pickle=True)
 ref=np.asarray(z['embeddings'],dtype=np.float32)
 cats=z['cats'].astype(int)
 class_map={}
 for cat in np.unique(cats):
  labels=set(map(str,z['labels'][cats==cat]))
  assert len(labels)==1,labels
  class_map[list(labels)[0]]=int(cat)
 net=Net(device,int(state['linear.weight'].shape[0]),int(state['dann.weight'].shape[0]),
         model_name=args.model_name,is_stn=args.is_stn,
         n_subcenters=int(state['subcenters'].shape[1]),
         embedding_version=args.embedding_version).to(device)
 net.load_state_dict(state,strict=True)
 net.eval()
 layer=net.model[6][-1].conv2
 transform=get_base_transform(args.normalize)
 cache={}
 def hook(module,inputs,output):
  cache['A']=output
  output.register_hook(lambda g:cache.__setitem__('G',g))
 handle=layer.register_forward_hook(hook)
 checkpoint_sha=hashlib.sha256((d/'model.pth').read_bytes()).hexdigest()
 for p in misses:
  name=p['name'];source=Path(args.path)/name
  im=Image.open(source).convert('RGB')
  resized=im.resize((int(args.new_size),int(args.new_size)))
  ar=np.asarray(resized,dtype=np.float32)/255.
  tensor=transform(ar).squeeze().unsqueeze(0).to(device)
  net.zero_grad(set_to_none=True);cache.clear()
  embedding,_=net(tensor)
  vec=embedding[0].float()
  # Fixed local nearest-neighbour contrast toward predicted class, same
  # embedding explanation principle as scripts/paper/export_otitenet_review.py
  v=vec.detach().numpy()
  distances=((ref-v[None,:])**2).sum(1)
  target_cat=class_map[p['pred']]
  same=np.where(cats==target_cat)[0];other=np.where(cats!=target_cat)[0]
  ns=same[np.argsort(distances[same])[:min(5,len(same))]]
  no=other[np.argsort(distances[other])[:min(5,len(other))]]
  score=((vec[None,:]-torch.tensor(ref[no]))**2).mean()-((vec[None,:]-torch.tensor(ref[ns]))**2).mean()
  score.backward()
  A=cache['A'].detach().float();G=cache['G'].detach().float()
  raw=torch.relu((G.mean((2,3),keepdim=True)*A).sum(1,keepdim=True))
  cam=torch.nn.functional.interpolate(raw,size=(64,64),mode='bilinear',align_corners=False)[0,0].numpy()
  flat=bool(np.ptp(cam)<1e-9)
  cam=(cam-cam.min())/(np.ptp(cam)+1e-12)
  display=im.copy();display.thumbnail((320,320))
  # Black-out only on displayed thumbnails. Inference/attribution on actual 64x64 input.
  dr=ImageDraw.Draw(display)
  dr.rectangle((0,0,display.width,int(display.height*.095)),fill='black')
  dr.rectangle((0,int(display.height*.915),display.width,display.height),fill='black')
  heatarr=np.asarray(Image.fromarray(np.uint8(cam*255)).resize(display.size,Image.Resampling.BILINEAR),dtype=np.float32)/255.
  heat=np.uint8(colormaps['inferno'](heatarr)[...,:3]*255)
  orig=np.asarray(display,dtype=np.float32)
  alpha=(.82*np.clip((heatarr-.13)/.85,0,1)**.70)[...,None]
  overlay=np.uint8(orig*(1-alpha)+heat.astype(np.float32)*alpha)
  overlay_im=Image.fromarray(overlay)
  panel=Image.new('RGB',(display.width*3,display.height),'white')
  for j,pic in enumerate((display,Image.fromarray(heat),overlay_im)):
   panel.paste(pic,(j*display.width,0))
  basename=f'fold{fold:02d}_{Path(name).stem}_{p["label"]}_to_{p["pred"]}'
  path=OUT/'images'/f'{basename}.jpg'
  panel.save(path,quality=89,optimize=True)
  results.append(dict(fold=fold,name=name,truth=p['label'],prediction=p['pred'],
       p_notnormal=p['probs_NotNormal'],type=('TP' if p['label']=='NotNormal' else 'TN') if p['label']==p['pred'] else ('FN' if p['label']=='NotNormal' else 'FP'),
       file='images/'+path.name,flat_cam=flat,checkpoint=str(d/'model.pth'),
       checkpoint_sha256=checkpoint_sha,attribution='predicted-class nearest-neighbor embedding distance contrast'))
 handle.remove();del net
print('TOTAL_VALID',len(results),flush=True)
with (OUT/'gradcam_index.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
def esc(s):return html.escape(str(s))
items=[]
for p in results:
 items.append(f"""<article class="card" data-fold="{p['fold']}" data-type="{p['type']}">
 <div class="header"><b>{esc(p['name'])}</b><span>Fold {p['fold']:02d} · {p['type']}</span></div>
 <div class="desc">Truth: <b>{esc(p['truth'])}</b> · Prediction: <b>{esc(p['prediction'])}</b> · P(NotNormal): {float(p['p_notnormal']):.3f}</div>
 <img src="{esc(p['file'])}" loading="lazy" alt="Original, heatmap, Grad-CAM overlay">
 <div class="foot">Original · Heatmap · Overlay {' · FLAT CAM' if p['flat_cam'] else ''}</div></article>""")
page='''<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>OtiteNet v2 - all valid Grad-CAM</title><style>
body{font:15px system-ui,sans-serif;background:#f3f6fb;color:#172337;margin:24px auto;max-width:1400px;padding:0 20px}
h1{font-size:26px}.sub{color:#536273}.warning{padding:12px 16px;background:#fff3d8;border-left:4px solid #b67c18;line-height:1.5}
.controls{display:flex;gap:12px;align-items:center;margin:20px 0;flex-wrap:wrap}
select{font:inherit;padding:7px}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(400px,1fr));gap:16px}
.card{background:white;border:1px solid #dce4ee;border-radius:12px;padding:14px;min-width:0}
.card img{width:100%;height:auto;border-radius:4px}
.header{display:flex;justify-content:space-between;gap:6px}.header span,.foot{font-size:12px;color:#667588}.desc{margin:8px 0 12px;font-size:13px}
</style></head><body><h1>OtiteNet v2 · Grad-CAM for all VALID images</h1>
<p class="sub">10-fold stratified CV · Optuna trial 1 · 10% Quebec support · ResNet18 + ArcFace + FGSM + inverseTriplet + kNN</p>
<p class="warning"><b>Attribution interpretation:</b> Grad-CAM is derived from a local predicted-class nearest-neighbour embedding-distance contrast. It is NOT the gradient of discrete kNN votes. The 64 × 64 model input is used for the attribution; displayed enlargement cannot recover lost detail. Display thumbnails mask header and footer; model input is unchanged. Saved test predictions determine which images appear. These scores are not used for model selection.</p>
<div class="controls">Filter fold <select id="fold"><option value="all">All folds</option>'''+''.join(f'<option value="{f}">Fold {f}</option>' for f,_,_ in runs)+'''</select>
Outcome <select id="type"><option value="all">All TP / TN / FP / FN</option><option value="TP">True positives (TP)</option><option value="TN">True negatives (TN)</option><option value="FP">False positives (FP)</option><option value="FN">False negatives (FN)</option></select>
<span id="visible"></span></div><section class="grid">'''+''.join(items)+'''</section>
<script>function update(){let f=document.querySelector('#fold').value,t=document.querySelector('#type').value,n=0;document.querySelectorAll('.card').forEach(e=>{let ok=(f==='all'||e.dataset.fold===f)&&(t==='all'||e.dataset.type===t);e.style.display=ok?'':'none';n+=ok});document.querySelector('#visible').textContent=n+' all valid predictions shown'}
document.querySelector('#fold').onchange=update;document.querySelector('#type').onchange=update;update()</script></body></html>'''
(OUT/'index.html').write_text(page)
(OUT/'manifest.json').write_text(json.dumps({'folds':[f for f,_,_ in runs],'n_valid':len(results),'attribution':'embedding-nearest-neighbour contrast, not kNN vote gradient', 'attribution_layer':'model[6][-1].conv2', 'native_grid':'4x4'},indent=2))
print('HTML',OUT/'index.html',flush=True)
