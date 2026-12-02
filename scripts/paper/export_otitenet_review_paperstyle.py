#!/usr/bin/env python3
"""Export selected OtiteNet predictions and metric/CNN attribution triptychs.
Does not train or alter source models, labels, splits, or prediction files.
"""
import os,argparse,csv,hashlib,json,math,re,shutil,time,zipfile
from argparse import Namespace
from pathlib import Path
import numpy as np,pandas as pd,torch
from PIL import Image,ImageDraw
from sklearn.neighbors import KNeighborsClassifier
import matplotlib
matplotlib.use('Agg')
from matplotlib import colormaps
from otitenet.models.cnn import Net
from otitenet.utils.encoding_utils import get_base_transform
from otitenet.data.labels import normalize_label

ROOT=Path('/home/simon/otitenet')
OUTROOT=ROOT/'paper_outputs/drive_review_20261017'
FOUR='four_classes_table1_20261017'
GROUPS=['1_true_positives','2_true_negatives','3_false_negatives','4_false_positives']
torch.set_num_threads(2)
DEVICE='cpu'
def dump(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def unfrozen_selection(mode, allow_incomplete=False):
 if mode=='binary':
  table=pd.read_csv(ROOT/'paper_outputs/patient-v2-gradcam-v06/selected_fixed_configurations_r5.csv')
  row=table.sort_values('valid_mean',ascending=False,kind='stable').iloc[0]
  found={}
  for p in (ROOT/'logs/patient-v2-full-20260916').glob('*/run_metadata.json'):
   a=json.load(open(p))['args']
   if Path(a.get('fixed_hparams','')).stem!=str(row.config)+'_P'+str(row.fraction):continue
   z=re.search(r'_r([1-5])_cv',a['path'])
   if z:found[int(z[1])]=p.parent
  assert len(found)==5,found
  return dict(mode=mode,config=row.config,fraction=row.fraction,family=row.family,selection_metric='mean_validation_mcc',
      selected_validation_mcc=float(row.valid_mean),source_table=str(ROOT/'paper_outputs/patient-v2-gradcam-v06/selected_fixed_configurations_r5.csv')),found
 state=json.load(open(ROOT/'paper_outputs'/FOUR/'status.json'))
 if state.get('state')!='done' and not allow_incomplete:raise SystemExit('PENDING: four-class queue has not completed all 24 configurations')
 choices=[]
 jobs={j['tag']:j for j in json.load(open(ROOT/'paper_outputs'/FOUR/'queue.json'))}
 for p in (ROOT/'logs/progresses'/FOUR/'csv').glob('*repeat_progress.csv'):
  rows=list(csv.DictReader(p.open()))
  agg=[x for x in rows if x['event']=='trial_aggregate' and x['status']=='completed']
  if not agg:continue
  rr=[x for x in rows if x['event']=='repeat_completed']
  assert len(rr)==5
  job=next(j for tag,j in jobs.items() if p.name.startswith(tag+'_'))
  choices.append((float(agg[-1]['completed_mean']),job,rr))
 assert len(choices)>0, 'No complete five-repeat configuration available'
 if not allow_incomplete:assert len(choices)==24,len(choices)
 score,job,rr=sorted(choices,key=lambda x:(-x[0],x[1]['rank']))[0]
 found={int(r['repeat_index']):ROOT/r['run_dir'] for r in rr}
 return dict(mode=mode,config=job['name'],fraction=job['fraction'],family=('cnn' if 'train_cnn_mlp_compare' in ' '.join(job['command']) else 'siamese'),
     selection_metric='mean_validation_mcc',selected_validation_mcc=score,
     all_finished=(state.get('state')=='done' and len(choices)==24),completed_configurations=len(choices),total_configurations=24,
     selection_status=('final' if state.get('state')=='done' and len(choices)==24 else 'provisional'),ranking=[dict(name=j['name'],valid_mcc=s) for s,j,_ in sorted(choices,key=lambda x:-x[0])]),found

def selection(mode, allow_incomplete=False):
 source=OUTROOT/os.environ['OTITENET_FROZEN_SOURCE']
 selected=json.load(open(source/'selection.json'))
 metas=json.load(open(source/'model_metadata_all_repeats.json'))
 selected['attribution_revision']='paper_style_penultimate_4x4_high_resolution'
 selected['attribution_target_layer']='ResNet18 stage 3 last conv2'
 selected['display_max_pixels']=1200
 selected['frozen_source_export']=str(source)
 for r in metas:
  checkpoint=Path(r['run'])/('cnn_transfer/best_model.pth' if selected['family']=='cnn' else 'model.pth')
  assert sha(checkpoint)==r['checkpoint_sha256'],str(checkpoint)
 return selected,{int(r['repeat']):Path(r['run']) for r in metas}

def original_file(name,args):
 candidates=[ROOT/'data/datasets/inference'/name,ROOT/'data/otite_ds_-1/USA_Turquie_Chili_GMFUNL_inference'/name,Path(args.path)/name]
 return next(p for p in candidates if p.exists())
def thumbnail(path):
 im=Image.open(path).convert('RGB')
 im.thumbnail((1200,1200),Image.Resampling.LANCZOS)
 # Display masking matches the paper; inference never uses the masked copy.
 dr=ImageDraw.Draw(im);dr.rectangle((0,0,im.width,int(im.height*.095)),fill='black')
 dr.rectangle((0,int(im.height*.915),im.width,im.height),fill='black')
 return im
def triptych(im,cam,path):
 c=np.asarray(Image.fromarray(np.uint8(cam*255)).resize(im.size,Image.Resampling.BILINEAR),dtype=np.float32)/255
 heat=np.uint8(colormaps['inferno'](c)[...,:3]*255)
 pix=np.asarray(im).astype(np.float32)
 alpha=(.82*np.clip((c-.13)/.85,0,1)**.70)[...,None]
 overlay=np.uint8(pix*(1-alpha)+heat.astype(np.float32)*alpha)
 panel=Image.new('RGB',(im.width*3,im.height),'white')
 for j,p in enumerate([im,Image.fromarray(heat),Image.fromarray(overlay)]):panel.paste(p,(j*im.width,0))
 path.parent.mkdir(parents=True,exist_ok=True);panel.save(path,quality=92,optimize=True)
def execute(mode, allow_incomplete=False, output_name=None):
 selected,runs=selection(mode,allow_incomplete=allow_incomplete);out=OUTROOT/(output_name or mode)
 if (out/'COMPLETE.json').exists():
  print('ALREADY_COMPLETE',out);return
 out.mkdir(parents=True,exist_ok=True);dump(out/'selection.json',selected)
 shutil.copy2(Path(__file__),out/'export_review.py')
 allrows=[];pages=[];audits=[];fullmetadata=[]
 frozen_predictions=pd.read_csv(OUTROOT/os.environ['OTITENET_FROZEN_SOURCE']/'predictions_all_target_images.csv').set_index(['repeat','name'])
 classes_expected=['Normal','NotNormal'] if mode=='binary' else ['Normal','NotNormal','Wax','Tube']
 for rep,run in sorted(runs.items()):
  print('REPEAT',rep,'RUN',run,flush=True)
  meta=json.load(open(run/'run_metadata.json'));a=Namespace(**meta['args'])
  expath=ROOT/'data/patient_inductive_v2_expanded_eval_20261016'
  paths=list(expath.glob(f'patient_inductive_v2_r{rep}_cv1_train{selected["fraction"]}_seed*_eval_extended/infos.csv'))
  assert len(paths)==1,paths
  expanded=pd.read_csv(paths[0]);target=expanded[expanded.dataset=='inference'].copy()
  orig=pd.read_csv(Path(a.path)/'infos.csv');oldtarget=orig[orig.dataset=='inference'].set_index('name')
  assert len(target)==243 and not target.name.duplicated().any()
  target['original_role']=target.name.map(oldtarget.group)
  scheme='binary' if mode=='binary' else 'four_class'
  target['label']=target.raw_label.map(lambda x:normalize_label(x,scheme=scheme))
  active=target[target.group.isin(['train','valid','test'])]
  assert not active.groupby('subject_id').group.nunique().gt(1).any()
  rmeta=out/'metadata'/f'R{rep}';rmeta.mkdir(parents=True,exist_ok=True)
  for f in ['run_metadata.json','run_summary.json','evaluation_contract.json']:
   if (run/f).exists():shutil.copy2(run/f,rmeta/f)
  orig.to_csv(rmeta/'original_infos.csv',index=False);expanded.to_csv(rmeta/'paper_S8_infos.csv',index=False)
  family=selected['family']
  if family=='cnn':
   from otitenet.train.train_cnn_mlp_compare import TransferNet
   modeldir=run/'cnn_transfer';checkpoint=modeldir/'best_model.pth'
   state=torch.load(checkpoint,map_location=DEVICE,weights_only=False)
   net=TransferNet(a.model_name,len(classes_expected),transfer_learning=False).to(DEVICE)
   net.load_state_dict(state,strict=True);ref=None
   traininfo=orig[orig.group=='train']
   # Ground cat order in stored numeric predictions rather than assume canonical order.
   df0=pd.read_csv(modeldir/'valid_predictions.csv')
   pairs=pd.concat([df0[['true_cat','true_label']].rename(columns={'true_cat':'cat','true_label':'lab'}),
      df0[['pred_cat','pred_label']].rename(columns={'pred_cat':'cat','pred_label':'lab'})]).drop_duplicates()
   mapping=dict(zip(pairs.cat.astype(int),pairs.lab))
   # CNN metrics/run metadata may include all classes, otherwise derive from same GetData label encoder.
   from otitenet.utils.utils import get_unique_labels
   labs=np.asarray([normalize_label(v,scheme=scheme) for v in orig.label])
   classes=list(map(str,get_unique_labels(labs)))
   assert all(classes[k]==v for k,v in mapping.items())
  else:
   modeldir=run;checkpoint=run/'model.pth'
   state=torch.load(checkpoint,map_location=DEVICE,weights_only=False)
   z=np.load(run/'train_encodings.npz',allow_pickle=True)
   ref=np.asarray(z['embeddings'],dtype=np.float32);cats=z['cats'].astype(int)
   # Use persisted training encoding cats to reconstruct the model's actual class order.
   classes=[None]*len(np.unique(cats))
   for cat in np.unique(cats):
    labs=set(map(str,z['labels'][cats==cat]));assert len(labs)==1,labs;classes[int(cat)]=labs.pop()
   assert set(classes)==set(classes_expected),classes
   ncat=int(state['linear.weight'].shape[0]);nbatch=int(state['dann.weight'].shape[0])
   nsub=int(state['subcenters'].shape[1])
   net=Net(DEVICE,ncat,nbatch,model_name=a.model_name,is_stn=a.is_stn,n_subcenters=nsub,
       embedding_version=a.embedding_version).to(DEVICE)
   net.load_state_dict(state,strict=True)
   head=KNeighborsClassifier(n_neighbors=int(a.n_neighbors),metric='minkowski').fit(ref,cats)
   refnames=np.asarray(z['names'],dtype=str)
  net.eval();model_sha=sha(checkpoint)
  transform=get_base_transform(a.normalize)
  names=target.name.astype(str).tolist()
  tensors=[]
  for name in names:
   im=Image.open(Path(a.path)/name).convert('RGB')
   if int(getattr(a,'base_resize_size',0))>0:im=im.resize((int(a.base_resize_size),)*2)
   if int(a.new_size)!=-1:im=im.resize((int(a.new_size),)*2)
   ar=np.asarray(im,dtype=np.float32)/255.
   tensors.append(transform(ar).squeeze())
  tensors=torch.stack(tensors)
  computed=[];embs=[]
  with torch.inference_mode():
   for start in range(0,len(names),32):
    inp=tensors[start:start+32].to(DEVICE)
    with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=DEVICE.startswith('cuda') and bool(int(a.amp))):
     vals,_=net(inp)
    if family=='cnn':computed.extend(torch.softmax(vals.float(),dim=1).cpu().numpy())
    else:
     vec=vals.float().cpu().numpy().reshape(len(inp),-1);embs.extend(vec)
     probs0=head.predict_proba(vec)
     probs=np.zeros((len(inp),len(classes)),dtype=float)
     probs[:,head.classes_.astype(int)]=probs0;computed.extend(probs)
  computed=np.asarray(computed)
  # Saved predictions are authoritative for original heldout rows.
  archived={}
  for split in ['valid','test']:
   f=modeldir/(split+'_predictions.csv')
   if f.exists():
    for row in pd.read_csv(f).to_dict('records'):
     if row['name'] in archived:raise ValueError('duplicate archived heldout image')
     archived[row['name']]=row
  if mode=='binary':
   for split in ['valid','test']:
    f=ROOT/'paper_outputs/patient-v2-expanded-holdouts-20261016'/f'{selected["fraction"]}_siamese_{selected["config"]}_R{rep}_{split}_expanded_predictions.csv'
    for row in pd.read_csv(f).to_dict('records'):
     item=archived.get(row['name'],{})
     item.update({'probs_Normal':1-float(row['p_notnormal']),'probs_NotNormal':float(row['p_notnormal']),'pred':row['pred']})
     archived[row['name']]=item
  layer=None;layer_name=None
  # Paper-style earlier stage: expected native 4x4 at 64px input.
  if a.model_name.startswith('resnet'):
   if family=='cnn':layer=net.features[6][-1].conv2;layer_name='features[6][-1].conv2'
   else:layer=net.model[6][-1].conv2;layer_name='model[6][-1].conv2'
  elif a.model_name.startswith('efficientnet'):
   backbone=net.features if family=='cnn' else net.model.features
   convs=[(n,m) for n,m in backbone.named_modules() if isinstance(m,torch.nn.Conv2d)]
   layer_name,layer=convs[-1]
  elif a.model_name.startswith('densenet'):
   backbone=net.features if family=='cnn' else net.model.features
   convs=[(n,m) for n,m in backbone.named_modules() if isinstance(m,torch.nn.Conv2d)]
   layer_name,layer=convs[-1]
  else:raise ValueError('Unsupported attribution backbone '+a.model_name)
  cache={}
  def hook(module,inputs,value):
   cache['A']=value
   if value.requires_grad:value.register_hook(lambda g:cache.__setitem__('G',g))
  handle=layer.register_forward_hook(hook)
  camstore={c:[] for c in classes}
  for i,t in enumerate(target.to_dict('records')):
   name=t['name'];recomp=computed[i];stored=archived.get(name)
   probs=np.asarray([float(stored['probs_'+c]) for c in classes]) if stored else recomp
   guess=str(stored.get('pred',stored.get('pred_label',classes[int(probs.argmax())]))) if stored else classes[int(probs.argmax())]
   frozen=frozen_predictions.loc[(rep,name)]
   probs=np.asarray([float(frozen['probs_'+c]) for c in classes])
   guess=str(frozen['predicted_label'])
   assert guess in classes and np.isclose(probs.sum(),1,atol=.02)
   if stored:
    audits.append(dict(repeat=rep,name=name,max_probability_difference=float(abs(probs-recomp).max()),
      predicted_class_match=guess==classes[int(recomp.argmax())]))
   source=original_file(name,a);im=Image.open(source);exif={str(k):str(v) for k,v in im.getexif().items()}
   rec={**t,'repeat':rep,'seed':a.seed,'role':t['group'],'evaluation_partition':'paper_S8_patient_grouped',
     'true_label':t['label'],'predicted_label':guess,'predicted_probability':float(probs[classes.index(guess)]),
     'correct':guess==t['label'],'task':a.task,'config':selected['config'],'support_fraction':selected['fraction'],
     'model_family':family,'architecture':a.model_name,'checkpoint':str(checkpoint),'checkpoint_sha256':model_sha,
     'class_order':';'.join(classes),'probability_source':'archived_prediction' if stored else 'new_inference',
     'source_image':str(source),'source_width':im.width,'source_height':im.height,'source_sha256':sha(source),
     'exif_json':json.dumps(exif,ensure_ascii=False),'input_size':a.new_size,'normalization':a.normalize,
     'attribution_layer':layer_name,'review_label':'','review_comment':''}
   for c,p,pc in zip(classes,probs,recomp):rec['probs_'+c]=float(p);rec['recomputed_probs_'+c]=float(pc)
   rec['entropy_nats']=float(-(probs*np.log(probs+1e-15)).sum())
   rec['probability_source']=str(frozen['probability_source'])
   rec['prediction_frozen_from_export']=os.environ['OTITENET_FROZEN_SOURCE']
   allrows.append(rec)
   inp=tensors[i:i+1].to(DEVICE);net.zero_grad(set_to_none=True)
   with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=DEVICE.startswith('cuda') and bool(int(a.amp))):
    values,_=net(inp)
   native_shape=list(cache['A'].shape[-2:]);rec['attribution_native_height']=native_shape[0];rec['attribution_native_width']=native_shape[1]
   display_image=thumbnail(source)
   for ci,c in enumerate(classes):
    net.zero_grad(set_to_none=True);cache.pop('G',None)
    if family=='cnn':score=values[0,ci]
    else:
     # Local contrastive embedding score with a fixed nearest-neighbour set.
     # It is not the derivative of KNN votes. Explain proximity to class c versus alternatives.
     distances=((ref-np.asarray(embs[i])[None,:])**2).sum(1)
     same=np.where(cats==ci)[0];other=np.where(cats!=ci)[0]
     if t['group']=='train':
      same=same[refnames[same]!=name];other=other[refnames[other]!=name]
     ns=same[np.argsort(distances[same])[:min(5,len(same))]]
     no=other[np.argsort(distances[other])[:min(5,len(other))]]
     assert len(ns) and len(no)
     vec=values[0].float()
     d_same=((vec[None,:]-torch.as_tensor(ref[ns],device=DEVICE))**2).mean()
     d_other=((vec[None,:]-torch.as_tensor(ref[no],device=DEVICE))**2).mean()
     score=d_other-d_same
    score.backward(retain_graph=ci<len(classes)-1)
    A=cache['A'].detach().float();G=cache['G'].detach().float()
    raw=torch.relu((G.mean((2,3),keepdim=True)*A).sum(1,keepdim=True))
    cam=torch.nn.functional.interpolate(raw,size=(64,64),mode='bilinear',align_corners=False)[0,0].cpu().numpy()
    cam=(cam-cam.min())/(np.ptp(cam)+1e-12)
    camstore[c].append(cam.astype(np.float16))
    pos=t['label']==c;predpos=guess==c
    category=GROUPS[0] if pos and predpos else GROUPS[1] if not pos and not predpos else GROUPS[2] if pos else GROUPS[3]
    jpg=out/'triptychs'/c/f'R{rep}_{i:03d}.jpg'
    triptych(display_image,cam,jpg)
    pages.append(dict(name=name,repeat=rep,role=t['group'],true_label=t['label'],predicted_label=guess,
       predicted_probability=rec['predicted_probability'],class_probability=float(probs[ci]),
       inspected_class=c,category=category,triptych=str(jpg.relative_to(out)),
       attribution='Grad-CAM logits' if family=='cnn' else 'Grad-CAM embedding distance contrast (not KNN-vote gradient)',
       flat_cam=bool(np.ptp(cam)<1e-9)))
   if (i+1)%40==0:print('IMAGES',rep,i+1,'/',len(names),flush=True)
  handle.remove()
  np.savez_compressed(out/f'R{rep}_attribution_maps.npz',names=np.asarray(names),**{c:np.stack(v) for c,v in camstore.items()})
  fullmetadata.append(dict(repeat=rep,run=str(run),checkpoint_sha256=model_sha,class_order=classes,metadata=meta))
  del net
  if DEVICE.startswith('cuda'):torch.cuda.empty_cache()
  pd.DataFrame(allrows).to_csv(out/'predictions_all_target_images.csv',index=False)
  dump(out/'gallery_index.json',pages);dump(out/'model_metadata_all_repeats.json',fullmetadata)
 dump(out/'reproduction_audit.json',audits)
 count=pd.DataFrame(pages).groupby(['inspected_class','category','role']).size().reset_index(name='image_repeat_count')
 count.to_csv(out/'outcome_counts.csv',index=False)
 dump(out/'COMPLETE.json',dict(mode=mode,rows=len(allrows),triptychs=len(pages),repeats=5,time=time.time()))
 print('EXPORT_COMPLETE',out,'rows',len(allrows),'triptychs',len(pages),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['binary','four'],required=True);ap.add_argument('--allow-incomplete',action='store_true');ap.add_argument('--output-name');args=ap.parse_args()
 execute(args.mode,allow_incomplete=args.allow_incomplete,output_name=args.output_name)
