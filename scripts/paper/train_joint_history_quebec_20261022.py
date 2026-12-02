#!/usr/bin/env python3
"""Joint source/Quebec embedding fine-tuning; target-only binary head, five patient-grouped folds."""
from __future__ import annotations
import argparse,csv,hashlib,json,os,random,re,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from PIL import Image
from sklearn.metrics import matthews_corrcoef,accuracy_score,roc_auc_score
from otitenet.models.cnn import Net

ROOT=Path('/home/simon/otitenet')
EXP='joint_history_quebec_embeddings_20261022'
OUT=ROOT/'paper_outputs'/EXP
TARGET=ROOT/'data/quebec_only_patient5fold_20261022/scenarios.csv'
SRC=ROOT/'data/patient_inductive_v2/patient_inductive_v2_r1_cv1_train0p0_seed42'
HISTORY={'binary':('patient-v2-full-20260916','C02_arcface_fgsm_inverse_triplet'),
         'four_class':('four_classes_table1_20261017','Rank08_C02_arcface_fgsm')}

def checkpoint(family,repeat):
 task,pattern=HISTORY[family]
 found=[]
 for m in (ROOT/'logs'/task).glob('*/run_metadata.json'):
  try:a=json.loads(m.read_text())['args'];t=a.get('run_tag','')
  except Exception:continue
  k=re.search(r'_R([1-5])_CV1_P0p0_',t)
  if pattern in t and k and int(k.group(1))==repeat:found.append((m.parent,a))
 assert len(found)==1,(family,repeat,len(found))
 p,a=found[0]
 assert a['model_name']=='resnet18'
 previous=pd.read_csv(Path(a['path'])/'infos.csv')
 assert not ((previous.dataset=='inference') & (previous.group=='train')).any()
 return p,a

def images(source,labels):
 xx=[]
 for filename in source.name:
  with Image.open(SRC/filename) as im:
   ar=np.asarray(im.convert('RGB').resize((64,64)),dtype=np.uint8)
  xx.append(ar.transpose(2,0,1))
 return torch.from_numpy(np.stack(xx)).contiguous()

def prep():
 if (OUT/'grid.json').exists():raise RuntimeError('Existing grid, refusing to overwrite')
 configs=[]
 for family in ['binary','four_class']:
  for mode,weight in [('frozen',0),('joint025',.25),('joint1',1.),('joint3',3.)]:
   configs.append(dict(name=f'{family}_{mode}',encoder=family,mode=mode,target_weight=weight,
      encoder_lr=3e-5,head_lr=3e-4,weight_decay=1e-3,steps_per_epoch=8,
      max_epochs=50,patience=10,seed=42))
 OUT.mkdir(parents=True,exist_ok=True)
 (OUT/'jobs').mkdir(exist_ok=True)
 (OUT/'grid.json').write_text(json.dumps(configs,indent=2))
 (OUT/'protocol.json').write_text(json.dumps(dict(task=EXP,source='historical collections only, from saved 0% target-support encoder',
  target='243 Quebec inference images (Normal 204, NotNormal 39), 138 patients',
  folds='same five disjoint Quebec patient folds as Quebec-only baseline',split='3 folds train + 1 fold validation + 1 fold test',
  training='At every epoch source CE and target Quebec CE update common encoder except frozen control; separate classification heads.',
  evaluation='Every epoch validation and test saved for audit, checkpoint and early-stop chosen exclusively by validation MCC; test never used in selection.',
  heads='target head only trained with Quebec train labels, source head only historical train labels',
  models=[x['name'] for x in configs]),indent=2))
 print('PREPARED',len(configs),'configs, 5 splits=',len(configs)*5,'runs',flush=True)

def train(config,repeat):
 family=config['encoder'];mode=config['mode'];seed=int(config['seed'])+repeat-1
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 torch.set_num_threads(2)
 device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
 path=OUT/'jobs'/config['name']/f'fold{repeat}'
 path.mkdir(parents=True,exist_ok=True)
 done=path/'DONE.json'
 if done.exists():print('SKIP_DONE',config['name'],repeat,flush=True);return
 checkpoint_path,args=checkpoint(family,repeat)
 ref=pd.read_csv(SRC/'infos.csv')
 src=ref[(ref.dataset!='inference') & (ref.group=='train')].copy().reset_index(drop=True)
 roles=pd.read_csv(Path(pd.read_csv(TARGET).set_index('repeat').loc[repeat,'dataset_path'])/'infos.csv')
 assert set(roles.dataset)=={'inference'} and len(roles)==243 and roles.subject_id.nunique()==138
 assert not roles.groupby('subject_id').group.nunique().gt(1).any()
 target_names=set(roles.name)
 assert not target_names.intersection(src.name)
 label_map={'Normal':0,'NotNormal':1,'Wax':2,'Tube':3} if family=='four_class' else {'Normal':0,'NotNormal':1,'Wax':1,'Tube':1}
 labels_src=np.array([label_map[x] for x in src.label])
 labels_tgt=np.array([0 if x=='Normal' else 1 for x in roles.label])
 assert set(np.unique(labels_src))==set(range(4 if family=='four_class' else 2))
 splitidx={x:np.where(roles.group.to_numpy()==x)[0] for x in ['train','valid','test']}
 for x,idx in splitidx.items():
  assert len(idx)>30 and set(labels_tgt[idx])=={0,1}
 assert len(set(np.concatenate(list(splitidx.values()))))==243
 assert len(src)==1951 and len(src[src.dataset=='GMFUNL_jan2023'])==15
 raw_src=images(src,labels_src)
 raw_tgt=images(roles,labels_tgt)
 state=torch.load(checkpoint_path/'model.pth',map_location='cpu',weights_only=True)
 nc=state['linear.weight'].shape[0]; nb=state['dann.weight'].shape[0];ns=state['subcenters'].shape[1]
 net=Net('cpu',int(nc),int(nb),model_name='resnet18',is_stn=int(args['is_stn']),n_subcenters=int(ns),embedding_version=args['embedding_version'])
 net.load_state_dict(state,strict=True);net=net.to(device)
 nclasses=4 if family=='four_class' else 2
 assert nc==nclasses
 source_head=nn.Linear(512,nclasses).to(device)
 target_head=nn.Linear(512,2).to(device)
 freeze=mode=='frozen'
 for p in net.parameters():p.requires_grad_(not freeze)
 params=[{'params':target_head.parameters(),'lr':config['head_lr']}]
 if not freeze:
  params.extend([{'params':net.model.parameters(),'lr':config['encoder_lr']},
                 {'params':source_head.parameters(),'lr':config['head_lr']}])
 opt=torch.optim.AdamW(params,weight_decay=config['weight_decay'])
 batch=32
 xsrc=raw_src.to(device,dtype=torch.float32).div(255)
 xtgt=raw_tgt.to(device,dtype=torch.float32).div(255)
 normalize=str(args['normalize']).lower() in ['yes','imagenet','true']
 if normalize:
  mean=torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
  std=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
  xsrc=(xsrc-mean)/std
  xtgt=(xtgt-mean)/std
 ysrc=torch.from_numpy(labels_src).to(device)
 ytgt=torch.from_numpy(labels_tgt).to(device)
 gen=np.random.default_rng(seed)
 isrc={v:np.where(labels_src==v)[0] for v in range(nclasses)}
 itgt={v:np.where(labels_tgt==v)[0] for v in range(2)}
 itgt={v:np.intersect1d(a,splitidx['train']) for v,a in itgt.items()}
 assert all(len(a)>2 for a in itgt.values())
 def draw(pools,size):
  classes=len(pools); ids=np.concatenate([gen.choice(pools[k],size=size//classes,replace=True) for k in range(classes)])
  gen.shuffle(ids);return torch.as_tensor(ids,device=device,dtype=torch.long)
 def aug(x):
  # Mild view augmentation, performed separately per image.
  if gen.random()<.5:x=x.flip(-1)
  if gen.random()<.5:x=x.flip(-2)
  bright=float(gen.uniform(.95,1.05));return x*bright
 @torch.inference_mode()
 def evaluate(role):
  net.eval();target_head.eval()
  idx=splitidx[role]
  logits=[]
  for off in range(0,len(idx),64):
   xx=xtgt[torch.as_tensor(idx[off:off+64],device=device)]
   feats,_=net(xx)
   logits.append(target_head(feats).softmax(1)[:,1].cpu().numpy())
  probs=np.concatenate(logits)
  labels=labels_tgt[idx]; pred=(probs>=.5).astype(int)
  tp=int(np.sum((labels==1)&(pred==1)));tn=int(np.sum((labels==0)&(pred==0)))
  fp=int(np.sum((labels==0)&(pred==1)));fn=int(np.sum((labels==1)&(pred==0)))
  return dict(mcc=float(matthews_corrcoef(labels,pred)),acc=float(accuracy_score(labels,pred)),
   sensitivity=tp/max(1,tp+fn),specificity=tn/max(1,tn+fp),
   auc=float(roc_auc_score(labels,probs)),prob=probs,idx=idx)
 def persist(epoch,metrics,valid,test,selected):
  metrics.append(dict(epoch=epoch,selected_by_validation=selected,
     valid_mcc=valid['mcc'],valid_accuracy=valid['acc'],valid_auc=valid['auc'],
     test_mcc=test['mcc'],test_accuracy=test['acc'],test_auc=test['auc']))
  pd.DataFrame(metrics).to_csv(path/'epochs.csv',index=False)
 best=-np.inf;bestepoch=0;bad=0;metrics=[]
 checkpoint_sha=hashlib.sha256((checkpoint_path/'model.pth').read_bytes()).hexdigest()
 for epoch in range(1,int(config['max_epochs'])+1):
  net.train(not freeze);target_head.train();source_head.train()
  for step in range(int(config['steps_per_epoch'])):
   si=draw(isrc,batch);ti=draw(itgt,batch)
   opt.zero_grad(set_to_none=True)
   if freeze:
    with torch.no_grad():
     target_enc,_=net(xtgt[ti])
    loss=nn.functional.cross_entropy(target_head(target_enc),ytgt[ti])
   else:
    sb=aug(xsrc[si]);tb=aug(xtgt[ti])
    with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=device.type=='cuda'):
     e0,_=net(sb);e1,_=net(tb)
     loss_src=nn.functional.cross_entropy(source_head(e0),ysrc[si])
     loss_tgt=nn.functional.cross_entropy(target_head(e1),ytgt[ti])
     loss=loss_src+float(config['target_weight'])*loss_tgt
   loss.backward();torch.nn.utils.clip_grad_norm_(params[0]['params'],2.)
   opt.step()
  valid=evaluate('valid');test=evaluate('test')
  improved=valid['mcc']>best+1e-6
  if improved:
   best=valid['mcc'];bestepoch=epoch;bad=0
   torch.save({'model':net.state_dict(),'target_head':target_head.state_dict(),'epoch':epoch,
    'source_checkpoint':str(checkpoint_path),'source_checkpoint_sha256':checkpoint_sha},path/'best.pt')
   for split,res in [('valid',valid),('test',test)]:
    idx=res['idx']; pnames=roles.iloc[idx].name.to_numpy()
    pd.DataFrame(dict(name=pnames,subject_id=roles.iloc[idx].subject_id.to_numpy(),
       true_notnormal=labels_tgt[idx],p_notnormal=res['prob'])).to_csv(path/f'best_{split}_predictions.csv',index=False)
  else:bad+=1
  persist(epoch,metrics,valid,test,improved)
  if epoch in [1,5,10] or improved or epoch%10==0:
   print('EPOCH',config['name'],repeat,epoch,'valid',round(valid['mcc'],4),'test',round(test['mcc'],4),
    'best_valid',round(best,4),'best_epoch',bestepoch,flush=True)
  if epoch>=8 and bad>=int(config['patience']):break
 selected=next(m for m in metrics if m['epoch']==bestepoch)
 record=dict(config=config['name'],encoder=family,repeat=repeat,epochs_run=epoch,best_epoch=bestepoch,
             best_valid_mcc=selected['valid_mcc'],best_test_mcc=selected['test_mcc'],
             best_valid_acc=selected['valid_accuracy'],best_test_acc=selected['test_accuracy'],
             best_valid_auc=selected['valid_auc'],best_test_auc=selected['test_auc'],
             source_checkpoint_sha256=checkpoint_sha,source_images=1951,target_train=len(splitidx['train']),
             target_valid=len(splitidx['valid']),target_test=len(splitidx['test']))
 done.write_text(json.dumps(record,indent=2));print('DONE',record,flush=True)

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true')
 parser.add_argument('--config');parser.add_argument('--repeat',type=int)
 a=parser.parse_args()
 if a.prepare:prep();return
 grid=json.loads((OUT/'grid.json').read_text())
 cfg=next(c for c in grid if c['name']==a.config)
 train(cfg,a.repeat)
if __name__=='__main__':main()
