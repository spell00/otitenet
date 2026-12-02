#!/usr/bin/env python3
"""NEW (non-identical to original losses) 1710-setting SOURCE-ONLY-gradient / detached-target-head grid.
Training source: 4 class historical data. Target: Quebec train only, 5 patient grouped folds.
At EACH epoch source encoder is updated with source-only gradients; freshly computed Quebec
embeddings are detached and used to optimize target head; validation selects checkpoints.
All original family labels and hyperparameter choices are preserved in the metadata but
the implementation is a source-loss PROXY, not a byte-identical re-run of original methods.
"""
from __future__ import annotations
import os,sys,json,math,hashlib,argparse,time,re
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from sklearn.metrics import matthews_corrcoef,accuracy_score,roc_auc_score,brier_score_loss
ROOT=Path('/home/simon/otitenet');sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
from otitenet.models.cnn import Net
TASK='source_encoder_detached_quebec_head_1710_20261022'
OUT=ROOT/'paper_outputs'/TASK
SOURCE_PATH=ROOT/'data/patient_inductive_v2/patient_inductive_v2_r1_cv1_train0p0_seed42'
SPLITS=ROOT/'data/quebec_only_patient5fold_20261022/scenarios.csv'
LABELS={'Normal':0,'NotNormal':1,'Tube':2,'Wax':3}
SRC_DATASETS=['Banque_Calaman_USA_2020_trie_CM','Banque_Comert_Turquie_2020_jpg','Banque_Viscaino_Chili_2020','GMFUNL_jan2023']
FRACTIONS={'0p0':0.,'0p02':.02,'0p05':.05,'0p1':.1,'0p25':.25,'0p5':.5}

def write_grid():
 ref=json.loads((ROOT/'paper_outputs/four_classes_full_20261019/queue.json').read_text())
 assert len(ref)==1710
 if (OUT/'grid.json').exists():raise RuntimeError('Grid already present')
 jobs=[]
 for job in ref:
  cmd=job['command'];f=Path(cmd[cmd.index('--fixed_hparams')+1])
  cfg=json.loads(f.read_text())
  jobs.append(dict(name=job['name'],config=job['config'],family=job['family'],
                   condition=job['condition'],fraction=job['fraction'],hparams=cfg))
 assert len({x['name'] for x in jobs})==1710
 OUT.mkdir(parents=True,exist_ok=True)
 (OUT/'jobs').mkdir(exist_ok=True)
 (OUT/'grid.json').write_text(json.dumps(jobs,indent=1))
 (OUT/'protocol.json').write_text(json.dumps(dict(
  name=TASK, grid_size=1710,folds_per_config=5,expected_fits=8550,
  source='1951 historical samples, 4-category development taxonomy',
  target='243 Quebec samples from 138 patients; binary NotNormal vs rest',
  grouping='same Quebec 5 patient-grouped train/valid/test folds as prior baselines',
  roles='Quebec target never used in source training; fresh Quebec train embeddings are detached after every encoder update',
  important='This is a NEW proxy source-objective grid, not exact replication of original 1710 source objective implementations.',
  target_support='Original 0%,2%,5%,10%,25%,50% fractions determine number of Quebec TRAIN-only images used for head fitting; 0% uses source head directly',
  source_loss='CE plus source-only source-embedding family objective; optional source FGSM, source DANN, or source inverse-triplet alignment',
  gradient_audit='Source optimizer excludes target head; target optimizer excludes source encoder; target embeddings computed under torch.no_grad() with eval mode',
  selection='validation MCC only; test calculated on validation-selected epoch but not used for selection',
  figures='All per-epoch valid/test MCC accuracy AUC and Brier saved; no training on validation or test',
  caution='High correlation across repeated holdouts; source objective adaptations are approximations.'
 ),indent=2))
 print('PREPARED',len(jobs),'configs /',len(jobs)*5,'fold fits',flush=True)

def image_tensors(df):
 arr=[]
 for name in df.name:
  with Image.open(SOURCE_PATH/name) as im:
   arr.append(np.asarray(im.convert('RGB').resize((64,64)),dtype=np.uint8).transpose(2,0,1))
 return torch.from_numpy(np.stack(arr))

def choose_support(df,trainidx,frac,seed):
 if frac==0:return np.array([],dtype=int)
 # Head is supervised only by Quebec training patients; never valid or test.
 k=min(len(trainidx),max(2,int(round(243*frac))))
 labels=(df.label.to_numpy()=='NotNormal').astype(int)
 pos=np.array([i for i in trainidx if labels[i]==1])
 neg=np.array([i for i in trainidx if labels[i]==0])
 gen=np.random.default_rng(seed)
 assert len(pos)>0 and len(neg)>0
 npos=max(1,min(len(pos),int(round(k*len(pos)/len(trainidx)))))
 nneg=k-npos
 if nneg>len(neg):nneg=len(neg);npos=min(len(pos),k-nneg)
 return np.concatenate([gen.choice(pos,size=npos,replace=False),
                        gen.choice(neg,size=nneg,replace=False)])

def supcon(enc,y,hard=False):
 z=F.normalize(enc,dim=1);sim=z@z.T/.15
 sim=sim-sim.detach().amax(dim=1,keepdim=True)
 n=len(y);diag=torch.eye(n,dtype=torch.bool,device=y.device)
 pos=(y[:,None]==y[None,:])&~diag
 good=pos.sum(dim=1)>0
 if not good.any():return z.sum()*0
 logp=sim-torch.logsumexp(sim.masked_fill(diag,-1e9),dim=1,keepdim=True)
 if hard:
  weight=1-torch.softmax(sim.masked_fill(diag,-1e9),dim=1).detach()
  score=(pos*weight*logp).sum(dim=1)/(pos*weight).sum(dim=1).clamp_min(1e-5)
 else:score=(pos*logp).sum(dim=1)/pos.sum(dim=1).clamp_min(1)
 return -score[good].mean()

def hard_triplet(enc,y,domain=None):
 z=F.normalize(enc,dim=1);dist=torch.cdist(z,z,p=2)
 n=len(y);eye=torch.eye(n,dtype=torch.bool,device=y.device)
 pos=(y[:,None]==y[None,:])&~eye
 if domain is not None:pos=pos&(domain[:,None]!=domain[None,:])
 neg=(y[:,None]!=y[None,:])
 valid=pos.any(dim=1)&neg.any(dim=1)
 if not valid.any():return z.sum()*0
 hi=dist.masked_fill(~pos,0).amax(dim=1)
 lo=dist.masked_fill(~neg,float('inf')).amin(dim=1)
 return F.relu(hi[valid]-lo[valid]+.25).mean()

def family_loss(enc,y,head,family):
 base=F.cross_entropy(head(enc),y)
 if family=='cnn_ce':return base
 if family=='cnn_hinge':
  logits=head(enc);yy=logits.gather(1,y[:,None]);other=logits.masked_fill(F.one_hot(y,logits.shape[1]).bool(),float('-inf')).amax(1)
  return .1*base+.9*F.relu(1+other-yy.squeeze(1)).mean()
 if family=='arcface':
  z=F.normalize(enc,dim=1);weights=F.normalize(head.weight,dim=1)
  cos=(z@weights.T).clamp(-.99,.99);margin=torch.cos(torch.acos(cos)+.35)
  logits=torch.where(F.one_hot(y,cos.shape[1]).bool(),margin,cos)*16
  return F.cross_entropy(logits,y)+.15*base
 if family in ('triplet','support_anchor','support_any'):
  penalty=hard_triplet(enc,y) if family!='support_any' else supcon(enc,y)
  return base+.25*penalty
 if family in ('contrastive','support_only'):
  return base+.20*supcon(enc,y)
 if family=='contrastive_attention':
  return base+.20*supcon(enc,y,hard=True)
 if family=='matching':
  cs=torch.unique(y);centers=torch.stack([enc[y==i].mean(0) for i in cs])
  p=F.normalize(enc,dim=1)@F.normalize(centers,dim=1).T*8
  idx=torch.searchsorted(cs,y)
  return .25*base+.75*F.cross_entropy(p,idx)
 raise ValueError(family)

def run(job,fold,max_epochs=None,root=None):
 root=root or OUT
 targetroot=root/'jobs'/job['name']/f'fold{fold}'
 targetroot.mkdir(parents=True,exist_ok=True)
 if (targetroot/'DONE.json').exists():print('SKIP',job['name'],fold,flush=True);return
 hp=job['hparams'];model_name=hp['model_name'];family=job['family'];cond=job['condition'];fraction=job['fraction']
 seed=42+fold-1;torch.manual_seed(seed);np.random.seed(seed);torch.set_num_threads(2)
 device='cuda' if torch.cuda.is_available() else 'cpu'
 source=pd.read_csv(SOURCE_PATH/'infos.csv')
 source=source[(source.dataset!='inference') & (source.group=='train')].reset_index(drop=True)
 assert len(source)==1951 and set(source.label)==set(LABELS)
 manifest=pd.read_csv(SPLITS).set_index('repeat').loc[fold]
 quebec=pd.read_csv(Path(manifest.dataset_path)/'infos.csv')
 assert len(quebec)==243 and quebec.subject_id.nunique()==138 and set(quebec.dataset)=={'inference'}
 assert (quebec.groupby('subject_id').group.nunique()==1).all()
 target_y=(quebec.label=='NotNormal').astype(int).to_numpy()
 target_split={s:np.where(quebec.group==s)[0] for s in ['train','valid','test']}
 assert all(len(np.unique(target_y[ids]))==2 for ids in target_split.values())
 support=choose_support(quebec,target_split['train'],FRACTIONS[fraction],seed)
 assert set(support)<=set(target_split['train'])
 src_y=np.array([LABELS[t] for t in source.label])
 src_dom=np.array([SRC_DATASETS.index(t) for t in source.dataset])
 def totensor(df):
  x=image_tensors(df).to(device,dtype=torch.float32)/255
  if hp.get('normalize','yes')=='yes':
   x=(x-torch.tensor([.485,.456,.406],device=device)[None,:,None,None])/torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
  return x
 xsrc=totensor(source);xtgt=totensor(quebec)
 ys=torch.tensor(src_y,dtype=torch.long,device=device);domains=torch.tensor(src_dom,dtype=torch.long,device=device)
 yt=torch.tensor(target_y,dtype=torch.long,device=device)
 net=Net('cpu',4,len(SRC_DATASETS),model_name=model_name,is_stn=0,n_subcenters=3,embedding_version='penultimate_v2').to(device)
 dim=net.linear.in_features
 src_head=net.linear
 target_head=nn.Linear(dim,2).to(device)
 source_params=list(net.parameters())
 target_params=list(target_head.parameters())
 assert not ({id(p) for p in source_params}&{id(p) for p in target_params})
 sourceopt=torch.optim.Adam(source_params,lr=float(hp.get('lr',1e-4)),weight_decay=float(hp.get('wd',1e-4)))
 targetopt=torch.optim.Adam(target_params,lr=float(hp.get('lr',1e-4))*3,weight_decay=float(hp.get('wd',1e-4)))
 pools={i:np.where(src_y==i)[0] for i in range(4)}
 rng=np.random.default_rng(seed)
 headpools={i:support[target_y[support]==i] for i in [0,1]}
 steps_per_epoch=8
 maxepochs=int(max_epochs or 55)
 patience=12
 def src_indices():
  indices=np.concatenate([rng.choice(pools[c],size=8,replace=True) for c in range(4)])
  rng.shuffle(indices);return torch.as_tensor(indices,device=device)
 def tgt_indices():
  if len(support)==0:return None
  indices=np.concatenate([rng.choice(headpools[c],size=16,replace=True) for c in [0,1]])
  rng.shuffle(indices);return torch.as_tensor(indices,device=device)
 def augment(x):
  if rng.random()<.5:x=x.flip(-1)
  if rng.random()<.5:x=x.flip(-2)
  return x*float(rng.uniform(.93,1.07))
 def src_pass(x,y,b):
  z,dom_out=net(x)
  loss=family_loss(z,y,src_head,family)
  if 'dann' in cond:loss=loss+0.1*F.nll_loss(dom_out,b)
  if 'inverse_triplet' in cond:loss=loss+.15*hard_triplet(z,y,b)
  return loss
 @torch.inference_mode()
 def evaluate(role):
  net.eval();target_head.eval()
  idx=target_split[role]
  ps=[]
  for off in range(0,len(idx),64):
   logits,_=net(xtgt[torch.tensor(idx[off:off+64],device=device)])
   if len(support)>0:pr=target_head(logits).softmax(1)[:,1]
   else:pr=src_head(logits).softmax(1)[:,1]
   ps.append(pr.cpu().numpy())
  probs=np.concatenate(ps); yy=target_y[idx];hat=(probs>=.5).astype(int)
  return {'mcc':float(matthews_corrcoef(yy,hat)),'accuracy':float(accuracy_score(yy,hat)),
          'auc':float(roc_auc_score(yy,probs)),'brier':float(brier_score_loss(yy,probs)),
          'probs':probs,'idx':idx}
 best=-float('inf');brierbest=float('inf');bestepoch=0;bad=0;records=[]
 for epoch in range(1,maxepochs+1):
  net.train();target_head.train()
  for step in range(steps_per_epoch):
   ii=src_indices(); xx=augment(xsrc[ii]);yy=ys[ii];bb=domains[ii]
   sourceopt.zero_grad(set_to_none=True)
   if 'fgsm' in cond:
    xx=xx.clone().detach().requires_grad_(True)
    loss0=src_pass(xx,yy,bb)
    grad=torch.autograd.grad(loss0,xx)[0]
    adv=(xx.detach()+.01*grad.sign()).detach()
    loss=src_pass(adv,yy,bb)
   else:loss=src_pass(xx,yy,bb)
   loss.backward()
   torch.nn.utils.clip_grad_norm_(source_params,2.)
   sourceopt.step()
   # target head learns CURRENT embeddings. NO target image contributes encoder gradients.
   if len(support):
    jj=tgt_indices()
    net.eval()
    with torch.no_grad():
     detached_embed,_=net(xtgt[jj])
     detached_embed=detached_embed.detach()
    targetopt.zero_grad(set_to_none=True)
    target_loss=F.cross_entropy(target_head(detached_embed),yt[jj])
    target_loss.backward()
    targetopt.step()
    net.train()
  valid=evaluate('valid');test=evaluate('test')
  better=valid['mcc']>best+1e-8 or (abs(valid['mcc']-best)<1e-8 and valid['brier']<brierbest)
  row={'epoch':epoch,'selected':bool(better),'valid_mcc':valid['mcc'],'valid_accuracy':valid['accuracy'],
       'valid_auc':valid['auc'],'valid_brier':valid['brier'],'test_mcc':test['mcc'],
       'test_accuracy':test['accuracy'],'test_auc':test['auc'],'test_brier':test['brier']}
  records.append(row)
  if better:
   best=valid['mcc'];brierbest=valid['brier'];bestepoch=epoch;bad=0
   # save only selected prediction probabilities by image; avoid 1710 full net checkpoints.
   for split,metric in [('valid',valid),('test',test)]:
    jj=metric['idx']
    pd.DataFrame(dict(image=quebec.iloc[jj].name.to_numpy(),patient=quebec.iloc[jj].subject_id.to_numpy(),
                      y_notnormal=target_y[jj],p_notnormal=metric['probs'])).to_csv(targetroot/f'best_{split}_predictions.csv',index=False)
  else:bad+=1
  if epoch%5==0 or better:
   pd.DataFrame(records).to_csv(targetroot/'epochs.csv',index=False)
  if bad>=patience and epoch>=15:break
 selected=next(x for x in records if x['epoch']==bestepoch)
 info=dict(config=job['name'],family=family,condition=cond,fraction=fraction,fold=fold,ntrain=len(support),
  source_only_gradients=True,target_embeddings_detached=True,epoch=bestepoch,epochs_run=epoch,
  valid_mcc=selected['valid_mcc'],valid_accuracy=selected['valid_accuracy'],valid_brier=selected['valid_brier'],
  test_mcc=selected['test_mcc'],test_accuracy=selected['test_accuracy'],test_brier=selected['test_brier'])
 (targetroot/'DONE.json').write_text(json.dumps(info,indent=2))
 print('DONE',job['name'],fold,'train',len(support),'val',round(selected['valid_mcc'],4),
       'test',round(selected['test_mcc'],4),'vbrier',round(selected['valid_brier'],4),flush=True)

def main():
 a=argparse.ArgumentParser();a.add_argument('--prepare',action='store_true');a.add_argument('--config')
 a.add_argument('--fold',type=int,default=1);a.add_argument('--smoke',action='store_true');a.add_argument('--epochs',type=int)
 ar=a.parse_args()
 if ar.prepare:write_grid();return
 grid=json.loads((OUT/'grid.json').read_text())
 job=next(j for j in grid if j['name']==ar.config)
 if ar.smoke:
  dummyroot=OUT/'pilot'
  run(job,ar.fold,max_epochs=ar.epochs or 3,root=dummyroot)
 else:run(job,ar.fold,max_epochs=ar.epochs)
if __name__=='__main__':main()
