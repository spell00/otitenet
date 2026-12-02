#!/usr/bin/env python3
"""Quebec 80/10/10 cross-test transfer of the best 0%-support OtiteNet encoder.

Fine-tunes only on Québec circle-cropped training images. Best 0%-support
ResNet18 ArcFace+FGSM saved encoder (seed42, repeat1, historic-only training)
is loaded by strict state_dict matching. New 2-class head for updated labels.
Compare linear-head (frozen backbone), last-block, and full network.
Select checkpoint on validation MCC (Brier tie-break); test once per fold.
WeightedRandomSampler prevents rare clinical abnormals from being ignored.
"""
from pathlib import Path
import argparse,csv,hashlib,json,random,time,math,os
import numpy as np,pandas as pd
from PIL import Image
from sklearn.metrics import matthews_corrcoef,confusion_matrix
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader,WeightedRandomSampler
from torchvision.models import resnet18
from torchvision.transforms import v2 as T
ROOT=Path('/home/simon/otitenet')
TASK='otitenet_finetune_quebec80_20261103'
OUT=ROOT/'paper_outputs'/TASK
SPLITS=ROOT/'data/otitenet_quebec80_10fold_20261103/binary/scenarios.csv'
SPLIT_REPORT=ROOT/'paper_outputs/otitenet_quebec80_10fold_20261103/status.json'
CHECKPOINT=ROOT/'logs/patient-v2-full-20260916/68a91be1-42d3-4c8c-9958-0e301ba88cea/model.pth'
LABELS=('Normal','NotNormal')
MODES=('linear_head','last_block','full')
IMSIZE=64
MEAN=torch.tensor([0.485,0.456,0.406]).reshape(3,1,1)
STD=torch.tensor([0.229,0.224,0.225]).reshape(3,1,1)
def hashfile(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def init_seed(seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
def load_samples(files):
 raw=[]
 for f in files:
  with Image.open(f) as image:
   # Match previous 64x64 learned input normalization.
   a=np.array(image.convert('RGB').resize((IMSIZE,IMSIZE)),dtype=np.uint8)
  raw.append(torch.from_numpy(a.copy()).permute(2,0,1).contiguous())
 return torch.stack(raw)
class ImageSet(Dataset):
 def __init__(self,images,targets,augment):
  self.images=images;self.targets=targets
  self.aug=T.Compose([T.RandomHorizontalFlip(p=0.5),T.RandomVerticalFlip(p=0.5),
       T.RandomRotation(15)]) if augment else None
 def __len__(self):return len(self.targets)
 def __getitem__(self,i):
  x=self.images[i].float()/255.0
  if self.aug is not None:x=self.aug(x)
  x=(x-MEAN)/STD
  return x,int(self.targets[i]),i
class Transfer(nn.Module):
 def __init__(self,source):
  super().__init__()
  base=resnet18(weights=None)
  self.backbone=nn.Sequential(*list(base.children())[:-1])
  state=torch.load(source,map_location='cpu',weights_only=True)
  weights={k[len('model.'):]:v for k,v in state.items() if k.startswith('model.')}
  result=self.backbone.load_state_dict(weights,strict=True)
  assert len(weights)==120,result
  self.head=nn.Linear(512,2)
 def forward(self,x):
  z=self.backbone(x).flatten(1)
  return self.head(z)
def apply_freeze(model,mode):
 for p in model.backbone.parameters():p.requires_grad_(mode=='full')
 if mode=='last_block':
  for p in model.backbone[7].parameters():p.requires_grad_(True)
 for p in model.head.parameters():p.requires_grad_(True)
 return {'linear_head':1e-3,'last_block':1e-4,'full':3e-5}[mode]
def epoch_train(model,dl,optimizer,mode,device,scaler):
 model.train()
 if mode=='linear_head':model.backbone.eval()
 if mode=='last_block':model.backbone[:7].eval()
 losses=[]
 for x,y,_ in dl:
  x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True)
  optimizer.zero_grad(set_to_none=True)
  if mode=='linear_head':
   with torch.no_grad():z=model.backbone(x).flatten(1)
   logits=model.head(z)
  else:logits=model(x)
  loss=nn.functional.cross_entropy(logits,y)
  loss.backward();optimizer.step()
  losses.append(float(loss.item()))
 return float(np.mean(losses))
@torch.no_grad()
def eval_model(model,dl,device):
 model.eval()
 all_y=[];all_probs=[];all_idxs=[]
 for x,y,idx in dl:
  logits=model(x.to(device)).float()
  prob=torch.softmax(logits,dim=1)[:,1]
  all_probs.extend(prob.cpu().tolist())
  all_y.extend(y.numpy().astype(int).tolist())
  all_idxs.extend(idx.numpy().astype(int).tolist())
 a=np.asarray(all_y,dtype=int);p=np.asarray(all_probs,dtype=float)
 pred=(p>=0.5).astype(int)
 tn,fp,fn,tp=confusion_matrix(a,pred,labels=[0,1]).ravel()
 return {'mcc':float(matthews_corrcoef(a,pred)),'acc':float(np.mean(pred==a)),
  'brier':float(np.mean((p-a)**2)),
  'sensitivity':float(tp/max(1,tp+fn)),'specificity':float(tn/max(1,tn+fp)),
  'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),
  'n':int(len(a)),'prob':p,'true':a,'pred':pred,'index':np.asarray(all_idxs)}
def clean_result(metrics):
 return {k:v for k,v in metrics.items() if k not in ('prob','true','pred','index')}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--epochs',type=int,default=22)
 ap.add_argument('--patience',type=int,default=6)
 ap.add_argument('--batch_size',type=int,default=32)
 ap.add_argument('--only_fold',type=int,default=0)
 args=ap.parse_args()
 assert args.epochs<=100
 assert CHECKPOINT.is_file()
 assert SPLITS.is_file()
 OUT.mkdir(exist_ok=True)
 (OUT/'runs').mkdir(exist_ok=True)
 folds=pd.read_csv(SPLITS)
 assert len(folds)==10
 provenance={'task':TASK,'source_model':str(CHECKPOINT),'source_sha256':hashfile(CHECKPOINT),
  'checkpoint_selection':'historical only 0%-support best ArcFace+FGSM config, fixed replicate1 seed42',
  'fine_tune_training':'Quebec only, same 80/10/10 patient grouped CV',
  'validation_selection':'highest MCC, lowest Brier tie-break; test never used for selection',
  'augmentation':'flip horizontal, vertical, ±15 degrees rotation, train only',
  'weighted_sampler':True,'new_head':'two-class linear head, initialized independently; pretrained encoder strictly loaded',
  'freeze_modes':list(MODES),'crop_summary_sha256':json.load(open(SPLIT_REPORT))['crop_metadata_sha256'],
  'manifest_sha256':hashfile(SPLITS),'class_order':LABELS,
  'epochs_max':args.epochs,'patience':args.patience,'batch_size':args.batch_size,
  'caveat':'source model was selected using previous Québec validation; this is exploratory CV, not fully independent external generalization'}
 (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 torch.set_num_threads(4)
 print('DEVICE',device,'CHECKPOINT',CHECKPOINT,'folds',len(folds),flush=True)
 for row in folds.itertuples():
  fold=int(row.fold)
  if args.only_fold and fold!=args.only_fold:continue
  df=pd.read_csv(Path(row.dataset_path)/'infos.csv',dtype=str,keep_default_na=False)
  assert len(df)==243
  assert df.groupby('subject_id').group.nunique().max()<=1
  assert set(df.label)==set(LABELS)
  names=df.name.tolist()
  all_imgs=load_samples([Path(row.dataset_path)/name for name in names])
  y=df.label.map({'Normal':0,'NotNormal':1}).astype(int).to_numpy()
  for mode in MODES:
   target=OUT/'runs'/f'fold{fold:02d}_{mode}'
   done=target/'done.json'
   if done.exists():
    print('ALREADY_DONE',fold,mode,flush=True);continue
   target.mkdir(exist_ok=True)
   init_seed(42000+fold)
   loaders={}
   for group in ('train','valid','test'):
    ix=np.flatnonzero(df.group.to_numpy()==group)
    assert len(ix)>0
    dataset=ImageSet(all_imgs[ix],y[ix],augment=group=='train')
    if group=='train':
     counts=np.bincount(y[ix],minlength=2)
     assert counts.min()>0,counts
     weights=np.array([1/counts[z] for z in y[ix]],dtype=float)
     sampler=WeightedRandomSampler(torch.tensor(weights,dtype=torch.double),
             num_samples=len(ix),replacement=True)
     loader=DataLoader(dataset,batch_size=args.batch_size,sampler=sampler,num_workers=0)
    else:loader=DataLoader(dataset,batch_size=args.batch_size,shuffle=False,num_workers=0)
    loaders[group]=(loader,ix)
   model=Transfer(CHECKPOINT).to(device)
   lr=apply_freeze(model,mode)
   optimizer=torch.optim.AdamW(filter(lambda p:p.requires_grad,model.parameters()),lr=lr,weight_decay=1e-4)
   best=(-float('inf'),float('inf'))
   best_epoch=-1
   best_state=None
   log=[]
   for epoch in range(args.epochs):
    trloss=epoch_train(model,loaders['train'][0],optimizer,mode,device,None)
    v=eval_model(model,loaders['valid'][0],device)
    cur=(v['mcc'],-v['brier'])
    improved=cur>best
    if improved:
     best=cur;best_epoch=epoch;best_state={k:t.detach().cpu().clone() for k,t in model.state_dict().items()}
    log.append({'epoch':epoch,'train_loss':trloss,**clean_result(v)})
    print('EPOCH',fold,mode,epoch,'loss',round(trloss,4),'valid_mcc',round(v['mcc'],3),
          'valid_sens',round(v['sensitivity'],3),'best_epoch',best_epoch,flush=True)
    if epoch-best_epoch>=args.patience:break
   assert best_state is not None
   model.load_state_dict(best_state)
   # Test exactly once after final checkpoint selection.
   valid=eval_model(model,loaders['valid'][0],device)
   test=eval_model(model,loaders['test'][0],device)
   assert len(test['index'])==int(row.test_n)
   torch.save({'source_checkpoint':str(CHECKPOINT),'model_state':best_state,
     'classes':LABELS,'mode':mode,'fold':fold,'best_epoch':best_epoch},target/'best_checkpoint.pth')
   pd.DataFrame(log).to_csv(target/'training_curve.csv',index=False)
   for group,metrics in [('valid',valid),('test',test)]:
    ids=loaders[group][1]
    temp=pd.DataFrame({'name':[names[ids[j]] for j in metrics['index']],
      'true_label':[LABELS[i] for i in metrics['true']],
      'pred_label':[LABELS[i] for i in metrics['pred']],
      'p_NotNormal':metrics['prob'],
      'fold':fold,'mode':mode})
    temp.to_csv(target/(group+'_predictions.csv'),index=False)
   result={'fold':fold,'mode':mode,'best_epoch':best_epoch,'checkpoint':str(CHECKPOINT),
      'lr':lr,'n_train':int(row.train_n),'n_valid':int(row.valid_n),'n_test':int(row.test_n),
      'valid':clean_result(valid),'test':clean_result(test),'time':time.time()}
   done.write_text(json.dumps(result,indent=2)+'\n')
   print('DONE',fold,mode,'valid',result['valid'],'test',result['test'],flush=True)
   del model
   if torch.cuda.is_available():torch.cuda.empty_cache()
   completed=list((OUT/'runs').glob('*/done.json'))
   (OUT/'status.json').write_text(json.dumps({'state':'running','done':len(completed),
     'total':30,'current_fold':fold,'current_mode':mode,
     'last':result,'time':time.time()},indent=2)+'\n')
 if not args.only_fold:
  completed=list((OUT/'runs').glob('*/done.json'))
  state='completed' if len(completed)==30 else 'partial'
  (OUT/'status.json').write_text(json.dumps({'state':state,'done':len(completed),'total':30,'time':time.time()},indent=2)+'\n')
  print('ALL_FINETUNES',state,len(completed),flush=True)
if __name__=='__main__':main()
