#!/usr/bin/env python3
"""Four-class 80/10/10 OtiteNet transfer, with only Quebec used in fine-tuning.

Initialization: best historical-only ResNet18 ArcFace-FGSM feature encoder;
a 4-way classification head is first fit on *historical images only*, with
Normal, NotNormal, Wax, Tube labels. No Quebec training in this step.
For each QC fold, tune only Normal/NotNormal logits using Quebec training
images while preserving Wax/Tube head rows; keep source-only head and encoder
for audit. Quebec has no Wax/Tube GT, so 4class Québec scores assess only two.
"""
from pathlib import Path
import argparse,hashlib,json,time,importlib.util
import numpy as np,pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader,WeightedRandomSampler
from sklearn.metrics import matthews_corrcoef,confusion_matrix
from torchvision.models import resnet18
from torch.nn import functional as F
SCRIPT=Path('/home/simon/otitenet/scripts/paper/finetune_quebec80_20261103.py')
spec=importlib.util.spec_from_file_location('ft',SCRIPT)
ft=importlib.util.module_from_spec(spec);spec.loader.exec_module(ft)
ROOT=ft.ROOT
TASK='otitenet_finetune_quebec80_fourclass_20261103'
OUT=ROOT/'paper_outputs'/TASK
SPLITS=ROOT/'data/otitenet_quebec80_10fold_20261103/four_classes/scenarios.csv'
OLD=ROOT/'data/patient_inductive_v3_rotating5fold_binary/scenarios.csv'
EXT=ROOT/'data/perforation_v4_20261101/external_manifest_clean_cv4x5_20261102.csv'
EXT_IMAGES=ROOT/'data/perforation_v4_20261101/external_images_64'
LABELS=('Normal','NotNormal','Wax','Tube')
def norm(s):
 import unicodedata
 return ''.join(c for c in unicodedata.normalize('NFKD',str(s).lower()) if not unicodedata.combining(c))
def recode(label):
 x=norm(label)
 if x in ('normal','tympanoskleros','myringosclerosis','myringosclerose','aspect post tympanoplastie'):return 'Normal'
 if x in ('earwax','earwax plug','wax','bouchon de cerumen'):return 'Wax'
 if x in ('tube','earventulation','aerateur transtympanique','tympanostomytubes'):return 'Tube'
 return 'NotNormal'
class Model4(nn.Module):
 def __init__(self,source):
  super().__init__()
  base=ft.Transfer(source)
  self.backbone=base.backbone
  self.head=nn.Linear(512,4)
 def forward(self,x):
  return self.head(self.backbone(x).flatten(1))
@torch.no_grad()
def evaluate(model,dl,device):
 model.eval()
 ys=[];ps=[];names=[]
 for x,y,i in dl:
  logits=model(x.to(device)).float()
  ps.extend(torch.softmax(logits,dim=1).cpu().numpy())
  ys.extend(y.numpy());names.extend(i.numpy())
 y=np.asarray(ys,dtype=int);p=np.asarray(ps);pred=np.argmax(p,axis=1)
 cm=confusion_matrix(y,pred,labels=range(4))
 tp=cm[1,1];fn=cm[1].sum()-tp;tn=cm[0,0];fp=cm[0].sum()-tn
 one=np.eye(4)[y]
 return dict(mcc=float(matthews_corrcoef(y,pred)),accuracy=float(np.mean(y==pred)),
  brier=float(np.mean(np.sum((p-one)**2,axis=1))),
  n=len(y),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),
  sens=float(tp/max(1,tp+fn)),spec=float(tn/max(1,tn+fp)),
  cm=cm.tolist(),pred=pred,prob=p,truth=y,index=np.asarray(names))
def metrics_scalar(d):return {k:v for k,v in d.items() if k not in ('pred','prob','truth','index')}
def train_source_head(checkpoint,device):
 out=OUT/'historical_head.pth'
 if out.is_file():
  a=torch.load(out,map_location='cpu',weights_only=True)
  assert a['labels']==LABELS
  return a
 m=pd.read_csv(OLD)
 old=Path(m[m.scenario_label.eq('0p0')].iloc[0].dataset_path)
 df=pd.read_csv(old/'infos.csv',dtype=str,keep_default_na=False)
 df=df[df.dataset!='inference']
 ext=pd.read_csv(EXT,dtype=str,keep_default_na=False)
 assert len(df)==1951 and len(ext)==75
 names=[old/n for n in df.name]+[EXT_IMAGES/n for n in ext.name]
 raw_labels=df.raw_label.tolist()+ext.raw_label.tolist()
 yy=np.array([LABELS.index(recode(l)) for l in raw_labels])
 counts=np.bincount(yy,minlength=4)
 assert (counts>0).all(),counts
 print('SOURCE_CLASSES',dict(zip(LABELS,counts.tolist())),flush=True)
 model=Model4(checkpoint).to(device)
 model.backbone.eval()
 for x in model.backbone.parameters():x.requires_grad_(False)
 images=ft.load_samples(names)
 feats=[]
 with torch.no_grad():
  for start in range(0,len(yy),96):
   batch=images[start:start+96].float().to(device)/255.0
   z=model.backbone((batch-ft.MEAN.to(device))/ft.STD.to(device)).flatten(1)
   feats.append(z.cpu())
 feats=torch.cat(feats).to(device)
 targets=torch.tensor(yy,dtype=torch.long,device=device)
 head=model.head
 optim=torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=1e-4)
 weights=torch.tensor([1/counts[y] for y in yy],dtype=torch.float32,device=device)
 for epoch in range(40):
  order=torch.multinomial(weights,num_samples=len(yy),replacement=True)
  for chunk in order.split(128):
   optim.zero_grad(set_to_none=True)
   logits=head(feats[chunk])
   loss=F.cross_entropy(logits,targets[chunk])
   loss.backward();optim.step()
  if epoch%10==0:
   with torch.no_grad():
    preds=head(feats).argmax(1);per={c:round(float((preds[targets==i]==i).float().mean()),3) for i,c in enumerate(LABELS)}
    print('SOURCE_HEAD',epoch,'balanced_train_accuracy',per,flush=True)
 state={'labels':LABELS,'source_checkpoint':str(checkpoint),'state':{k:v.cpu() for k,v in head.state_dict().items()},
        'n_historical':len(yy),'counts':counts.tolist(),'head_training_epochs':40}
 torch.save(state,out)
 return state

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--epochs',type=int,default=22)
 p.add_argument('--patience',type=int,default=6)
 args=p.parse_args()
 OUT.mkdir(exist_ok=True)
 (OUT/'runs').mkdir(exist_ok=True)
 folds=pd.read_csv(SPLITS)
 assert len(folds)==10
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 torch.set_num_threads(4)
 ft.init_seed(42)
 source=train_source_head(ft.CHECKPOINT,device)
 provenance={'task':TASK,'source_checkpoint':str(ft.CHECKPOINT),'source_sha256':ft.hashfile(ft.CHECKPOINT),
  'head_initialization':'trained ONLY from 2026 historical images on pretrained source encoder',
  'fine_tuning':'Quebec only, 10 folds, 80/10/10 grouped',
  'loss':'CE on Normal and NotNormal logits only during Quebec tune, Wax/Tube rows fixed',
  'note':'No Quebec wax/tube positive samples; must assess Wax/Tube on independent external held-out sets.',
  'source_head_counts':source['counts'],'source_head_epochs':source['head_training_epochs'],
  'fold_split_sha':ft.hashfile(SPLITS),'clinical_review_pending':True}
 (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
 print('FOURCLASS_FINE_TUNING_START',device,flush=True)
 for row in folds.itertuples():
  k=int(row.fold)
  df=pd.read_csv(Path(row.dataset_path)/'infos.csv',dtype=str,keep_default_na=False)
  assert len(df)==243 and set(df.label)=={'Normal','NotNormal'}
  assert df.groupby('subject_id').group.nunique().max()==1
  names=df.name.tolist()
  images=ft.load_samples([Path(row.dataset_path)/name for name in names])
  yy=df.label.map({'Normal':0,'NotNormal':1}).astype(int).to_numpy()
  for mode in ft.MODES:
   target=OUT/'runs'/f'fold{k:02d}_{mode}'
   if (target/'done.json').exists():continue
   target.mkdir(exist_ok=True)
   ft.init_seed(43000+k)
   loaders={}
   for group in ('train','valid','test'):
    idx=np.flatnonzero(df.group.to_numpy()==group)
    dataset=ft.ImageSet(images[idx],yy[idx],augment=group=='train')
    if group=='train':
     counts=np.bincount(yy[idx],minlength=2)
     assert counts.min()>0
     weights=torch.tensor([1/counts[v] for v in yy[idx]],dtype=torch.double)
     sampling=WeightedRandomSampler(weights,len(idx),replacement=True)
     dl=DataLoader(dataset,batch_size=32,sampler=sampling)
    else:dl=DataLoader(dataset,batch_size=32,shuffle=False)
    loaders[group]=(dl,idx)
   model=Model4(ft.CHECKPOINT).to(device)
   model.head.load_state_dict(source['state'])
   lr=ft.apply_freeze(model,mode)
   opt=torch.optim.AdamW(filter(lambda x:x.requires_grad,model.parameters()),lr=lr,weight_decay=1e-4)
   best=(-float('inf'),float('inf'))
   best_epoch=-1;best_state=None;history=[]
   for epoch in range(args.epochs):
    model.train()
    if mode=='linear_head':model.backbone.eval()
    if mode=='last_block':model.backbone[:7].eval()
    losses=[]
    for x,y,_ in loaders['train'][0]:
     x=x.to(device);y=y.to(device)
     opt.zero_grad(set_to_none=True)
     if mode=='linear_head':
      with torch.no_grad():emb=model.backbone(x).flatten(1)
      logits=model.head(emb)
     else:logits=model(x)
     loss=F.cross_entropy(logits[:,:2],y)
     loss.backward()
     # Head rows for Wax and Tube get zero gradient and remain fixed.
     if model.head.weight.grad is not None:model.head.weight.grad[2:]=0
     if model.head.bias.grad is not None:model.head.bias.grad[2:]=0
     opt.step();losses.append(float(loss.item()))
    val=evaluate(model,loaders['valid'][0],device)
    score=(val['mcc'],-val['brier'])
    if score>best:
     best=score;best_epoch=epoch
     best_state={key:v.detach().cpu().clone() for key,v in model.state_dict().items()}
    history.append({'epoch':epoch,'loss':float(np.mean(losses)),**metrics_scalar(val)})
    print('EPOCH',k,mode,epoch,'valid_mcc',round(val['mcc'],3),'sens',round(val['sens'],3),flush=True)
    if epoch-best_epoch>=args.patience:break
   model.load_state_dict(best_state)
   valid=evaluate(model,loaders['valid'][0],device)
   test=evaluate(model,loaders['test'][0],device)
   torch.save({'source_checkpoint':str(ft.CHECKPOINT),'source_4class_head':str(OUT/'historical_head.pth'),
      'mode':mode,'fold':k,'best_epoch':best_epoch,'classes':LABELS,'state':best_state},target/'best_checkpoint.pth')
   pd.DataFrame(history).to_csv(target/'training_curve.csv',index=False)
   for group,met in (('valid',valid),('test',test)):
    idx=loaders[group][1]
    frame=pd.DataFrame({'name':[names[idx[j]] for j in met['index']],
      'true_label':[LABELS[v] for v in met['truth']],
      'pred_label':[LABELS[v] for v in met['pred']],
      **{'p_'+LABELS[i]:met['prob'][:,i] for i in range(4)}})
    frame.to_csv(target/(group+'_predictions.csv'),index=False)
   result={'fold':k,'mode':mode,'best_epoch':best_epoch,'valid':metrics_scalar(valid),
      'test':metrics_scalar(test),'n_train':int(row.train_n),'time':time.time()}
   (target/'done.json').write_text(json.dumps(result,indent=2)+'\n')
   done=list((OUT/'runs').glob('*/done.json'))
   (OUT/'status.json').write_text(json.dumps({'state':'running','done':len(done),'total':30,'fold':k,'mode':mode,
     'last':result,'time':time.time()},indent=2)+'\n')
   print('DONE',k,mode,'valid_mcc',round(valid['mcc'],3),'test_mcc',round(test['mcc'],3),flush=True)
   del model
   if torch.cuda.is_available():torch.cuda.empty_cache()
 done=list((OUT/'runs').glob('*/done.json'))
 (OUT/'status.json').write_text(json.dumps({'state':'completed' if len(done)==30 else 'partial',
    'done':len(done),'total':30,'time':time.time()},indent=2)+'\n')
 print('FOURCLASS_COMPLETE',len(done),flush=True)
if __name__=='__main__':main()
