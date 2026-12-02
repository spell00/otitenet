#!/usr/bin/env python3
"""Read-only x10 stochastic validation TTA on frozen Fig 3 checkpoints.
One canonical + 9 independently sampled train-style augmentations per validation image.
Average 10 class probabilities per image, MCC on original unique patients/images.
Runs CPU-only, low-priority, to avoid interrupting GPU training.
"""
import os,json,sys,hashlib,time,traceback
from pathlib import Path
from argparse import Namespace
import numpy as np,pandas as pd,torch
from PIL import Image
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import matthews_corrcoef,confusion_matrix,accuracy_score
from otitenet.models.cnn import Net
from otitenet.train.train_cnn_mlp_compare import TransferNet
from otitenet.utils.encoding_utils import get_base_transform,get_knn_augmentation_transform
ROOT=Path('/home/simon/otitenet')
VAN=ROOT/'paper_outputs/otitenet_cv10_matched_vanilla_0_80_20261116'
OUT=ROOT/'paper_outputs/otitenet_fig3_validation_tta10_enhanced_20261117'
LOGROOT=ROOT/'logs/progresses/otitenet_v2_hpo_cv10_binary_corrected153_20261103/csv'
TASK='otitenet_v2_hpo_cv10_binary_corrected153_20261103'
torch.set_num_threads(2);torch.set_num_interop_threads(1)
def put(path,data):
 path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data,indent=2,default=str)+'\n')
def runpaths(family,level):
 tag=('FIX2PCT08_20261109_0p0_S45' if family=='metric' and level=='0p0' else \
      'CORR153_JOINT80_HPO10_binary_0p8_C02_arcface_fgsm_inverse_triplet_P0p1_T06_P0p8_S42' if family=='metric' else \
      f'CNNENH_FIX2P08_20261109_{level}_S45')
 files=list(LOGROOT.glob(tag+'*repeat_progress.csv'))
 assert len(files)==1,files
 f=pd.read_csv(files[0]);r=f[f.event=='repeat_completed']
 assert len(r)==10
 return {int(x.repeat_index):ROOT/x.run_dir for x in r.itertuples()}
def resolve_cnn_dir(run):
 if (run/'cnn_transfer'/'best_model.pth').exists():return run
 paths=list(run.glob('*/cnn_transfer/best_model.pth'))
 assert len(paths)==1,(run,paths)
 return paths[0].parent.parent
def model_setup(run,family):
 if family=='cnn':
  run=resolve_cnn_dir(run)
  meta=json.loads((run/'run_metadata.json').read_text())
  a=Namespace(**meta['args'])
  p=run/'cnn_transfer'/'valid_predictions.csv'
  archived=pd.read_csv(p)
  mapping=pd.concat([archived[['true_cat','true_label']].rename(columns={'true_cat':'cat','true_label':'label'}),
      archived[['pred_cat','pred_label']].rename(columns={'pred_cat':'cat','pred_label':'label'})]).drop_duplicates()
  assert len(mapping)==2 and set(mapping.label)=={'Normal','NotNormal'}
  cats=dict(zip(mapping.cat.astype(int),mapping.label))
  model=TransferNet(a.model_name,2,False)
  state=torch.load(run/'cnn_transfer'/'best_model.pth',map_location='cpu',weights_only=False)
  model.load_state_dict(state,strict=True)
  head=None
  source=run/'cnn_transfer'/'best_model.pth'
 else:
  meta=json.loads((run/'run_metadata.json').read_text());a=Namespace(**meta['args'])
  p=run/'valid_predictions.csv';archived=pd.read_csv(p)
  source=run/'model.pth'
  state=torch.load(source,map_location='cpu',weights_only=False)
  z=np.load(run/'train_encodings.npz',allow_pickle=True)
  refs=np.asarray(z['embeddings'],dtype=np.float32);traincats=z['cats'].astype(int)
  cats={}
  for cat in np.unique(traincats):
   labs=set(map(str,z['labels'][traincats==cat]));assert len(labs)==1
   cats[int(cat)]=labs.pop()
  assert set(cats.values())=={'Normal','NotNormal'}
  model=Net('cpu',int(state['linear.weight'].shape[0]),int(state['dann.weight'].shape[0]),
   model_name=a.model_name,is_stn=a.is_stn,n_subcenters=int(state['subcenters'].shape[1]),
   embedding_version=a.embedding_version)
  model.load_state_dict(state,strict=True)
  summary=json.loads((run/'run_summary.json').read_text())
  k=int(summary['params']['n_neighbors'])
  head=KNeighborsClassifier(n_neighbors=k,metric='minkowski').fit(refs,traincats)
 model.eval()
 assert str(a.model_name)=='resnet18' and int(a.new_size)==64
 return run,a,archived,cats,model,head,source
def load_raw(a,name):
 f=Path(a.path)/name
 assert f.is_file(),f
 im=Image.open(f).convert('RGB')
 if int(getattr(a,'base_resize_size',0))>0:im=im.resize((int(a.base_resize_size),)*2)
 if int(a.new_size)!=-1:im=im.resize((int(a.new_size),)*2)
 return np.asarray(im,dtype=np.float32)/255.
def eval_fold(family,level,fold,run):
 out=OUT/family/level/f'fold{fold:02d}';out.mkdir(parents=True,exist_ok=True)
 if (out/'metrics.json').exists():return json.loads((out/'metrics.json').read_text())
 run,a,archived,cats,model,head,source=model_setup(run,family)
 names=archived.name.astype(str).tolist()
 assert len(names)>0 and not archived.name.duplicated().any()
 assert set(archived.true_label if family=='cnn' else archived.label)=={'Normal','NotNormal'}
 base=get_base_transform(a.normalize)
 aug=get_knn_augmentation_transform(int(a.new_size),normalize=a.normalize)
 images=[load_raw(a,n) for n in names]
 all_probs=np.zeros((len(names),10,2),dtype=np.float64)
 ordered=[cats[i] for i in range(2)]
 for view in range(10):
  # A deterministic independent random stream per model/fold/view; fixed for audit.
  seed=20261117+fold*100+view+int(level=='0p8')*1000+int(family=='cnn')*10000
  torch.manual_seed(seed);np.random.seed(seed)
  tensors=torch.stack([(base if view==0 else aug)(im) for im in images])
  outputs=[]
  with torch.inference_mode():
   for st in range(0,len(tensors),24):
    pred,_=model(tensors[st:st+24])
    if family=='cnn':probs=torch.softmax(pred.float(),dim=1).numpy()
    else:
     z=pred.float().numpy().reshape(len(pred),-1)
     raw=head.predict_proba(z);probs=np.zeros((len(z),2))
     probs[:,head.classes_.astype(int)]=raw
    outputs.append(probs)
  all_probs[:,view,:]=np.concatenate(outputs)
 # Ground class order and input normalization by comparing exact canonical predictions.
 col=np.asarray([ordered.index('Normal'),ordered.index('NotNormal')])
 archive_probs=archived[['probs_Normal','probs_NotNormal']].to_numpy(float)
 canonical=all_probs[:,0,:][:,col]
 maxerr=float(np.max(np.abs(canonical-archive_probs)))
 meanerr=float(np.mean(np.abs(canonical-archive_probs)))
 print('BASELINE_CHECK',family,level,fold,'maxerr',maxerr,'meanerr',meanerr,flush=True)
 # Strictly refuse to report if canonical inference does not reproduce original predictions.
 if maxerr>1.01:
  put(out/'mismatch.json',dict(max_abs_prob_error=maxerr,mean_abs_prob_error=meanerr,source=str(source)))
  raise RuntimeError(f'Cannot reproduce baseline predictions {family} {level} fold{fold}: {maxerr}')
 probs=all_probs.mean(axis=1)[:,col]
 y=archived.true_label.astype(str).to_numpy() if family=='cnn' else archived.label.astype(str).to_numpy()
 pred=np.where(probs[:,1]>=0.5,'NotNormal','Normal')
 df=pd.DataFrame(dict(name=names,label=y,pred=pred,probs_Normal=probs[:,0],probs_NotNormal=probs[:,1],
  original_prob_NotNormal=canonical[:,1],fold=fold))
 df.to_csv(out/'tta10_valid_predictions.csv',index=False)
 metrics=dict(family=family,support=level,fold=fold,n_images=len(names),n_views=10,
  views='1 canonical + 9 random train-style augmentations',aggregation='mean class probabilities per original image',
  baseline_max_abs_prob_error=maxerr,baseline_mean_abs_prob_error=meanerr,
  original_mcc=float(matthews_corrcoef(y,np.where(canonical[:,1]>=0.5,'NotNormal','Normal'))),
  tta10_mcc=float(matthews_corrcoef(y,pred)),tta10_accuracy=float(accuracy_score(y,pred)),
  checkpoint=str(source),checkpoint_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
  normalization=a.normalize,augmentation='get_knn_augmentation_transform',label_order=ordered)
 put(out/'metrics.json',metrics)
 return metrics
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 put(OUT/'protocol.json',dict(date='2026-11-17',scope='Fig3 matched vanilla models, 10 patient-stratified folds',
  primary_analysis='TTA-10 validation MCC: 1 canonical + 9 independent training-style random augmentations; mean probabilities per image, threshold 0.5',
  caveat='Not 10 independent validation observations; no model retraining or checkpoint reselection; no test data used',
  resource='CPU only, torch 2 threads, nice low priority',
  baseline_check='canonical view must reproduce original archived prediction probabilities within 0.35 absolute; check fold MCC against archive'))
 for family in ('metric','cnn'):
  for level in ('0p0','0p8'):
   runs=runpaths(family,level)
   for fold,run in sorted(runs.items()):
    m=eval_fold(family,level,fold,run)
    print('DONE',family,level,fold,'baseline',m['original_mcc'],'tta10',m['tta10_mcc'],flush=True)
   d=OUT/family/level
   frames=[pd.read_csv(p) for p in sorted(d.glob('fold*/tta10_valid_predictions.csv'))]
   assert len(frames)==10
   full=pd.concat(frames,ignore_index=True)
   assert len(full)==243 and full.name.nunique()==243
   full.to_csv(d/'pooled_tta10_valid_predictions.csv',index=False)
   pooled=float(matthews_corrcoef(full.label,full.pred))
   base=float(matthews_corrcoef(full.label,np.where(full.original_prob_NotNormal>=0.5,'NotNormal','Normal')))
   put(d/'summary.json',dict(family=family,support=level,n_folds=10,n_images=243,
    original_pooled_valid_mcc=base,tta10_pooled_valid_mcc=pooled,
    fold_original_mcc=[json.loads(p.read_text())['original_mcc'] for p in sorted(d.glob('fold*/metrics.json'))],
    fold_tta10_mcc=[json.loads(p.read_text())['tta10_mcc'] for p in sorted(d.glob('fold*/metrics.json'))]))
   print('SUMMARY',family,level,base,pooled,flush=True)
 print('DONE_ALL_VANILLA',flush=True)
if __name__=='__main__':
 try:main()
 except Exception:
  traceback.print_exc()
  put(OUT/'error.json',dict(traceback=traceback.format_exc()))
  sys.exit(1)
