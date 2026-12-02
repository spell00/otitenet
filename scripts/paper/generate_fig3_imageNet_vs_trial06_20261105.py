#!/usr/bin/env python3
"""OtiteNet manuscript Figure 3: one common image set, ImageNet vs Trial06/fold01.
All labels/sources from frozen CV10 manifest, no simulated data. All 243 target
images plotted; target training points are descriptive and not out-of-fold.
"""
import os,sys,json,hashlib
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
os.environ['NUMBA_NUM_THREADS']='2'
import numpy as np
import pandas as pd
import torch
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import colors
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

R=Path('/home/simon/otitenet')
sys.path.insert(0,str(R/'src'))
from otitenet.models.cnn import Net
from otitenet.utils.encoding_utils import get_base_transform
from torchvision.models import ResNet18_Weights
import umap

SEED=42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(2)
D=R/'data/otitenet_v2_hpo_cv10_stratified_20261103/binary/support_0p8/fold01'
OUT=R/'paper_outputs/otitenet_figure3_pca_umap_trial06_20261105'
OUT.mkdir(exist_ok=True,parents=True)
META=R/'logs/otitenet_v2_hpo_cv10_binary_corrected153_20261103/a0eb94d2-e768-4b3f-9441-c0f8fd4cb58d/run_metadata.json'
CKPT=META.parent/'model.pth'
args=json.loads(META.read_text())['args']
assert args['embedding_version']=='penultimate_v2'
assert args['model_name']=='resnet18' and args['normalize']=='yes'
assert int(args['new_size'])==64 and int(args['is_stn'])==0
assert int(args['n_calibration'])==193
frame=pd.read_csv(D/'infos.csv',keep_default_na=False,dtype=str)
sources={
'Banque_Calaman_USA_2020_trie_CM':'United States',
'Banque_Comert_Turquie_2020_jpg':'Türkiye',
'Banque_Viscaino_Chili_2020':'Chile',
'DeepORL':'DeepORL',
'perforation-CSOM':'CSOM/perforation',
'inference':'Québec',
}
df=frame.loc[frame['dataset'].isin(sources)].copy()
df['source']=df['dataset'].map(sources)
assert df['name'].is_unique,(len(df),df.name.nunique())
assert len(df)==2254,len(df)
assert (df.source=='Québec').sum()==243
counts=df.source.value_counts().to_dict()
assert counts=={'Türkiye':948,'Chile':720,'United States':268,'Québec':243,'DeepORL':68,'CSOM/perforation':7},counts
paths=[D/name for name in df.name]
assert all(p.is_file() for p in paths),'some frozen-manifest images are missing'
df['image_role']=np.where(df.source=='Québec',df['group'],'historical')
# Actual model uses 64x64 images with ImageNet normalization.
trans=get_base_transform('yes')
def input_tensor(p):
 with Image.open(p) as im:
  im=im.convert('RGB').resize((64,64),resample=Image.Resampling.BILINEAR)
  return trans(np.asarray(im,dtype=np.uint8))
device='cuda' if torch.cuda.is_available() else 'cpu'
print('DEVICE',device,'N',len(df),'SOURCE_COUNTS',counts,flush=True)
# Net uses torchvision ResNet18_Weights.DEFAULT on construction.
state=torch.load(CKPT,map_location='cpu',weights_only=False)
nclasses=int(state['linear.weight'].shape[0])
nbatches=int(state['dann.weight'].shape[0])
nsubcenters=int(state['subcenters'].shape[1])
print('MODEL',nclasses,nbatches,nsubcenters,'CHECKPOINT',CKPT,flush=True)
def instantiate():
 return Net(device,nclasses,nbatches,model_name='resnet18',is_stn=0,
            n_subcenters=nsubcenters,embedding_version='penultimate_v2').to(device).eval()
net=instantiate()
features_before=[]
features_after=[]
batch_size=64
with torch.inference_mode():
 for start in range(0,len(paths),batch_size):
  bs=torch.stack([input_tensor(p) for p in paths[start:start+batch_size]]).to(device)
  xb,_=net(bs)
  features_before.append(xb.float().cpu().numpy())
  if start%512==0:print('ENCODE_PRE',start,'/',len(paths),flush=True)
pre=np.concatenate(features_before)
del net
if device=='cuda':torch.cuda.empty_cache()
trained=instantiate()
trained.load_state_dict(state,strict=True)
del state
with torch.inference_mode():
 for start in range(0,len(paths),batch_size):
  bs=torch.stack([input_tensor(p) for p in paths[start:start+batch_size]]).to(device)
  with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
   xa,_=trained(bs)
  features_after.append(xa.float().cpu().numpy())
  if start%512==0:print('ENCODE_POST',start,'/',len(paths),flush=True)
post=np.concatenate(features_after)
assert pre.shape==post.shape==(2254,512)
assert np.isfinite(pre).all() and np.isfinite(post).all()
df['manifest_index']=np.arange(len(df))
df[['dataset','name','label','group','subject_id','source','image_role','manifest_index']].to_csv(
    OUT/'figure3_source_metadata_RESTRICTED.csv',index=False)
np.savez_compressed(OUT/'figure3_feature_matrices_RESTRICTED.npz',
    features_imagenet=pre,features_trial06_fold01=post)
coords={}
metrics={}
for tag,X in [('imagenet',pre),('trial06',post)]:
 Xz=StandardScaler().fit_transform(X).astype(np.float32)
 pca50=PCA(n_components=50,random_state=SEED).fit(Xz)
 Xp=pca50.transform(Xz)
 pca2=Xp[:,:2]
 print('PCA',tag,'variance',pca50.explained_variance_ratio_[:2],flush=True)
 u=umap.UMAP(n_neighbors=30,min_dist=0.15,n_components=2,metric='euclidean',
             random_state=SEED,transform_seed=SEED,n_jobs=1)
 um=u.fit_transform(Xp[:,:40])
 coords[tag]={'pca':pca2,'umap':um}
 metrics[tag]={
  'pca_explained_variance_ratio_first_two':pca50.explained_variance_ratio_[:2].tolist(),
  'silhouette_source_standardized_features':float(silhouette_score(Xz,df.source.values,
                                                         metric='euclidean',sample_size=None)),
 }
 print('UMAP',tag,'n=',len(um), 'silhouette=',metrics[tag]['silhouette_source_standardized_features'],flush=True)
df['PCA_pre_PC1']=coords['imagenet']['pca'][:,0]
df['PCA_pre_PC2']=coords['imagenet']['pca'][:,1]
df['UMAP_pre_1']=coords['imagenet']['umap'][:,0]
df['UMAP_pre_2']=coords['imagenet']['umap'][:,1]
df['PCA_post_PC1']=coords['trial06']['pca'][:,0]
df['PCA_post_PC2']=coords['trial06']['pca'][:,1]
df['UMAP_post_1']=coords['trial06']['umap'][:,0]
df['UMAP_post_2']=coords['trial06']['umap'][:,1]
df.drop(columns=['manifest_index']).to_csv(OUT/'figure3_coordinates_RESTRICTED.csv',index=False)

# Unmistakably mark the local support cohort vs the held-out Quebec images.
palette={'United States':'#3273a6','Türkiye':'#D98F34','Chile':'#399678',
         'DeepORL':'#9966A4','CSOM/perforation':'#7B8191','Québec':'#C94855'}
order=['United States','Türkiye','Chile','DeepORL','CSOM/perforation','Québec']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':12,
    'axes.labelsize':10,'figure.facecolor':'white','savefig.facecolor':'white',
    'axes.spines.top':False,'axes.spines.right':False,
    'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
fig,axes=plt.subplots(2,2,figsize=(12.7,10.2),layout='constrained')
for row,tag in enumerate(('imagenet','trial06')):
 for col,method in enumerate(('pca','umap')):
  ax=axes[row,col]
  xy=coords[tag][method]
  for src in order[:-1]:
   idx=np.flatnonzero(df.source.values==src)
   ax.scatter(xy[idx,0],xy[idx,1],s=13,alpha=0.56,c=palette[src],
         marker='o',rasterized=True,linewidths=0,zorder=2)
  qc=df.source.values=='Québec'
  train=qc & (df.group.values=='train')
  held=qc & (df.group.values!='train')
  ax.scatter(xy[train,0],xy[train,1],s=22,c=palette['Québec'],alpha=0.65,
      marker='o',edgecolors='white',linewidths=0.25,rasterized=True,zorder=3)
  ax.scatter(xy[held,0],xy[held,1],s=35,c=palette['Québec'],alpha=0.95,
      marker='D',edgecolors='black',linewidths=0.48,rasterized=True,zorder=4)
  letter='ABCD'[row*2+col]
  if method=='pca':
   var=metrics[tag]['pca_explained_variance_ratio_first_two']
   ax.set_xlabel(f'PC 1 ({var[0]*100:.1f}% variance)')
   ax.set_ylabel(f'PC 2 ({var[1]*100:.1f}% variance)')
  else:ax.set_xlabel('UMAP 1');ax.set_ylabel('UMAP 2')
  ax.set_title(f'{letter}  {("ImageNet pretrained" if row==0 else "Trial 6, fold 1 fine-tuned")} · {method.upper()}',
               loc='left',weight='bold',pad=11)
  ax.grid(alpha=.12,color='#666666',linewidth=.6)
  ax.tick_params(length=2.5,labelsize=8)
fig.suptitle('Dataset structure before and after otoscopic fine-tuning',
             fontsize=16,weight='bold')
legend=[
 Line2D([0],[0],linestyle='',marker='o',markersize=7,
        markerfacecolor=palette[x],markeredgecolor='none',label=f'{x} (n={counts[x]})')
 for x in order[:-1]
]
legend += [Line2D([0],[0],linestyle='',marker='o',markersize=8,
     markerfacecolor=palette['Québec'],markeredgecolor='white',label='Québec local support (n=193)'),
           Line2D([0],[0],linestyle='',marker='D',markersize=8,
     markerfacecolor=palette['Québec'],markeredgecolor='black',
     label='Québec held-out, validation + test (n=50)')]
fig.legend(handles=legend,loc='outside lower center',ncol=4,frameon=False,fontsize=9)
fig.savefig(OUT/'Figure3_PCA_UMAP_ImageNet_vs_Trial06_fold1.png',dpi=300,bbox_inches='tight')
fig.savefig(OUT/'Figure3_PCA_UMAP_ImageNet_vs_Trial06_fold1.pdf',bbox_inches='tight')
fig.savefig(OUT/'Figure3_PCA_UMAP_ImageNet_vs_Trial06_fold1.svg',bbox_inches='tight')
plt.close(fig)
manifest={
 'figure':'Figure 3','data_source':str(D/'infos.csv'),'n_all':len(df),
 'n_quebec':int(qc.sum()),'quebec_support_n':int(train.sum()),
 'quebec_holdout_n':int(held.sum()),'source_counts':counts,
 'model_checkpoint':str(CKPT),
 'checkpoint_sha256':hashlib.sha256(CKPT.read_bytes()).hexdigest(),
 'encoder':'ResNet18 penultimate 512-dimensional embeddings',
 'before':'ImageNet pretrained backbone, no otoscopic fine-tuning',
 'after':'ArcFace Trial 6 fold 1 checkpoint, single embedding space',
 'cv_note':'Illustrative fold1 projection; 193 Quebec points trained on this fold. 50 held out. Not out-of-fold 243 evaluation.',
 'pca':'StandardScaler then PCA(50); first 2 PCs displayed',
 'umap':'UMAP of first 40 standardized PCA scores; n_neighbors 30, min_dist 0.15, random_state 42',
 'metrics':metrics}
(OUT/'figure3_reproducibility.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
print('DONE',OUT,'counts',counts,flush=True)
