import os
os.environ['OPENBLAS_NUM_THREADS']='4'
os.environ['OMP_NUM_THREADS']='4'
os.environ['NUMBA_NUM_THREADS']='4'
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import umap, unicodedata
R=Path('/home/simon/otitenet')
D=R/'data/otitenet_v2_hpo_cv10_stratified_20261103/binary/support_0p8/fold01'
P=R/'paper_outputs/otitenet_figure3_pca_umap_trial06_20261105'
O=R/'paper_outputs/otitenet_raw_normalized_vs_arcface_20261109'
O.mkdir(parents=True,exist_ok=True)
f=pd.read_csv(P/'figure3_coordinates_RESTRICTED.csv',keep_default_na=False)
assert len(f)==2254
mu=np.array([.485,.456,.406],dtype='float32')
sd=np.array([.229,.224,.225],dtype='float32')
X=np.empty((len(f),12288),dtype='float32')
for i,name in enumerate(f.name):
 with Image.open(D/name) as im: rgb=np.asarray(im.convert('RGB').resize((64,64),resample=Image.Resampling.BILINEAR),dtype='float32')/255.0
 X[i]=((rgb-mu)/sd).reshape(-1)
 if i%500==0: print('LOADED',i,flush=True)
X=StandardScaler().fit_transform(X)
Y=PCA(n_components=40,svd_solver='randomized',random_state=42).fit_transform(X)
del X
print('PCA completed',flush=True)
Z=umap.UMAP(n_neighbors=30,min_dist=.15,random_state=42,transform_seed=42,n_jobs=1).fit_transform(Y)
print('UMAP completed',flush=True)
np.save(O/'normalized_pixels_umap_coordinates.npy',Z)
f['umap_raw_1']=Z[:,0];f['umap_raw_2']=Z[:,1]
f.drop(columns=['subject_id','name']).to_csv(O/'plot_data_no_names.csv',index=False)
def norm(s):return ''.join(c for c in unicodedata.normalize('NFKD',str(s).lower()) if not unicodedata.combining(c))
def category(raw):
 k=norm(raw)
 if k in ('normal','tympan normal'):return 'Normal'
 if 'wax' in k or 'cerumen' in k:return 'Cerumen / wax'
 if k in ('tube','earventulation') or 'aerateur' in k:return 'Tympanostomy tube'
 if 'chronic' in k or 'chornic' in k:return 'Chronic otitis media'
 if k=='aom' or 'otite moyenne aigue' in k:return 'Acute otitis media'
 if 'effusion' in k or 'seromuqueuse' in k:return 'Serous otitis / OME'
 if 'scleros' in k or 'skleros' in k:return 'Tympanosclerosis / myringosclerosis'
 if 'extern' in k or 'otomycos' in k:return 'Otitis externa'
 if 'perforation' in k:return 'Tympanic perforation'
 return 'Other'
f['cat']=f.raw_label.map(category)
src={'United States':'#3273a6','Türkiye':'#D98F34','Chile':'#399678','DeepORL':'#9966A4','CSOM/perforation':'#7B8191','Québec':'#C94855'}
cats=dict(zip(['Normal','Cerumen / wax','Tympanosclerosis / myringosclerosis','Chronic otitis media','Tympanostomy tube','Serous otitis / OME','Acute otitis media','Otitis externa','Tympanic perforation','Other'],['#3d5568','#f2b331','#a070ae','#c56a55','#78aa91','#7aaed1','#367ca5','#278a7a','#c94855','#777e88']))
def draw(ax,xy,labels,palette):
 srcs=f.source.values
 for label,color in palette.items():
  ix=(labels==label)&(srcs!='Québec')
  if ix.any():ax.scatter(xy[ix,0],xy[ix,1],s=10,c=color,alpha=.46,edgecolors='none',rasterized=True)
 for g,m,size in [('train','o',17),('valid','s',25),('test','D',25)]:
  for label,color in palette.items():
   ix=(labels==label)&(srcs=='Québec')&(f.group.values==g)
   if ix.any():ax.scatter(xy[ix,0],xy[ix,1],s=size,c=color,marker=m,alpha=.9,edgecolors='black',linewidths=.4,rasterized=True)
 ax.set_xlabel('UMAP 1');ax.set_ylabel('UMAP 2');ax.grid(alpha=.14)
fig,axes=plt.subplots(3,2,figsize=(13,12),dpi=180)
b=f[['UMAP_post_1','UMAP_post_2']].to_numpy()
groups=[(f.source.values,src,'source dataset'),(f.cat.values,cats,'source-reported condition'),(f.label.values,{'Normal':'#3273a6','NotNormal':'#C94855'},'binary classification')]
for i,(labels,palette,text) in enumerate(groups):
 for j,xy in enumerate((Z,b)):
  ax=axes[i,j];draw(ax,xy,labels,palette)
  ax.set_title(('ACE'[i] if j==0 else 'BDF'[i])+'  '+('Normalized pixels' if j==0 else 'Fine-tuned ArcFace (same UMAP coordinates)')+' | '+text,loc='left',weight='bold',fontsize=10)
fig.suptitle('OtiteNet: normalized RGB pixels vs learned embeddings',weight='bold',fontsize=16)
for i,(labels,palette,text) in enumerate(groups):
 handles=[Line2D([],[],marker='o',linestyle='',color=color,markersize=6,label=label) for label,color in palette.items()]
 fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.205-.063*i),ncol=5,frameon=False,fontsize=7.7)
fig.text(.5,.018,'Same 2,254 images. A/C/E: standardized 64 x 64 RGB pixels, PCA(40) + UMAP. B/D/F: original fitted-model coordinates, unchanged.',ha='center',fontsize=8.6)
plt.subplots_adjust(left=.07,right=.97,top=.93,bottom=.35,hspace=.38,wspace=.2)
out=O/'Figure3_normalized_pixels_vs_original_BDF.png'
fig.savefig(out,dpi=200,bbox_inches='tight')
fig.savefig(O/'Figure3_normalized_pixels_vs_original_BDF.pdf',bbox_inches='tight')
print('FINISHED',out,flush=True)
