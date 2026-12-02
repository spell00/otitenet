#!/usr/bin/env python3
from pathlib import Path
import pandas as pd,csv
from PIL import Image,ImageDraw,ImageFont
from sklearn.metrics import matthews_corrcoef
ROOT=Path('/home/simon/otitenet')
OUT=ROOT/'paper_outputs/otitenet_v2_hpo_cv10_stratified_pooled_20261103/error_review_trial01_folds1-3'
OUT.mkdir(exist_ok=True)
p=next((ROOT/'logs/progresses/otitenet_v2_hpo_cv10_binary_stratified_20261103/csv').glob('*repeat_progress.csv'))
progress=pd.read_csv(p); done=progress[progress.event=='repeat_completed'].sort_values('repeat_index')
print('COMPLETED_FOLDS',done.repeat_index.tolist(),flush=True)
qc=pd.read_csv(ROOT/'data/perforation_v4_20261101/quebec_targets_binary_benignwax_tube_20261102.csv',dtype=str,keep_default_na=False).set_index('image')
infos=pd.read_csv(ROOT/'data/otitenet_v2_hpo_cv10_stratified_20261103/binary/support_0p1/fold01/infos.csv',dtype=str).set_index('name')
def id_for(name):
 parts=name.split('-')
 return '-'.join(parts[:2]) if len(parts)>=2 else name[:12]
fontpath='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
bold='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
font=ImageFont.truetype(fontpath,15);small=ImageFont.truetype(fontpath,13)
titlefont=ImageFont.truetype(bold,27);boldfont=ImageFont.truetype(bold,15)
data=[]
for z in done.itertuples():
 for group in ('valid','test'):
  pred=pd.read_csv(ROOT/str(z.run_dir)/(group+'_predictions.csv'))
  for row in pred[pred.label!=pred.pred].itertuples():
   q=qc.loc[row.name]
   item={'dataset':group,'fold':int(z.repeat_index),'case':id_for(row.name),
         'filename':row.name,'patient_id':str(infos.loc[row.name,'subject_id']),
         'error_type':'FP' if row.label=='Normal' else 'FN',
         'true_label':row.label,'prediction':row.pred,
         'p_NotNormal':round(float(row.probs_NotNormal),4),
         'original_label':q.original_label,'diagnostic_5classes':q.diagnostic_5classes,
         'clinical_note':q.clinical_note,'decision':q.decision,
         'review_flags':q.review_flags,
         'image_path':str(ROOT/'data/quebec_circle_square_v2_20261103/images_512'/row.name)}
   data.append(item)
pd.DataFrame(data).to_csv(OUT/'error_details.csv',index=False)
def create(group,ncol=4):
 examples=[x for x in data if x['dataset']==group]
 cols=ncol
 rows=(len(examples)+cols-1)//cols
 tile_w=228;tile_h=273
 margin=22;heading=110
 im=Image.new('RGB',(cols*tile_w+2*margin,heading+rows*tile_h+margin),'#f7f7f7')
 draw=ImageDraw.Draw(im)
 draw.text((margin,14),f'OTITENET V2 | {group.upper()} errors',fill='#181818',font=titlefont)
 draw.text((margin,54),f'Trial 1, 10% support | CV folds 1-3 | {len(examples)} errors',fill='#555',font=font)
 draw.text((margin,76),'FP: Normal classified NotNormal   FN: NotNormal classified Normal',fill='#555',font=small)
 for i,item in enumerate(examples):
  x=margin+(i%cols)*tile_w;y=heading+(i//cols)*tile_h
  filepath=item['image_path']
  src=Image.open(filepath).convert('RGB')
  src.thumbnail((206,201))
  p=Image.new('RGB',(210,205),'#dedede');p.paste(src,((210-src.width)//2,(205-src.height)//2))
  im.paste(p,(x,y))
  color='#b63838' if item['error_type']=='FN' else '#a36d0a'
  draw.rectangle((x,y,x+209,y+204),outline=color,width=3)
  draw.text((x+2,y+210),f'Fold {item["fold"]}  {item["case"]}   {item["error_type"]}',fill=color,font=boldfont)
  draw.text((x+2,y+231),f'True {item["true_label"]}',fill='#292929',font=small)
  draw.text((x+2,y+249),f'P(NotNormal)={item["p_NotNormal"]:.2f}',fill='#292929',font=small)
 f=OUT/(group+'_errors_contact_sheet.png')
 im.save(f,optimize=True)
 print('CREATED',f,'size',f.stat().st_size,'resolution',im.size,flush=True)
for group in ('valid','test'):create(group)
print('ERROR_CSV',OUT/'error_details.csv', 'N',len(data),flush=True)
