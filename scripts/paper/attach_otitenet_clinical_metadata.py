from pathlib import Path
import pandas as pd,json,re,unicodedata,hashlib,sys
R=Path('/home/simon/otitenet');D=R/'data/datasets/inference';OUT=R/'paper_outputs/drive_review_20261017/clinical_metadata';OUT.mkdir(exist_ok=True)
ref=pd.read_csv(R/'data/patient_inductive_v2/patient_inductive_v2_r1_cv1_train0p1_seed42/infos.csv')
names=ref[ref.dataset.eq('inference')].name.astype(str).tolist();assert len(names)==243
def norm(s):
 s=unicodedata.normalize('NFKD',str(s)).encode('ascii','ignore').decode().lower().strip()
 s=re.sub(r'\.(jpeg|jpg|png)$','',s);s=re.sub(r'^0+(\d)',r'\1',s);return s
def pid(s):
 z=re.search(r'(\d+)\s*$',str(s));return str(int(z[1])) if z else None
def npid(name):return str(int(re.match(r'^(\d+)-',name)[1]))
records={'master':[],'stage':[]}
master=D/'LOG_Entrainement_IA.xlsx'
m=pd.read_excel(master,sheet_name='MASTER',header=6).fillna('')
for idx,row in m.iterrows():
 p=pid(row.get('ID*',''))
 if not p:continue
 for ear in ['D','G']:
  image=str(row.get('ID image '+ear,'')).strip()
  if not re.match(r'^\d+-[DG]',image,re.I):continue
  if ear=='D':dx=row.get('Diagnostic  tympan D','');comment=row.get('Commentaire tympan D','');quality=row.get('Note sur la qualité de l’image tympan D','')
  else:dx=row.get('Diagnostic  tympan G','');comment=row.get('Commentaire  tympan G','');quality=row.get('Note sur la qualité de l’image tympan G','')
  records['master'].append(dict(patient_code=row.get('ID*',''),patient_id=p,ear=ear,image_id=image,diagnosis=dx,
      ear_comment=comment,general_comment=row.get('Commentaire',''),image_quality=quality,
      orl_rediscussion=row.get('Rediscussion ORL et médicin',''),source_workbook=master.name,source_sheet='MASTER',source_excel_row=int(idx)+8))
stage=D/'Log.IMAGES.TYMPANS.rapport_de_stage (2).xlsx'
m=pd.read_excel(stage,sheet_name='Feuil1').fillna('')
for idx,row in m.iterrows():
 p=pid(row.get('ID',''))
 if not p:continue
 for ear,suffix in [('D',''),('G','.1')]:
  image=str(row.get('ID image '+ear,'')).strip()
  if not re.match(r'^\d+-[DG]',image,re.I):continue
  records['stage'].append(dict(patient_code=row.get('ID',''),patient_id=p,ear=ear,image_id=image,
       diagnosis=row.get('Dx clinicien'+suffix,''),ear_comment=row.get('Commentaire'+suffix,''),
       inclusion_status=row.get('Unnamed: 1',''),source_workbook=stage.name,source_sheet='Feuil1',source_excel_row=int(idx)+2))
output=[]
for name in names:
 base=norm(name);series=re.sub(r'-\d+$','',base);one=dict(name=name,patient_id=npid(name))
 for source,items in records.items():
  exact=[x for x in items if norm(x['image_id'])==base and x['patient_id']==npid(name)]
  candidates=exact or [x for x in items if norm(x['image_id'])==series and x['patient_id']==npid(name)]
  rule='exact_normalized_stem' if exact else 'same_acquisition_series' if candidates else 'unmatched'
  one[source+'_match_rule']=rule;one[source+'_record_count']=len(candidates)
  one[source+'_records_json']=json.dumps(candidates,ensure_ascii=False,default=str)
  for field in ['diagnosis','ear_comment','general_comment','image_quality','orl_rediscussion','inclusion_status','patient_code','image_id','source_excel_row']:
   vals=[]
   for x in candidates:
    v=x.get(field,'')
    if str(v).strip() and v not in vals:vals.append(v)
   one[source+'_'+field]=vals[0] if len(vals)==1 else json.dumps(vals,ensure_ascii=False,default=str) if vals else ''
  one[source+'_ambiguous_records']=len(candidates)>1
 output.append(one)
data=pd.DataFrame(output);assert not data.name.duplicated().any();data.to_csv(OUT/'clinical_metadata_by_image.csv',index=False)
audit={'images':len(data),'mapping':'exact normalized image stem, otherwise same acquisition stem after removal of final numeric frame suffix; no diagnosis match by patient ID alone',
       'workbooks':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [master,stage]},
       'coverage':{source:{'matched_images':int(data[source+'_record_count'].gt(0).sum()),'ambiguous_images':int(data[source+'_ambiguous_records'].sum()),'rules':data[source+'_match_rule'].value_counts().to_dict()} for source in records},
       'any_source_matched_images':int((data['master_record_count'].gt(0)|data['stage_record_count'].gt(0)).sum()),'reference_labels_changed':False,'excluded_unrelated_sheet':'Cas manqués is not part of the evaluated image cohort and was not exported.'}
(OUT/'clinical_mapping_audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False))
for mode in (sys.argv[1:] or ['binary','four_provisional_rank01']):
 p=R/'paper_outputs/drive_review_20261017'/mode
 if not (p/'predictions_all_target_images.csv').exists():continue
 for fname in ['predictions_all_target_images.csv','predictions_valid.csv','predictions_test.csv']:
  file=p/fname
  df=pd.read_csv(file);original=list(zip(df.name,df.repeat,df.true_label,df.predicted_label,df.predicted_probability))
  clinical=data.drop(columns=['patient_id']).add_prefix('clinical_').rename(columns={'clinical_name':'name'})
  remove=[c for c in df if c.startswith('clinical_')]
  df=df.drop(columns=remove).merge(clinical,on='name',how='left',validate='many_to_one',sort=False)
  assert list(zip(df.name,df.repeat,df.true_label,df.predicted_label,df.predicted_probability))==original
  df.to_csv(file,index=False)
 meta=p/'metadata'/'clinical';meta.mkdir(parents=True,exist_ok=True)
 for file in OUT.glob('*'):
  if file.is_file():__import__('shutil').copy2(file,meta/file.name)
 readme=p/'README.md'
 if readme.exists() and '## Clinical source metadata' not in readme.read_text():
  with readme.open('a') as f:f.write('\n## Clinical source metadata\n\nClinician diagnosis, comments, image quality and source inclusion information are retained separately from the model reference labels. Columns clinical_master_* and clinical_stage_* record each source. A same_acquisition_series match applies a source image-series record to a numeric-suffixed frame; it is not a new per-frame adjudication. Exact match rules, source Excel rows, all candidate records and ambiguity flags are included. No diagnosis has been joined by patient ID alone, and no reference label or prediction was changed. Coverage is in metadata/clinical/clinical_mapping_audit.json.\n')
print(json.dumps(audit,ensure_ascii=False),flush=True)
