#!/usr/bin/env python3
"""OtiteNet, Quebec circle-cropped 4-class classifier.

Four exclusive labels: Normal, NotNormal, Wax, Tube.
Primary data: prior patient-independent 5 repeated splits at 10% or 50% support.
QC-only images replaced with square circle-cropped 512px images.
Historical TFS duplicate images are never imported; Turkish source instances
remain once with earlier annotations. Myringosclerosis and isolated post-op
findings are mapped Normal. All Quebec perforations NotNormal.
Reuses 8 fixed previous winner configurations, 5 repeats each (40 fits).
"""
import argparse
import csv
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import time
import unicodedata
from pathlib import Path
import pandas as pd

ROOT=Path('/home/simon/otitenet')
TASK='otitenet_crop_binary_benignwax_tube_20261103'
OUT=ROOT/'paper_outputs'/TASK
DATA=ROOT/'data'/TASK
MANIFEST=DATA/'scenarios.csv'
SOURCE=ROOT/'data/patient_inductive_v3_rotating5fold_binary/scenarios.csv'
CROP=ROOT/'data/quebec_circle_square_v2_20261103/images_512'
QC=ROOT/'data/perforation_v4_20261101/quebec_targets_binary_benignwax_tube_20261102.csv'
EXT=ROOT/'data/perforation_v4_20261101/external_manifest_clean_cv4x5_20261102.csv'
EXT_IMAGES=ROOT/'data/perforation_v4_20261101/external_images_64'
OLD_QUEUE=ROOT/'paper_outputs/otitenet_perforation_v1_fixedbest_20261102/queue.json'
LEVELS=['0p1','0p5','0p0','0p02','0p05','0p25']
LABELS={'Normal','NotNormal'}
BENIGN={'normal','tympan normal','tympanoskleros','myringosclerosis',
        'myringosclerose','aspect post tympanoplastie'}
WAX={'wax','earwax','earwax plug','bouchon de cerumen'}
TUBE={'tube','earventulation','aerateur transtympanique','tympanostomytubes'}

def normalized(s):
 s=unicodedata.normalize('NFKD',str(s).strip().lower())
 return ''.join(c for c in s if not unicodedata.combining(c))
def historical_label(raw):
 s=normalized(raw)
 if s in BENIGN:return 'Normal'
 if s in WAX:return 'Normal'
 if s in TUBE:return 'Normal'
 return 'NotNormal'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def link(path,src):
 assert src.is_file(),src
 assert not path.exists() and not path.is_symlink(),path
 path.symlink_to(src.resolve())
def setflag(cmd,key,v):
 assert cmd.count(key)==1,(key,cmd)
 cmd[cmd.index(key)+1]=str(v)
def is_completed(j):
 for ledger in (ROOT/'logs/progresses'/TASK/'csv').glob(j['tag']+'*repeat_progress.csv'):
  with ledger.open() as f:
   for row in csv.DictReader(f):
    if row.get('event')=='trial_aggregate' and row.get('status')=='completed':
     try:
      if len(json.loads(row['completed_scores']))==5:return True
     except (KeyError,ValueError,TypeError):pass
 return False

def prepare():
 assert not OUT.exists() and not DATA.exists(), 'Refusing overwrite'
 assert len(list(CROP.iterdir()))==243
 qc=pd.read_csv(QC,dtype=str,keep_default_na=False).set_index('image',verify_integrity=True)
 assert len(qc)==243
 assert qc.target_binary.value_counts().to_dict()=={'Normal':214,'NotNormal':29}
 assert qc.loc[qc.perforation_confirmed.eq('1'),'target_binary'].eq('NotNormal').all()
 ext=pd.read_csv(EXT,dtype=str,keep_default_na=False)
 assert len(ext)==75 and ext.name.is_unique
 sources=pd.read_csv(SOURCE,dtype={'scenario_label':str})
 sources=sources[sources.scenario_label.isin(LEVELS)]
 assert len(sources)==30
 DATA.mkdir();OUT.mkdir()
 for sub in ('jobs','configs'):(OUT/sub).mkdir()
 rows=[]
 for _,scenario in sources.iterrows():
  old=Path(scenario.dataset_path)
  a=pd.read_csv(old/'infos.csv',dtype=str,keep_default_na=False)
  assert len(a)==2194 and a.name.is_unique
  q=a[a.dataset=='inference'].copy()
  assert len(q)==243 and set(q.name)==set(qc.index)
  destination=DATA/f"repeat{int(scenario['repeat'])}_{scenario['scenario_label']}"
  destination.mkdir()
  added=[]
  for row in a.to_dict('records'):
   if row['dataset']=='inference':
    row['label']=qc.at[row['name'],'target_binary']
    src=CROP/row['name']
   else:
    row['label']=historical_label(row['raw_label'])
    src=old/row['name']
   assert row['label'] in LABELS
   added.append(row)
   link(destination/row['name'],src)
  for row in ext.to_dict('records'):
   new={c:'' for c in a.columns}
   new.update(dataset=row['dataset'],name=row['name'],raw_label=row['raw_label'],
       label=historical_label(row['raw_label']),group='train',subject_id=row['subject_id'])
   assert new['label'] in LABELS
   added.append(new)
   link(destination/row['name'],EXT_IMAGES/row['name'])
  frame=pd.DataFrame(added,columns=a.columns)
  assert len(frame)==2269 and frame.name.is_unique
  assert set(frame.label)==LABELS
  assert frame.loc[frame.dataset!='inference','group'].eq('train').all()
  q2=frame[frame.dataset=='inference']
  assert q2.set_index('name').group.equals(q.set_index('name').group)
  assert q2.groupby('subject_id').group.nunique().max()<=1
  assert len(q2[q2.label=='NotNormal'])==29
  assert len(q2[q2.label=='Tube'])==0
  assert not q2.label.eq('Wax').any()
  assert q2[q2.group.isin(['valid','test'])].label.isin(LABELS).all()
  for split in ('valid','test'):
   assert {'Normal','NotNormal'}.issubset(set(frame.loc[frame.group==split,'label'])),(split,destination)
  frame.to_csv(destination/'infos.csv',index=False)
  item=scenario.to_dict()
  item['dataset_path']=str(destination)
  item['evaluation_protocol']=TASK
  item['historical_train']=int(((frame.dataset!='inference')&(frame.group=='train')).sum())
  for split in ('train','valid','test','unused'):
   item['inference_'+split]=int((q2.group==split).sum())
   item['perforation_'+split]=int(((q2.group==split)&q2.name.isin(qc[qc.perforation_confirmed=='1'].index)).sum())
  rows.append(item)
  print('DATA',item['repeat'],item['scenario_label'],q2.groupby(['group','label']).size().to_dict(),flush=True)
 pd.DataFrame(rows).to_csv(MANIFEST,index=False)
 qprior=json.loads(OLD_QUEUE.read_text())
 sel=[j for j in qprior if j['fraction'] in LEVELS]
 assert len(sel)==24
 sel.sort(key=lambda j:(LEVELS.index(j['fraction']),
                        0 if j['family']=='cnn' and j['category']=='vanilla' else
                        1 if j['family']=='cnn' else
                        2 if j['category']=='vanilla' else 3))
 jobs=[]
 for j in sel:
  cmd=list(j['command'])
  cfg=Path(cmd[cmd.index('--fixed_hparams')+1])
  config=OUT/'configs'/cfg.name
  shutil.copy2(cfg,config)
  sc=next(r for r in rows if int(r['repeat'])==1 and r['scenario_label']==j['fraction'])
  tag='CROPBIN_'+str(j['fraction'])+'_'+('CNN' if j['family']=='cnn' else 'SIAM')+'_'+j['name']+'_S42'
  for flag,v in {'--task':TASK,'--exp_id':tag,'--run_tag':tag,
      '--path':sc['dataset_path'],'--repeat_manifest':MANIFEST,
      '--repeat_label':j['fraction'],'--n_repeats':5,
      '--n_calibration':sc['inference_train'],'--fixed_hparams':config,
      '--n_trials':1,'--seed':42}.items():setflag(cmd,flag,v)
  assert cmd[cmd.index('--new_size')+1]=='64'
  jobs.append({'name':j['name'],'fraction':j['fraction'],'tag':tag,'family':j['family'],
   'category':j['category'],'command':cmd,'sha_fixed_hparams':sha(config)})
 (OUT/'queue.json').write_text(json.dumps(jobs,indent=2)+'\n')
 with (OUT/'commands.sh').open('w') as f:
  f.write('#!/bin/sh\n# Inspection only: use dedicated launcher for tracked runs.\n')
  for j in jobs:f.write(shlex.join(j['command'])+'\n')
 meta={'task':TASK,'state':'prepared','fraction_order':LEVELS,'jobs':24,'repeats':5,
  'planned_fits':120,'new_hpo':False,
  'label_counts_quebec':qc.target_binary.value_counts().to_dict(),
  'no_verified_quebec_wax':True,'quebec_tube_images':0,
  'perforation_quebec':9,'same_patient_groups_as_binary_v3':True,
  'crop_summary':str(CROP.parent/'summary.json'),
  'crop_sha256':sha(CROP.parent/'summary.json'),
  'qc_target_file':str(QC),'qc_target_sha256':sha(QC),
  'source_manifest_sha256':sha(SOURCE),'manifest_sha256':sha(MANIFEST),
  'warning':'Sparse Quebec four-class validation; WAX 0 and TUBE 0 total. Do not claim four-class Quebec MCC validates either class.',
  'historical_mapping':{'myringosclerosis':'Normal','tympanoskleros':'Normal',
       'tube':'Normal','wax':'Normal','perforation':'NotNormal'},
  'review_pending':int(qc.review_flags.ne('').sum())}
 (OUT/'experiment.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n')
 (OUT/'status.json').write_text(json.dumps({'state':'prepared','done':0,'total':24})+'\n')
 print('READY',str(OUT),'24 jobs, 120 fits',flush=True)

def execute():
 jobs=json.loads((OUT/'queue.json').read_text())
 frozen=json.loads((OUT/'experiment.json').read_text())
 assert sha(QC)==frozen['qc_target_sha256']
 assert sha(MANIFEST)==frozen['manifest_sha256']
 env={**os.environ,'PYTHONPATH':str(ROOT/'src')+':'+str(ROOT),'PYTHONUNBUFFERED':'1',
      'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','DVC_STUDIO_OFFLINE':'true'}
 for idx,j in enumerate(jobs,1):
  done=OUT/'jobs'/(j['name']+'.done.json')
  if done.is_file():continue
  assert sha(Path(j['command'][j['command'].index('--fixed_hparams')+1]))==j['sha_fixed_hparams']
  (OUT/'status.json').write_text(json.dumps({'state':'running','job':idx,'total':24,
    'name':j['name'],'done':sum((OUT/'jobs'/(x['name']+'.done.json')).exists() for x in jobs),
    'time':time.time()})+'\n')
  with (OUT/'jobs'/(j['name']+'.log')).open('a') as logfile:
   logfile.write('$ '+shlex.join(j['command'])+'\n');logfile.flush()
   p=subprocess.Popen(j['command'],cwd=ROOT,env=env,stdout=subprocess.PIPE,
      stderr=subprocess.STDOUT,text=True)
   for line in p.stdout:
    logfile.write(line);logfile.flush();print(line,end='',flush=True)
   rc=p.wait()
  if rc!=0 or not is_completed(j):
   (OUT/'status.json').write_text(json.dumps({'state':'blocked','job':idx,
      'name':j['name'],'returncode':rc,'five_repeats_verified':is_completed(j)})+'\n')
   raise RuntimeError('Failed/incomplete '+j['name'])
  done.write_text(json.dumps({'name':j['name'],'repeats':5,'rc':rc})+'\n')
 (OUT/'status.json').write_text(json.dumps({'state':'completed','jobs':24,'time':time.time()})+'\n')
 print('ALL_JOBS_COMPLETED',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser()
 mode=p.add_mutually_exclusive_group(required=True)
 mode.add_argument('--prepare',action='store_true')
 mode.add_argument('--execute',action='store_true')
 args=p.parse_args()
 if args.prepare:prepare()
 else:execute()
