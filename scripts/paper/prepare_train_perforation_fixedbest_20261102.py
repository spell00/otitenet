#!/usr/bin/env python3
"""Perforation-only fixed-best rerun using exact prior 5-repeat support splits.

Positive (encoded NotNormal): explicitly labelled/clinically documented perforation.
Negative (encoded Normal): images labelled no-perforation in frozen multiclasses audit.
Uncertain: excluded, never converted to negative. This is a perforation task,
not a rerun of the clinical Normal/NotNormal semantics.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path
import pandas as pd

ROOT=Path('/home/simon/otitenet')
SOURCE=ROOT/'data/patient_inductive_v3_rotating5fold_binary/scenarios.csv'
AUDIT=ROOT/'data/perforation_v4_20261101'
LABELS=AUDIT/'multiclasses_perforation_minimal_20261102.csv'
CLEAN=AUDIT/'external_manifest_clean_cv4x5_20261102.csv'
POOL=AUDIT/'external_images_64'
DATA=ROOT/'data/patient_inductive_perforation_v1_fixedbest_20261102'
OUT=ROOT/'paper_outputs/otitenet_perforation_v1_fixedbest_20261102'
TASK='otitenet_perforation_binary_v1_20261102'
SELECTED=ROOT/'paper_outputs/patient-v2-gradcam-v06/selected_fixed_configurations_r5.csv'
SOURCE_QUEUE=ROOT/'paper_outputs/patient-v2-full-20260916/queue.json'
LEVELS={'0p0','0p02','0p05','0p1','0p25','0p5'}

def sha(p):
 return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def setflag(command,flag,value):
 if flag not in command:raise ValueError('Missing required '+flag)
 command[command.index(flag)+1]=str(value)
def link(dest,source):
 if dest.exists() or dest.is_symlink():raise RuntimeError('Refusing to overwrite '+str(dest))
 assert source.exists(),source
 dest.symlink_to(source.resolve())
def jobs_complete(j):
 target=ROOT/'logs/progresses'/TASK/'csv'
 for ledger in target.glob(j['tag']+'*repeat_progress.csv'):
  for row in csv.DictReader(ledger.open()):
   if row.get('event')=='trial_aggregate' and row.get('status')=='completed':
    try:
     if len(json.loads(row.get('completed_scores','[]')))==5:return True
    except (ValueError,TypeError):pass
 return False

def prepare():
 assert not DATA.exists() and not OUT.exists(), 'Previous output exists: refusing destructive rebuild'
 mapping=pd.read_csv(LABELS,dtype=str,keep_default_na=False).set_index('image_manifest',verify_integrity=True)
 assert len(mapping)==2269
 assert mapping.perforation_visible_target.value_counts(dropna=False).to_dict()=={'0':1408,'':789,'1':72}
 historical=pd.read_csv(SOURCE,dtype={'scenario_label':str})
 assert len(historical)==30 and set(historical.scenario_label)==LEVELS
 assert historical.groupby('scenario_label').size().eq(5).all()
 ext=pd.read_csv(CLEAN,dtype=str,keep_default_na=False)
 assert len(ext)==75 and ext.name.is_unique
 assert set(ext.dataset)=={'DeepORL','perforation-CSOM'}
 for _,r in ext.iterrows():
  assert mapping.loc[r['name'],'dataset']==r['dataset']
 # Every source image is included in the mapping, and no TFS/Figshare duplicate
 # images are staged. Labels are frozen before training.
 DATA.mkdir(parents=True)
 OUT.mkdir(parents=True)
 for sub in ('configs','jobs'): (OUT/sub).mkdir()
 scenarios=[]
 first=None
 repeats={}
 for _,scenario in historical.iterrows():
  old=Path(scenario.dataset_path)
  input_csv=old/'infos.csv'
  src=pd.read_csv(input_csv,dtype=str,keep_default_na=False)
  assert len(src)==2194 and src.name.is_unique
  assert (src.dataset=='inference').sum()==243
  target=DATA/old.name.replace('patient_inductive_v3_rotating5fold_binary','patient_inductive_perforation_v1_fixedbest_20261102')
  assert not target.exists(),target
  target.mkdir()
  new_rows=[]
  drop={'train':0,'valid':0,'test':0,'unused':0}
  for row in src.to_dict('records'):
   key=row['name']
   assert key in mapping.index,(row['dataset'],key)
   a=mapping.loc[key]
   assert row['dataset']==a['dataset'],(key,row['dataset'],a['dataset'])
   lab=a['perforation_visible_target']
   if lab not in ('0','1') or a['training_eligible']!='1':
    drop[row['group']]+=1
    continue
   # Existing binary learner uses Normal/NotNormal encoding. New clinical task
   # is absence/presence of perforation, not general clinical normality.
   row['label']='NotNormal' if lab=='1' else 'Normal'
   link(target/key,old/key)
   new_rows.append(row)
  for row in ext.to_dict('records'):
   a=mapping.loc[row['name']]
   lab=a['perforation_visible_target']
   if lab not in ('0','1') or a['training_eligible']!='1':continue
   added={'dataset':row['dataset'],'name':row['name'],'raw_label':row['raw_label'],
          'label':'NotNormal' if lab=='1' else 'Normal','group':'train','subject_id':row['subject_id']}
   link(target/row['name'],POOL/row['name'])
   new_rows.append(added)
  df=pd.DataFrame(new_rows,columns=src.columns)
  assert df.name.is_unique
  assert len(df)==1480,('row count',len(df))
  assert df.label.value_counts().to_dict()=={'Normal':1408,'NotNormal':72}
  assert not ((df.dataset!='inference')&(df.group!='train')).any()
  assert df[df.dataset=='inference'].groupby('subject_id').group.nunique().max()<=1
  qc=df[df.dataset=='inference']
  vc=qc[qc.group=='valid'].label.value_counts()
  tc=qc[qc.group=='test'].label.value_counts()
  assert vc.get('Normal',0)>0 and vc.get('NotNormal',0)>0,(target,'valid',vc.to_dict())
  assert tc.get('Normal',0)>0 and tc.get('NotNormal',0)>0,(target,'test',tc.to_dict())
  df.to_csv(target/'infos.csv',index=False)
  row=scenario.to_dict()
  row['dataset_path']=str(target);row['evaluation_protocol']=TASK
  for group in ('train','valid','test','unused'):
   row['inference_'+group]=int((qc.group==group).sum())
  row['historical_train']=int(((df.dataset!='inference')&(df.group=='train')).sum())
  row['n_images_known_labels']=len(df)
  row['positive_train']=int(((df.group=='train')&(df.label=='NotNormal')).sum())
  row['positive_valid']=int(vc.get('NotNormal',0))
  row['positive_test']=int(tc.get('NotNormal',0))
  row['dropped_unknown_train']=drop['train'];row['dropped_unknown_valid']=drop['valid'];row['dropped_unknown_test']=drop['test']
  scenarios.append(row)
  repeats.setdefault(int(row['repeat']),{})[row['scenario_label']]=row['inference_train']
  if len(scenarios)==1:
   first={'dataset':df.dataset.value_counts().to_dict(),
          'label':df.label.value_counts().to_dict(),
          'quebec_group_counts':{f'{a}:{b}':int(n) for (a,b),n in qc.groupby(['group','label']).size().items()},
          'drop_unknown_by_group':drop}
  if len(scenarios)%6==0:print('PREPARED repeat',len(scenarios)//6,'/5',flush=True)
 manifest=pd.DataFrame(scenarios)
 assert len(manifest)==30
 for _,g in manifest.groupby('repeat'):
  assert len(g)==6 and g.scenario_label.nunique()==6
  assert len(g[g.scenario_label=='0p0'])==1
  assert g[['positive_valid','positive_test']].min().min()>0
  assert g.inference_train.sort_values().is_monotonic_increasing
 # Explicit old split identity for all active items by source group.
 for _,row in manifest.iterrows():
  source_row=historical[(historical.repeat==row['repeat'])&(historical.scenario_label==row['scenario_label'])].iloc[0]
  old=pd.read_csv(Path(source_row.dataset_path)/'infos.csv',usecols=['name','group'],dtype=str).set_index('name')
  new=pd.read_csv(Path(row.dataset_path)/'infos.csv',usecols=['name','group'],dtype=str).set_index('name')
  overlap=old.index.intersection(new.index)
  assert old.loc[overlap,'group'].equals(new.loc[overlap,'group']),row.dataset_path
 manifest.to_csv(DATA/'scenarios.csv',index=False)
 selected=pd.read_csv(SELECTED,dtype={'fraction':str})
 assert len(selected)==24 and selected[['fraction','family','category']].drop_duplicates().shape[0]==24
 source_jobs={j['name']:j for j in json.loads(SOURCE_QUEUE.read_text())}
 jobs=[]
 for _,r in selected.iterrows():
  fraction=str(r['fraction'])
  name=str(r['config']).removeprefix('V2_CNN_MLP_')+'_P'+fraction
  old=source_jobs[name]
  command=list(old['command'])
  source_config=Path(command[command.index('--fixed_hparams')+1])
  dest=OUT/'configs'/source_config.name
  shutil.copy2(source_config,dest)
  sc=manifest[(manifest.repeat==1)&(manifest.scenario_label==fraction)].iloc[0]
  tag='PERF_V1_'+('CNN' if r.family=='cnn' else 'SIAM')+'_'+name+'_S42'
  flags={'--task':TASK,'--exp_id':tag,'--run_tag':tag,
         '--path':sc.dataset_path,'--repeat_manifest':DATA/'scenarios.csv',
         '--repeat_label':fraction,'--n_repeats':5,'--n_trials':1,
         '--fixed_hparams':dest,'--n_calibration':int(sc.inference_train),'--seed':42}
  for flag,value in flags.items():setflag(command,flag,value)
  assert command[command.index('--new_size')+1]=='64'
  assert command[command.index('--n_trials')+1]=='1'
  jobs.append({'name':name,'tag':tag,'fraction':fraction,'family':r.family,
               'category':r.category,'prior_valid_mcc':float(r.valid_mean),
               'prior_test_mcc':float(r.test_mean),'fixed_hparams_sha256':sha(dest),
               'command':command})
 assert len(jobs)==24 and len(set(x['tag'] for x in jobs))==24
 (OUT/'queue.json').write_text(json.dumps(jobs,indent=2,ensure_ascii=False)+'\n')
 with (OUT/'commands.sh').open('w') as f:
  f.write('#!/bin/sh\n# For inspection; run the dedicated launcher to track jobs.\n')
  for j in jobs:f.write(shlex.join(j['command'])+'\n')
 (OUT/'inputs.json').write_text(json.dumps({
  'task':TASK,'labels_csv':str(LABELS),'labels_sha256':sha(LABELS),
  'manifest':str(DATA/'scenarios.csv'),'manifest_sha256':sha(DATA/'scenarios.csv'),
  'selected_configs':str(SELECTED),'selected_configs_sha256':sha(SELECTED),
  'external_manifest':str(CLEAN),'external_sha256':sha(CLEAN),
  'training_images':1480,'positive':72,'negative':1408,
  'ignored_uncertain':789,'split_policy':'identical patient membership and role to v3 rotating 5 repeats, 6 support fractions',
  'label_encoding':{'NotNormal':'perforation confirmed/annotated','Normal':'no perforation documented, benign source'},
  'warning':'Only 1-3 Quebec positive validation/test examples per repeat. No definitive sensitivity claim.',
  'new_hyperparameter_search':False,'n_jobs':24,'n_model_fits':120,
  'source_unchanged':True,'first_repeat':first
 },indent=2,ensure_ascii=False)+'\n')
 (OUT/'status.json').write_text(json.dumps({'state':'prepared','jobs':len(jobs),'done':0,'start':None},indent=2)+'\n')
 print('READY',OUT,'24 configurations, 5 repeats each, 72 pos 1408 neg')
def execute():
 assert (OUT/'queue.json').exists(),'Run --prepare first'
 jobs=json.loads((OUT/'queue.json').read_text())
 frozen=json.loads((OUT/'inputs.json').read_text())
 for p,k in ((LABELS,'labels_sha256'),(SELECTED,'selected_configs_sha256'),(CLEAN,'external_sha256'),(DATA/'scenarios.csv','manifest_sha256')):
  assert sha(p)==frozen[k],('source changed',p)
 env={**os.environ,'PYTHONPATH':str(ROOT/'src')+':'+str(ROOT),
      'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4',
      'DVC_STUDIO_OFFLINE':'true','TOKENIZERS_PARALLELISM':'false'}
 for i,j in enumerate(jobs,1):
  done=OUT/'jobs'/(j['name']+'.done.json')
  if done.exists():continue
  fixed=Path(j['command'][j['command'].index('--fixed_hparams')+1])
  assert sha(fixed)==j['fixed_hparams_sha256']
  (OUT/'status.json').write_text(json.dumps({'state':'running','job':i,'total':len(jobs),'name':j['name'],
                                            'done':sum((OUT/'jobs'/(x['name']+'.done.json')).exists() for x in jobs),
                                            'time':time.time()},indent=2))
  with (OUT/'jobs'/(j['name']+'.log')).open('a') as log:
   log.write('$ '+shlex.join(j['command'])+'\n');log.flush()
   p=subprocess.Popen(j['command'],cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
   for line in p.stdout:
    log.write(line);log.flush();print(line,end='',flush=True)
   rc=p.wait()
  verified=jobs_complete(j)
  if rc!=0 or not verified:
   (OUT/'status.json').write_text(json.dumps({'state':'blocked','job':i,'name':j['name'],
       'returncode':rc,'five_repeats_verified':verified,'time':time.time()},indent=2))
   raise RuntimeError(f'Run failed/incomplete {j["name"]}: rc={rc}, verified={verified}')
  done.write_text(json.dumps({'name':j['name'],'tag':j['tag'],'repeats':5,'returncode':0})+'\n')
 (OUT/'status.json').write_text(json.dumps({'state':'completed','jobs':24,'time':time.time()},indent=2))
 print('ALL JOBS COMPLETED')
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 group=parser.add_mutually_exclusive_group(required=True)
 group.add_argument('--prepare',action='store_true')
 group.add_argument('--execute',action='store_true')
 args=parser.parse_args()
 if args.prepare:prepare()
 else:execute()
