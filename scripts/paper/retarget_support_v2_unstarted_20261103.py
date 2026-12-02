#!/usr/bin/env python3
"""Retarget *unstarted* binary/4-class support configurations from v1 crops to v2.

Safeguards: refuse to touch completed or running jobs; preserve historical
training symlinks and all prior completed fine-tuning datasets. Update the
prepared experiments' crop provenance and execution script defaults.
"""
from pathlib import Path
import json,hashlib,pandas as pd,os
ROOT=Path('/home/simon/otitenet')
DATA=ROOT/'data'
PAPER=ROOT/'paper_outputs'
V1=DATA/'quebec_circle_square_20261102/images_512'
V2=DATA/'quebec_circle_square_v2_20261103/images_512'
SUMMARY=V2.parent/'summary.json'
assert len(list(V2.iterdir()))==243
assert json.loads(SUMMARY.read_text())['state']=='complete'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
tasks={
 'otitenet_crop_4classes_curated_20261103':'scripts/paper/prepare_otitenet_crop_4classes_curated_20261103.py',
 'otitenet_crop_binary_benignwax_tube_20261103':'scripts/paper/prepare_otitenet_crop_binary_benignwax_tube_20261103.py',
}
for task,script in tasks.items():
 exp_dir=PAPER/task
 status_path=exp_dir/'status.json'
 status=json.loads(status_path.read_text())
 assert status['state']=='prepared' and status['done']==0,(task,status)
 assert not list((exp_dir/'jobs').glob('*.done.json'))
 assert not list((exp_dir/'jobs').glob('*.log'))
 assert not list((exp_dir/'jobs').glob('*launcher*'))
 scenario=DATA/task/'scenarios.csv'
 a=pd.read_csv(scenario,dtype={'scenario_label':str})
 assert len(a)==30
 # Preconditions across all datasets BEFORE mutating any paths.
 plan=[]
 for item in a.itertuples():
  directory=Path(item.dataset_path)
  infos=pd.read_csv(directory/'infos.csv',dtype=str,keep_default_na=False)
  qu=infos[infos.dataset=='inference']
  assert len(qu)==243 and len(infos)==2269
  assert qu.name.is_unique
  for name in qu.name:
   old=directory/name
   assert old.is_symlink(),old
   assert old.resolve()==(V1/name).resolve(),(old,old.resolve())
   assert (V2/name).is_file()
   plan.append((old,V2/name))
 assert len(plan)==7290,len(plan)
 code_path=ROOT/script
 script_code=code_path.read_text()
 needle="CROP=ROOT/'data/quebec_circle_square_20261102/images_512'"
 assert script_code.count(needle)==1,(task,script)
 print('PREPARED',task,'links',len(plan))
 # Mutate only Québec image symlinks from unstarted experiment.
 for path,new in plan:
  path.unlink()
  path.symlink_to(new.resolve())
 assert all(path.resolve()==target.resolve() for path,target in plan)
 code_path.write_text(script_code.replace(needle,"CROP=ROOT/'data/quebec_circle_square_v2_20261103/images_512'"))
 meta_path=exp_dir/'experiment.json'
 meta=json.loads(meta_path.read_text())
 assert meta['crop_sha256']==sha(V1.parent/'summary.json')
 meta['replaces_crop_version']='quebec_circle_square_20261102'
 meta['crop_summary']=str(SUMMARY)
 meta['crop_sha256']=sha(SUMMARY)
 meta['crop_version']='quebec_circle_square_v2_20261103'
 meta['crop_retarged_while_prepared']=True
 meta['future_training_source']='revised source annotations masked; 15% larger square'
 meta_path.write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n')
 status.update({'crop_version':'v2_20261103','data_links_retargeted':len(plan)})
 status_path.write_text(json.dumps(status,indent=2)+'\n')
 print('UPDATED',task,'v2_hash',sha(SUMMARY)[:12])
print('ALL_UNSTARTED_SUPPORT_EXPERIMENTS_USE_V2')
