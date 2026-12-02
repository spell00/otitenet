"""Serial, resumable matched 10-architecture historical factorial."""
from pathlib import Path
import os,sys,json,subprocess,fcntl,time,shutil,hashlib
root=Path(__file__).resolve().parents[1]
out=root/'sota2026/results/historical_factorial224_20261130'
out.mkdir(parents=True,exist_ok=True)
lock=open(out/'queue.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
script=root/'sota2026/train_historical_factorial224_20261130.py'
env=os.environ.copy()
env.update(PYTHONPATH=f'{root}/sota2026/envpkgs:{root}/sota2026/dinov3',CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
# Depth is fixed within architecture. Stage-based backbones unfreeze their final stage.
depths={'resnet18':4,'dinov2':2,'dinov3_vitb16':2,'dinov2_base':4,'dinov3_vits16':4,'dinov3_convnext_tiny':4,'siglip2':4,'biomedclip':4,'swin':4,'convnextv2':4}
jobs=[]
for arch,depth in depths.items():
 for af in [False,True]:
  for it,fgsm in [(False,False),(True,False),(False,True),(True,True)]:
   mode=('AF' if af else 'CE')+('_IT' if it else '')
   tag=f'{arch}_historical_source_last{depth}_{mode}_'+('FGSM' if fgsm else 'clean')
   cmd=[str(root/'env/bin/python'),'-u',str(script),'--arch',arch,'--protocol','historical_source','--blocks',str(depth),'--folds','3','--epochs','1000','--patience','20','--batch-size','16','--device','cuda:0']
   for flag,on in [('--arcface',af),('--inverse-triplet',it),('--fgsm',fgsm)]:
    if on:cmd.append(flag)
   jobs.append(dict(tag=tag,arch=arch,depth=depth,arcface=af,inverseTriplet=it,fgsm=fgsm,cmd=cmd))
assert len(jobs)==80
manifest_dir=root.parent/'data/otitenet_historical_only_quebec243_controls_20261111'
manifest_hashes={s:hashlib.sha256((manifest_dir/s/'infos.csv').read_bytes()).hexdigest() for s in ('valid_usa','valid_turkey','valid_chile')}
meta={'jobs':jobs,'folds_per_job':3,'training_runs':240,'image_size':224,'historical_images':1999,'external_test_images':243,'checkpoint_selection':'historical validation MCC, log loss tie-break','head':'direct softmax CE or margin-free ArcFace (FP32 angular computation); legacy ResNet AF+kNN separate','fine_tuning':'ResNet18 full; stage models last stage; ViT last specified blocks plus normalization/head','manifest_sha256':manifest_hashes,'script_sha256':hashlib.sha256(script.read_bytes()).hexdigest()}
manifest=out/'queue_manifest.json'
if manifest.exists():assert json.loads(manifest.read_text())==meta,'manifest changed; new output directory required'
else:manifest.write_text(json.dumps(meta,indent=2))
# Prioritize plausible high performers; do not change the immutable experiment manifest.
first=[
 ('resnet18','AF_IT_FGSM'),('resnet18','AF_IT_clean'),
 ('dinov2_base','CE_IT_FGSM'),('dinov2','CE_IT_FGSM'),
 ('dinov3_vitb16','AF_IT_clean'),('dinov3_vitb16','CE_IT_FGSM'),
 ('siglip2','CE_IT_FGSM'),('resnet18','AF_clean'),
 ('dinov2_base','AF_IT_FGSM'),('dinov2','AF_IT_clean'),
 ('dinov3_vitb16','AF_IT_FGSM'),('siglip2','AF_IT_clean'),
]
def rank(j):
 recipe=j['tag'].split('_last',1)[1].split('_',1)[1]
 key=(j['arch'],recipe)
 if key in first:return (0,first.index(key),0)
 # Complete the most promising remaining regularized recipes before low-priority ablations.
 recipes=['AF_IT_FGSM','CE_IT_FGSM','AF_IT_clean','AF_clean','CE_clean','CE_IT_clean','CE_FGSM','AF_FGSM']
 return (1,recipes.index(recipe),list(depths).index(j['arch']))
jobs.sort(key=rank)
(out/'priority_order.json').write_text(json.dumps([j['tag'] for j in jobs],indent=2))
def event(*a):print(time.strftime('%FT%T%z'),*a,flush=True)
def done(j):
 d=out/j['tag'];return (d/'summary.json').is_file() and (d/'historical_ensemble_quebec_test.csv').is_file() and all((d/f'historical_source_fold{i:02}.csv').is_file() and (d/f'historical_source_fold{i:02}.pt').is_file() for i in range(1,4))
def wait_gpu():
 while True:
  row=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
  mem,util=map(int,row.split(','))
  if mem<7000 and util<10:return
  event('WAIT_GPU',mem,util);time.sleep(30)
if '--plan-only' in sys.argv:
 event('PLAN',len(jobs),'matched configurations');sys.exit(0)
event('QUEUE_START',len(jobs),'configurations',sum(done(j) for j in jobs),'complete')
failed=[]
for j in jobs:
 if done(j):event('SKIP_COMPLETE',j['tag']);continue
 if shutil.disk_usage(out).free<8*1024**3:
  event('STOP_DISK_GUARD',shutil.disk_usage(out).free);sys.exit(2)
 for k,h in manifest_hashes.items():assert hashlib.sha256((manifest_dir/k/'infos.csv').read_bytes()).hexdigest()==h
 wait_gpu()
 event('RUN',j['tag'])
 with (out/(j['tag']+'.log')).open('a') as f:
  f.write('COMMAND '+repr(j['cmd'])+'\n');f.flush()
  rc=subprocess.run(j['cmd'],cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL).returncode
 if rc or not done(j):
  failed.append(j['tag']);event('FAILED',j['tag'],rc)
 else:event('DONE',j['tag'])
event('QUEUE_FINISHED',json.dumps(failed));sys.exit(bool(failed))
