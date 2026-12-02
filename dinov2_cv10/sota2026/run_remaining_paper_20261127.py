#!/usr/bin/env python3
"""Serial priority queue. Never interrupt other GPU projects. Resume complete folds."""
import os,sys,time,json,subprocess,fcntl
from pathlib import Path
root=Path(__file__).resolve().parents[1]
results=root/'sota2026/results'
log=results/'remaining_paper_20261127.log'
manifest=results/'remaining_paper_20261127_manifest.json'
lock=open(results/'remaining_paper_20261127.lock','w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
py=str(root/'env/bin/python')
def event(msg):
 s=time.strftime('%Y-%m-%dT%H:%M:%S%z')+' '+msg
 print(s,flush=True)
 with log.open('a') as f:f.write(s+'\n')
def free():
 # VM1_BASELINE_GUARD: allow dormant old contexts, not an active baseline.
 if subprocess.run(['pgrep','-f','^/home/simon/otitenet/.conda/bin/python -u /home/simon/otitenet/scripts/paper/run_resnet18_ce224_baseline_20261127.py$'],stdout=subprocess.DEVNULL).returncode==0:return set()
 rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
 return {int(i) for i,m,u in (r.split(',') for r in rows.splitlines()) if int(m)<7000 and int(u)<10}
def waitgpu():
 event('WAIT_IDLE_GPU')
 while True:
  a=free()
  if a:
   time.sleep(30)
   b=a&free()
   if b:return min(b)
  time.sleep(60)
def make(arch,protocol,script,tag,epochs,patience,blocks=None,it=False,fgsm=False,output_tag=None,folds=10):
 args=['--arch',arch,'--protocol',protocol,'--folds',str(folds),'--batch-size','16','--epochs',str(epochs),'--patience',str(patience),'--device','cuda:0']
 if blocks is not None:args+=['--blocks',str(blocks)]
 if it:args+=['--inverse-triplet']
 if fgsm:args+=['--fgsm']
 if output_tag:args+=['--output-tag',output_tag]
 return dict(tag=tag,protocol=protocol,folds=folds,cmd=[py,'-u',str(root/'sota2026'/script),*args],out=str(results/tag))
jobs=[]
for arch in ['swin','siglip2','biomedclip','convnextv2']:
 if arch in ['swin','convnextv2']:
  jobs.append(make(arch,'local0','train_convergence_pilot.py',f'{arch}_local0_last4_inverseTriplet_FGSM_convergence1000_pat20',1000,20,4,True,True,'convergence1000_pat20'))
 else:
  jobs.append(make(arch,'local0','train_inductive_triplet_fgsm.py',f'{arch}_local0_inverseTriplet_FGSM',35,9))
d3=[]
for support in ['local0','local80']:
 for it,fgsm in [(False,False),(True,False),(False,True),(True,True)]:
  mode='AF_IT' if it else 'AF'
  tag=f'dinov3_vitb16_{support}_last2_{mode}_'+('FGSM' if fgsm else 'clean')+'_convergence1000_pat20'
  d3.append(make('dinov3_vitb16',support,'train_dinov3_arcface_factorial_20261127.py',tag,1000,20,2,it,fgsm,'convergence1000_pat20'))
d2=[dict(variant=v,support=s,folds=10,completed=sum((root/'convergence/arcface2'/v/f'{s}_fold{i:02}.csv').exists() and (root/'convergence/arcface2'/v/f'{s}_fold{i:02}.pt').exists() for i in range(1,11))) for s in ('0p0','0p8') for v in ('AF','AF_IT','AF_FGSM','AF_IT_FGSM')]
hist=json.loads((results/'historical_variants_20261126_manifest.json').read_text())
manifest.write_text(json.dumps(dict(priority_order=['figure3','dinov2_arcface','historical','dinov3_arcface'],figure3=jobs,dinov2_arcface=d2,historical=hist,dinov3_arcface=d3),indent=2))
fail=[]
def run(job):
 out=Path(job['out']);p=job['protocol'];n=job['folds'];tag=job['tag']
 def done():return (out/'summary.json').is_file() and all((out/f'{p}_fold{i:02}.csv').is_file() and (out/f'{p}_fold{i:02}.pt').is_file() for i in range(1,n+1))
 if done():event('SKIP_COMPLETE '+tag);return
 gpu=waitgpu()
 env=os.environ.copy()
 env.update(PYTHONPATH=f'{root}/sota2026/envpkgs:{root}/sota2026/dinov3',CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
 event(f'RUN GPU={gpu} {tag}')
 with (results/(tag+'.paper_queue.log')).open('a') as f:
  f.write('COMMAND '+repr(job['cmd'])+'\n');f.flush()
  rc=subprocess.run(job['cmd'],cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT).returncode
 if rc or not done():fail.append(tag);event(f'FAILED {tag} code={rc}')
 else:event('DONE '+tag)
def group(script,name):
 event('START_GROUP '+name)
 with (results/(name+'_paper_queue_launcher.log')).open('a') as f:
  rc=subprocess.run([py,'-u',str(root/script)],cwd=root,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT).returncode
 if rc:fail.append(name);event(f'FAILED_GROUP {name} code={rc}')
 else:event('DONE_GROUP '+name)
if '--plan-only' in sys.argv:
 print('PLAN_VALID',len(jobs),sum(10-x['completed'] for x in d2),len(hist),len(d3),flush=True);sys.exit(0)
event('QUEUE_START figure3=40 DINOv2_remaining='+str(sum(10-x['completed'] for x in d2))+' historical='+str(3*len(hist))+' DINOv3=80')
for job in jobs:run(job)
group('convergence/run_arcface2_factorial_20261127.py','dinov2_arcface')
group('sota2026/run_historical_variants_20261126.py','historical')
for job in d3:run(job)
event('QUEUE_FINISHED failed='+json.dumps(fail))
sys.exit(bool(fail))
