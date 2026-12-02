#!/usr/bin/env python3
"""Missing historical-source controls, same AUC checkpoint rule as archived runs.
Rank configurations afterwards by mean historical validation MCC, never Quebec test.
Wait for an idle GPU; do not interrupt other projects.
"""
import os,sys,time,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]
results=root/'sota2026/results'
log=results/'historical_variants_20261126.log'
jobs=[
 ('dinov2',2,True),('dinov2',4,True),('dinov2',2,False),
 ('dinov2_base',4,False),('dinov2_base',4,True),
 ('dinov2_base',2,False),('dinov2_base',2,True),
 ('dinov3_convnext_tiny',4,True),('biomedclip',4,True),
 ('swin',4,True),('siglip2',4,True),('convnextv2',4,True),
]
def event(s):
 line=time.strftime('%Y-%m-%dT%H:%M:%S%z')+' '+s
 print(line,flush=True)
 with log.open('a') as f:f.write(line+'\n')
def free():
 # VM1_BASELINE_GUARD: allow dormant old contexts, not an active baseline.
 if subprocess.run(['pgrep','-f','^/home/simon/otitenet/.conda/bin/python -u /home/simon/otitenet/scripts/paper/run_resnet18_ce224_baseline_20261127.py$'],stdout=subprocess.DEVNULL).returncode==0:return set()
 rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
 return {int(i) for i,m,u in (r.split(',') for r in rows.splitlines()) if int(m)<7000 and int(u)<10}
def waitgpu():
 event('WAIT_IDLE_GPU')
 while True:
  first=free()
  if first:
   time.sleep(30)
   both=first&free()
   if both:return min(both)
  time.sleep(60)
event(f'QUEUE_START {len(jobs)} configs x 3 folds; historical AUC checkpoint; epoch cap 35 patience 9')
(results/'historical_variants_20261126_manifest.json').write_text(json.dumps([{'arch':a,'blocks':b,'inverseTriplet':r,'fgsm':r,'protocol':'historical_source','folds':3,'epochs':35,'patience':9,'batch_size':16} for a,b,r in jobs],indent=2))
failed=[]
for j,(arch,b,reg) in enumerate(jobs,1):
 tag=f'{arch}_historical_source_last{b}_'+('inverseTriplet_FGSM' if reg else 'CE_clean')
 out=results/tag
 if len(list(out.glob('historical_source_fold??.csv')))==3 and (out/'summary.json').is_file():
  event('SKIP_COMPLETE '+tag);continue
 gpu=waitgpu()
 env=os.environ.copy()
 env.update(PYTHONPATH=f'{root}/sota2026/envpkgs:{root}/sota2026/dinov3',CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
 cmd=[str(root/'env/bin/python'),'-u',str(root/'sota2026/train_convergence_pilot.py'),'--arch',arch,'--protocol','historical_source','--blocks',str(b),'--folds','3','--epochs','35','--patience','9','--batch-size','16','--device','cuda:0']
 if reg:cmd+=['--inverse-triplet','--fgsm']
 event(f'RUN {j}/{len(jobs)} GPU={gpu} '+tag)
 with (results/(tag+'.historical_queue.log')).open('a') as f:
  f.write('COMMAND '+repr(cmd)+'\n');f.flush()
  p=subprocess.run(cmd,env=env,cwd=root,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
 if p.returncode or len(list(out.glob('historical_source_fold??.csv')))!=3 or not (out/'summary.json').is_file():
  failed.append(tag);event(f'FAILED {tag} code={p.returncode}')
 else:event('DONE '+tag)
event('QUEUE_FINISHED failed='+json.dumps(failed))
sys.exit(bool(failed))
