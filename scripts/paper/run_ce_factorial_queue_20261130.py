import os,subprocess,sys,shutil
from pathlib import Path
r=Path('/home/simon/otitenet')
for recipe in ['CE_IT_FGSM','CE_IT','CE_FGSM']:
 if shutil.disk_usage(r).free<8*1024**3:raise SystemExit('disk guard')
 dest=r/'paper_outputs/otitenet_resnet18_ce224_factorial_20261130'/recipe
 dest.mkdir(parents=True,exist_ok=True)
 print('RUN',recipe,flush=True)
 with (dest/'launcher.log').open('a') as f:
  rc=subprocess.run([str(r/'.conda/bin/python'),'-u',str(r/'scripts/paper/run_resnet18_ce224_factorial_20261130.py'),'--recipe',recipe],cwd=r,stdout=f,stderr=subprocess.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':'0'}).returncode
 print('DONE',recipe,rc,flush=True)
# repair earlier missing DINO queue option; use noncolliding output tag via separate trainer copy
d=r/'dinov2_cv10'
trainer=d/'sota2026/train_dinov3_ablation.py'
s=trainer.read_text();s=s.replace("out=root/'sota2026/results'/tag","tag += '_convergence1000_pat20'\nout=root/'sota2026/results'/tag")
new=trainer.with_name('train_dinov3_ablation_figure3_missing_20261130.py')
new.write_text(s);compile(s,str(new),'exec')
env={**os.environ,'CUDA_VISIBLE_DEVICES':'0','PYTHONPATH':f'{d}/sota2026/envpkgs:{d}/sota2026/dinov3','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4'}
for arch,blocks,opts in [('dinov2_base',4,['--inverse-triplet','--fgsm']),('dinov3_vits16',2,['--fgsm']),('dinov2_base',4,[])]:
 if shutil.disk_usage(r).free<8*1024**3:raise SystemExit('disk guard')
 print('RUN DINO',arch,opts,flush=True)
 with (d/'sota2026/results'/('figure3_missing_retry_'+arch+'_'+str(blocks)+'_'+('_'.join(opts) or 'CE')+'.log')).open('a') as f:
  rc=subprocess.run([str(d/'env/bin/python'),'-u',str(new),'--arch',arch,'--protocol','local0','--blocks',str(blocks),'--folds','10','--batch-size','16','--epochs','1000','--patience','20',*opts],cwd=d,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
 print('DONE DINO',arch,opts,rc,flush=True)
os.chdir(d);os.execv(str(d/'env/bin/python'),[str(d/'env/bin/python'),'-u',str(d/'sota2026/run_historical_factorial224_20261130.py')])
