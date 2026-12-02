import os,subprocess,sys,time
from pathlib import Path
r=Path(__file__).resolve().parents[1]
env=os.environ.copy();env.update(PYTHONPATH=f'{r}/sota2026/envpkgs:{r}/sota2026/dinov3',CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
for arch,blocks,opts in [('dinov2_base',4,['--inverse-triplet','--fgsm']),('dinov3_vits16',2,['--fgsm']),('dinov2_base',4,[])]:
 cmd=[str(r/'env/bin/python'),'-u',str(r/'sota2026/train_dinov3_ablation.py'),'--arch',arch,'--protocol','local0','--blocks',str(blocks),'--folds','10','--batch-size','16','--epochs','1000','--patience','20','--output-tag','convergence1000_pat20',*opts]
 tag=arch+'_'+str(blocks)+'_'+('_'.join(opts) or 'CE')
 print('RUN',tag,flush=True)
 with (r/'sota2026/results'/('figure3_missing_'+tag+'.log')).open('a') as f:
  rc=subprocess.run(cmd,cwd=r,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
 print('DONE',tag,rc,flush=True)
os.execv(str(r/'env/bin/python'),[str(r/'env/bin/python'),'-u',str(r/'sota2026/run_historical_factorial224_20261130.py')])
