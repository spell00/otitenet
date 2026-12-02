import os,json,subprocess,sys,time,fcntl
from pathlib import Path
r=Path(__file__).resolve().parents[1]; out=r/'sota2026/results'
lock=open(out/'retry_dinov3_arcface_fp32_20261128.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
env=os.environ.copy();env.update(PYTHONPATH=f'{r}/sota2026/envpkgs:{r}/sota2026/dinov3',CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
jobs=json.loads((out/'remaining_paper_20261127_manifest.json').read_text())['dinov3_arcface']
failed=[]
for j in jobs:
 cmd=j['cmd'].copy();cmd[2]=str(r/'sota2026/train_dinov3_arcface_factorial_fp32_20261128.py');cmd[cmd.index('--output-tag')+1]='convergence1000_pat20_fp32arc_20261128'
 tag=j['tag']+'_fp32arc_20261128'
 print(time.strftime('%FT%T%z'),'RUN',tag,flush=True)
 with (out/(tag+'.log')).open('a') as f:
  f.write('COMMAND '+repr(cmd)+'\n');f.flush()
  rc=subprocess.run(cmd,cwd=r,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT).returncode
 print(time.strftime('%FT%T%z'),'DONE' if rc==0 else 'FAILED',tag,rc,flush=True)
 if rc:failed.append(tag)
print('FINISHED',failed,flush=True)
sys.exit(bool(failed))
