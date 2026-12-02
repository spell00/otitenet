import os,sys,json,subprocess,time,csv
from pathlib import Path
R=Path('/home/simon/otitenet')
os.chdir(R)
env={**os.environ,'PYTHONPATH':str(R/'src')+':'+str(R),'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','DVC_STUDIO_OFFLINE':'true'}
for task in ['patient_inductive_v3_cv4x5_binary','patient_inductive_v3_cv4x5_4classes']:
 out=R/'paper_outputs'/task
 job=json.loads((out/'queue.json').read_text())[0]
 status=out/'status.json'
 status.write_text(json.dumps({'state':'running','job':job['name'],'runs_expected':20}))
 log=out/'train.log'
 print('BEGIN',task,flush=True)
 with log.open('a') as f:
  proc=subprocess.Popen(job['command'],stdout=f,stderr=subprocess.STDOUT,env=env,cwd=R)
  rc=proc.wait()
 if rc:
  status.write_text(json.dumps({'state':'failed','returncode':rc}))
  raise SystemExit(f'FAILED {task} code={rc}')
 status.write_text(json.dumps({'state':'completed','returncode':0,'runs_expected':20}))
 print('DONE',task,flush=True)
