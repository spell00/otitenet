#!/usr/bin/env python3
"""Sequential corrected-label training queue; 80%-support both protocols first."""
from pathlib import Path
import subprocess,os,time,json,sys,traceback
R=Path('/home/simon/otitenet')
OUT=R/'paper_outputs/otitenet_v2_hpo_cv10_corrected153_priority_queue_20261103';OUT.mkdir(parents=True,exist_ok=True)
PHASES=[
 ('01_joint80_initial','run_joint80_corrected153_20261103.py','0p8',True),
 ('02_history80_initial','run_history80_corrected153_20261103.py','0p8',True),
 ('03_joint80_remaining','run_joint80_corrected153_20261103.py','0p8',False),
 ('04_history80_remaining','run_history80_corrected153_20261103.py','0p8',False),
 ('05_joint10_restart','run_joint10_corrected153_20261103.py','0p1',False),
 ('06_history50_restart','run_history50_corrected153_20261103.py','0p5',False)]
for index,(label,script,level,baseline) in enumerate(PHASES):
 cmd=[sys.executable,'-u',str(R/'scripts/paper'/script),'--kind','binary','--support',level,'--trials','20']
 if baseline:cmd.append('--baseline_only')
 obj={'phase':label,'index':index+1,'n_phases':len(PHASES),'status':'running','updated':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'command':cmd,'patient153':'both ears Normal'}
 (OUT/'status.json').write_text(json.dumps(obj,indent=2)+'\n')
 print('START',label,flush=True)
 with (OUT/(label+'.log')).open('a') as f:
  code=subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONPATH':str(R/'src')+':'+str(R)}).returncode
 if code:
  obj['status']='failed';obj['returncode']=code;(OUT/'status.json').write_text(json.dumps(obj,indent=2)+'\n')
  print('FAILED',label,code,flush=True);sys.exit(code)
 print('FINISHED',label,flush=True)
(OUT/'status.json').write_text(json.dumps({'status':'completed','n_phases':len(PHASES),'patient153':'both ears Normal'},indent=2)+'\n')
print('ALL_CORRECTED_STUDIES_FINISHED',flush=True)
