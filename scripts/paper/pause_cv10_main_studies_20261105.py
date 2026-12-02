#!/usr/bin/env python3
"""Pause/resume exactly three OtiteNet CV10 training trees without losing in-flight progress.
SIGSTOP pauses GPU compute but reserves existing GPU memory. SIGCONT restores same state.
"""
import datetime
import json
import os
import psutil
import signal
import sys
from pathlib import Path

STATE=Path('/home/simon/otitenet/paper_outputs/paused_cv10_main_studies_20261105.json')
TARGETS={
 'arcface_80':(2812944,'run_joint80_corrected153_20261103.py'),
 'cnn_80':(2715178,'run_cnn_enhanced_cv10_corrected153_20261104_fixed.py'),
 'cnn_0':(2759637,'run_cnn_zero_cv10_corrected153_20261104.py'),
}
KEEP=(1042390,'run_siamese_cv10_supports_10trials_20261105.py')

def record(p):
 return {'pid':p.pid,'created':p.create_time(),'cmdline':p.cmdline(),'name':p.name()}

def find_live(pid,created=None):
 try:
  p=psutil.Process(int(pid))
  if created is not None and abs(p.create_time()-created)>0.001:
   raise RuntimeError('PID recycled '+str(pid))
  return p if p.is_running() else None
 except psutil.NoSuchProcess:
  return None

def timestamp():
 return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')

def pause():
 if STATE.is_file() and json.loads(STATE.read_text()).get('active'):
  print('ALREADY_PAUSED',STATE)
  return
 keep=find_live(KEEP[0])
 assert keep is not None and KEEP[1] in ' '.join(keep.cmdline()),'New siamese scheduler not running'
 roots={}
 for label,(pid,expected) in TARGETS.items():
  p=find_live(pid)
  assert p is not None and expected in ' '.join(p.cmdline()),f'Missing/changed launcher {label}'
  roots[label]=p
 snapshot={'active':True,'paused_utc':timestamp(),'paused_studies':{},'keep':record(keep)}
 for label,p in roots.items():
  # Capture workers before suspending launcher, then expand after launcher is stopped.
  children=p.children(recursive=True)
  os.kill(p.pid,signal.SIGSTOP)
  try: children+=p.children(recursive=True)
  except Exception: pass
  seen=set()
  records=[]
  for c in sorted(children,key=lambda x:x.pid,reverse=True):
   if c.pid in seen:continue
   seen.add(c.pid)
   try:
    records.append(record(c))
    os.kill(c.pid,signal.SIGSTOP)
   except (psutil.NoSuchProcess,ProcessLookupError):pass
  snapshot['paused_studies'][label]={'root':record(p),'workers':records}
  print('PAUSED',label,'root',p.pid,'descendants',len(records),flush=True)
 STATE.parent.mkdir(parents=True,exist_ok=True)
 tmp=STATE.with_suffix('.tmp')
 tmp.write_text(json.dumps(snapshot,indent=2,ensure_ascii=False)+'\n')
 os.replace(tmp,STATE)
 print('PAUSE_STATE',STATE)
 print('KEEP_RUNNING',keep.pid,keep.status())

def resume():
 if not STATE.exists():raise RuntimeError('No pause state found')
 state=json.loads(STATE.read_text())
 if not state.get('active'):
  print('ALREADY_RESUMED')
  return
 for label,job in state['paused_studies'].items():
  # Bring workers back before the waiting launcher; verify PID creation time.
  for rec in job['workers']+[job['root']]:
   p=find_live(rec['pid'],rec['created'])
   if p is None:
    print('MISSING',label,rec['pid'])
    continue
   os.kill(p.pid,signal.SIGCONT)
  print('RESUMED',label)
 state['active']=False
 state['resumed_utc']=timestamp()
 STATE.write_text(json.dumps(state,indent=2)+'\n')
 print('RESUME_DONE')

def status():
 if STATE.exists():
  state=json.loads(STATE.read_text())
  print('STATE_ACTIVE',state.get('active'))
  for label,job in state.get('paused_studies',{}).items():
   rec=job['root'];p=find_live(rec['pid'],rec['created'])
   print(label,'root',rec['pid'],'state',p.status() if p else 'not-running','workers',len(job['workers']))
 p=find_live(KEEP[0])
 print('SIAMESE_QUEUE',p.pid if p else 'absent',p.status() if p else 'absent')

if __name__=='__main__':
 action=sys.argv[1] if len(sys.argv)>1 else 'status'
 if action=='pause': pause()
 elif action=='resume':resume()
 elif action=='status':status()
 else:raise ValueError(action)
