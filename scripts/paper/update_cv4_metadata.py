from pathlib import Path
import json
R=Path('/home/simon/otitenet')
for task in ['patient_inductive_v3_cv4x5_binary','patient_inductive_v3_cv4x5_4classes']:
 out=R/'paper_outputs'/task
 queue=out/'queue.json'
 jobs=json.loads(queue.read_text())
 for j in jobs:
  cmd=j['command']
  if '--evaluation_protocol' in cmd:cmd[cmd.index('--evaluation_protocol')+1]=task
  else:cmd.extend(['--evaluation_protocol',task])
 queue.write_text(json.dumps(jobs,indent=2))
 # Running binary uses args in memory; relabel completed run records, without touching metrics or scores.
 for file in (R/'logs'/task).glob('*/run_metadata.json'):
  d=json.loads(file.read_text())
  if d.get('args',{}).get('evaluation_protocol')=='patient_inductive_v2':
   d['args']['evaluation_protocol']=task
   file.write_text(json.dumps(d,indent=2))
 for file in (R/'logs'/task).glob('*/evaluation_contract.json'):
  d=json.loads(file.read_text())
  if d.get('evaluation_protocol')=='patient_inductive_v2':
   d['evaluation_protocol']=task
   file.write_text(json.dumps(d,indent=2))
 print(task,'queue corrected; existing metadata aligned')
