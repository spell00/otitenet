"""Apply confirmed patient-153 label to all current CV10 split manifests, retain pre-change audit."""
from pathlib import Path
import csv,json,hashlib
R=Path('/home/simon/otitenet')
AUD=R/'paper_outputs/otitenet_label_review_20261103';AUD.mkdir(exist_ok=True,parents=True)
DATA=['data/otitenet_v2_hpo_cv10_stratified_20261103','data/otitenet_v2_hpo_cv10_20261103']
TARGETS={'0153-D-31juillet2026.JPEG','0153-G-31juillet2026.JPEG'}
log=[]
for folder in DATA:
 for p in sorted((R/folder).glob('*/support_*/fold*/infos.csv')):
  content=p.read_bytes()
  with p.open(newline='') as f:
   reader=csv.DictReader(f);columns=reader.fieldnames;rows=list(reader)
  touched=[]
  for row in rows:
   if row['name'] in TARGETS:
    touched.append({'name':row['name'],'before':row['label'],'after':'Normal'})
    assert row['raw_label']=='Normal',p
    row['label']='Normal'
  assert len(touched)==2,(p,touched)
  if not any(x['before']!='Normal' for x in touched):continue
  import io
  buff=io.StringIO(newline='');writer=csv.DictWriter(buff,fieldnames=columns,lineterminator='\n');writer.writeheader();writer.writerows(rows)
  p.write_text(buff.getvalue())
  log.append({'path':str(p),'sha256_before':hashlib.sha256(content).hexdigest(),'sha256_after':hashlib.sha256(p.read_bytes()).hexdigest(),'changes':touched})
(AUD/'patient153_cv10_manifest_corrections.json').write_text(json.dumps({'reference':'User confirmed both 153-G and 153-D Normal','count_files':len(log),'changes':log,'legacy_checkpoints_unchanged':True},indent=2)+'\n')
print('UPDATED',len(log),'files; corrected 153-D from NotNormal to Normal; 153-G already Normal',flush=True)
