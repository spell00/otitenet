
import json,os,subprocess,time,sys
from pathlib import Path
root=Path('/home/simon/otitenet');os.chdir(root)
base=root/'paper_outputs/drive_review_20261017'
status=base/'paperstyle_refresh_status.json'
def save(**x):status.write_text(json.dumps(dict(time=time.time(),**x),indent=2))
def run(args,env=None):subprocess.run(args,check=True,env=env)
try:
 for mode,source,out in [('binary','binary','binary_paperstyle'),('four','four_provisional_rank01','four_provisional_rank01_paperstyle')]:
  save(state='running',mode=mode,output=out,stage='maps')
  env=dict(os.environ,PYTHONPATH='src',OTITENET_FROZEN_SOURCE=source)
  run(['.conda/bin/python','-u','scripts/paper/export_otitenet_review_paperstyle.py','--mode',mode,'--output-name',out,'--allow-incomplete'],env)
  import pandas as pd
  old=pd.read_csv(base/source/'predictions_all_target_images.csv').sort_values(['repeat','name']).reset_index(drop=True)
  new=pd.read_csv(base/out/'predictions_all_target_images.csv').sort_values(['repeat','name']).reset_index(drop=True)
  cols=['repeat','name','role','true_label','predicted_label','predicted_probability']+[c for c in old if c.startswith('probs_')]
  pd.testing.assert_frame_equal(old[cols],new[cols],check_dtype=False,atol=1e-12,rtol=1e-12)
  assert new.attribution_native_height.eq(4).all() and new.attribution_native_width.eq(4).all()
  save(state='running',mode=mode,output=out,stage='pdfs')
  env=dict(os.environ,PYTHONPATH=str(base/'review_deps'))
  run(['.conda/bin/python','scripts/paper/build_review_pdfs.py',str(base/out)],env)
  run(['.conda/bin/python','scripts/paper/enrich_review_audit_generic.py',str(base/out)],env)
  run(['.conda/bin/python','scripts/paper/attach_otitenet_clinical_metadata.py',out],env)
  test=subprocess.run(['.conda/bin/python','-c','import fitz'],env=env)
  if test.returncode:run(['.conda/bin/python','-m','pip','install','--target',str(base/'review_deps'),'pymupdf'],env)
  run(['.conda/bin/python','scripts/paper/deduplicate_review.py',str(base),out],env)
  (base/out/'PAPERSTYLE_READY.json').write_text(json.dumps({'state':'ready_for_visual_QA_and_upload','source':source,'native_shape':[4,4],'display_max_pixels':1200,'predictions_unchanged':True,'clinically_validated_localization':False},indent=2))
 save(state='ready_for_visual_QA_and_upload',outputs=['binary_paperstyle','four_provisional_rank01_paperstyle'])
except Exception as e:
 save(state='failed',error=repr(e));raise
