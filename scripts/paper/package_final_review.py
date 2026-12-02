
from pathlib import Path
import sys,json,subprocess,zipfile,hashlib,shutil,time
root=Path('/home/simon/otitenet/paper_outputs/drive_review_20261017')
name=sys.argv[1];src=root/name
assert (src/'COMPLETE.json').exists()
stage=root/(name+'_publish');stage.mkdir(exist_ok=True)
unique=src/'unique_split_review'
inventory=json.load(open(unique/'pdf_inventory_unique.json'))
env=None
for r in inventory:
 rel=r['path'];p=unique/rel;dest=stage/rel;dest.parent.mkdir(exist_ok=True,parents=True)
 if not dest.exists():
  cmd=['gs','-sDEVICE=pdfwrite','-dCompatibilityLevel=1.4','-dNOPAUSE','-dBATCH','-dQUIET','-dDetectDuplicateImages=true','-dDownsampleColorImages=true','-dColorImageDownsampleType=/Bicubic','-dColorImageResolution=180','-dAutoFilterColorImages=false','-dColorImageFilter=/DCTEncode','-dJPEGQ=85','-sOutputFile='+str(dest),str(p)]
  subprocess.run(cmd,check=True)
 if dest.stat().st_size>=10000000:
  cmd=[x.replace('ColorImageResolution=180','ColorImageResolution=150').replace('JPEGQ=85','JPEGQ=82') for x in cmd]
  subprocess.run(cmd,check=True)
 assert dest.stat().st_size<10000000,(str(dest),dest.stat().st_size)
 r['bytes']=dest.stat().st_size;r['display_compression']='Ghostscript max180dpi JPEG85;150dpi JPEG82 fallback for large files'
 print(rel,r['bytes'],flush=True)
for n in ['predictions_valid.csv','predictions_test.csv','README.md']:shutil.copy2(unique/n,stage/n)
for n in ['predictions_all_target_images.csv','selection.json','outcome_counts.csv','class_confusion_by_role.csv','reproduction_audit.json','review_audit_summary.json','model_metadata_all_repeats.json','model_signature.json','PAPERSTYLE_READY.json']:
 if (src/n).exists():shutil.copy2(src/n,stage/n)
(stage/'pdf_inventory_unique.json').write_text(json.dumps(inventory,indent=2))
audit=json.load(open(stage/'review_audit_summary.json'));audit['pdf_count']=len(inventory);audit['unique_split_rows']={role:len(__import__('pandas').read_csv(unique/('predictions_'+role+'.csv'))) for role in ['valid','test']};(stage/'review_audit_summary.json').write_text(json.dumps(audit,indent=2))
note='\n\n## Paper-style attribution revision\nResNet18 stage 3 final conv2, native 4x4 at 64px input, replaces the former native2x2 map. Display source photograph uses up to1200px JPEG92. PDF display uses max180dpi JPEG85, with150dpi JPEG82 fallback for files exceeding10MB; see per-file inventory. Final model selected exclusively by mean validation MCC across 24 completed configurations, five repetitions each. Saved probabilities of this newly selected model are authoritative where available; independently recomputed values/audits remain separate. For5NN this is the local embedding-distance contrast surrogate, never the gradient of a discrete vote. No medical localisation validation is claimed. Border/background responses are retained for review, not hidden or tuned away.\n'
with (stage/'README.md').open('a') as f:f.write(note)
subprocess.run(['.conda/bin/python','scripts/paper/stamp_paperstyle_pdfs.py',str(stage)],check=True,env=dict(__import__('os').environ,PYTHONPATH=str(root/'review_deps')))
archive=stage/('OtiteNet_'+name+'_metadata_and_maps.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for p in sorted((src/'metadata').rglob('*')):
  if p.is_file():z.write(p,p.relative_to(src))
 for p in sorted(src.glob('R*_attribution_maps.npz')):z.write(p,p.name)
 for p in stage.iterdir():
  if p.is_file() and p.suffix in ['.csv','.json','.md']:z.write(p,p.name)
 for p in [Path('/home/simon/otitenet/scripts/paper/export_otitenet_review_final_paperstyle.py'),Path('/home/simon/otitenet/scripts/paper/deduplicate_review.py'),Path('/home/simon/otitenet/scripts/paper/stamp_paperstyle_pdfs.py')]:z.write(p,'scripts/'+p.name)
zipout=root/(name+'_publish.zip')
with zipfile.ZipFile(zipout,'w',zipfile.ZIP_DEFLATED) as z:
 for p in sorted(stage.rglob('*')):
  if p.is_file():z.write(p,p.relative_to(stage))
info={'path':str(zipout),'bytes':zipout.stat().st_size,'sha256':hashlib.sha256(zipout.read_bytes()).hexdigest(),'files':len([p for p in stage.rglob('*') if p.is_file()])}
(root/(name+'_publish_manifest.json')).write_text(json.dumps(info,indent=2));print(json.dumps(info),flush=True)
