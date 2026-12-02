import json,math,shutil,sys
from pathlib import Path
import pandas as pd
import fitz
BASE=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/workspace/scratch/ce68a457f7c6/review')
for mode in (sys.argv[2:] or ['binary','four_provisional']):
 root=BASE/mode;out=root/'unique_split_review';out.mkdir(exist_ok=True)
 df=pd.read_csv(root/'predictions_all_target_images.csv')
 gallery=json.load(open(root/'gallery_index.json'))
 cats=['1_true_positives','2_true_negatives','3_false_negatives','4_false_positives']
 classes=sorted(set(r['inspected_class'] for r in gallery))
 selected={};counts={};inventory=[]
 for role in ['valid','test']:
  s=df[df.role.eq(role)].sort_values(['repeat','name'],kind='stable').drop_duplicates('name',keep='first')
  assert s.name.is_unique
  s=s.sort_values(['predicted_probability','name'],ascending=[False,True],kind='stable')
  s.to_csv(out/f'predictions_{role}.csv',index=False)
  selected[role]=set(zip(s['repeat'].astype(int),s['name']));counts[role]=len(s)
 for cat in cats:
  (out/cat).mkdir(exist_ok=True)
  for cls in classes:
   rows=sorted([r for r in gallery if r['category']==cat and r['inspected_class']==cls],key=lambda r:(-r['predicted_probability'],-r['class_probability'],r['name'],r['repeat']))
   src=fitz.open(root/cat/(cls+'.pdf'))
   assert len(src)==max(1,math.ceil(len(rows)/3))
   for role in ['valid','test']:
    keep=[(i,r) for i,r in enumerate(rows) if (int(r['repeat']),r['name']) in selected[role]]
    dst=fitz.open();W,H=src[0].rect.width,src[0].rect.height
    for pg in range(max(1,math.ceil(len(keep)/3))):
     page=dst.new_page(width=W,height=H)
     page.insert_text((30,34),cat[2:].replace('_',' ').title()+' - '+cls,fontsize=14)
     page.insert_text((30,49),f'OtiteNet {mode} | {role.upper()} | {len(keep)} unique images | page {pg+1}',fontsize=8)
     page.insert_text((30,62),'Earliest available repetition per image in this split; descending predicted confidence.',fontsize=7)
     for slot,(idx,r) in enumerate(keep[pg*3:pg*3+3]):
      oldslot=idx%3
      clip=fitz.Rect(0,77+oldslot*233,W,310+oldslot*233)
      page.show_pdf_page(fitz.Rect(0,77+slot*233,W,310+slot*233),src,idx//3,clip=clip)
     if not keep:page.insert_text((40,125),'No images in this category for the recorded labels.',fontsize=10)
     page.insert_text((30,H-28),'Predicted-class map; one-versus-rest grouping for the class named above.',fontsize=7)
     page.insert_text((30,H-18),'PROVISIONAL model' if json.load(open(root/'selection.json')).get('selection_status')=='provisional' else 'Selected model',fontsize=7)
    path=out/cat/f'{cls}_{role}.pdf';dst.save(path,garbage=4,deflate=True);dst.close()
    inventory.append({'path':str(path.relative_to(out)),'role':role,'class':cls,'rows':len(keep),'pages':max(1,math.ceil(len(keep)/3))})
   src.close()
 (out/'pdf_inventory_unique.json').write_text(json.dumps(inventory,indent=2))
 note='''\n\n## Unique-image review, validation and test separated\nThe current outcome PDFs are named CLASS_valid.pdf and CLASS_test.pdf. Each image appears once per split, using its lowest-numbered available repetition in that split, selected before confidence sorting. The same image may appear in both files if its role differs across repetitions; these are not globally disjoint pooled cohorts. For a given image and split, the same repetition is used across all class/outcome PDFs. No train or unused rows appear in these PDFs. The main all-target CSV and metadata/maps archive retain all five repetitions. The separate predictions_valid.csv and predictions_test.csv match the unique-image PDF selection. Historical pooled PDFs are archived. Labels and model predictions are unchanged.\n'''
 (out/'README.md').write_text((root/'README.md').read_text()+note)
 print(mode,counts,'PDFs',len(inventory),flush=True)
 # Render sample nonempty page for visual verification.
 for r in inventory:
  if r['rows']>0:
   d=fitz.open(out/r['path']);d[0].get_pixmap(matrix=fitz.Matrix(1,1)).save(out/'qa_unique.png');break
