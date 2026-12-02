from pathlib import Path
import json,sys,hashlib,zipfile,os
import fitz
root=Path(sys.argv[1]);sel=json.load(open(root/'selection.json'));inv=json.load(open(root/'pdf_inventory_unique.json'))
for row in inv:
 p=root/row['path'];doc=fitz.open(p)
 for page in doc:
  W,H=page.rect.width,page.rect.height
  page.draw_rect(fitz.Rect(0,H-39,W,H-4),color=None,fill=(1,1,1),overlay=True)
  method='5-NN: Grad-CAM of local embedding-distance contrast; not a gradient of the votes.' if sel['family']!='cnn' else 'CNN: Grad-CAM of the predicted-class logit.'
  page.insert_text((30,H-29),method,fontsize=6.5)
  page.insert_text((30,H-19),'Native 4 x 4 map at 64px model input; enlarged for display. Medical localization is not validated.',fontsize=6.5)
  status='PROVISIONAL' if sel.get('selection_status')=='provisional' else 'Binary selected model' if sel['mode']=='binary' else 'FINAL'
  page.insert_text((30,H-9),status+' | One class versus all others | '+row['role'].upper(),fontsize=6.5)
 tmp=p.with_suffix('.stamped.pdf');doc.save(tmp,garbage=4,deflate=True);doc.close();os.replace(tmp,p)
 row['bytes']=p.stat().st_size;row['sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
 assert row['bytes']<10000000
 d=fitz.open(p);assert len(d)==row['pages'];assert 'Grad-CAM' in d[0].get_text();d.close()
(root/'pdf_inventory_unique.json').write_text(json.dumps(inv,indent=2))
# Refresh the inventory stored inside the metadata archive, preserving all maps/clinical records.
archive=next(root.glob('*metadata_and_maps.zip'));temp=archive.with_suffix('.new.zip')
with zipfile.ZipFile(archive) as src,zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as dst:
 for entry in src.infolist():
  if entry.filename!='pdf_inventory_unique.json':dst.writestr(entry,src.read(entry.filename))
 dst.write(root/'pdf_inventory_unique.json','pdf_inventory_unique.json')
os.replace(temp,archive)
doc=fitz.open(root/inv[0]['path']);doc[0].get_pixmap(matrix=fitz.Matrix(1.4,1.4)).save(root/'QA_stamped.png')
print(json.dumps({'pdfs':len(inv),'all_pages_verified':True,'max_bytes':max(r['bytes'] for r in inv)}))
