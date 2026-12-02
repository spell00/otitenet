#!/usr/bin/env python3
"""Local VM1 gallery for revised Québec crops. No external hosting."""
from pathlib import Path
from html import escape
import pandas as pd, numpy as np, cv2
ROOT=Path('/home/simon/otitenet/data/quebec_circle_square_v2_20261103')
OLD=Path('/home/simon/otitenet/data/quebec_circle_square_20261102')
OUT=ROOT/'review_gallery'
OUT.mkdir(exist_ok=True)
audit=pd.read_csv(ROOT/'crop_audit.csv')
assert len(audit)==243 and audit.name.is_unique
rows=[]
for i,r in audit.iterrows():
 name=str(r['name'])
 img=ROOT/'images_512'/name
 assert img.is_file()
 rows.append(f'<article class="item"><a href="../images_512/{escape(name,quote=True)}" target="_blank"><img loading="lazy" src="../images_512/{escape(name,quote=True)}" alt="{escape(name,quote=True)}"></a><div class="fname">{escape(name)}</div><div class="sub">Crop +{(r.new_old_side_ratio-1)*100:.0f}%</div></article>')
head="""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>OtiteNet Quebec crop v2</title><style>
body{font:15px system-ui,sans-serif;background:#f6f7f8;color:#1c2630;max-width:1400px;margin:24px auto;padding:0 18px}
h1{font-size:1.8em}p{line-height:1.5}.sub{color:#596776;font-size:12px}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(205px,1fr));gap:14px}
.item{background:white;border:1px solid #dee4e9;border-radius:10px;padding:8px}.item img{display:block;width:100%;aspect-ratio:1;object-fit:contain;background:black;border-radius:5px}
.fname{font-size:12px;font-family:monospace;overflow-wrap:anywhere;margin-top:6px}.toolbar{position:sticky;top:0;background:#f6f7f8;padding:10px 0;z-index:10}
input{padding:9px 12px;min-width:280px;border-radius:7px;border:1px solid #bbc}.review{max-width:950px;max-height:900px;object-fit:contain}
</style></head><body><h1>OtiteNet • Québec crop v2</h1><p>243 processed Québec images. The square is approximately 15% wider than v1. All source annotation areas and pixels outside the clinical viewport are masked black. Originals remain untouched. This is a private, locally hosted review on vm1, not a public website.</p><p><a href="../crop_audit.csv">Image-by-image crop audit</a> | <a href="../summary.json">Method and verification</a> | <a href="../../quebec_circle_square_20261102/review_gallery/index.html">Old v1 gallery</a></p><details><summary>Show raw / v1 / v2 comparison (contains original text)</summary><p>Three columns: source image, old crop v1, new crop v2. This comparison includes original unmasked text in the first column, for private verification.</p><a href="../sample_original_v1_v2.jpg"><img class="review" loading="lazy" src="../sample_original_v1_v2.jpg" alt="Old vs new crop comparison"></a></details><div class="toolbar"><label>Filter by filename: <input id="query" placeholder="e.g. 00035-D or 0155-D" oninput="filterTiles()"></label> <span id="counter">243 images</span></div><div class="grid" id="grid">"""
tail="""</div><script>function filterTiles(){var s=document.getElementById('query').value.toLowerCase().trim(),n=0;document.querySelectorAll('.item').forEach(function(e){var show=e.textContent.toLowerCase().includes(s);e.style.display=show?'':'none';if(show)n++});document.getElementById('counter').textContent=n+' images';}</script></body></html>"""
(OUT/'index.html').write_text(head+'\n'.join(rows)+tail)
print('GALLERY_CREATED',OUT/'index.html',len(rows))
# Four-by-five contact sheets for rapid auditing without the browser.
for start in range(0,len(audit),20):
 chunk=audit.iloc[start:start+20]
 blocks=[]
 for _,row in chunk.iterrows():
  im=cv2.imread(str(ROOT/'images_512'/row['name']))
  assert im is not None
  img=cv2.resize(im,(238,238),interpolation=cv2.INTER_AREA)
  canvas=np.zeros((271,238,3),np.uint8)
  canvas[:238]=img
  cv2.putText(canvas,row['name'][:24],(4,254),cv2.FONT_HERSHEY_SIMPLEX,.37,(255,255,255),1,cv2.LINE_AA)
  blocks.append(canvas)
 while len(blocks)<20:
  blocks.append(np.zeros((271,238,3),np.uint8))
 sheet=np.vstack([np.hstack(blocks[i:i+4]) for i in range(0,20,4)])
 cv2.imwrite(str(OUT/f'sheet_{start//20+1:02d}.jpg'),sheet,[int(cv2.IMWRITE_JPEG_QUALITY),90])
print('SHEETS_CREATED',len(list(OUT.glob('sheet_*.jpg'))))
