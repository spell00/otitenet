#!/usr/bin/env python3
"""Adaptive text exclusion preview for Québec otoscopy.

V3 retains the v2 field geometry, but swaps the full-width top and bottom
blackout bands for fixed, instrument-overlay-specific ROIs. This retains
middle-right anatomy in the first 10% of the frame, and right-side tissue
near the bottom. ROIs are source-coordinate, not per-patient estimates.
The original and v2 datasets remain unchanged.

IMPORTANT: This is a human-QC preview. Some source images might have overlays
outside the expected instrument overlay ROIs. Inspect before training.
"""
import importlib.util,json
from pathlib import Path
import pandas as pd,cv2,numpy as np

ROOT=Path('/home/simon/otitenet')
SOURCE=ROOT/'data/datasets/inference'
V1=ROOT/'data/quebec_circle_square_20261102'
V2=ROOT/'data/quebec_circle_square_v2_20261103'
OUT=ROOT/'data/quebec_circle_square_v3_preview_20261103'
spec=importlib.util.spec_from_file_location('cropv2',ROOT/'scripts/paper/quebec_circle_square_v2_20261103.py')
cropv2=importlib.util.module_from_spec(spec);spec.loader.exec_module(cropv2)

# These text regions are defined in ORIGINAL full-resolution photo fractions.
# Source preview shows name and side near upper-left, arrow at upper-right,
# and scanner/time near bottom-left.
TEXT_REGIONS=(
 ('top_left_name',0.00,0.00,0.70,0.105),
 ('top_right_arrow',0.82,0.00,1.00,0.090),
 ('bottom_camera_stamp',0.00,0.907,0.92,1.00),
)
SELECT=[
'00001-D-27mai2025-2.jpeg','00001-G-27mai2025-2.jpeg',
'00002-D-30mai2025-1.jpeg','00002-G-30mai2025-3.jpeg',
'00004-D-5juin2025-5.jpeg','00004-G-5juin2025-5.jpeg',
'00013-D-26juin2025-2.jpeg','00035-D-4août2025.jpeg','00035-G-4août2025.jpeg',
'0054-D-13Mars2026.jpeg','0054-G-13Mars2026.jpeg','0083-G-20Mai2026.JPEG',
'0086-D-29Mai2026.JPEG','0110-D-29juin2026.jpeg',
'0145-D-27juillet2026.JPEG','0145-G-27juillet2026.JPEG',
'0153-D-31juillet2026.JPEG','0155-D-31juillet2026.JPEG',
'0164-D-4août2026.JPEG','0171-D-5août2026.JPEG',
'0177-D-7août2026.JPEG','0177-G-7août2026.JPEG',
]
def image_v3(name, entry):
    im=cv2.imread(str(SOURCE/name))
    if im is None:raise RuntimeError('Missing '+name)
    h,w=im.shape[:2]
    size=int(entry.side)
    x0=int(entry.x0);y0=int(entry.y0)
    raw=im[y0:y0+size,x0:x0+size].copy()
    assert raw.shape[:2]==(size,size)
    view=cv2.resize(raw,(512,512),interpolation=cv2.INTER_AREA)
    mask,scale=cropv2.clinical_mask(im)
    trans=np.array([[size*scale/512,0,x0*scale],
                    [0,size*scale/512,y0*scale]],dtype=np.float32)
    clinical=cv2.warpAffine(mask,trans,(512,512),
       flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP,
       borderMode=cv2.BORDER_CONSTANT,borderValue=0)>0
    ys=y0+(np.arange(512)+.5)*size/512
    xs=x0+(np.arange(512)+.5)*size/512
    text_mask=np.zeros((512,512),dtype=np.bool_)
    for label,left,top,right,bottom in TEXT_REGIONS:
        text_mask |= ((xs>=left*w)&(xs<right*w))[None,:] & ((ys>=top*h)&(ys<bottom*h))[:,None]
    approved=clinical & ~text_mask
    view[~approved]=0
    return view, dict(name=name,kept_frac=round(float(approved.mean()),4),
      no_clinical_frac=round(float((~clinical).mean()),4),
      text_mask_frac=round(float(text_mask.mean()),4),
      dark_frac=round(float((cv2.cvtColor(view,cv2.COLOR_BGR2GRAY)<22).mean()),4))

def tile(img, name, label):
    resized=cv2.resize(img,(280,280),interpolation=cv2.INTER_AREA)
    canvas=np.full((312,280,3),24,np.uint8)
    canvas[:280]=resized
    cv2.putText(canvas,label,(8,300),cv2.FONT_HERSHEY_SIMPLEX,.57,(236,236,236),1,cv2.LINE_AA)
    return canvas
def main():
    assert not OUT.exists(),'No overwrite: '+str(OUT)
    (OUT/'images_512').mkdir(parents=True)
    audit=pd.read_csv(V2/'crop_audit.csv').set_index('name',verify_integrity=True)
    assert set(SELECT).issubset(set(audit.index))
    records=[];sheets=[]
    for i,name in enumerate(SELECT):
        entry=audit.loc[name]
        view,row=image_v3(name,entry)
        original=cv2.imread(str(SOURCE/name))
        old=cv2.imread(str(V2/'images_512'/name))
        assert old is not None
        out=OUT/'images_512'/name
        assert cv2.imwrite(str(out),view,[int(cv2.IMWRITE_JPEG_QUALITY),94])
        records.append(row)
        # Gallery comparison with uncropped source for QC: contains identifiable
        # text in LEFT original only; never in user-facing training images.
        source_preview=cv2.resize(original,(280,280),interpolation=cv2.INTER_AREA)
        sections=np.hstack((tile(source_preview,name,'Original'),tile(old,name,'v2'),tile(view,name,'v3 ROI')))
        heading=np.full((38,840,3),28,np.uint8)
        cv2.putText(heading,name,(8,25),cv2.FONT_HERSHEY_SIMPLEX,.64,(242,242,242),1,cv2.LINE_AA)
        sheets.append(np.vstack((heading,sections)))
    pd.DataFrame(records).to_csv(OUT/'crop_audit.csv',index=False)
    canvas=np.vstack(sheets)
    assert cv2.imwrite(str(OUT/'comparison_original_v2_v3.jpg'),canvas,[int(cv2.IMWRITE_JPEG_QUALITY),91])
    summary={'state':'preview_only','n_processed':len(records),
       'not_suitable_for_training_without_manual_visual_review':True,
       'roi_mask_source_coordinates':TEXT_REGIONS,
       'retained_same_square_as_v2':True,
       'new_images_sha_policy':'originals and v2 unmodified'}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    df=pd.DataFrame(records)
    print('SUMMARY',json.dumps(summary),flush=True)
    print('CROP_DARK_FRACTION_MEAN',df.dark_frac.mean(),
       'SAMPLE_CROPS',len(df),'AVERAGE_KEPT',df.kept_frac.mean(),flush=True)
if __name__=='__main__':main()
