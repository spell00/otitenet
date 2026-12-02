#!/usr/bin/env python3
"""OtiteNet Quebec viewport crop v2: retain more field, remove overlay text.
The 243 original images are not altered. Full crop provenance is recorded.
No OCR, inpainting or synthetic replacement of clinical pixels: any overlay
bands and pixels outside viewing field become solid black.
"""
from pathlib import Path
import argparse,json
import cv2, numpy as np, pandas as pd

ROOT=Path('/home/simon/otitenet')
SRC=ROOT/'data/datasets/inference'
V1=ROOT/'data/quebec_circle_square_20261102'
OUT=ROOT/'data/quebec_circle_square_v2_20261103'
TOP_FRAC=.092
BOTTOM_START=.888
EXPAND=1.15
ERODE_SMALL_PX=3

def clinical_mask(raw):
    h,w=raw.shape[:2]
    scale=640/max(w,h)
    small=cv2.resize(raw,(int(round(w*scale)),int(round(h*scale))),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
    bright=np.uint8(cv2.GaussianBlur(gray,(9,9),0)>22)*255
    bright=cv2.morphologyEx(bright,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(29,29)))
    bright=cv2.morphologyEx(bright,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
    contours,_=cv2.findContours(bright,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:raise RuntimeError('No viewport contour')
    cont=max(contours,key=cv2.contourArea)
    if cv2.contourArea(cont)/bright.size<.18:raise RuntimeError('Too small foreground fraction')
    mask=np.zeros_like(bright)
    cv2.drawContours(mask,[cont],-1,255,-1)
    k=2*ERODE_SMALL_PX+1
    mask=cv2.erode(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)),iterations=1)
    return mask,scale

def crop_v2(name, info):
    original=cv2.imread(str(SRC/name))
    if original is None:raise RuntimeError('Missing original: '+name)
    h,w=original.shape[:2]
    size=min(w,h,int(round(float(info.side)*EXPAND)))
    cx=float(info.cx_orig);cy=float(info.cy_orig)
    x0=max(0,min(w-size,int(round(cx-size/2))))
    y0=max(0,min(h-size,int(round(cy-size/2))))
    crop=original[y0:y0+size,x0:x0+size]
    assert crop.shape[:2]==(size,size)
    view=cv2.resize(crop,(512,512),interpolation=cv2.INTER_AREA)
    mask,scale=clinical_mask(original)
    # From destination output pixel to original-image coordinates expressed in small-mask coordinates.
    trans=np.array([[size*scale/512.0,0,x0*scale],[0,size*scale/512.0,y0*scale]],dtype=np.float32)
    in_field=cv2.warpAffine(mask,trans,(512,512),
        flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT,borderValue=0)>0
    # These source photos have identifying / direction overlays at the top,
    # and a timestamp/camera label along the bottom, often in the circular field.
    # Black these entire source-coordinate bands, rather than inpaint text.
    orig_y=y0+(np.arange(512)+.5)*size/512.0
    allowed_y=(orig_y>=TOP_FRAC*h)&(orig_y<=BOTTOM_START*h)
    approved=in_field & allowed_y[:,None]
    view[~approved]=0
    # Small edge halo (no text) may remain only inside approved clinical mask.
    fraction=float(approved.mean())
    assert fraction>.46,(name,fraction)
    return original,view,dict(x0=x0,y0=y0,side=size,
         old_side=int(info.side),new_old_side_ratio=round(size/float(info.side),4),
         text_top_end_y=int(round(TOP_FRAC*h)),text_bottom_start_y=int(round(BOTTOM_START*h)),
         kept_fraction=round(fraction,4),
         dark_fraction=round(float((cv2.cvtColor(view,cv2.COLOR_BGR2GRAY)<22).mean()),4))

def montage(before, old, new, name, meta):
    # original shown for auditing only; all source photos remain private on vm1
    def tile(x,width=300,height=400):
        h,w=x.shape[:2]
        scale=min(width/w,height/h)
        a=cv2.resize(x,(int(round(w*scale)),int(round(h*scale))),interpolation=cv2.INTER_AREA)
        canvas=np.zeros((height,width,3),np.uint8)
        xx=(width-a.shape[1])//2;yy=(height-a.shape[0])//2
        canvas[yy:yy+a.shape[0],xx:xx+a.shape[1]]=a
        return canvas
    banner=np.full((43,900,3),35,np.uint8)
    cv2.putText(banner,name[:45],(8,27),cv2.FONT_HERSHEY_SIMPLEX,.65,(240,240,240),1,cv2.LINE_AA)
    return np.vstack([banner,np.hstack([tile(before),tile(old),tile(new)])])

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--all',action='store_true')
    p.add_argument('--preview_count',type=int,default=16)
    a=p.parse_args()
    assert not OUT.exists(),'Refusing overwrite '+str(OUT)
    audit=pd.read_csv(V1/'crop_audit.csv')
    assert len(audit)==243 and audit.name.is_unique
    count=len(audit) if a.all else a.preview_count
    (OUT/'images_512').mkdir(parents=True)
    frames=[];meta=[]
    for i,entry in audit.iloc[:count].iterrows():
        name=entry['name']
        original,view,details=crop_v2(name,entry)
        out=OUT/'images_512'/name
        assert cv2.imwrite(str(out),view,[int(cv2.IMWRITE_JPEG_QUALITY),95])
        meta.append({'name':name,**details})
        if i<a.preview_count:
            old=cv2.imread(str(V1/'images_512'/name))
            frames.append(montage(original,old,view,name,details))
        if (i+1)%25==0:print('PROCESSED',i+1,'/',count,flush=True)
    df=pd.DataFrame(meta)
    df.to_csv(OUT/'crop_audit.csv',index=False)
    if frames:
        montage_out=np.vstack(frames)
        cv2.imwrite(str(OUT/'sample_original_v1_v2.jpg'),montage_out,
            [int(cv2.IMWRITE_JPEG_QUALITY),88])
    summary={'state':'complete' if a.all else 'preview',
        'n_processed':len(df),'n_expected':243,'originals_unchanged':True,
        'method':'enlarged v1 center crop (1.15x), viewport silhouette, upper/lower annotation blackout',
        'expand_factor':EXPAND,
        'top_annotation_zone_source_image_frac':TOP_FRAC,
        'bottom_annotation_zone_source_image_frac_start':BOTTOM_START,
        'outside_field_set_black':True,
        'annotation_pixels_black_not_inpainted':True,
        'side_increase_avg':float(df.new_old_side_ratio.mean()),
        'dark_frac_mean':float(df.dark_fraction.mean()),
        'smallest_kept_fraction':float(df.kept_fraction.min()),
        'clinical_review_required':True}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('SUMMARY',json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
