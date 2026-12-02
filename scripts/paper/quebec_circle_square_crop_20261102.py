#!/usr/bin/env python3
"""Reproducible Quebec-only otoscope viewport crop.

Input: original raw full-resolution Quebec photos (no source-image changes).
Detect the largest contiguous nonblack viewing region, fill dark holes,
find its maximal-inscribed-circle center, choose largest centered square
with >=97.5% viewport occupancy, resize to 512x512, log QC metrics.
All training splits must use the same source-independent preprocessing.
"""
from pathlib import Path
import argparse
import csv
import json
import math
import cv2
import numpy as np
import pandas as pd

R=Path('/home/simon/otitenet')
SOURCE=R/'data/datasets/inference'
NAMES=R/'data/perforation_v4_20261101/quebec_labels_corrected_for_cv4x5_20261102.csv'
OUTPUT=R/'data/quebec_circle_square_20261102'

def crop_region(rgb):
    h,w=rgb.shape[:2]
    scale=640.0/max(w,h)
    sw,sh=max(3,int(round(w*scale))),max(3,int(round(h*scale)))
    small=cv2.resize(rgb,(sw,sh),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
    smooth=cv2.GaussianBlur(gray,(9,9),0)
    bright=(smooth>22).astype(np.uint8)*255
    bright=cv2.morphologyEx(bright,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(29,29)))
    bright=cv2.morphologyEx(bright,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
    contours,_=cv2.findContours(bright,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:raise ValueError('No viewing region found')
    largest=max(contours,key=cv2.contourArea)
    area=cv2.contourArea(largest)
    if area/(sw*sh)<.18:raise ValueError(f'Implausible viewing area {area/(sw*sh):.3f}')
    mask=np.zeros_like(bright)
    cv2.drawContours(mask,[largest],-1,255,thickness=-1)
    # Pad with zero background: otherwise distanceTransform can select an
    # image-edge location for viewports that meet the image boundary.
    padded=cv2.copyMakeBorder(mask,1,1,1,1,cv2.BORDER_CONSTANT,value=0)
    dist=cv2.distanceTransform(padded,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    _,rad,_,pt=cv2.minMaxLoc(dist)
    cx,cy=int(pt[0])-1,int(pt[1])-1
    if rad<min(sw,sh)*.12:raise ValueError('Viewport center/radius implausible')
    # Square requires preserving mostly viewing region, not the full circular diameter.
    def occupancy(side):
        x0=max(0,int(round(cx-side/2)))
        y0=max(0,int(round(cy-side/2)))
        x1=min(sw,x0+int(round(side)))
        y1=min(sh,y0+int(round(side)))
        if x1-x0!=int(round(side)) or y1-y0!=int(round(side)):return 0
        return float(np.count_nonzero(mask[y0:y1,x0:x1]))/((x1-x0)*(y1-y0))
    lo=int(max(50,round(rad*1.15)))
    hi=int(min(sw,sh,round(rad*1.95),2*cx,2*(sw-cx),2*cy,2*(sh-cy)))
    if hi<lo:lo=max(16,hi//2)
    best=lo
    while lo<=hi:
        m=(lo+hi)//2
        if occupancy(m)>=0.975:best=m;lo=m+1
        else:hi=m-1
    # Preserve bounds exactly; centered on discovered viewport.
    ox=(cx-best/2)/scale
    oy=(cy-best/2)/scale
    side=best/scale
    bx0=int(max(0,round(ox)));by0=int(max(0,round(oy)))
    bx1=int(min(w,round(ox+side)));by1=int(min(h,round(oy+side)))
    pixel_side=min(bx1-bx0,by1-by0)
    assert pixel_side>min(h,w)*.3,(pixel_side,h,w,cx,cy,rad,lo,best,scale,area/(sw*sh))
    crop=rgb[by0:by0+pixel_side,bx0:bx0+pixel_side].copy()
    return crop,dict(cx_orig=round(cx/scale,2),cy_orig=round(cy/scale,2),
                     radius_orig=round(rad/scale,2),x0=bx0,y0=by0,
                     side=pixel_side,foreground_frac=round(area/(sw*sh),4),
                     square_occupancy=round(occupancy(best),4),
                     raw_dark_frac=round(float(np.mean(cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY)<22)),4),
                     crop_dark_frac=round(float(np.mean(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)<22)),4))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--all',action='store_true')
    a=p.parse_args()
    names=pd.read_csv(NAMES,usecols=['name']).name.tolist()
    assert len(names)==243 and len(set(names))==243
    if OUTPUT.exists():raise RuntimeError('Refusing overwrite '+str(OUTPUT))
    (OUTPUT/'images_512').mkdir(parents=True)
    results=[]
    samples=[]
    for i,name in enumerate(names):
        if not a.all and i>=14:break
        raw=cv2.imread(str(SOURCE/name))
        assert raw is not None,name
        print("CROPPING",name,flush=True)
        crop,meta=crop_region(raw)
        view=cv2.resize(crop,(512,512),interpolation=cv2.INTER_AREA)
        target=OUTPUT/'images_512'/name
        assert cv2.imwrite(str(target),view,[int(cv2.IMWRITE_JPEG_QUALITY),94]),target
        results.append(dict(name=name,original_height=raw.shape[0],original_width=raw.shape[1],
                            **meta))
        if i<14:
            before=cv2.resize(raw,(300,400),interpolation=cv2.INTER_AREA)
            x0=int(meta['x0']*300/raw.shape[1]);y0=int(meta['y0']*400/raw.shape[0]);s=int(meta['side']*300/raw.shape[1])
            cv2.rectangle(before,(x0,y0),(x0+s,y0+s),(0,255,0),3)
            after=cv2.resize(view,(300,400),interpolation=cv2.INTER_AREA)
            sample=np.concatenate([before,after],axis=1)
            cv2.putText(sample,f'{i+1} {name[:27]}',(7,25),cv2.FONT_HERSHEY_SIMPLEX,.49,(255,255,255),2,cv2.LINE_AA)
            samples.append(sample)
        if (i+1)%40==0:print('PROCESSED',i+1,'/',len(names),flush=True)
    pd.DataFrame(results).to_csv(OUTPUT/'crop_audit.csv',index=False)
    if samples:
        montage=np.concatenate(samples,axis=0)
        cv2.imwrite(str(OUTPUT/'sample_before_after.jpg'),montage,[int(cv2.IMWRITE_JPEG_QUALITY),85])
    audit=pd.DataFrame(results)
    summary={'state':'complete' if a.all else 'sample_only',
             'n_processed':len(results),'n_expected':243,
             'originals_unchanged':True,'method':'largest foreground component + inscribed circle + square foreground >=97.5%',
             'raw_dark_fraction_mean':float(audit.raw_dark_frac.mean()),
             'crop_dark_fraction_mean':float(audit.crop_dark_frac.mean()),
             'crop_dark_fraction_max':float(audit.crop_dark_frac.max()),
             'square_occupancy_min':float(audit.square_occupancy.min())}
    (OUTPUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('SUMMARY',json.dumps(summary),flush=True)
if __name__=='__main__':main()
