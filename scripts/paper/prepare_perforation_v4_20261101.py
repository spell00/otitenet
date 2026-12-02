#!/usr/bin/env python3
"""Stage external OtiteNet data for v4 experiments without modifying prior runs."""
from pathlib import Path
from collections import Counter
import csv, hashlib, re, json, shutil
from PIL import Image, ImageOps
ROOT = Path('/home/simon/otitenet')
SRC = ROOT/'data/datasets/external/perforation_candidates_20261101'
OUT = ROOT/'data/perforation_v4_20261101'
POOL = OUT/'external_images_64'
POOL.mkdir(parents=True, exist_ok=True)
EXTS = {'.png','.jpg','.jpeg','.bmp','.webp'}
def dhash(path):
    with Image.open(path) as im:
        im.draft('RGB',(128,128))
        a = list(ImageOps.grayscale(im).resize((9,8)).getdata())
    return sum((a[y*9+x] > a[y*9+x+1]) << (y*8+x) for y in range(8) for x in range(8))
def metric(a,b): return (a^b).bit_count()
def canonical(s):
    return re.sub(r'\.rf\.[^.]+$', '', Path(s).stem, flags=re.I).lower().replace(' ', '_')
def label_of(src, raw):
    k=raw.casefold().strip()
    if src == 'DeepORL':
        if 'tympan normal' in k:return 'Normal'
        if 'cerumen' in k:return 'Wax'
        if 'aérateur' in k or 'aérateur' in k:return 'Tube'
        return 'NotNormal'
    if src.startswith('tfs'):
        return 'Normal' if k=='normal_tm' else 'NotNormal'
    if src=='figshare_eardrum':
        return 'Normal' if k=='normal' else 'Wax' if k=='earwax' else 'Tube' if k=='tympanostomytubes' else 'NotNormal'
    return 'NotNormal'
def rows():
    p=SRC/'DeepORL'
    for f in p.rglob('*'):
        if f.suffix.lower() in EXTS:
            yield ('DeepORL',f,f.parent.name,f.parent.parent.name)
    p=SRC/'perforation-CSOM-multiclass'
    for f in p.glob('*/_classes.csv'):
        with f.open() as h:
            for r in csv.DictReader(h):
                if r.get('Perforation-CSOM','0').strip()=='1':
                    yield ('perforation-CSOM',f.parent/r['filename'],'Perforation-CSOM',f.parent.name)
    for name in ['tfs_multiclass1','tfs_multiclass2']:
        p=SRC/name
        for f in p.glob('*/_classes.csv'):
            with f.open() as h:
                for r in csv.DictReader(h):
                    positive=[k for k,v in r.items() if k!='filename' and v.strip()=='1']
                    if not positive: continue
                    if 'normal_tm' in positive and len(positive)>1:continue
                    raw='|'.join(positive)
                    yield (name,f.parent/r['filename'],raw,f.parent.name)
    p=SRC/'figshare_eardrum/extracted/eardrum'
    for f in p.rglob('*'):
        if f.suffix.lower() in EXTS:
            yield ('figshare_eardrum',f,f.parent.name,'unspecified')
# Avoid collisions with Quebec holdouts and training, through hash comparisons.
quebec=ROOT/'data/datasets/inference'
qhash=[]
for f in quebec.iterdir():
    if f.suffix.lower() in EXTS:
        try:qhash.append((f.name,dhash(f)))
        except Exception:pass
kept=[]; excluded=[]; dup_exact=set(); dup_name=set(); errors=[]
for src, f, raw, split in rows():
    if not f.is_file():
        errors.append({'source':src,'file':str(f),'error':'missing'});continue
    try:
        sha=hashlib.sha256(f.read_bytes()).hexdigest()
        h=dhash(f)
        key=(src,canonical(f.name))
        group_match=re.search(r'(p\d+)_frame_',f.name,re.I)
        subject=(src+':'+(group_match.group(1).lower() if group_match else canonical(f.name)))
        lab=label_of(src,raw)
        if sha in dup_exact or key in dup_name:
            excluded.append({'file':str(f),'reason':'duplicate_sha_or_source_filename'});continue
        close=[n for n,v in qhash if metric(h,v)<=2]
        if close:
            excluded.append({'file':str(f),'reason':'possible_Quebec_image_overlap','matches':close[:5]});continue
        name='ext_'+src+'_'+sha[:20]+'.png'
        target=POOL/name
        if not target.exists():
            with Image.open(f) as im:
                im.draft('RGB',(256,256))
                ImageOps.exif_transpose(im).convert('RGB').resize((64,64)).save(target)
        kept.append({'dataset':src,'name':name,'raw_label':raw,'label':lab,'group':'train','subject_id':subject,
                     'sha256':sha,'source_path':str(f.relative_to(SRC)),'original_split':split,'dhash':hex(h)})
        dup_exact.add(sha);dup_name.add(key)
    except Exception as e:
        errors.append({'source':src,'file':str(f),'error':str(e)})
fields=list(kept[0])
with (OUT/'external_manifest.csv').open('w',newline='') as h:
    w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(kept)
with (OUT/'excluded_review.json').open('w') as h:json.dump(excluded,h,indent=2)
with (OUT/'errors.json').open('w') as h:json.dump(errors,h,indent=2)
print('External kept',len(kept),'labels',dict(Counter((r['dataset'],r['label']) for r in kept)),'excluded',len(excluded),'errors',len(errors),flush=True)
# Create independent v4 scenario datasets: old images symlinked, additions train-only.
remaps={'00035-D-4août2025.jpeg','00035-G-4août2025.jpeg'}
total_scenarios=0
for variant in ['binary','4classes']:
    old=ROOT/('data/patient_inductive_v3_rotating5fold_'+variant)
    new=ROOT/('data/patient_inductive_v4_perforation20261101_'+variant)
    new.mkdir(parents=True,exist_ok=True)
    scenario_rows=[]
    for olddir in sorted(old.glob('patient_inductive_v3_rotating5fold_*')):
        if not olddir.is_dir() or not (olddir/'infos.csv').exists():continue
        outdir=new/olddir.name.replace('v3_rotating5fold','v4_perforation20261101')
        outdir.mkdir(parents=True,exist_ok=True)
        with (olddir/'infos.csv').open() as h:original=list(csv.DictReader(h))
        if not original: continue
        rows_new=[]; nchange=0
        for row in original:
            row=dict(row)
            if row['dataset']=='inference' and row['name'] in remaps:
                assert row['label']=='NotNormal',row
                row['label']='Normal';nchange+=1
            rows_new.append(row)
            p=olddir/row['name']
            assert p.exists(),f'Cannot resolve original {p}'
            target=outdir/row['name']
            if not target.exists():target.symlink_to(p.resolve())
        assert nchange==2, f'Expected two Québec relabels, got {nchange} for {olddir}'
        original_cols=list(original[0])
        for entry in kept:
            new_label=entry['label']
            if variant=='binary' and new_label!='Normal':new_label='NotNormal'
            row={k:'' for k in original_cols}
            row.update(dataset=entry['dataset'],name=entry['name'],raw_label=entry['raw_label'],
                       label=new_label,group='train')
            if 'subject_id' in row:row['subject_id']=entry['subject_id']
            rows_new.append(row)
            target=outdir/entry['name']
            if not target.exists():target.symlink_to((POOL/entry['name']).resolve())
        with (outdir/'infos.csv').open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=original_cols);w.writeheader();w.writerows(rows_new)
        scenario_rows.append({'scenario':outdir.name,'dataset_path':str(outdir),'old_rows':len(original),
                              'new_training_rows':len(kept),'quebec_relabels':nchange})
        total_scenarios+=1
    with (new/'scenario_manifest.csv').open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=['scenario','dataset_path','old_rows','new_training_rows','quebec_relabels'])
        w.writeheader();w.writerows(scenario_rows)
    print(variant,len(scenario_rows),'scenarios created',flush=True)
report={'run_name':'otitenet_perforation_v4_20261101','all_external_images_train_only':True,
        'source_image_count':len(kept),'excluded_count':len(excluded),'errors_count':len(errors),
        'quebec_relabel_images':sorted(remaps),'prior_runs_modified':False,
        'patient_group_warning':'source video frames must not be independently split; external images train only',
        'note':'Additional source labels may need clinical review; 64px anchor images are ready.'}
(OUT/'preparation_report.json').write_text(json.dumps(report,indent=2))
print('DONE',total_scenarios,'scenarios',flush=True)
