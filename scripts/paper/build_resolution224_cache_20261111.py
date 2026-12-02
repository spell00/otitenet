#!/usr/bin/env python3
"""Save lossless 224px image caches for corrected-label CV10 resolution comparison.
Does not modify original fold manifests or active training.
"""
from pathlib import Path
from PIL import Image
import pandas as pd
import hashlib, json, os, time
R=Path('/home/simon/otitenet')
D=R/'data/otitenet_v2_hpo_cv10_stratified_20261103/binary'
OUT=R/'data/otitenet_v2_cv10_resolution224_cache_20261111'
LEVELS=['0p8','0p5','0p25','0p1','0p0']
MANIFESTS={}
refs={}
for level in LEVELS:
    m=pd.read_csv(D/f'manifest_{level}.csv')
    assert len(m)==10
    MANIFESTS[level]=[str(x) for x in m.dataset_path]
    for fold in m.dataset_path:
        p=Path(fold)
        f=pd.read_csv(p/'infos.csv')
        assert f.name.is_unique
        for name in f.name:
            src=(p/name).resolve(strict=True)
            old=refs.get(name)
            if old is not None and old!=src:
                raise ValueError(f'Source image changes across folds/support: {name}: {old} vs {src}')
            refs[name]=src
print('VALIDATED',len(refs),'unique images across',sum(map(len,MANIFESTS.values())),'fold datasets',flush=True)
OUT.mkdir(parents=True,exist_ok=True)
rows=[]
for i,(name,src) in enumerate(sorted(refs.items()),1):
    with Image.open(src) as img:
        im=img.convert('RGB')
        original=im.size
        for variant in ('direct224','low64_up224'):
            output=OUT/variant/'images'/(hashlib.sha256(name.encode()).hexdigest()[:20]+'.png')
            output.parent.mkdir(parents=True,exist_ok=True)
            if not output.exists():
                pic=im.resize((64,64)) if variant=='low64_up224' else im
                pic=pic.resize((224,224))
                pic.save(output,format='PNG',compress_level=4)
            rows.append(dict(variant=variant,name=name,original_path=str(src),original_width=original[0],original_height=original[1],cache_path=str(output)))
    if i%250==0: print('CACHED',i,'/',len(refs),flush=True)
pd.DataFrame(rows).to_csv(OUT/'image_index.csv',index=False)
(OUT/'manifest_paths.json').write_text(json.dumps(MANIFESTS,indent=2)+'\n')
(OUT/'README.txt').write_text(
    'Lossless 224x224 cache for corrected-label CV10 binary images.\n'
    'direct224: original RGB image resized directly to 224x224.\n'
    'low64_up224: original RGB resized to 64x64 then to 224x224.\n'
    'Same PIL resize operations as data_getters.py, no normalization or augmentations baked in.\n'
    'Training/validation/test splits remain in the original CV10 fold infos.csv files.\n'
    'Active runs still use original files with on-the-fly resize; cache is for future reuse.\n'
    'image_index.csv maps each original name to its cached PNG.\n')
print('CACHE_COMPLETE',len(refs),'images',len(rows),'variant-images',flush=True)
