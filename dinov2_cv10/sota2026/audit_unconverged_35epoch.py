#!/usr/bin/env python3
"""Detect folds truncated by the 35-epoch ceiling rather than early-stopped.
Generate selection using only training logs, independent of test scores.
"""
import json,re
from pathlib import Path
out=Path(__file__).resolve().parent/'results'
records=[]
for p in sorted(out.glob('*.log')):
    n=p.stem
    if '_local80_' not in n or n.endswith('_convergence100_pat20') or 'resnet' in n:continue
    if any(x in n for x in ('launcher','queue','historical','local0','convergence1000','finetune')):continue
    s=p.read_text(errors='replace')
    row=re.findall(r'^fold=(\d+) epoch=(\d+) valid_auc=([0-9.]+) best_auc=([0-9.]+) stale=(\d+)\s*$',s,re.M)
    done={int(f) for f in re.findall(r'^FOLD_DONE\s+(\d+)\s+epoch',s,re.M)}
    if len(done)!=10 or not row:continue
    last={}
    for f,e,auc,best,stale in row:last[int(f)]=(int(e),int(stale))
    capped=sorted(f for f,(e,stale) in last.items() if e==35 and stale<9)
    if not capped:continue
    b=n
    m=re.match(r'^(dinov2_base|dinov2|dinov3_vits16|dinov3_vitb16|dinov3_convnext_tiny|swin|siglip2|convnextv2|biomedclip)_local80_(.*)$',b)
    if not m:continue
    arch,suffix=m.groups()
    if suffix.startswith('last'):
        q=re.fullmatch(r'last([24])_(ce|inv|CE|inverseTriplet)_(fgsm|FGSM|clean)',suffix)
        if not q:
            print('UNRECOGNIZED_SUFFIX',n,suffix)
            continue
        blocks=int(q.group(1));loss='inverseTriplet' if q.group(2).lower() in ('inv','inversetriplet') else 'CE';adv='FGSM' if q.group(3).lower()=='fgsm' else 'clean'
    elif suffix=='invtriplet_fgsm':
        blocks=4;loss='inverseTriplet';adv='FGSM'
    else:
        print('UNRECOGNIZED_NONLAST',n,suffix)
        continue
    records.append({'arch':arch,'blocks':blocks,'loss':loss,'adv':adv,'original_log':str(p),'capped_folds':capped,'reached_35':sorted(f for f,(e,_) in last.items() if e==35),'source_max_epochs':35,'source_patience':9})
unique={}
for r in records:
    k=(r['arch'],r['blocks'],r['loss'],r['adv'])
    if k not in unique:unique[k]=r
    else:
        unique[k]['capped_folds']=sorted(set(unique[k]['capped_folds']) | set(r['capped_folds']))
        unique[k]['additional_source_log']=str(r['original_log'])
records=list(unique.values())
(out/'convergence1000_audit.json').write_text(json.dumps({'method':'max epoch 35 reached and stale below 9, no early stop, using training logs only','eligible_configurations':records,'untested_legacy_protocol':'Old DINOv2-S 4 blocks FGSM fold 5 finished max epoch 100 without early stop, separate legacy trainer'},indent=2))
print('ELIGIBLE_CONFIGS',len(records),'CAPPED_FOLDS',sum(len(r['capped_folds']) for r in records))
for x in records:print(x['arch'],x['blocks'],x['loss'],x['adv'],'capped',x['capped_folds'])
