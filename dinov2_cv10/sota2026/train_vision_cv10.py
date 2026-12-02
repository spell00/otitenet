"""Fixed-partition patient-grouped 80%-support comparisons of image-only pretrained encoders.

No zero-shot, no training on valid/test. One test prediction per Québec image.
Checkpoint and head selection: validation AUC only (logloss tie-break).
"""
import argparse, json, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from PIL import Image
from sklearn.metrics import roc_auc_score, matthews_corrcoef, log_loss
from transformers import AutoModel, AutoImageProcessor

ap=argparse.ArgumentParser()
ap.add_argument('--arch',choices=['siglip2','swin','convnextv2','biomedclip','dinov3_vits16','dinov3_vitb16','dinov3_convnext_tiny'],required=True)
ap.add_argument('--folds',type=int,default=10)
ap.add_argument('--epochs',type=int,default=35)
ap.add_argument('--patience',type=int,default=9)
ap.add_argument('--batch-size',type=int,default=24)
ap.add_argument('--device',default='cuda:0')
a=ap.parse_args()
root=Path(__file__).resolve().parents[1]
names={'siglip2':'google/siglip2-base-patch16-224','swin':'microsoft/swin-tiny-patch4-window7-224','convnextv2':'facebook/convnextv2-tiny-1k-224','biomedclip':'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224','dinov3_vits16':'DINOv3 ViT-S/16 LVD-1689M','dinov3_vitb16':'DINOv3 ViT-B/16 LVD-1689M','dinov3_convnext_tiny':'DINOv3 ConvNeXt Tiny LVD-1689M'}
name=names[a.arch]
out=root/'sota2026/results'/f'{a.arch}_partial_finetune'
out.mkdir(parents=True,exist_ok=True)
print('START',a.arch,name,'device',a.device,'time',time.strftime('%c'),flush=True)
if a.arch.startswith('dinov3_'):
    processor=None
elif a.arch=='biomedclip':
    import open_clip
    _model,_,processor=open_clip.create_model_and_transforms(name,device='cpu')
    del _model
else:
    processor=AutoImageProcessor.from_pretrained(name)
index=pd.read_csv(root/'image_index.csv').query("variant=='direct224'").reset_index(drop=True)
assert index.name.is_unique
lookup=pd.Index(index.name.to_numpy())
cache=root/'sota2026/results'/(f'{a.arch}_processed_pixels.pt' if not a.arch.startswith('dinov3_') else 'dinov3_imagenet_pixels.pt')
if cache.exists():
    pixels=torch.load(cache,map_location='cpu',weights_only=True)
    print('cached pixels',tuple(pixels.shape),flush=True)
else:
    ims=[]
    for i,p in enumerate(index.cache_path):
        with Image.open(root/'images'/Path(p).name) as im:
            ims.append(np.asarray(im.convert('RGB'),dtype=np.uint8))
    batches=[]
    for j in range(0,len(ims),48):
        if a.arch.startswith('dinov3_'):
            batch=torch.from_numpy(np.stack(ims[j:j+48])).permute(0,3,1,2).float()/255.
            batch=(batch-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
        elif a.arch=='biomedclip':
            batch=torch.stack([processor(Image.fromarray(im)) for im in ims[j:j+48]])
        else:
            batch=processor(images=ims[j:j+48],return_tensors='pt',do_resize=False,do_center_crop=False)['pixel_values']
        assert tuple(batch.shape[1:])==(3,224,224),tuple(batch.shape)
        batches.append(batch.to(torch.float16))
    pixels=torch.cat(batches).contiguous()
    torch.save(pixels,cache)
    print('processed images',tuple(pixels.shape),'time',time.strftime('%c'),flush=True)
xgpu=pixels.to(a.device,dtype=torch.float32,non_blocking=False)
del pixels
def features(base,x):
    if a.arch.startswith('dinov3_') or a.arch=='biomedclip':
        return base(x)
    return base(pixel_values=x).pooler_output

def make_model():
    if a.arch.startswith('dinov3_'):
        from dinov3.hub.backbones import dinov3_vits16,dinov3_vitb16,dinov3_convnext_tiny
        ckpts={
            'dinov3_vits16':'dinov3_vits16_pretrain_lvd1689m-08c60483.pth',
            'dinov3_vitb16':'dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth',
            'dinov3_convnext_tiny':'dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth',
        }
        path=root/'sota2026/weights'/ckpts[a.arch]
        assert path.is_file() and path.stat().st_size>10000000,'Missing pretrained DINOv3 checkpoint'
        factory={'dinov3_vits16':dinov3_vits16,'dinov3_vitb16':dinov3_vitb16,'dinov3_convnext_tiny':dinov3_convnext_tiny}[a.arch]
        base=factory(weights=str(path))
        if a.arch=='dinov3_convnext_tiny':
            tail_modules=[base.stages[-1],base.norm,base.head]
        else:
            tail_modules=[base.blocks[-4:],base.norm]
    elif a.arch=='biomedclip':
        whole,_,_=open_clip.create_model_and_transforms(name,device='cpu')
        base=whole.visual
        del whole
        tail_modules=[base.trunk.blocks[-4:],base.trunk.norm,base.head]
    else:
        base=AutoModel.from_pretrained(name,dtype=torch.float32)
    if a.arch=='siglip2':
        base=base.vision_model
        tail=base.encoder.layers[-4:]
        tail_modules=[tail]
        if hasattr(base,'head'):tail_modules.append(base.head)
        if hasattr(base,'post_layernorm'):tail_modules.append(base.post_layernorm)
    elif a.arch=='swin':
        tail_modules=[base.encoder.layers[-1],base.layernorm]
    elif a.arch=='convnextv2':
        tail_modules=[base.encoder.stages[-1],base.layernorm]
    base.requires_grad_(False)
    for module in tail_modules:module.requires_grad_(True)
    base=base.to(a.device)
    base.eval()
    with torch.no_grad():
        h=features(base,xgpu[:2])
        assert h is not None and h.ndim==2,h.shape
    head=nn.Linear(h.shape[-1],2).to(a.device)
    return base,head
def pred(base,head,rows,bs=48):
    base.eval();head.eval();p=[]
    with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.bfloat16):
        for b in rows.split(bs):
            h=features(base,xgpu[b])
            p.append(torch.softmax(head(h.float()),dim=1)[:,1].float().cpu())
    return torch.cat(p).numpy()

fold_results=[]
for fold in range(1,a.folds+1):
    path=out/f'0p8_fold{fold:02}.csv'
    if path.exists():
        print('SKIP existing',path,flush=True)
        fold_results.append(pd.read_csv(path))
        continue
    df=pd.read_csv(root/f'0p8/fold{fold:02}.csv')
    assert df.name.is_unique
    local=df.query("dataset=='inference' and group!='unused'")
    assert local.subject_id.notna().all(), 'Missing Québec patient identifiers'
    assert local.groupby('subject_id').group.nunique().max()==1, 'Patient leakage between splits'
    selected=lookup.get_indexer(df.name)
    assert (selected>=0).all() and len(selected)==len(index)
    ids=torch.tensor(selected,device=a.device)
    y=torch.tensor(df.label.eq('NotNormal').to_numpy().astype('int64'),device=a.device)
    grouped={g:torch.tensor(np.flatnonzero(df.group==g),device=a.device) for g in ['train','valid','test']}
    v=grouped['valid'];t=grouped['test'];tr=grouped['train']
    assert len(v)>0 and len(t)>0
    truth=y[v].cpu().numpy()
    assert len(np.unique(truth))==2
    seed=100+fold;torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    base,head=make_model()
    trainable=[p for p in base.parameters() if p.requires_grad]
    print('fold',fold,'train',len(tr),'valid',len(v),'test',len(t),'trainable',sum(p.numel() for p in trainable),flush=True)
    opt=torch.optim.AdamW([{'params':trainable,'lr':1.0e-5},{'params':head.parameters(),'lr':2.0e-4}],weight_decay=0.01)
    counts=torch.bincount(y[tr],minlength=2).float()
    weight=(len(tr)/counts.clamp_min(1))
    weight=weight/weight.min()
    weight=weight.clamp(max=3.0)
    best=(-1.,-float('inf'));stale=0
    best_state=None
    for epoch in range(1,a.epochs+1):
        base.train();head.train()
        order=tr[torch.randperm(len(tr),device=a.device)]
        for b in order.split(a.batch_size):
            opt.zero_grad(set_to_none=True)
            bx=xgpu[ids[b]]
            # train partial backbone; fixed pixel preprocessing and no leakage of other folds
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                h=features(base,bx)
                logits=head(h.float())
                loss=nn.functional.cross_entropy(logits.float(),y[b],weight=weight)
            if not torch.isfinite(loss):
                raise RuntimeError(f'non-finite loss at fold {fold} epoch {epoch}')
            loss.backward()
            nn.utils.clip_grad_norm_(trainable+list(head.parameters()),1.0)
            opt.step()
        vp=pred(base,head,ids[v])
        auc=float(roc_auc_score(truth,vp))
        tie=-float(log_loss(truth,vp,labels=[0,1]))
        metric=(auc,tie)
        if metric>best:
            best=metric;best_epoch=epoch;stale=0
            best_state={'base':{k:w.detach().cpu().clone() for k,w in base.state_dict().items() if k in {n for n,p in base.named_parameters() if p.requires_grad}},
                        'head':{k:w.detach().cpu().clone() for k,w in head.state_dict().items()}}
            # capture eval scores at actual checkpoint so no need to reload
            best_valid=vp.copy()
            best_test=pred(base,head,ids[t]).copy()
        else:stale+=1
        if epoch<=2 or epoch%5==0 or stale>=a.patience:
            print(f'fold={fold} epoch={epoch} valid_auc={auc:.4f} best_auc={best[0]:.4f} stale={stale}',flush=True)
        if stale>=a.patience:break
    assert best_state is not None
    result=df.loc[df.group.isin(['valid','test'])].copy()
    result.loc[result.group=='valid','score']=best_valid
    result.loc[result.group=='test','score']=best_test
    result['epoch']=best_epoch;result['fold']=fold;result['arch']=a.arch
    temp=path.with_suffix('.tmp');result.to_csv(temp,index=False);temp.replace(path)
    torch.save({'epoch':best_epoch,'best_valid_auc':best[0],**best_state},out/f'0p8_fold{fold:02}.pt')
    fold_results.append(result)
    print('FOLD_DONE',fold,'epoch',best_epoch,'valid_auc',best[0],flush=True)
    del base,head,opt
    torch.cuda.empty_cache()

pooled=pd.concat(fold_results,ignore_index=True)
summary={}
for group in ['valid','test']:
    d=pooled.query('group==@group')
    yy=d.label.eq('NotNormal').to_numpy()
    pp=d.score.to_numpy()
    assert len(d)==243 and d.name.nunique()==243,(group,len(d),d.name.nunique())
    summary[group]={'n':len(d),'auc':float(roc_auc_score(yy,pp)),'mcc_at_0p5':float(matthews_corrcoef(yy,pp>=.5)),'positives':int(yy.sum())}
(out/'summary.json').write_text(json.dumps({'model':name,'method':'partial vision encoder fine-tuning, cross entropy, select checkpoint by valid AUC','metrics':summary},indent=2))
print('FINISHED',a.arch,summary,flush=True)
