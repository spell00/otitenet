"""Matched historical 224x224 CE/ArcFace x IT x FGSM factorial benchmark.
Patient-grouped partitions; select checkpoints using validation MCC; test never used in selection.
Inductive inverseTriplet samples within train minibatches only.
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
ap.add_argument('--protocol',choices=['local80','local0','historical_source'],required=True)
ap.add_argument('--blocks',type=int,choices=[2,4],required=True)
ap.add_argument('--inverse-triplet',action='store_true')
ap.add_argument('--fgsm',action='store_true')
ap.add_argument('--arcface',action='store_true')
ap.add_argument('--arch',choices=['resnet18','siglip2','swin','convnextv2','biomedclip','dinov3_vits16','dinov3_vitb16','dinov3_convnext_tiny','dinov2','dinov2_base'],required=True)
ap.add_argument('--folds',type=int,default=10)
ap.add_argument('--epochs',type=int,default=35)
ap.add_argument('--patience',type=int,default=9)
ap.add_argument('--batch-size',type=int,default=24)
ap.add_argument('--device',default='cuda:0')
ap.add_argument('--fold-list',type=int,nargs='+',default=None)
ap.add_argument('--output-tag',type=str,default='')
a=ap.parse_args()
root=Path(__file__).resolve().parents[1]
names={'resnet18':'ImageNet ResNet18','siglip2':'google/siglip2-base-patch16-224','swin':'microsoft/swin-tiny-patch4-window7-224','convnextv2':'facebook/convnextv2-tiny-1k-224','biomedclip':'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224','dinov3_vits16':'DINOv3 ViT-S/16 LVD-1689M','dinov3_vitb16':'DINOv3 ViT-B/16 LVD-1689M','dinov3_convnext_tiny':'DINOv3 ConvNeXt Tiny LVD-1689M','dinov2':'DINOv2 ViT-S/14 pretrained','dinov2_base':'DINOv2 ViT-B/14 pretrained (facebook/dinov2-base)'}
name=names[a.arch]
assert a.protocol=='historical_source' and a.folds==3
mode=('AF' if a.arcface else 'CE')+('_IT' if a.inverse_triplet else '')
adv='FGSM' if a.fgsm else 'clean'
tag=f'{a.arch}_{a.protocol}_last{a.blocks}_{mode}_{adv}'
if a.output_tag: tag=tag+'_'+a.output_tag
out=root/'sota2026/results/historical_factorial224_20261130'/tag
out.mkdir(parents=True,exist_ok=True)
print('START',a.arch,name,'device',a.device,'time',time.strftime('%c'),flush=True)
if a.arch.startswith('dinov3_') or a.arch in ['dinov2','dinov2_base','resnet18']:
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
cache=root/'sota2026/results'/(f'{a.arch}_processed_pixels.pt' if not (a.arch.startswith('dinov3_') or a.arch in ['dinov2','dinov2_base','resnet18']) else 'dinov3_imagenet_pixels.pt')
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
        if a.arch.startswith('dinov3_') or a.arch in ['dinov2','dinov2_base','resnet18']:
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
assert pixels.shape==(len(index),3,224,224),tuple(pixels.shape)
xgpu=pixels.to(a.device,dtype=torch.float32,non_blocking=False)
del pixels
def features(base,x):
    if a.arch.startswith('dinov3_') or a.arch in ['biomedclip','resnet18']:
        return base(x)
    return base(pixel_values=x).pooler_output

class ArcFaceHead(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.weight=nn.Parameter(torch.empty(2,dim))
        nn.init.xavier_uniform_(self.weight)
    def forward(self,h,labels=None):
        # Angular margin during training only, margin-free cosine logits for inference.
        # Keep the angular-margin computation in FP32 even inside BF16 autocast.
        # BF16 rounds the clamp endpoints to +/-1, making acos gradients singular.
        with torch.autocast(device_type=h.device.type, enabled=False):
            cosine=nn.functional.linear(nn.functional.normalize(h.float(),dim=1),nn.functional.normalize(self.weight.float(),dim=1))
            if labels is not None:
                c=cosine.clamp(-1+1e-7,1-1e-7)
                target=torch.cos(torch.acos(c)+.5)
                cosine=torch.where(nn.functional.one_hot(labels,2).bool(),target,cosine)
            return 30.*cosine

class CEHead(nn.Linear):
    def forward(self,h,labels=None):
        return super().forward(h)
def make_model():
    if a.arch=='resnet18':
        from torchvision.models import resnet18,ResNet18_Weights
        base=resnet18(weights=ResNet18_Weights.DEFAULT)
        base.fc=nn.Identity()
        tail_modules=[base]  # full fine-tuning, fixed for all eight ResNet recipes
    elif a.arch.startswith('dinov3_'):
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
            tail_modules=[base.blocks[-a.blocks:],base.norm]
    elif a.arch in ['dinov2','dinov2_base','resnet18']:
        backbone=str(root/'weights') if a.arch=='dinov2' else 'facebook/dinov2-base'
        base=AutoModel.from_pretrained(backbone,dtype=torch.float32)
        tail_modules=[base.encoder.layer[-a.blocks:],base.layernorm]
    elif a.arch=='biomedclip':
        whole,_,_=open_clip.create_model_and_transforms(name,device='cpu')
        base=whole.visual
        del whole
        tail_modules=[base.trunk.blocks[-a.blocks:],base.trunk.norm,base.head]
    else:
        base=AutoModel.from_pretrained(name,dtype=torch.float32)
    if a.arch=='siglip2':
        base=base.vision_model
        tail=base.encoder.layers[-a.blocks:]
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
    head=(ArcFaceHead(h.shape[-1]) if a.arcface else CEHead(h.shape[-1],2)).to(a.device)
    return base,head
def pred(base,head,rows,bs=48):
    base.eval();head.eval();p=[]
    with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.bfloat16):
        for b in rows.split(bs):
            h=features(base,xgpu[b])
            p.append(torch.softmax(head(h.float()),dim=1)[:,1].float().cpu())
    return torch.cat(p).numpy()

if a.protocol=='historical_source':
    heldout_sources=['Banque_Calaman_USA_2020_trie_CM','Banque_Comert_Turquie_2020_jpg','Banque_Viscaino_Chili_2020']
    assert a.folds==3
else:
    heldout_sources=None
    assert a.folds==10

fold_results=[]
for fold in (a.fold_list if a.fold_list is not None else range(1,a.folds+1)):
    path=out/f'{a.protocol}_fold{fold:02}.csv'
    if path.exists() and path.with_suffix('.pt').exists():
        print('SKIP existing',path,flush=True)
        fold_results.append(pd.read_csv(path))
        continue
    if a.protocol in ['local0','local80']:
        support='0p8' if a.protocol=='local80' else '0p0'
        df=pd.read_csv(root/f'{support}/fold{fold:02}.csv')
        if a.protocol=='local0':
            assert not ((df.dataset=='inference') & (df.group=='train')).any(), 'Québec training leak'
        local=df.query("dataset=='inference' and group!='unused'")
        assert local.subject_id.notna().all(), 'Missing Québec patient identifiers'
        assert local.groupby('subject_id').group.nunique().max()==1, 'Patient leakage between splits'
        assert (local.group=='valid').any() and (local.group=='test').any()
        heldout_label=None
    else:
        scenario=['valid_usa','valid_turkey','valid_chile'][fold-1]
        df=pd.read_csv(root.parent/'data/otitenet_historical_only_quebec243_controls_20261111'/scenario/'infos.csv',keep_default_na=False)
        heldout_label=heldout_sources[fold-1]
        assert df.query("group=='valid'").dataset.eq(heldout_label).all()
        assert not df.query("group=='train'").dataset.isin([heldout_label,'inference','GMFUNL_jan2023']).any()
        assert df.query("group=='test'").dataset.eq('inference').all()
        assert len(df.query("group=='test'"))==243
        assert len(df)==2242
    assert df.name.is_unique
    selected=lookup.get_indexer(df.name)
    assert (selected>=0).all() and len(selected)==2242
    ids=torch.tensor(selected,device=a.device)
    y=torch.tensor(df.label.eq('NotNormal').to_numpy().astype('int64'),device=a.device)
    grouped={g:torch.tensor(np.flatnonzero(df.group==g),device=a.device) for g in ['train','valid','test']}
    v=grouped['valid'];t=grouped['test'];tr=grouped['train']
    assert len(v)>0 and len(t)>0
    if a.protocol=='historical_source': assert len(t)==243 and len(tr)+len(v)==1999
    truth=y[v].cpu().numpy()
    assert len(np.unique(truth))==2
    seed=100+fold;torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    base,head=make_model()
    trainable=[p for p in base.parameters() if p.requires_grad]
    print('fold',fold,'train',len(tr),'valid',len(v),'test',len(t),'trainable',sum(p.numel() for p in trainable),flush=True)
    opt=torch.optim.AdamW([{'params':trainable,'lr':1.0e-5},{'params':head.parameters(),'lr':2.0e-4}],weight_decay=0.01)
    src=torch.tensor(pd.factorize(df.dataset)[0],device=a.device)
    if a.arch.startswith('dinov3_') or a.arch in ['dinov2','dinov2_base','resnet18']:
        means=[.485,.456,.406];stds=[.229,.224,.225]
    elif a.arch=='biomedclip':
        means=[.48145466,.4578275,.40821073];stds=[.26862954,.26130258,.27577711]
    else:
        means=list(processor.image_mean);stds=list(processor.image_std)
    pixelmean=torch.tensor(means,device=a.device).view(1,3,1,1)
    pixelstd=torch.tensor(stds,device=a.device).view(1,3,1,1)
    epsilon=0.04884105854248337
    triplet_weight=0.011142878534203817
    adv_weight=0.1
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
            bx=xgpu[ids[b]].detach().requires_grad_(True)
            # Inductive: training only. Pair mining uses train mini-batch and train source labels.
            sources=src[b]
            eligible=torch.zeros(len(b),device=a.device,dtype=torch.bool)
            if a.inverse_triplet:
                same=(sources[:,None]==sources[None,:])
                same.fill_diagonal_(False)
                diff=(sources[:,None]!=sources[None,:])
                eligible=same.any(dim=1)&diff.any(dim=1)
                if bool(eligible.any()):
                    pos=torch.rand_like(diff,dtype=torch.float32).masked_fill(~diff,-1.)[eligible].argmax(dim=1)
                    neg=torch.rand_like(same,dtype=torch.float32).masked_fill(~same,-1.)[eligible].argmax(dim=1)
            def criterion(h):
                ce=nn.functional.cross_entropy(head(h.float(),y[b]).float(),y[b],weight=weight)
                if a.inverse_triplet and bool(eligible.any()):
                    reg=nn.functional.triplet_margin_loss(h.float()[eligible],h.float()[pos],h.float()[neg],margin=1.)
                    ce=ce+triplet_weight*reg
                return ce
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                h=features(base,bx)
                clean_loss=criterion(h)
            if not torch.isfinite(clean_loss):
                raise RuntimeError(f'non-finite clean loss fold={fold} epoch={epoch}')
            clean_loss.backward()
            if a.fgsm:
                # FGSM in raw 0..1 pixel units, then renormalize for the backbone.
                # Only train minibatch labels and train images contribute gradients.
                with torch.no_grad():
                    orig=(bx.detach()*pixelstd+pixelmean).clamp(0,1)
                    perturbed=(orig+epsilon*bx.grad.sign()).clamp(0,1)
                    adv=(perturbed-pixelmean)/pixelstd
                with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                    adv_features=features(base,adv)
                    adv_loss=criterion(adv_features)
                if not torch.isfinite(adv_loss):
                    raise RuntimeError(f'non-finite adversarial loss fold={fold} epoch={epoch}')
                (adv_weight*adv_loss).backward()
            nn.utils.clip_grad_norm_(trainable+list(head.parameters()),1.0,error_if_nonfinite=True)
            opt.step()
        vp=pred(base,head,ids[v])
        auc=float(roc_auc_score(truth,vp))
        tie=-float(log_loss(truth,vp,labels=[0,1]))
        valid_mcc=float(matthews_corrcoef(truth,vp>=.5))
        metric=(valid_mcc,tie)
        if metric>best:
            best=metric;best_epoch=epoch;stale=0
            best_state={'base':{k:w.detach().cpu().clone() for k,w in base.state_dict().items() if k in ({n for n,p in base.named_parameters() if p.requires_grad}|{n for n,b in base.named_buffers()})},
                        'head':{k:w.detach().cpu().clone() for k,w in head.state_dict().items()}}
            # capture eval scores at actual checkpoint so no need to reload
            best_valid=vp.copy()
            # Test not evaluated during model selection.
        else:stale+=1
        if epoch<=2 or epoch%5==0 or stale>=a.patience:
            print(f'fold={fold} epoch={epoch} valid_mcc={valid_mcc:.4f} valid_auc={auc:.4f} best_mcc={best[0]:.4f} stale={stale}',flush=True)
        if stale>=a.patience:break
    assert best_state is not None
    # Restore validation-selected checkpoint and evaluate the test split once.
    base.load_state_dict(best_state['base'],strict=False)
    head.load_state_dict(best_state['head'])
    best_valid_replay=pred(base,head,ids[v]).copy()
    assert np.allclose(best_valid,best_valid_replay,atol=1e-6,rtol=1e-6), 'validation replay mismatch'
    best_test=pred(base,head,ids[t]).copy()
    result=df.loc[df.group.isin(['valid','test'])].copy()
    result.loc[result.group=='valid','score']=best_valid
    result.loc[result.group=='test','score']=best_test
    result['epoch']=best_epoch;result['fold']=fold;result['arch']=a.arch;result['protocol']=a.protocol
    result['heldout_source']=heldout_label
    checkpoint=path.with_suffix('.pt');tmp_ckpt=checkpoint.with_suffix('.pt.tmp')
    torch.save({'epoch':best_epoch,'best_valid_mcc':best[0],**best_state},tmp_ckpt);tmp_ckpt.replace(checkpoint)
    temp=path.with_suffix('.tmp');result.to_csv(temp,index=False);temp.replace(path)
    fold_results.append(result)
    print('FOLD_DONE',fold,'epoch',best_epoch,'valid_mcc',best[0],flush=True)
    del base,head,opt
    torch.cuda.empty_cache()

if a.fold_list is not None:
    print('PILOT_DONE',a.arch,a.output_tag,'folds',a.fold_list,'best_epochs',[int(f.epoch.iloc[0]) for f in fold_results],flush=True)
    raise SystemExit(0)
pooled=pd.concat(fold_results,ignore_index=True)
summary={}
if a.protocol in ['local0','local80']:
    for group in ['valid','test']:
        d=pooled.query('group==@group')
        yy=d.label.eq('NotNormal').to_numpy()
        pp=d.score.to_numpy()
        assert len(d)==243 and d.name.nunique()==243,(group,len(d),d.name.nunique())
        summary[group]={'n':len(d),'auc':float(roc_auc_score(yy,pp)),'mcc_at_0p5':float(matthews_corrcoef(yy,pp>=.5)),'positives':int(yy.sum())}
else:
    predictions=[]
    for fold,df in enumerate(fold_results,start=1):
        valid=df.query("group=='valid'").copy()
        test=df.query("group=='test'").copy()
        assert len(test)==243 and test.name.nunique()==243 and test.dataset.eq('inference').all()
        yy=test.label.eq('NotNormal').to_numpy();pp=test.score.to_numpy()
        yv=valid.label.eq('NotNormal').to_numpy()
        summary[heldout_sources[fold-1]]={
            'historical_valid_n':len(valid),'historical_valid_auc':float(roc_auc_score(yv,valid.score)),
            'historical_valid_mcc':float(matthews_corrcoef(yv,valid.score>=.5)),
            'Quebec_test_n':len(test),'Quebec_test_auc':float(roc_auc_score(yy,pp)),
            'Quebec_test_mcc_at_0p5':float(matthews_corrcoef(yy,pp>=.5)),
        }
        predictions.append(test[['name','score','label']].set_index('name').rename(columns={'score':f'score_{fold}'}))
    ens=predictions[0]
    for other in predictions[1:]:
        assert ens.label.equals(other.label),'Québec test alignment mismatch'
        ens=ens.join(other.drop(columns='label'),how='inner',validate='one_to_one')
    assert len(ens)==243
    avg=ens[[f'score_{k}' for k in range(1,4)]].mean(axis=1).to_numpy()
    labels=ens.label.eq('NotNormal').to_numpy()
    summary['ensemble_on_243_same_Quebec_test_images']={
        'n':243,'auc':float(roc_auc_score(labels,avg)),
        'mcc_at_0p5':float(matthews_corrcoef(labels,avg>=.5)),
        'note':'Exploratory 3-model probability average; test set is the same 243 images in all 3 models; not 729 independent images.'
    }
    ens.assign(score=avg).to_csv(out/'historical_ensemble_quebec_test.csv')
    for metric in ['mcc','auc']:
        vals=[summary[held]['historical_valid_'+metric] for held in heldout_sources]
        summary['historical_validation_'+metric]={'mean':float(np.mean(vals)),'sd':float(np.std(vals,ddof=1)),'sources':vals}

(out/'summary.json').write_text(json.dumps({
    'model':name,'protocol':a.protocol,
    'method':'Matched CE or ArcFace direct softmax, optional inductive inverseTriplet and FGSM; validation MCC checkpoint with log loss tie-break; test evaluated once after selection','arcface':a.arcface,'arcface_scale':30. if a.arcface else None,'arcface_margin':.5 if a.arcface else None,'epochs_cap':a.epochs,'patience':a.patience,'batch_size':a.batch_size,
    'last_unfrozen_blocks':a.blocks,'inverseTriplet':a.inverse_triplet,'fgsm':a.fgsm,
    'historical_data_count':1999,'image_size':224,'selection':'historical validation MCC then log loss','seed':'100 + fold','triplet_weight':(0.011142878534203817 if a.inverse_triplet else 0.0),
    'fgsm_pixel_epsilon':(0.04884105854248337 if a.fgsm else 0.0),'fgsm_loss_weight':(0.1 if a.fgsm else 0.0),
    'protocol_details':('Historical and local training, Québec validation/test patient-grouped rotating folds' if a.protocol=='local80' else 'Historical only train; Québec local validation/test patient-grouped rotating folds' if a.protocol=='local0'
       else 'Historical train/validation leave-one-major-historical-dataset-out (USA, Türkiye, Chile); full Québec cohort test only'),
    'metrics':summary
},indent=2))
print('FINISHED',a.arch,a.protocol,summary,flush=True)
