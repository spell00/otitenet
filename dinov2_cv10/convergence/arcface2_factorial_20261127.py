from copy import deepcopy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
import os
from PIL import Image
from transformers import Dinov2Model
from sklearn.metrics import matthews_corrcoef, log_loss

import sys
depth=2
variant=sys.argv[1]
assert variant in ('AF','AF_IT','AF_FGSM','AF_IT_FGSM')
use_it='IT' in variant
use_fgsm='FGSM' in variant
out=Path('convergence/arcface2')/variant
out.mkdir(parents=True,exist_ok=True)
class ArcFaceHead(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.weight=nn.Parameter(torch.empty(2,dim))
        nn.init.xavier_uniform_(self.weight)
    def forward(self,h,labels=None):
        cosine=F.linear(F.normalize(h,dim=1),F.normalize(self.weight,dim=1))
        if labels is not None:
            target=torch.cos(torch.acos(cosine.clamp(-1+1e-7,1-1e-7))+.5)
            cosine=torch.where(F.one_hot(labels,2).bool(),target,cosine)
        return 30.*cosine
print('START',variant,'depth',depth,'ArcFace scale=30 margin=.5, inference=cosine softmax',flush=True)
index=pd.read_csv("image_index.csv").query("variant=='direct224'").set_index('name')
assert index.index.is_unique
base=Dinov2Model.from_pretrained("weights").cuda().eval().requires_grad_(False)
assert len(base.encoder.layer)==12
mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
def encode_pixels(x):
    h=base.embeddings((x-mean)/std)
    for layer in base.encoder.layer[:-depth]:
        h=layer(h)[0]
    return h.half().float()

pixels=[]
epsilon=0.04884105854248337
tokens=[]
with torch.no_grad():
    for start in range(0,len(index),32):
        batch=[]
        for path in index.cache_path.iloc[start:start+32]:
            with Image.open(Path('images')/Path(path).name) as image:
                batch.append(np.array(image.convert('RGB')))
        pixels.append(torch.tensor(np.stack(batch),device='cuda').permute(0,3,1,2))
        x=pixels[-1]/255
        h=base.embeddings((x-mean)/std)
        for layer in base.encoder.layer[:-depth]:
            h=layer(h)[0]
        tokens.append(h.half())
tokens=torch.cat(tokens)
pixels=torch.cat(pixels)
class Tail(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks=deepcopy(base.encoder.layer[-depth:]).requires_grad_(True)
        self.norm=deepcopy(base.layernorm).requires_grad_(True)
        self.head=ArcFaceHead(base.config.hidden_size)
    def forward(self,h):
        for block in self.blocks:
            h=block(h)[0]
        return self.norm(h[:,0])

for support in sys.argv[2:]:
    for fold in range(1,11):
        prefix=out/f'{support}_fold{fold:02}'
        if prefix.with_suffix('.csv').exists() and prefix.with_suffix('.pt').exists():
            continue
        df=pd.read_csv(f'{support}/fold{fold:02}.csv')
        local=df.query("dataset=='inference' and group!='unused'")
        assert local.subject_id.notna().all() and local.groupby('subject_id').group.nunique().max()==1
        assert df.name.is_unique and set(df.name)==set(index.index)
        ids=torch.tensor(index.index.get_indexer(df.name),device='cuda')
        y=torch.tensor(df.label.eq('NotNormal').to_numpy(),device='cuda').long()
        regions={g:torch.tensor(np.flatnonzero(df.group==g),device='cuda') for g in ['train','valid','test']}
        torch.manual_seed(45+fold)
        model=Tail().cuda()
        domains=torch.tensor(pd.factorize(df.dataset)[0],device='cuda')
        sample_rng=torch.Generator(device='cuda').manual_seed(1000+fold)
        opt=torch.optim.AdamW([{'params':model.blocks.parameters(),'lr':1e-5},{'params':model.norm.parameters(),'lr':1e-5},{'params':model.head.parameters(),'lr':3e-4}],weight_decay=.01)
        best=(-2,-float('inf'))
        def score(rows):
            with torch.no_grad():
                return torch.cat([model.head(model(tokens[ids[b]].float())).softmax(1)[:,1] for b in rows.split(64)]).cpu().numpy()
        stale=0
        for epoch in range(1,101):
            model.train()
            train=regions['train']
            for step,b in enumerate(train[torch.randperm(len(train),device='cuda')].split(32)):
                opt.zero_grad(set_to_none=True)
                x=(pixels[ids[b]]/255).requires_grad_(use_fgsm)
                features=model(encode_pixels(x))
                loss=nn.functional.cross_entropy(model.head(features,y[b]),y[b])
                same=domains[b,None]==domains[b][None,:]
                same.fill_diagonal_(False)
                diff=domains[b,None]!=domains[b][None,:]
                eligible=(same.any(1)&diff.any(1)) if use_it else torch.zeros(len(b),device="cuda",dtype=torch.bool)
                if eligible.any():
                    def sample(mask):
                        noise=torch.rand(mask.shape,device='cuda',generator=sample_rng)
                        return noise.masked_fill(~mask,-1)[eligible].argmax(1)
                    pos=sample(diff)
                    neg=sample(same)
                    triplet=nn.functional.triplet_margin_loss(features[eligible],features[pos],features[neg],margin=1.)
                    loss=loss+0.011142878534203817*triplet
                loss.backward()
                if use_fgsm:
                    with torch.no_grad():
                        perturbed=(x+epsilon*x.grad.sign()).clamp(0,1)
                        if step==0 and epoch==1:
                            delta=(perturbed-x).abs().max().item()
                            assert 0 < delta <= epsilon+1e-6
                            print('FGSM max pixel change',delta,flush=True)
                        adv_tokens=encode_pixels(perturbed)
                    adv_features=model(adv_tokens)
                    adv_loss=nn.functional.cross_entropy(model.head(adv_features,y[b]),y[b])
                    if eligible.any():
                        adv_loss=adv_loss+0.011142878534203817*nn.functional.triplet_margin_loss(adv_features[eligible],adv_features[pos],adv_features[neg],margin=1.)
                    (0.1*adv_loss).backward()
                if step==0 and epoch==1:
                    probes=[block.attention.attention.query.weight for block in model.blocks]
                    before=[p.detach().clone() for p in probes]
                opt.step()
                if step==0 and epoch==1:
                    changes=[(p-v).abs().max().item() for p,v in zip(probes,before)]
                    assert min(changes)>0
                    print(support,fold,'first-step max weight changes',changes,flush=True)
            model.eval()
            prob=score(regions['valid'])
            truth=y[regions['valid']].cpu().numpy()
            metric=(matthews_corrcoef(truth,prob>=.5),-log_loss(truth,prob,labels=[0,1]))
            if metric>best:
                best=metric
                best_epoch=epoch
                saved=deepcopy(model.state_dict())
                ckpt=prefix.with_suffix('.best.tmp')
                torch.save({'state_dict':saved,'epoch':best_epoch,'valid_mcc':float(best[0]),'valid_logloss':float(-best[1]),'variant':variant},ckpt)
                ckpt.replace(prefix.with_suffix('.best.pt'))
                stale=0
            else:
                stale+=1
            if epoch==1 or epoch%5==0:
                print(support,fold,'epoch',epoch,'valid_mcc',float(metric[0]),'best',float(best[0]),'stale',stale,flush=True)
            if stale>=20:
                print(support,fold,"early stop",epoch,"best",best_epoch,flush=True)
                break
        model.load_state_dict(saved)
        torch.save({'state_dict':saved,'epoch':best_epoch,'variant':variant,'scale':30.,'margin':.5,'valid_mcc':float(best[0])},prefix.with_suffix('.pt.tmp'))
        prefix.with_suffix('.pt.tmp').replace(prefix.with_suffix('.pt'))
        valid_scores=score(regions['valid'])
        pos=np.sort(valid_scores[truth==1])[::-1]
        threshold=pos[int(np.ceil(.9*len(pos)))-1]
        result=df[df.group.isin(['valid','test'])].copy()
        for group in ['valid','test']:
            result.loc[result.group==group,'score']=score(regions[group])
        result['fold']=fold
        result['epoch']=best_epoch
        result['variant']=variant
        result['threshold90']=threshold
        temp=prefix.with_suffix('.tmp')
        result.to_csv(temp,index=False)
        temp.replace(prefix.with_suffix('.csv'))
        prefix.with_suffix('.best.pt').unlink(missing_ok=True)
        print(support,fold,'complete, epoch',best_epoch,flush=True)
