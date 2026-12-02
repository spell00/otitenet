"""End-to-end episodic Matching Networks trainer with pretrained ResNet18."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights
from otitenet.ml.matching_networks_torch import matching_nll,class_probabilities

class MatchingResNet18(nn.Module):
    def __init__(self, embedding_dim=128, pretrained=True):
        super().__init__()
        weights=ResNet18_Weights.DEFAULT if pretrained else None
        self.encoder=resnet18(weights=weights)
        features=self.encoder.fc.in_features
        self.encoder.fc=nn.Linear(features,embedding_dim)
    def forward(self,x):
        return self.encoder(x)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--episodes",required=True)
    p.add_argument("--epochs",type=int,default=50)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--embedding-dim",type=int,default=128)
    p.add_argument("--temperature",type=float,default=0.1)
    p.add_argument("--metric",choices=["cosine","euclidean"],default="cosine")
    p.add_argument("--pretrained",type=int,default=1)
    p.add_argument("--output",default="matching_network_metrics.json")
    a=p.parse_args(); data=np.load(a.episodes)
    req={"support_images","support_labels","query_images","query_labels","classes"}
    if not req.issubset(data.files):
        raise ValueError(f"image episodes require {sorted(req)}; got {data.files}")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=MatchingResNet18(a.embedding_dim,bool(a.pretrained)).to(device)
    support=torch.tensor(data["support_images"],dtype=torch.float32,device=device)
    query=torch.tensor(data["query_images"],dtype=torch.float32,device=device)
    if support.ndim==4 and support.shape[1] not in (1,3) and support.shape[-1] in (1,3): support=support.permute(0,3,1,2)
    if query.ndim==4 and query.shape[1] not in (1,3) and query.shape[-1] in (1,3): query=query.permute(0,3,1,2)
    if support.max()>1.5: support=support/255.; query=query/255.
    sl=torch.tensor(data["support_labels"],device=device); ql=torch.tensor(data["query_labels"],device=device); classes=torch.tensor(data["classes"],device=device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr)
    history=[]
    for epoch in range(a.epochs):
        model.train(); opt.zero_grad()
        loss=matching_nll(model(query),ql,model(support),sl,classes,a.temperature,a.metric)
        loss.backward(); opt.step(); history.append(float(loss.detach().cpu()))
    model.eval()
    with torch.no_grad():
        probs=class_probabilities(model(query),model(support),sl,classes,a.temperature,a.metric)
        acc=float((classes[probs.argmax(1)]==ql).float().mean().cpu())
    out={"objective":"matching_nll","encoder":"resnet18","pretrained":bool(a.pretrained),"embedding_dim":a.embedding_dim,"temperature":a.temperature,"metric":a.metric,"epochs":a.epochs,"loss":history[-1],"training_query_accuracy":acc,"evaluation_split":"train_only_not_a_benchmark","device":str(device)}
    Path(a.output).write_text(json.dumps(out,indent=2)); print(json.dumps(out))
if __name__=="__main__": main()
