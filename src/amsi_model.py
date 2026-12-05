
import torch
from torch import nn
import torch.nn.functional as F

class TargetAttention(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.score=nn.Sequential(nn.Linear(4*d,64),nn.GELU(),nn.Linear(64,1))
    def forward(self,h,q,mask):
        q=q[:,None,:].expand_as(h)
        scores=self.score(torch.cat([h,q,h*q,(h-q).abs()],-1)).squeeze(-1).float()
        w=torch.softmax(scores.masked_fill(~mask,-1e9),dim=1)*mask
        w=w/w.sum(1,keepdim=True).clamp_min(1e-8)
        return (h*w.to(h.dtype).unsqueeze(-1)).sum(1)

class AMSINet(nn.Module):
    def __init__(self,pca,tags,cfg):
        super().__init__(); d=cfg['dim']; self.recent_k=cfg['recent_k']; drop=cfg['dropout']
        self.register_buffer('pca',torch.as_tensor(pca,dtype=torch.float32),persistent=False)
        self.register_buffer('tags',torch.as_tensor(tags,dtype=torch.long),persistent=False)
        self.ids=nn.Embedding(len(pca),cfg['id_dim'],padding_idx=0)
        self.tag_emb=nn.Embedding(int(self.tags.max())+1,cfg['tag_dim'],padding_idx=0)
        self.semantic=nn.Sequential(nn.Linear(128,64),nn.LayerNorm(64),nn.GELU())
        self.item_encoder=nn.Sequential(nn.Linear(cfg['id_dim']+cfg['tag_dim']+64,d),nn.LayerNorm(d),nn.GELU())
        self.short=TargetAttention(d); self.long=TargetAttention(d)
        self.gate=nn.Sequential(nn.Linear(3*d,d),nn.Sigmoid())
        self.likes=nn.Embedding(11,8); self.views=nn.Embedding(11,8)
        self.input=nn.Sequential(nn.Linear(6*d+16,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(drop))
        self.residual=nn.Sequential(nn.Linear(256,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(drop),nn.Linear(256,256))
        self.head=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,128),nn.GELU(),nn.Dropout(drop),nn.Linear(128,1))
    def encode(self,ids):
        t=self.tags[ids]; m=t.ne(0)
        te=(self.tag_emb(t)*m.unsqueeze(-1)).sum(-2)/m.sum(-1,keepdim=True).clamp_min(1)
        z=self.item_encoder(torch.cat([self.ids(ids),te,self.semantic(self.pca[ids])],-1))
        return z*ids.ne(0).unsqueeze(-1)
    def forward(self,b):
        ids=b['hist'].long(); target=b['item'].long(); mask=ids.ne(0)
        # Encode unique items once per batch, preserving gradient flow.
        all_ids=torch.cat([ids.flatten(),target]); unique,inverse=torch.unique(all_ids,return_inverse=True)
        z=self.encode(unique)[inverse]; h=z[:-len(target)].reshape(*ids.shape,-1); q=z[-len(target):]
        reverse_rank=mask.flip(1).long().cumsum(1).flip(1)
        recent=mask & (reverse_rank<=self.recent_k)
        s=self.short(h,q,recent); l=self.long(h,q,mask)
        g=self.gate(torch.cat([q,s,l],-1)); u=g*s+(1-g)*l
        x=torch.cat([q,u,s,l,q*u,(q-u).abs(),self.likes(b['likes'].long()),self.views(b['views'].long())],-1)
        x=self.input(x); return self.head(x+self.residual(x)).squeeze(-1)
