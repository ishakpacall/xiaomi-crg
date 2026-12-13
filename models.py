"""Compact numerical-tabular regression adaptations, not official reproductions.
References and deviations are documented in ARCHITECTURES.md.
"""
import math
import torch
from torch import nn

DL_NAMES=['MLP','ResNet','FTTransformer','DCNv2','AutoInt']

def dense(n,width,layers,dropout):
    blocks=[]
    for _ in range(layers):
        blocks.extend([nn.Linear(n,width),nn.ReLU(),nn.Dropout(dropout)])
        n=width
    return nn.Sequential(*blocks)

class MLP(nn.Module):
    def __init__(self,n,c):
        super().__init__();self.body=dense(n,c['width'],c['layers'],c['dropout']);self.head=nn.Linear(c['width'],1)
    def forward(self,x):return self.head(self.body(x)).squeeze(-1)

class ResidualBlock(nn.Module):
    def __init__(self,w,p):
        super().__init__();self.body=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,2*w),nn.ReLU(),nn.Dropout(p),nn.Linear(2*w,w),nn.Dropout(p))
    def forward(self,x):return x+self.body(x)

class ResNet(nn.Module):
    def __init__(self,n,c):
        super().__init__();w=c['width'];self.input=nn.Linear(n,w)
        self.blocks=nn.Sequential(*[ResidualBlock(w,c['dropout']) for _ in range(c['layers'])])
        self.head=nn.Sequential(nn.LayerNorm(w),nn.ReLU(),nn.Linear(w,1))
    def forward(self,x):return self.head(self.blocks(self.input(x))).squeeze(-1)

class NumericTokens(nn.Module):
    def __init__(self,n,d):
        super().__init__();self.weight=nn.Parameter(torch.empty(n,d));self.bias=nn.Parameter(torch.zeros(n,d))
        nn.init.uniform_(self.weight,-1/math.sqrt(d),1/math.sqrt(d))
    def forward(self,x):return x.unsqueeze(-1)*self.weight+self.bias

class FTTransformer(nn.Module):
    def __init__(self,n,c):
        super().__init__();e=c['embed_dim'];self.tokens=NumericTokens(n,e);self.cls=nn.Parameter(torch.zeros(1,1,e))
        layer=nn.TransformerEncoderLayer(e,4,dim_feedforward=2*e,dropout=c['dropout'],activation='gelu',batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,c['layers'],enable_nested_tensor=False)
        # TransformerEncoder clones initial weights: independently initialize the blocks.
        for b in self.encoder.layers:
            nn.init.xavier_uniform_(b.self_attn.in_proj_weight)
            for linear in [b.self_attn.out_proj,b.linear1,b.linear2]:
                nn.init.xavier_uniform_(linear.weight);nn.init.zeros_(linear.bias)
        self.head=nn.Sequential(nn.LayerNorm(e),nn.ReLU(),nn.Linear(e,1))
    def forward(self,x):
        t=self.tokens(x);t=torch.cat([self.cls.expand(x.shape[0],-1,-1),t],dim=1)
        return self.head(self.encoder(t)[:,0]).squeeze(-1)

class DCNv2(nn.Module):
    """Full-matrix cross layers: x_(l+1)=x0*(W_l*x_l+b_l)+x_l."""
    def __init__(self,n,c):
        super().__init__();self.cross=nn.ModuleList([nn.Linear(n,n) for _ in range(c['layers'])])
        self.deep=dense(n,c['width'],c['layers'],c['dropout']);self.head=nn.Linear(n+c['width'],1)
    def forward(self,x):
        z=x
        for layer in self.cross:z=x*layer(z)+z
        return self.head(torch.cat([z,self.deep(x)],dim=1)).squeeze(-1)

class Interaction(nn.Module):
    def __init__(self,e,p):
        super().__init__();self.attention=nn.MultiheadAttention(e,4,dropout=p,batch_first=True)
        self.residual=nn.Linear(e,e);self.dropout=nn.Dropout(p)
    def forward(self,x):
        z,_=self.attention(x,x,x,need_weights=False)
        return torch.relu(self.dropout(z)+self.residual(x))

class AutoInt(nn.Module):
    def __init__(self,n,c):
        super().__init__();e=c['embed_dim'];self.tokens=NumericTokens(n,e)
        self.interaction=nn.Sequential(*[Interaction(e,c['dropout']) for _ in range(c['layers'])])
        self.deep=dense(n,c['width'],c['layers'],c['dropout']);self.head=nn.Linear(n*e+c['width'],1)
    def forward(self,x):
        a=self.interaction(self.tokens(x)).flatten(1)
        return self.head(torch.cat([a,self.deep(x)],dim=1)).squeeze(-1)

def build(name,n_features,config):
    return {'MLP':MLP,'ResNet':ResNet,'FTTransformer':FTTransformer,'DCNv2':DCNv2,'AutoInt':AutoInt}[name](n_features,config)
