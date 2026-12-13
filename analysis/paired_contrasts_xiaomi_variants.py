"""Fold-level RMSE and paired group-bootstrap contrasts of Xiaomi-CRG against the Xiaomi variants, with Holm adjustment (Table 10)."""
import numpy as np,pandas as pd
from common import paths
_p=paths(__doc__);P=str(_p.xcrg/'point')+'/';R=str(_p.tables)+'/'
V=['Full','No_B3_Nonlinear','No_B1_Composition','LinearSCM','No_B2_Retrieval','No_B4_Gate','B1_B2_Retrieval','RidgeAdapter','Derived17','Raw8','B1_Composition','SplineSCM']
seeds=[42,17,71,101,202]
# fold-level RMSE
rows=[]
for v in V:
    for k in range(5):
        for s in seeds:
            z=pd.read_csv(f'{P}{v}/fold_{k:02d}/validation_seed_{s}.csv')
            rows.append({'variant':v,'fold':k,'seed':s,'n':len(z),'groups':z.group.nunique(),'rmse':np.sqrt(((z.actual_mpa-z.predicted_mpa)**2).mean())})
f=pd.DataFrame(rows);f.to_csv(R+'fold_seed_rmse.csv',index=False)
fm=f.groupby(['variant','fold']).rmse.mean().unstack()
D=fm.apply(lambda r: fm.loc['Full']-r,axis=1).T  # columns variants, rows folds: Full - ref
print('fold sizes',f.groupby('fold')[['n','groups']].first().to_dict())
print('Fold-level RMSE (mean over seeds):');print(fm.round(3).to_string())
print('\nFull minus reference by fold:');print(D.drop(columns='Full').round(3).T.to_string())
print('\nfolds where Full better:',(D.drop(columns='Full')<0).sum().to_dict())
# group bootstrap replicate + p-values
def load(v,label):
    pp=[];first=None
    for s in seeds:
        z=pd.read_csv(f'{P}{v}/{label}_seed_{s}.csv').sort_values('row_index')
        if first is None:first=z
        assert (z.row_index.values==first.row_index.values).all()
        pp.append(z.predicted_mpa.to_numpy())
    return first,np.asarray(pp)
out=[]
for label,kind in [('oof','development'),('test','holdout')]:
    first,_=load('Full',label);g=first.group.to_numpy();u,inv=np.unique(g,return_inverse=True)
    rng=np.random.default_rng(98765)
    counts=np.array([np.bincount(rng.integers(0,len(u),len(u)),minlength=len(u)) for _ in range(2000)])
    W=counts[:,inv];den=W.sum(1);y=first.actual_mpa.to_numpy()
    def err(v):
        _,pp=load(v,label);sq=(pp-y)**2
        return np.sqrt(sq.mean(1)).mean(),np.sqrt((W@sq.T)/den[:,None]).mean(1)
    F,Fb=err('Full')
    for v in V[1:]:
        b,bb=err(v);diff=Fb-bb;lo,hi=np.quantile(diff,[.025,.975])
        p=min(1.,2*min((diff>=0).mean(),(diff<=0).mean()))
        out.append({'evaluation':kind,'reference':v,'delta':F-b,'ci_low':lo,'ci_high':hi,'p_boot':p,'groups':len(u)})
o=pd.DataFrame(out)
# Holm on exploratory (all except LinearSCM) within each evaluation
o['primary']=o.reference=='LinearSCM'
o['p_holm']=np.nan
for kind in o.evaluation.unique():
    m=(o.evaluation==kind)&(~o.primary);p=o.loc[m,'p_boot'].values;order=np.argsort(p);adj=np.empty_like(p);run=0
    for r,i in enumerate(order):run=max(run,min(1,(len(p)-r)*p[i]));adj[i]=run
    o.loc[m,'p_holm']=adj
o.to_csv(R+'paired_bootstrap_holm.csv',index=False)
print(o.round(4).to_string(index=False))
