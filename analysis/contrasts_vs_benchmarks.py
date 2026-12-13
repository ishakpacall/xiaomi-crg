"""Paired group-bootstrap contrasts of Xiaomi-CRG against the conventional benchmarks (development and holdout)."""
import numpy as np,pandas as pd
from common import paths
_p=paths(__doc__);P=str(_p.xcrg/'point')+'/';B=str(_p.bench)+'/';R=str(_p.tables)+'/';C=str(_p.classical)+'/';seeds=[42,17,71,101,202]
BENCH={'augmented':'main','raw':'main_raw'}  # benchmark.py output folders
def full(label):
    return [pd.read_csv(f'{P}Full/{label}_seed_{s}.csv').sort_values('row_index') for s in seeds]
def bench(feat,model,label):
    out=[]
    for s in seeds:
        if label=='oof':z=pd.concat([pd.read_csv(f'{B}{BENCH[feat]}/models/{model}/fold_{k:02d}/validation_seed_{s}.csv') for k in range(5)])
        else:z=pd.read_csv(f'{B}{BENCH[feat]}/models/{model}/test_seed_{s}.csv');z['row_index']=z.excel_row-3
        out.append(z.sort_values('row_index'))
    return out
def mlp(feat,label):
    base=f'{C}dev_{feat}/MLP/'
    return [pd.read_csv(f'{base}{"oof" if label=="oof" else "test"}_seed_{s}.csv').sort_values('row_index') for s in seeds]
rows=[]
for label,kind in [('oof','development'),('test','holdout')]:
    F=full(label);y=F[0].actual_mpa.to_numpy();g=F[0].group.to_numpy();u,inv=np.unique(g,return_inverse=True)
    rng=np.random.default_rng(98765);W=np.array([np.bincount(rng.integers(0,len(u),len(u)),minlength=len(u)) for _ in range(2000)])[:,inv];den=W.sum(1)
    def stats(L):
        for z in L:assert np.array_equal(z.row_index.to_numpy(),F[0].row_index.to_numpy())
        sq=(np.array([z.predicted_mpa.to_numpy() for z in L])-y)**2
        return np.sqrt(sq.mean(1)).mean(),np.sqrt((W@sq.T)/den[:,None]).mean(1)
    f,fb=stats(F)
    cands=[(f'{m} ({feat})',bench(feat,m,label)) for feat in ['raw','augmented'] for m in ['Ridge','RandomForest','ExtraTrees','XGBoost','CatBoost','LightGBM']]+[(f'MLP ({feat})',mlp(feat,label)) for feat in ['raw','augmented']]
    for name,L in cands:
        b,bb=stats(L);d=fb-bb;lo,hi=np.quantile(d,[.025,.975])
        rows.append({'evaluation':kind,'reference':name,'ref_rmse':b,'full_rmse':f,'delta':f-b,'ci_low':lo,'ci_high':hi})
o=pd.DataFrame(rows);o.to_csv(R+'full_vs_benchmarks.csv',index=False);print(o.round(3).to_string(index=False))
