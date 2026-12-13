"""Conventional benchmarks on the locked folds of a grouping design or on the original development folds (CPU).

Uses the same 8-trial random search and 3-fold inner GroupKFold as benchmark.py; adds a scikit-learn MLP.
Example: python analysis/classical_locked_folds.py --design composition --out outputs/classical/composition
"""
import sys,argparse
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
import benchmark as bm
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
_space=bm.ml_space;_make=bm.make_ml
def ml_space(name):
    if name=='MLP':return {'hidden_layer_sizes':[(64,),(128,),(128,64),(256,128)],'alpha':[1e-4,1e-3,1e-2],'learning_rate_init':[1e-3,3e-3],'batch_size':[32,64]}
    return _space(name)
def make_ml(name,cfg,seed,args):
    if name=='MLP':
        m=MLPRegressor(**cfg,max_iter=2000,early_stopping=True,validation_fraction=.15,n_iter_no_change=35,random_state=seed)
        return TransformedTargetRegressor(regressor=Pipeline([('scale',StandardScaler()),('model',m)]),transformer=StandardScaler())
    return _make(name,cfg,seed,args)
bm.ml_space=ml_space;bm.make_ml=make_ml
ap=argparse.ArgumentParser();ap.add_argument('--design',required=True);ap.add_argument('--features',default='augmented')
ap.add_argument('--models',default='Ridge,RandomForest,ExtraTrees,XGBoost,CatBoost,LightGBM,MLP')
ap.add_argument('--locks',default=str(ROOT/'outputs/xiaomi_crg_revision/locks'),help='Folder with <design>_folds.csv written by the revision lock stage.')
ap.add_argument('--data',default=str(ROOT/'data/scm_concrete.xlsx'))
ap.add_argument('--split',default=str(ROOT/'outputs/scm_2026_nomamba/split_membership.csv'),help='Original split; used with --design dev.')
ap.add_argument('--out',required=True);a=ap.parse_args()
args=SimpleNamespace(ml_trials=8,inner_folds=3,split_seed=42,jobs=1,smoke=False)
x8=pd.read_excel(a.data,header=1);y=x8.iloc[:,-1].to_numpy(float)
raw=x8.iloc[:,1:9].copy();raw.columns=bm.RAW;x,_=bm.add_features(raw,a.features)
if a.design=='dev':
    sm=pd.read_csv(a.split).sort_values('row_index')
    g=sm.group.to_numpy();dev=sm.row_index[sm.partition=='development'].to_numpy();test=sm.row_index[sm.partition=='test'].to_numpy()
    folds=[(np.setdiff1d(dev,sm.row_index[(sm.partition=='development')&(sm.validation_fold==k)]),sm.row_index[(sm.partition=='development')&(sm.validation_fold==k)].to_numpy()) for k in range(5)]
else:
    t=pd.read_csv(f'{a.locks}/{a.design}_folds.csv').sort_values('row_index');g=t.group.to_numpy();ids=t.row_index.to_numpy()
    folds=[(ids[t.outer_fold!=k],ids[t.outer_fold==k]) for k in range(5)];dev=ids;test=np.array([],int)
out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=[];seeds=[42,17,71,101,202]
for name in a.models.split(','):
    for k,(tr,va) in enumerate(folds):
        assert not set(g[tr])&set(g[va])
        p=out/name/f'fold_{k:02d}';ch=bm.tune_ml(name,x[tr],y[tr],g[tr],p/'tuning',args)
        for s in seeds:
            f=p/f'val_seed_{s}.csv'
            if not f.exists():
                est=make_ml(name,ch['config'],s,args).fit(x[tr],y[tr]);pd.DataFrame({'row_index':va,'group':g[va],'actual_mpa':y[va],'predicted_mpa':est.predict(x[va])}).to_csv(f,index=False)
    for s in seeds:
        z=pd.concat([pd.read_csv(out/name/f'fold_{k:02d}/val_seed_{s}.csv') for k in range(5)]).sort_values('row_index')
        assert np.array_equal(z.row_index.to_numpy(),np.sort(dev));z.to_csv(out/name/f'oof_seed_{s}.csv',index=False)
        rows.append({'model':name,'kind':'cv','seed':s,**bm.scores(z.actual_mpa,z.predicted_mpa)})
    if len(test):
        ch=bm.tune_ml(name,x[dev],y[dev],g[dev],out/name/'final/tuning',args)
        for s in seeds:
            f=out/name/f'test_seed_{s}.csv'
            if not f.exists():
                est=make_ml(name,ch['config'],s,args).fit(x[dev],y[dev]);pd.DataFrame({'row_index':test,'group':g[test],'actual_mpa':y[test],'predicted_mpa':est.predict(x[test])}).to_csv(f,index=False)
            z=pd.read_csv(f);rows.append({'model':name,'kind':'holdout','seed':s,**bm.scores(z.actual_mpa,z.predicted_mpa)})
    print('done',name,flush=True)
    d=pd.DataFrame(rows);d.to_csv(out/'seed_metrics.csv',index=False)
print(d.groupby(['kind','model'])[['rmse','mae','r2','a20']].agg(['mean','std']).round(3).to_string())
