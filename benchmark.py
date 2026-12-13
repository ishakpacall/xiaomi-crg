"""Shared-group benchmark of conventional and neural regressors. Run commands are in README.md.
Stages: prepare, train, test. No final-test scoring in train.
"""
import argparse, hashlib, importlib.metadata, json, math, os, platform, random, sys, time, traceback
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, ParameterSampler
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error

ML_NAMES=['Ridge','ElasticNet','SVR','RandomForest','ExtraTrees','GradientBoosting','HistGradientBoosting','XGBoost','CatBoost','LightGBM']
DL_NAMES=['MLP','ResNet','FTTransformer','DCNv2','AutoInt']
RAW=['cement','water','coarse_aggregate','fine_aggregate','fly_ash','silica_fume','ggbfs','superplasticizer']

def write_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,path)

def scores(y,p):
    y=np.asarray(y);p=np.asarray(p);mse=float(mean_squared_error(y,p))
    return {'r2':float(r2_score(y,p)),'mse':mse,'rmse':math.sqrt(mse),'mae':float(mean_absolute_error(y,p)),
            'a20':float(np.mean(np.abs(y-p)<=.2*y)),'n':len(y)}

def add_features(x,mode):
    z=x.copy()
    if mode=='augmented':
        b=x.cement+x.fly_ash+x.silica_fume+x.ggbfs;z['total_binder']=b;z['water_binder']=x.water/b
        for c in ['cement','fly_ash','silica_fume','ggbfs','superplasticizer']:z[c+'_binder']=x[c]/b
        z['scm_binder']=(x.fly_ash+x.silica_fume+x.ggbfs)/b
        z['fine_aggregate_fraction']=x.fine_aggregate/(x.fine_aggregate+x.coarse_aggregate)
    if not np.isfinite(z.to_numpy()).all():raise ValueError('Non-finite features; review input/denominators.')
    return z.to_numpy(dtype=np.float32),list(z.columns)

def load_data(args):
    src=Path(args.data)
    if not src.exists():raise FileNotFoundError(f'Dataset not found: {src}')
    df=pd.read_excel(src,header=1)
    if len(df.columns)!=10:raise ValueError('Expected Mix ID, eight predictors and one response, with header in Excel row 2.')
    numeric=df.iloc[:,1:].apply(pd.to_numeric,errors='raise')
    if numeric.isna().any().any():raise ValueError('Missing values require a documented treatment before training.')
    if (numeric.iloc[:,-1]<=0).any():raise ValueError('Non-positive response values found.')
    raw=numeric.iloc[:,:8].copy();raw.columns=RAW
    x,features=add_features(raw,args.features);y=numeric.iloc[:,-1].to_numpy(dtype=np.float64)
    if args.group_column:
        side=pd.read_csv(args.metadata)
        if 'excel_row' not in side or args.group_column not in side:raise ValueError('Metadata requires excel_row and requested group column.')
        if side.excel_row.duplicated().any():raise ValueError('Metadata contains duplicate excel_row values.')
        labels=side.set_index('excel_row').reindex(np.arange(len(df))+3)[args.group_column]
        if labels.isna().any():raise ValueError('All rows must have known group labels; no source-ID guessing.')
        # Link studies sharing identical recipes, keeping connected components together.
        base_group=pd.factorize(labels)[0];parent=list(range(int(base_group.max())+1))
        def root(a):
            while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
            return a
        recipes=pd.factorize(pd.MultiIndex.from_frame(raw))[0]
        for recipe in np.unique(recipes):
            studies=np.unique(base_group[recipes==recipe]);r=root(int(studies[0]))
            for study in studies[1:]:parent[root(int(study))]=r
        groups=pd.factorize([root(int(v)) for v in base_group])[0]
        grouping='source components connected by exact recipes'
    else:groups=pd.factorize(pd.MultiIndex.from_frame(raw),sort=True)[0];grouping='exact eight-input compositions'
    if len(np.unique(groups))<max(args.folds+1,6):raise ValueError('Too few independent groups for this protocol.')
    return df,x,y,groups,features,grouping

def protocol(args,features,grouping):
    code=b''.join((Path(__file__).parent/f).read_bytes() for f in ['benchmark.py','models.py'])
    return {'data_sha256':hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
       'metadata_sha256':hashlib.sha256(Path(args.metadata).read_bytes()).hexdigest() if args.group_column else None,
       'code_sha256':hashlib.sha256(code).hexdigest(),'group_column':args.group_column,'grouping':grouping,
       'features':features,'folds':args.folds,'inner_folds':args.inner_folds,'split_seed':args.split_seed,
       'seeds':args.seeds,'ml_trials':args.ml_trials,'dl_trials':args.dl_trials,
       'max_epochs':args.max_epochs,'patience':args.patience,'batch_size':args.batch_size,'test_fraction':args.test_fraction,
       'smoke':args.smoke,'note':'Prior pilot exposed this dataset. This holdout is exploratory, not new independent confirmatory evidence.'}

def prepare(args,df,x,y,groups,features,grouping):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);p=protocol(args,features,grouping)
    if (out/'protocol.json').exists():
        old=json.loads((out/'protocol.json').read_text())
        if old!=p:raise ValueError('Protocol/data/code changed. Use a new --out directory; existing results are protected.')
    else:write_json(out/'protocol.json',p)
    dev,test=next(GroupShuffleSplit(n_splits=1,test_size=args.test_fraction,random_state=args.split_seed).split(x,y,groups))
    folds=list(GroupKFold(n_splits=args.folds).split(x[dev],y[dev],groups[dev]))
    assert set(groups[dev]).isdisjoint(groups[test])
    fold_label=np.full(len(df),-1,dtype=int)
    for k,(_,v) in enumerate(folds):fold_label[dev[v]]=k
    canonical=df.copy();canonical.columns=['mix_id']+RAW+['strength_mpa']
    canonical.insert(0,'excel_row',np.arange(len(df))+3);canonical['group']=groups
    canonical['partition']=np.where(fold_label<0,'test','development');canonical['validation_fold']=fold_label
    canonical.to_csv(out/'split_membership.csv',index=False)
    versions={}
    for name in ['numpy','pandas','scikit-learn','torch','xgboost','catboost','lightgbm']:
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]='not installed'
    if not (out/'environment.json').exists():
        write_json(out/'environment.json',{'python':platform.python_version(),'platform':platform.platform(),'versions':versions})
    write_json(out/'audit.json',{'records':len(df),'raw_unique_compositions':len(df.iloc[:,1:9].drop_duplicates()),'groups':len(np.unique(groups)),
       'development_rows':len(dev),'test_rows':len(test),'group_overlap':0,'retention':'All supplied rows retained; duplicated recipes stay together.'})
    return dev,test,folds

def ml_space(name):
    return {
      'Ridge':{'alpha':[.01,.1,1.,10.,100.]},
      'ElasticNet':{'alpha':[.0001,.001,.01,.1,1.],'l1_ratio':[.1,.5,.9]},
      'SVR':{'C':[1.,10.,100.,300.],'gamma':['scale',.01,.1],'epsilon':[.01,.05,.1]},
      'RandomForest':{'n_estimators':[300,600],'min_samples_leaf':[1,2,4],'max_features':[.7,1.],'max_depth':[None,12,24]},
      'ExtraTrees':{'n_estimators':[300,600],'min_samples_leaf':[1,2,4],'max_features':[.7,1.],'max_depth':[None,12,24]},
      'GradientBoosting':{'n_estimators':[150,300,500],'learning_rate':[.03,.05,.1],'max_depth':[2,3,4],'min_samples_leaf':[2,5,10]},
      'HistGradientBoosting':{'max_iter':[150,300,500],'learning_rate':[.03,.05,.1],'max_leaf_nodes':[7,15,31],'l2_regularization':[0.,.1,1.]},
      'XGBoost':{'n_estimators':[300,600],'max_depth':[2,3,5],'learning_rate':[.03,.05,.1],'subsample':[.8,1.],'colsample_bytree':[.8,1.]},
      'CatBoost':{'iterations':[300,600],'depth':[3,5,7],'learning_rate':[.03,.05,.1],'l2_leaf_reg':[1.,3.,10.]},
      'LightGBM':{'n_estimators':[300,600],'num_leaves':[7,15,31],'learning_rate':[.03,.05,.1],'min_child_samples':[10,20,40],'reg_lambda':[0.,1.]}}[name]

def make_ml(name,cfg,seed,args):
    from sklearn.linear_model import Ridge,ElasticNet
    from sklearn.svm import SVR
    from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor,GradientBoostingRegressor,HistGradientBoostingRegressor
    cfg=dict(cfg)
    if args.smoke:
        for k in ['n_estimators','iterations','max_iter']:
            if k in cfg:cfg[k]=8
    if name=='Ridge':model=Ridge(**cfg)
    elif name=='ElasticNet':model=ElasticNet(**cfg,max_iter=20000)
    elif name=='SVR':model=SVR(**cfg)
    elif name=='RandomForest':model=RandomForestRegressor(**cfg,random_state=seed,n_jobs=args.jobs)
    elif name=='ExtraTrees':model=ExtraTreesRegressor(**cfg,random_state=seed,n_jobs=args.jobs)
    elif name=='GradientBoosting':model=GradientBoostingRegressor(**cfg,random_state=seed)
    elif name=='HistGradientBoosting':model=HistGradientBoostingRegressor(**cfg,random_state=seed,early_stopping=False)
    elif name=='XGBoost':
        from xgboost import XGBRegressor
        model=XGBRegressor(**cfg,random_state=seed,n_jobs=args.jobs,objective='reg:squarederror',tree_method='hist')
    elif name=='CatBoost':
        from catboost import CatBoostRegressor
        model=CatBoostRegressor(**cfg,random_seed=seed,thread_count=args.jobs,loss_function='RMSE',verbose=False,allow_writing_files=False)
    elif name=='LightGBM':
        from lightgbm import LGBMRegressor
        model=LGBMRegressor(**cfg,random_state=seed,n_jobs=args.jobs,verbosity=-1)
    else:raise ValueError(name)
    scaler=StandardScaler() if name in ['Ridge','ElasticNet','SVR'] else 'passthrough'
    # Both input and target transformers learn only from the fit partition.
    return TransformedTargetRegressor(regressor=Pipeline([('scale',scaler),('model',model)]),transformer=StandardScaler())

def tune_ml(name,x,y,g,path,args):
    path.mkdir(parents=True,exist_ok=True)
    if (path/'selection.json').exists():return json.loads((path/'selection.json').read_text())
    space=ml_space(name);n=min(args.ml_trials,math.prod(len(v) for v in space.values()))
    trials=list(ParameterSampler(space,n_iter=n,random_state=args.split_seed))
    splitter=list(GroupKFold(n_splits=args.inner_folds).split(x,y,g));best=None;all_rows=[]
    for t,cfg in enumerate(trials):
        part=[]
        for k,(a,b) in enumerate(splitter):
            cache=path/f'trial_{t:02d}_inner_{k:02d}.json'
            if cache.exists():s=json.loads(cache.read_text())
            else:
                est=make_ml(name,cfg,args.split_seed+k,args);est.fit(x[a],y[a]);s=scores(y[b],est.predict(x[b]));write_json(cache,s)
            part.append(s)
        mse=sum(v['mse']*v['n'] for v in part)/sum(v['n'] for v in part)
        all_rows.append({'trial':t,'config':cfg,'inner_mse':mse})
        if best is None or mse<best['inner_mse']:best={'config':cfg,'inner_mse':mse,'trial':t}
    write_json(path/'search.json',all_rows);write_json(path/'selection.json',best);return best

def choose_device(args):
    import torch
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA was requested but is unavailable in this Python environment.')
    if args.device=='mps' and not torch.backends.mps.is_available():raise RuntimeError('MPS unavailable.')
    return args.device if args.device!='auto' else ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

def seed_all(seed):
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def save_torch(path,state):
    import torch
    tmp=path.with_suffix(path.suffix+'.tmp');torch.save(state,tmp);os.replace(tmp,path)

def fit_dl(name,cfg,x,y,path,args,seed,xv=None,yv=None,epochs=None):
    import torch
    from models import build
    path.mkdir(parents=True,exist_ok=True);saved=path/'checkpoint.pt';done=path/'done.json'
    if done.exists():return json.loads(done.read_text())
    seed_all(seed);torch.set_num_threads(args.jobs);device=choose_device(args)
    xm=x.mean(0);xs=x.std(0);xs=np.where(xs<1e-8,1.,xs);ym=float(y.mean());ys=max(float(y.std()),1e-8)
    xx=torch.tensor((x-xm)/xs,dtype=torch.float32,device=device);yy=torch.tensor((y-ym)/ys,dtype=torch.float32,device=device)
    vv=torch.tensor((xv-xm)/xs,dtype=torch.float32,device=device) if xv is not None else None
    target=torch.tensor((yv-ym)/ys,dtype=torch.float32,device=device) if yv is not None else None
    model=build(name,x.shape[1],cfg).to(device);opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    begin=0;best=float('inf');best_epoch=0;bad=0;best_state=None;history=[]
    if saved.exists():
        state=torch.load(saved,map_location='cpu',weights_only=False)
        model.load_state_dict(state['model_state']);opt.load_state_dict(state['optimizer_state']);begin=state['epoch']
        best=state['best_loss'];best_epoch=state['best_epoch'];bad=state['bad'];best_state=state['best_state'];history=state['history']
        random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng']);torch.set_rng_state(state['torch_rng'])
        if device=='cuda' and state['cuda_rng'] is not None:torch.cuda.set_rng_state_all(state['cuda_rng'])
    limit=epochs if epochs is not None else args.max_epochs
    for epoch in range(begin,limit):
        if xv is not None and bad>=args.patience:break
        model.train();indices=torch.randperm(len(xx));loss_sum=0.
        for start in range(0,len(xx),args.batch_size):
            ids=indices[start:start+args.batch_size].to(device);opt.zero_grad(set_to_none=True)
            loss=torch.nn.functional.mse_loss(model(xx[ids]),yy[ids])
            if not torch.isfinite(loss):raise FloatingPointError(f'Non-finite loss: {name}; {path}')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step();loss_sum+=float(loss.detach().cpu())*len(ids)
        model.eval()
        with torch.no_grad():
            val=float(torch.nn.functional.mse_loss(model(vv),target).cpu()) if vv is not None else None
        history.append({'epoch':epoch+1,'train_mse_standardized':loss_sum/len(xx),'validation_mse_mpa2':None if val is None else val*ys*ys})
        if xv is None or val<best-1e-8:
            best=0. if xv is None else val;best_epoch=epoch+1;bad=0
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:bad+=1
        state={'name':name,'config':cfg,'n_features':x.shape[1],'x_mean':xm,'x_std':xs,'y_mean':ym,'y_std':ys,
               'epoch':epoch+1,'model_state':{k:v.detach().cpu() for k,v in model.state_dict().items()},'optimizer_state':opt.state_dict(),
               'best_state':best_state,'best_loss':best,'best_epoch':best_epoch,'bad':bad,'history':history,
               'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
               'cuda_rng':torch.cuda.get_rng_state_all() if device=='cuda' else None,'device':device,'seed':seed}
        save_torch(saved,state)
        if (epoch+1)%25==0 or epoch==begin:print(f'  {name} epoch {epoch+1}/{limit} | train MSE(z) {history[-1]["train_mse_standardized"]:.4f} | val MSE(MPa²) {history[-1]["validation_mse_mpa2"]}',flush=True)
    if best_state is None:raise RuntimeError('No valid DL checkpoint.')
    pd.DataFrame(history).to_csv(path/'history.csv',index=False)
    result={'best_epoch':best_epoch,'validation_mse':None if xv is None else best*ys*ys,'trained_epochs':len(history),
            'parameters':sum(p.numel() for p in model.parameters()),'seed':seed,'device':device}
    write_json(done,result);return result

def predict_dl(path,x,args):
    import torch
    from models import build
    p=torch.load(Path(path)/'checkpoint.pt',map_location='cpu',weights_only=False)
    model=build(p['name'],p['n_features'],p['config']);model.load_state_dict(p['best_state']);model.eval()
    device=choose_device(args);model.to(device);pieces=[]
    with torch.no_grad():
        for k in range(0,len(x),args.batch_size):
            t=torch.tensor((x[k:k+args.batch_size]-p['x_mean'])/p['x_std'],dtype=torch.float32,device=device)
            pieces.append(model(t).cpu().numpy()*p['y_std']+p['y_mean'])
    return np.concatenate(pieces)

def tune_dl(name,x,y,g,path,args):
    path.mkdir(parents=True,exist_ok=True)
    if (path/'selection.json').exists():return json.loads((path/'selection.json').read_text())
    space={'width':[64,128],'layers':[2,3],'embed_dim':[16,32],'dropout':[0.,.1,.2],
           'lr':[.0003,.001,.003],'weight_decay':[.0001,.001]}
    trials=list(ParameterSampler(space,n_iter=args.dl_trials,random_state=args.split_seed))
    splits=list(GroupKFold(n_splits=args.inner_folds).split(x,y,g));best=None;rows=[]
    for t,cfg in enumerate(trials):
        mse=[];ep=[];sizes=[]
        for k,(a,b) in enumerate(splits):
            fit=fit_dl(name,cfg,x[a],y[a],path/f'trial_{t:02d}_inner_{k:02d}',args,args.split_seed+k,x[b],y[b])
            mse.append(fit['validation_mse']);ep.append(fit['best_epoch']);sizes.append(len(b))
        value=float(np.average(mse,weights=sizes));row={'config':cfg,'inner_mse':value,'epochs':int(np.median(ep)),'trial':t}
        rows.append(row)
        if best is None or value<best['inner_mse']:best=row
    write_json(path/'search.json',rows);write_json(path/'selection.json',best);return best

def predict(name,path,x,args,seed):
    return predict_dl(path/f'seed_{seed}',x,args) if name in DL_NAMES else joblib.load(path/f'seed_{seed}.joblib').predict(x)

def fit_selected(name,choice,x,y,path,args,seed):
    path.mkdir(parents=True,exist_ok=True)
    if name in DL_NAMES:return fit_dl(name,choice['config'],x,y,path/f'seed_{seed}',args,seed,epochs=choice['epochs'])
    saved=path/f'seed_{seed}.joblib'
    if not saved.exists():
        est=make_ml(name,choice['config'],seed,args);est.fit(x,y);tmp=saved.with_suffix('.tmp');joblib.dump(est,tmp,compress=3);os.replace(tmp,saved)
    return {}

def select_models(args):
    available=ML_NAMES if args.family=='ml' else DL_NAMES if args.family=='dl' else ML_NAMES+DL_NAMES
    if args.models:
        requested=args.models.split(',')
        unknown=set(requested)-set(available)
        if unknown:raise ValueError(f'Unknown/unselected model names: {unknown}')
        return requested
    return available

def train(args,x,y,g,dev,folds):
    out=Path(args.out)
    for name in select_models(args):
        print(f'\nMODEL {name}',flush=True)
        try:
            if name in DL_NAMES:import torch
            else:make_ml(name,{},args.split_seed,args) # Dependency preflight.
            for k,(it,iv) in enumerate(folds):
                tr=dev[it];va=dev[iv];path=out/'models'/name/f'fold_{k:02d}'
                assert set(g[tr]).isdisjoint(g[va])
                choice=(tune_dl if name in DL_NAMES else tune_ml)(name,x[tr],y[tr],g[tr],path/'tuning',args)
                for seed in args.seeds:
                    result=path/f'validation_seed_{seed}.json'
                    if result.exists():continue
                    tick=time.monotonic();fit_selected(name,choice,x[tr],y[tr],path/'fitted',args,seed)
                    pred=predict(name,path/'fitted',x[va],args,seed)
                    pd.DataFrame({'row_index':va,'excel_row':va+3,'group':g[va],'actual_mpa':y[va],'predicted_mpa':pred}).to_csv(path/f'validation_seed_{seed}.csv',index=False)
                    val={'model':name,'fold':k,'seed':seed,**scores(y[va],pred),'runtime_seconds':time.monotonic()-tick}
                    write_json(result,val);print(f'VALIDATION {name} fold={k} seed={seed} R2={val["r2"]:.4f} RMSE={val["rmse"]:.3f}',flush=True)
            # Final training sees all development rows; the outer test remains untouched.
            final=out/'models'/name/'final'
            choice=(tune_dl if name in DL_NAMES else tune_ml)(name,x[dev],y[dev],g[dev],final/'tuning',args)
            for seed in args.seeds:fit_selected(name,choice,x[dev],y[dev],final/'fitted',args,seed)
            write_json(out/'models'/name/'complete.json',{'model':name,'seeds':args.seeds,'folds':args.folds,'final_choice':choice})
            stale_error=out/f'ERROR_{name}.txt'
            if stale_error.exists():stale_error.unlink()
        except (KeyboardInterrupt,SystemExit):raise
        except Exception:
            error=traceback.format_exc();print(error,flush=True)
            (out/f'ERROR_{name}.txt').write_text(error,encoding='utf-8')
        summarize(out,args)

def summarize(out,args):
    fold_rows=[];seed_rows=[];rank=[]
    for name in ML_NAMES+DL_NAMES:
        path=out/'models'/name;per_seed=[];ok=True
        for seed in args.seeds:
            chunks=[]
            for k in range(args.folds):
                f=path/f'fold_{k:02d}'/f'validation_seed_{seed}.csv';meta=f.with_suffix('.json')
                if not f.exists() or not meta.exists():ok=False;continue
                chunks.append(pd.read_csv(f));fold_rows.append(json.loads(meta.read_text()))
            if len(chunks)==args.folds:
                z=pd.concat(chunks);assert not z.row_index.duplicated().any()
                result={'model':name,'seed':seed,**scores(z.actual_mpa,z.predicted_mpa)};seed_rows.append(result);per_seed.append(result)
        if ok and len(per_seed)==len(args.seeds) and (path/'complete.json').exists():
            row={'model':name,'family':'DL' if name in DL_NAMES else 'ML','completed_seeds':len(per_seed)}
            for metric in ['r2','mse','rmse','mae','a20']:
                vals=[v[metric] for v in per_seed];row['cv_'+metric+'_mean']=float(np.mean(vals));row['cv_'+metric+'_sd']=float(np.std(vals,ddof=1)) if len(vals)>1 else 0.
            rank.append(row)
    pd.DataFrame(fold_rows).to_csv(out/'validation_fold_metrics.csv',index=False)
    pd.DataFrame(seed_rows).to_csv(out/'validation_seed_metrics.csv',index=False)
    if rank:
        ranking=pd.DataFrame(rank).sort_values(['cv_rmse_mean','cv_mae_mean','model']).reset_index(drop=True);ranking.insert(0,'rank',np.arange(len(ranking))+1)
        ranking.to_csv(out/'validation_ranking.csv',index=False)
        write_json(out/'recommended_model.json',{'selection_metric':'Minimum development OOF RMSE averaged across seeds; test not used.',
            'winner':ranking.iloc[0].to_dict(),'complete_models':ranking.model.tolist(),'all_15_complete':len(rank)==15,
            'provisional':len(rank)<15,'smoke':args.smoke})
        print(ranking[['rank','model','cv_r2_mean','cv_rmse_mean']].to_string(index=False),flush=True)

def test(args,x,y,g,dev,test_ids):
    out=Path(args.out);rec=out/'recommended_model.json'
    if not rec.exists():raise ValueError('Train models first; no validation-based selection exists.')
    selection=json.loads(rec.read_text());rows=[];ensemble=[]
    for name in select_models(args):
        path=out/'models'/name
        if not (path/'complete.json').exists():print(f'SKIP incomplete {name}',flush=True);continue
        preds=[]
        for seed in args.seeds:
            yp=predict(name,path/'final'/'fitted',x[test_ids],args,seed);preds.append(yp)
            row={'model':name,'seed':seed,**scores(y[test_ids],yp)};rows.append(row)
            pd.DataFrame({'excel_row':test_ids+3,'group':g[test_ids],'actual_mpa':y[test_ids],'predicted_mpa':yp}).to_csv(path/f'test_seed_{seed}.csv',index=False)
        yp=np.mean(preds,axis=0);ensemble.append({'model':name,'kind':'mean_of_seed_models',**scores(y[test_ids],yp)})
        pd.DataFrame({'excel_row':test_ids+3,'group':g[test_ids],'actual_mpa':y[test_ids],'predicted_mpa':yp}).to_csv(path/'test_seed_ensemble.csv',index=False)
    if not rows:raise ValueError('No complete models selected for testing.')
    frame=pd.DataFrame(rows);frame.to_csv(out/'test_seed_metrics.csv',index=False);summary=[]
    for name,z in frame.groupby('model'):
        row={'model':name,'n_seeds':len(z)}
        for metric in ['r2','mse','rmse','mae','a20']:row[metric+'_mean']=float(z[metric].mean());row[metric+'_sd']=float(z[metric].std(ddof=1)) if len(z)>1 else 0.
        summary.append(row)
    pd.DataFrame(summary).sort_values('model').to_csv(out/'test_summary.csv',index=False)
    pd.DataFrame(ensemble).to_csv(out/'test_seed_ensemble_metrics.csv',index=False)
    write_json(out/'test_evaluation_note.json',{'selection_before_test':selection,'test_used_for_selection':False,
       'warning':'This dataset was used in the prior pilot. Model selection uses validation; these test scores remain exploratory.'})
    print(pd.DataFrame(summary)[['model','r2_mean','mse_mean','rmse_mean','mae_mean']].to_string(index=False),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','train','test'])
    ap.add_argument('--data',default='data/scm_concrete.xlsx');ap.add_argument('--out',default='outputs/main')
    ap.add_argument('--family',choices=['all','ml','dl'],default='all');ap.add_argument('--models',default='')
    ap.add_argument('--features',choices=['raw','augmented'],default='augmented');ap.add_argument('--metadata',default='')
    ap.add_argument('--group-column',default='');ap.add_argument('--folds',type=int,default=5);ap.add_argument('--inner-folds',type=int,default=3)
    ap.add_argument('--split-seed',type=int,default=42);ap.add_argument('--seeds',type=int,nargs='+',default=[42,17,71,101,202])
    ap.add_argument('--test-fraction',type=float,default=.2);ap.add_argument('--ml-trials',type=int,default=8);ap.add_argument('--dl-trials',type=int,default=4)
    ap.add_argument('--max-epochs',type=int,default=400);ap.add_argument('--patience',type=int,default=35);ap.add_argument('--batch-size',type=int,default=64)
    ap.add_argument('--jobs',type=int,default=4);ap.add_argument('--device',choices=['auto','cpu','cuda','mps'],default='auto');ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    if args.smoke:
        if args.out=='outputs/main':args.out='outputs/smoke'
        args.folds=2;args.inner_folds=2;args.ml_trials=1;args.dl_trials=1;args.max_epochs=2;args.patience=2;args.seeds=[42];args.jobs=min(args.jobs,2)
    if args.folds<2 or args.inner_folds<2 or min(args.ml_trials,args.dl_trials,args.max_epochs,args.patience,args.batch_size,args.jobs)<1:ap.error('Invalid training budget or fold count.')
    if len(set(args.seeds))!=len(args.seeds):ap.error('Duplicate seeds are not allowed.')
    if not 0<args.test_fraction<.5:ap.error('test fraction must be between 0 and 0.5.')
    if args.group_column and not args.metadata:ap.error('--metadata CSV required with --group-column.')
    # Avoid excessive OpenMP workers in CPU estimators; preserve explicit user settings.
    os.environ.setdefault('OMP_NUM_THREADS',str(args.jobs))
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=args.jobs):
        df,x,y,g,features,grouping=load_data(args);dev,te,folds=prepare(args,df,x,y,g,features,grouping)
        print(f'Features={len(features)} development={len(dev)} test={len(te)} grouping={grouping}',flush=True)
        if args.stage=='train':
            train(args,x,y,g,dev,folds)
            missing=[n for n in select_models(args) if not (Path(args.out)/'models'/n/'complete.json').exists()]
            if missing:raise RuntimeError('Incomplete models; see ERROR files and rerun: '+', '.join(missing))
        elif args.stage=='test':test(args,x,y,g,dev,te)

if __name__=='__main__':main()
