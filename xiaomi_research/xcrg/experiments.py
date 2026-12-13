"""Prespecified evaluation of Xiaomi-CRG (blocks B1-B4) and its ablations."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time
import zipfile
from contextlib import contextmanager
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits

from scm_addon import workflow as old
from scm_prx_models import group_conformal_quantile, ApplicabilityDomain
from .models import VARIANTS, FoundationStore, AdapterBundle, pipeline_predict, splits


def scope_path(root, ids, config, seed, variant):
    digest=hashlib.sha256(json.dumps({'ids':np.sort(np.asarray(ids,int)).tolist(),
        'config':config,'seed':int(seed),'variant':variant},sort_keys=True).encode()).hexdigest()
    return Path(root)/'bundle_cache'/variant/digest/'bundle.joblib'


def fit_bundle(store, args, ids, config, seed, variant):
    spec=VARIANTS[variant]
    if 'blocks' not in spec:
        model=store.get_model(ids,config,seed,spec['mode'],spec['prior']);old.release(model)
        return None
    path=scope_path(store.root.parent,ids,config,seed,variant)
    if path.exists():
        bundle=joblib.load(path)
        if not np.array_equal(bundle.fit_ids_,np.asarray(ids,int)):raise ValueError('Bundle cache IDs changed.')
        return bundle
    begin=time.monotonic()
    print(f'  adapter fit: {variant}, rows={len(ids)}, seed={seed}',flush=True)
    bundle=AdapterBundle(variant,config,seed,args.smoke).fit(store,ids)
    old.dump(path,bundle)
    old.write_json(path.with_suffix('.fit.json'),{'variant':variant,'blocks':spec['blocks'],
        'fit_ids':np.asarray(ids,int).tolist(),'fit_groups':np.unique(store.run.groups[ids]).tolist(),
        'gate_audit':bundle.gate_audit_,'retrieval_audit':bundle.retrieval_audit_,
        'head_fit_seconds':time.monotonic()-begin,'seed':int(seed),'config':config})
    return bundle


def predict(store,args,fit,query,config,seed,variant,raw_override=None):
    bundle=fit_bundle(store,args,fit,config,seed,variant)
    result=pipeline_predict(store,bundle,variant,fit,query,config,seed,raw_override)
    if len(result)!=len(query) or not np.isfinite(result).all():raise ValueError('Invalid extended predictions.')
    return result


def fit_audit(store,args,fit,query,config,seed,variant,path):
    fit,query=np.asarray(fit,int),np.asarray(query,int)
    run=store.run
    overlap=set(run.groups[fit]) & set(run.groups[query])
    if overlap:raise ValueError('Outer evaluation group overlap.')
    report={'variant':variant,'seed':int(seed),'fit_rows':len(fit),'fit_groups':np.unique(run.groups[fit]).tolist(),
            'evaluation_groups':np.unique(run.groups[query]).tolist(),'group_overlap':0,'config':config}
    if 'blocks' in VARIANTS[variant]:
        p=scope_path(store.root.parent,fit,config,seed,variant).with_suffix('.fit.json')
        info=old.read(p)
        report.update({'blocks':info['blocks'],'gate_audit':info['gate_audit'],
                       'retrieval_audit':info['retrieval_audit'],'fit_seconds':info['head_fit_seconds']})
    old.write_json(path,report)


def tune(store,args,ids,variant,path):
    path=Path(path)
    if (path/'selection.json').is_file():return old.read(path/'selection.json')['config']
    records=[]
    for t,config in enumerate(args.configs):
        parts=[]
        for k,(fit,val) in enumerate(splits(ids,store.run.groups,store.run.benchmark['inner_folds'])):
            file=path/f'trial_{t:02d}_inner_{k:02d}.json'
            if file.is_file():score=old.read(file)
            else:
                p=predict(store,args,fit,val,config,store.run.benchmark['split_seed']+k,variant)
                score=old.bm.scores(store.run.y[val],p)
                old.write_json(file,score)
            parts.append(score)
        mse=float(np.average([p['mse'] for p in parts],weights=[p['n'] for p in parts]))
        records.append({'trial':t,'config':config,'inner_mse':mse})
        print(f'{variant}: inner trial {t+1}/{len(args.configs)} RMSE={math.sqrt(mse):.4f}',flush=True)
    selected=min(records,key=lambda p:(p['inner_mse'],p['trial']))
    old.write_json(path/'search.json',records);old.write_json(path/'selection.json',selected)
    return selected['config']


def summarize(root,kind,rows):
    df=pd.DataFrame(rows);old.csv(root/f'{kind}_seed_metrics.csv',df)
    summary=df.groupby('variant')[['r2','rmse','mae','a20']].agg(['mean','std'])
    summary.columns=['_'.join(c) for c in summary.columns]
    for column in summary.columns:
        if column.endswith('_std'):summary[column]=summary[column].fillna(0.)
    summary=summary.reset_index().sort_values(['rmse_mean','mae_mean','variant'])
    old.csv(root/f'{kind}_summary.csv',summary)
    print(summary.to_string(index=False),flush=True)
    return summary


def train(store,args):
    run=store.run;root=run.out/'point';rows=[]
    for variant in args.variants:
        dest=root/variant
        for k,(fit,val) in enumerate(run.folds):
            folder=dest/f'fold_{k:02d}'
            config=tune(store,args,fit,variant,folder/'tuning')
            for seed in args.seeds:
                file=folder/f'validation_seed_{seed}.csv'
                if not file.is_file():
                    p=predict(store,args,fit,val,config,seed,variant)
                    old.csv(file,old.frame(run,val,p))
                fit_audit(store,args,fit,val,config,seed,variant,folder/f'seed_{seed}.audit.json')
        config=tune(store,args,run.dev,variant,dest/'final/tuning')
        for seed in args.seeds:
            fit_bundle(store,args,run.dev,config,seed,variant)
            fit_audit(store,args,run.dev,run.test,config,seed,variant,dest/'final'/f'seed_{seed}.audit.json')
            z=pd.concat([pd.read_csv(dest/f'fold_{k:02d}/validation_seed_{seed}.csv')
                         for k in range(len(run.folds))]).sort_values('row_index')
            if not np.array_equal(z.row_index.to_numpy(),np.sort(run.dev)):raise ValueError('OOF predictions do not cover development once.')
            old.csv(dest/f'oof_seed_{seed}.csv',z)
            rows.append({'variant':variant,'seed':seed,**old.bm.scores(z.actual_mpa,z.predicted_mpa)})
        old.write_json(dest/'complete.json',{'seeds':args.seeds,'test_evaluated':False})
    summary=summarize(root,'validation',rows)
    old.write_json(root/'selection.json',{'winner':summary.iloc[0].to_dict(),
        'prespecified_proposed_variant':'Full','selection':'Nested development group-CV mean seed RMSE',
        'test_used':False,'smoke':args.smoke,'external_validation':False,
        'history':'Architecture follows previously observed exploratory results; this is not confirmatory evidence.'})
    bootstrap(store,args,'validation')


def test(store,args):
    run=store.run;root=run.out/'point';selection=old.read(root/'selection.json');rows=[]
    for variant in args.variants:
        dest=root/variant
        if not (dest/'complete.json').is_file():raise ValueError('Complete all training variants before test.')
        config=old.read(dest/'final/tuning/selection.json')['config']
        for seed in args.seeds:
            file=dest/f'test_seed_{seed}.csv'
            if not file.is_file():
                p=predict(store,args,run.dev,run.test,config,seed,variant)
                old.csv(file,old.frame(run,run.test,p))
            z=pd.read_csv(file).sort_values('row_index')
            if not np.array_equal(z.row_index.to_numpy(),np.sort(run.test)):raise ValueError('Test prediction IDs differ.')
            rows.append({'variant':variant,'seed':seed,**old.bm.scores(z.actual_mpa,z.predicted_mpa)})
    summarize(root,'test',rows)
    old.write_json(root/'test_note.json',{'selection_before_test':selection,'test_used_for_selection':False,
        'status':'Exploratory previously observed original holdout; not independent external validation.'})
    bootstrap(store,args,'test');figures(run)


def bootstrap(store,args,kind):
    run=store.run;root=run.out/'point';label='oof' if kind=='validation' else 'test'
    if 'Full' not in args.variants:return
    first=pd.read_csv(root/'Full'/f'{label}_seed_{args.seeds[0]}.csv').sort_values('row_index')
    groups=first.group.to_numpy();unique,inv=np.unique(groups,return_inverse=True)
    rng=np.random.default_rng(98765);counts=np.array([np.bincount(rng.integers(0,len(unique),len(unique)),
        minlength=len(unique)) for _ in range(args.bootstrap)])
    weights=counts[:,inv];den=weights.sum(axis=1)
    def errors(variant):
        pp=[]
        for seed in args.seeds:
            z=pd.read_csv(root/variant/f'{label}_seed_{seed}.csv').sort_values('row_index')
            pd.testing.assert_frame_equal(z[['row_index','group','actual_mpa']].reset_index(drop=True),
                                         first[['row_index','group','actual_mpa']].reset_index(drop=True))
            pp.append(z.predicted_mpa.to_numpy())
        squared=(np.asarray(pp)-first.actual_mpa.to_numpy())**2
        return np.sqrt(squared.mean(axis=1)).mean(),np.sqrt((weights@squared.T)/den[:,None]).mean(axis=1)
    full,fb=errors('Full');rows=[]
    for variant in args.variants:
        if variant=='Full':continue
        base,bb=errors(variant);diff=fb-bb;ci=np.quantile(diff,[.025,.975])
        # Paired percentile intervals, exploratory and not multiplicity-adjusted.
        rows.append({'reference':variant,'delta_rmse_full_minus_reference':full-base,
          'ci95_low':float(ci[0]),'ci95_high':float(ci[1]),'groups':len(unique),
          'bootstrap_repetitions':args.bootstrap,'sign':'Negative favours Full',
          'inferential_status':'Exploratory; no multiplicity adjustment; repeated seeds are not independent datasets.'})
    old.csv(root/f'{kind}_paired_group_bootstrap.csv',pd.DataFrame(rows))


def figures(run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=run.out/'point';a=pd.read_csv(root/'validation_summary.csv');b=pd.read_csv(root/'test_summary.csv')
    z=a.merge(b,on='variant',suffixes=('_cv','_test')).sort_values('rmse_mean_cv')
    fig,axes=plt.subplots(1,2,figsize=(13,6))
    y=np.arange(len(z));colors=['#bb3f36' if v=='Full' else '#287591' for v in z.variant]
    for ax,label,title in zip(axes,['cv','test'],['Development group-CV','Exploratory holdout']):
        ax.barh(y,z[f'rmse_mean_{label}'],xerr=z[f'rmse_std_{label}'],color=colors,capsize=3)
        ax.set_yticks(y,z.variant);ax.invert_yaxis();ax.set_xlabel('RMSE (MPa); error bars: seed SD');ax.set_title(title)
    fig.tight_layout();fig.savefig(root/'comparison.png',dpi=400);fig.savefig(root/'comparison.pdf');plt.close(fig)


def robustness(store,args):
    run=store.run;root=run.out/'robustness';rows=[];point=run.out/'point'
    old.read(point/'selection.json')
    original=run.raw.iloc[run.test].reset_index(drop=True)
    for variant in args.variants:
        config=old.read(point/variant/'final/tuning/selection.json')['config']
        clean=np.mean([pd.read_csv(point/variant/f'test_seed_{s}.csv').sort_values('row_index').predicted_mpa
                       for s in args.seeds],axis=0)
        for sigma in [.01,.03,.05]:
            for replicate in range(1 if args.smoke else 3):
                file=root/variant/f'noise_{sigma}_rep_{replicate}.csv'
                if not file.is_file():
                    rng=np.random.default_rng(9999+replicate)
                    perturbed=original*np.exp(sigma*rng.standard_normal(original.shape)-sigma*sigma/2)
                    p=np.mean([predict(store,args,run.dev,run.test,config,s,variant,perturbed) for s in args.seeds],axis=0)
                    old.csv(file,old.frame(run,run.test,p))
                z=pd.read_csv(file).sort_values('row_index')
                rows.append({'variant':variant,'multiplicative_input_noise_sd':sigma,'replicate':replicate,
                    'prediction_kind':'Mean of fixed seed models','mean_abs_prediction_shift_mpa':float(np.mean(abs(z.predicted_mpa-clean))),
                    **old.bm.scores(z.actual_mpa,z.predicted_mpa)})
    old.csv(root/'measurement_noise_metrics.csv',pd.DataFrame(rows))
    old.write_json(root/'note.json',{'interpretation':'Simulated predictor measurement uncertainty with original labels retained.',
        'not_new_mixtures':'Perturbed inputs do not have newly measured strength; not laboratory or external validation.',
        'noise_levels':[.01,.03,.05],'retuning':False,'source_of_labels':'Previously observed original holdout.'})


def regime_test(store,args):
    run=store.run;raw=run.raw;root=run.out/'regime';rows=[]
    binder=raw.cement+raw[['fly_ash','silica_fume','ggbfs']].sum(axis=1)
    descriptors={'high_scm':raw[['fly_ash','silica_fume','ggbfs']].sum(axis=1)/binder,
                 'high_water_binder':raw.water/binder}
    variants=[v for v in ['Raw8','LinearSCM','Full'] if v in args.variants]
    for label,feature in descriptors.items():
        grouped=pd.DataFrame({'group':run.groups[run.dev],'feature':feature.iloc[run.dev].to_numpy()}).groupby('group').feature.mean()
        threshold=float(grouped.quantile(.8));held=set(grouped[grouped>=threshold].index)
        query=run.dev[np.isin(run.groups[run.dev],list(held))];fit=np.setdiff1d(run.dev,query)
        if len(np.unique(run.groups[fit]))<6 or len(query)<2:raise ValueError('Too few regime groups.')
        old.write_json(root/label/'membership.json',{'train_ids':fit.tolist(),'heldout_ids':query.tolist(),
            'feature_threshold':threshold,'split_rule':'Upper 20% group feature means in development; no label-defined split.',
            'status':'Exploratory internal regime holdout; not external validation.'})
        for variant in variants:
            # Never reuse all-development hyperparameters for a regime holdout.
            config=tune(store,args,fit,variant,root/label/variant/'tuning')
            for seed in args.seeds:
                file=root/label/variant/f'test_seed_{seed}.csv'
                if not file.is_file():old.csv(file,old.frame(run,query,predict(store,args,fit,query,config,seed,variant)))
                z=pd.read_csv(file)
                rows.append({'regime':label,'variant':variant,'seed':seed,'fit_rows':len(fit),
                             **old.bm.scores(z.actual_mpa,z.predicted_mpa)})
    old.csv(root/'regime_seed_metrics.csv',pd.DataFrame(rows))


def uq_train(store,args):
    run=store.run;root=run.out/'uncertainty'
    if (root/'complete.json').is_file():print('New Full uncertainty training already complete.',flush=True);return
    if 'Full' not in args.variants:raise ValueError('Full variant is required for UQ.')
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=run.protocol['calibration_fraction'],random_state=314159).split(run.dev,groups=run.groups[run.dev]))
    proper,cal=run.dev[a],run.dev[b]
    group_conformal_quantile(np.zeros(len(cal)),run.groups[cal],.05)
    old.csv(root/'membership.csv',pd.DataFrame({'row_index':np.r_[proper,cal],'group':np.r_[run.groups[proper],run.groups[cal]],
          'partition':['proper_training']*len(proper)+['calibration']*len(cal)}))
    config=tune(store,args,proper,'Full',root/'tuning')
    for seed in args.seeds:fit_bundle(store,args,proper,config,seed,'Full')
    oof=np.full(len(proper),np.nan);positions={int(i):k for k,i in enumerate(proper)}
    for k,(fit,val) in enumerate(splits(proper,run.groups,run.benchmark['inner_folds'])):
        file=root/f'proper_oof_fold_{k:02d}.csv'
        if not file.is_file():
            p=np.mean([predict(store,args,fit,val,config,s,'Full') for s in args.seeds],axis=0)
            old.csv(file,old.frame(run,val,p))
        z=pd.read_csv(file)
        if not np.array_equal(z.row_index,val):raise ValueError('UQ OOF alignment changed.')
        oof[[positions[int(i)] for i in val]]=z.predicted_mpa
    if not np.isfinite(oof).all():raise ValueError('Incomplete Full proper-training OOF.')
    scale=RandomForestRegressor(n_estimators=12 if args.smoke else 200,max_depth=3,min_samples_leaf=20,
                               random_state=12345,n_jobs=args.jobs).fit(run.x[proper],abs(run.y[proper]-oof))
    domain=ApplicabilityDomain().fit(run.x[proper],run.groups[proper])
    old.dump(root/'error_scale.joblib',scale);old.dump(root/'domain.joblib',domain)
    p=np.mean([predict(store,args,proper,cal,config,s,'Full') for s in args.seeds],axis=0)
    sv=np.maximum(scale.predict(run.x[cal]),1.)
    quantiles={}
    for alpha in [.1,.05]:quantiles[str(alpha)],ng=group_conformal_quantile(abs(run.y[cal]-p)/sv,run.groups[cal],alpha)
    z=old.frame(run,cal,p);z['error_scale_mpa']=sv;old.csv(root/'calibration_predictions.csv',z)
    old.write_json(root/'calibration.json',{'quantiles':quantiles,'calibration_groups':ng,
        'proper_rows':len(proper),'calibration_rows':len(cal),'config':config,'seeds':args.seeds,
        'family':'Prespecified Full extension only; no family selection using calibration/test labels.',
        'score':'Per-group maximum of absolute error / proper-training error scale',
        'coverage_limits':'Exchangeable new groups only; no conditional, shift, optimizer-selected recipe guarantee.'})
    old.write_json(root/'complete.json',{'variant':'Full','seeds':args.seeds,'original_EXAONE_UQ_changed':False})


def uq_test(store,args):
    run=store.run;root=run.out/'uncertainty';old.read(root/'complete.json')
    cal=old.read(root/'calibration.json');membership=pd.read_csv(root/'membership.csv')
    proper=membership.loc[membership.partition=='proper_training','row_index'].to_numpy(int)
    p=np.mean([predict(store,args,proper,run.test,cal['config'],s,'Full') for s in args.seeds],axis=0)
    scale=np.maximum(joblib.load(root/'error_scale.joblib').predict(run.x[run.test]),1.)
    domain=joblib.load(root/'domain.joblib');accepted=domain.accepted(run.x[run.test]);distance=domain.distance(run.x[run.test])
    z=old.frame(run,run.test,p);z['in_domain']=accepted;z['domain_distance']=distance;rows=[]
    for alpha in [.1,.05]:
        level=int(round((1-alpha)*100));width=cal['quantiles'][str(alpha)]*scale
        lower,upper=p-width,p+width;covered=(run.y[run.test]>=lower)&(run.y[run.test]<=upper)
        z[f'lower_{level}_mpa']=lower;z[f'upper_{level}_mpa']=upper;z[f'covered_{level}']=covered
        for label,mask in [('all',np.ones(len(p),bool)),('in_domain',accepted),('out_of_domain',~accepted)]:
            ng=np.unique(run.groups[run.test][mask])
            rows.append({'variant':'Full','subset':label,'nominal_coverage':1-alpha,'n':int(mask.sum()),'groups':len(ng),
                'negative_lower_bounds':int((lower[mask]<0).sum()),'nonpositive_predictions':int((p[mask]<=0).sum()),
                'record_coverage':float(covered[mask].mean()) if mask.any() else None,
                'group_all_records_coverage':float(np.mean([covered[mask & (run.groups[run.test]==g)].all() for g in ng])) if len(ng) else None,
                'mean_width_mpa':float(2*width[mask].mean()) if mask.any() else None})
    old.csv(root/'test_intervals.csv',z);old.csv(root/'coverage_summary.csv',pd.DataFrame(rows))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)


def profile(store,args):
    run=store.run;root=run.out/'profile';rows=[]
    import torch
    for variant in [v for v in ['Raw8','LinearSCM','Full'] if v in args.variants]:
        config=old.read(run.out/'point'/variant/'final/tuning/selection.json')['config']
        seed=args.seeds[0];bundle=fit_bundle(store,args,run.dev,config,seed,variant)
        # Bypass prediction CSVs: every repeat calls actual core inference.
        spec=VARIANTS[variant];mode=spec.get('mode','augmented');prior=spec.get('prior','linear')
        core=store.get_model(run.dev,config,seed,mode,prior)
        x,_=old.bm.add_features(run.raw.iloc[run.test],mode)
        core.predict(x[:min(16,len(x))])
        for repetition in range(3):
            if args.device=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            begin=time.perf_counter();base=np.concatenate([np.asarray(core.predict(x[j:j+args.batch]),float) for j in range(0,len(x),args.batch)])
            if bundle is not None:
                from .blocks import composition_features
                b1,b2,_,b4=VARIANTS[variant]['blocks'];raw=run.raw.iloc[run.test]
                f=np.column_stack([composition_features(raw,b1),base])
                if b2:f=np.column_stack([f,bundle.memory_.features(raw)])
                c=bundle.head_.predict(f)
                if b4:c=np.clip(c,-bundle.residual_limit_,bundle.residual_limit_)
                base=bundle.gate_.apply(base,c,bundle.memory_.attenuation(raw)) if bundle.gate_ else base+c
            if args.device=='cuda':torch.cuda.synchronize()
            elapsed=time.perf_counter()-begin
            rows.append({'variant':variant,'repetition':repetition,'rows':len(x),'seconds':elapsed,
              'rows_per_second':len(x)/elapsed,'prediction_cache_used':False,
              'gpu_peak_allocated_mb':float(torch.cuda.max_memory_allocated()/2**20) if args.device=='cuda' else None,
              'scope':'Warm runtime; frozen core and CPU adapter; model initialization excluded.'})
        old.release(core)
    old.csv(root/'inference_profile.csv',pd.DataFrame(rows))


def diagnose(args,run):
    root=Path(args.ablation_out);rows=[];raw=run.raw;b=raw.cement+raw[['fly_ash','silica_fume','ggbfs']].sum(axis=1)
    regimes={'scm_fraction':pd.cut(raw[['fly_ash','silica_fume','ggbfs']].sum(axis=1)/b,
                                   bins=[-.001,.25,.5,.75,1.001],labels=['0-.25','.25-.50','.50-.75','.75-1']),
             'water_binder':pd.cut(raw.water/b,bins=[0,.3,.5,np.inf],labels=['<=.3','.3-.5','>.5'])}
    for variant in ['raw8','derived17','linear_scm','spline_scm']:
        files=[root/'SCM_XiaomiTabLDM'/variant/f'oof_seed_{s}.csv' for s in run.benchmark['seeds']]
        if not all(p.is_file() for p in files):continue
        for path,seed in zip(files,run.benchmark['seeds']):
            z=pd.read_csv(path).sort_values('row_index');ids=z.row_index.to_numpy(int)
            if not np.array_equal(ids,np.sort(run.dev)):raise ValueError('Diagnosis must use development OOF only.')
            for name,labels in regimes.items():
                selected=labels.iloc[ids].astype(str).to_numpy()
                for group in np.unique(selected):
                    mask=selected==group
                    if mask.sum()<2:continue
                    rows.append({'variant':variant,'seed':seed,'regime':name,'bin':group,
                        **old.bm.scores(z.actual_mpa.to_numpy()[mask],z.predicted_mpa.to_numpy()[mask])})
    if not rows:raise FileNotFoundError('No existing Xiaomi ablation OOF files found; pass --ablation-out.')
    old.csv(run.out/'diagnosis/development_regime_errors.csv',pd.DataFrame(rows))


def guard(args,run,project):
    original_sources=old.original_signature(project)
    files=sorted((project/'xiaomi_research').rglob('*.py'))
    code=hashlib.sha256(b''.join(str(f.relative_to(project)).encode()+f.read_bytes() for f in files)).hexdigest()
    info={'version':'Xiaomi-CRG-research-1.0','extension_code_sha256':code,'original_source_sha256':original_sources,
          'original_protocol_sha256':old.sha(run.base/'protocol.json'),'split_sha256':old.sha(run.base/'split_membership.csv'),
          'data_sha256':old.sha(args.data),'variants':{v:VARIANTS[v] for v in args.variants},'configs':args.configs,
          'seeds':args.seeds,'bootstrap':args.bootstrap,'device':args.device,'jobs':args.jobs,'batch':args.batch,
          'checkpoint_root':str(Path(args.checkpoint_root).resolve()),'smoke':args.smoke,
          'core_crossfit_folds':run.benchmark['inner_folds'],'head_epochs_or_iterations':12 if args.smoke else 200,
          'gate_fraction':.2,'gate_seed':252525,'retrieval_scales':[8,32],
          'experiment_budget':'Same eight core configuration choices per pipeline in full run; shared exact-fit core cache. Compute is not equal.',
          'external_data':False,'original_test_status':'Exploratory previously observed holdout',
          'novelty_status':'Candidate integrated extension of known principles; no novelty or improvement claim before evidence.'}
    info=json.loads(json.dumps(info))
    path=run.out/'protocol.json'
    if path.is_file() and old.read(path)!=info:raise ValueError('Research code/settings changed. Use a new --out directory; old outputs retained.')
    if not path.is_file():old.write_json(path,info)
    old.write_json(run.out/'environment.json',{'python':platform.python_version(),'platform':platform.platform(),
        'numpy':np.__version__,'pandas':pd.__version__,'device':args.device})


def export(run):
    output=run.out.parent/(run.out.name+'_results.zip')
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(run.out.rglob('*')):
            if path.is_file() and not any(p in path.parts for p in ['core_cache','bundle_cache']):
                if path.name.endswith('.lock'):continue
                z.write(path,str(path.relative_to(run.out)))
    print('Results ZIP: '+str(output.resolve()),flush=True)


class Tee:
    def __init__(self,*streams):self.streams=streams
    def write(self,s):
        for stream in self.streams:stream.write(s);stream.flush()
        return len(s)
    def flush(self):
        for stream in self.streams:stream.flush()


def main(project):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['all','audit','diagnose','train','test','robustness','regime-test','uq-train','uq-test','profile','export'])
    ap.add_argument('--base-out',default='')
    ap.add_argument('--out',default='')
    ap.add_argument('--data',default=str(project/'data/scm_concrete.xlsx'))
    ap.add_argument('--metadata',default='')
    ap.add_argument('--ablation-out',default=str(project/'outputs/scm_2026_addons/ablation'))
    ap.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    ap.add_argument('--checkpoint-root',default=str(project/'model_cache'))
    ap.add_argument('--jobs',type=int,default=4);ap.add_argument('--batch',type=int,default=64)
    ap.add_argument('--bootstrap',type=int,default=2000);ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    if min(args.jobs,args.batch,args.bootstrap)<1:ap.error('jobs, batch and bootstrap must be positive.')
    args.out=args.out or str(project/('outputs/xiaomi_crg_smoke' if args.smoke else 'outputs/xiaomi_crg_v1'))
    for key in ['data','base_out','out','metadata','checkpoint_root','ablation_out']:
        if getattr(args,key):setattr(args,key,str(Path(getattr(args,key)).resolve()))
    args.base_out=str(old.resolve_base(args,project));run=old.load_run(args,project)
    args.seeds=[run.benchmark['seeds'][0]] if args.smoke else run.benchmark['seeds']
    args.configs=old.choices(run)[:1] if args.smoke else old.choices(run)
    args.variants=['LinearSCM','Full','No_B2_Retrieval'] if args.smoke else list(VARIANTS)
    if args.stage not in ['audit','diagnose','export']:
        try:import torch
        except ImportError as exc:raise RuntimeError('PyTorch is required; see README.md for the environment.') from exc
        if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA is not available in the current Python environment.')
        from scm_checkpoints import checkpoint
        checkpoint('xiaomi',args.checkpoint_root)
    with old.output_lock(run.out):
        guard(args,run,project);old.audit(args,run,project)
        if args.stage=='audit':return
        if args.stage=='diagnose':diagnose(args,run);return
        if args.stage=='export':export(run);return
        store=FoundationStore(run,args,run.out/'core_cache')
        steps=['train','test','robustness','regime-test','uq-train','uq-test','profile','export'] if args.stage=='all' else [args.stage]
        with threadpool_limits(limits=args.jobs):
            for step in steps:
                print('\nSTAGE: '+step,flush=True)
                log=run.out/'logs'/f'{step}.log';log.parent.mkdir(parents=True,exist_ok=True)
                with log.open('a',encoding='utf-8') as stream:
                    saved=sys.stdout;sys.stdout=Tee(saved,stream)
                    try:
                        if step=='export':export(run)
                        else:globals()[step.replace('-','_')](store,args)
                    finally:sys.stdout=saved
