"""Honest nested residual features and a cached frozen-core integration."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from scm_addon import workflow as old
from .blocks import composition_features, GroupMemory, ResidualHead, DistanceGate

VARIANTS = {
    'Raw8': {'mode':'raw', 'prior':'none'},
    'Derived17': {'mode':'augmented', 'prior':'none'},
    'LinearSCM': {'mode':'augmented', 'prior':'linear'},
    'SplineSCM': {'mode':'augmented', 'prior':'spline'},
    'RidgeAdapter': {'blocks':(False,False,False,False)},
    'B1_Composition': {'blocks':(True,False,False,False)},
    'B1_B2_Retrieval': {'blocks':(True,True,False,False)},
    'No_B4_Gate': {'blocks':(True,True,True,False)},
    'Full': {'blocks':(True,True,True,True)},
    'No_B1_Composition': {'blocks':(False,True,True,True)},
    'No_B2_Retrieval': {'blocks':(True,False,True,True)},
    'No_B3_Nonlinear': {'blocks':(True,True,False,True)},
}


def splits(ids, groups, requested=3):
    ids = np.asarray(ids, int)
    k = min(requested, len(np.unique(groups[ids])))
    if k < 2:
        raise ValueError('Not enough groups for cross-fitting.')
    return [(ids[a], ids[b]) for a,b in GroupKFold(k).split(ids, groups=groups[ids])]


class FoundationStore:
    def __init__(self, run, args, root):
        self.run, self.args, self.root = run, args, Path(root)
        self.fit_audits = []

    def key(self, fit, config, seed, mode='augmented', prior='linear'):
        info = {'ids':np.sort(np.asarray(fit,int)).tolist(), 'config':config, 'seed':int(seed),
                'mode':mode, 'prior':prior}
        return hashlib.sha256(json.dumps(info,sort_keys=True).encode()).hexdigest()

    def model_path(self, fit, config, seed, mode='augmented', prior='linear'):
        return self.root/self.key(fit,config,seed,mode,prior)/'model.joblib'

    def get_model(self, fit, config, seed, mode='augmented', prior='linear'):
        path = self.model_path(fit,config,seed,mode,prior)
        if path.exists():
            model = old.joblib.load(path)
            model.device=self.args.device; model.jobs=self.args.jobs
            model.checkpoint_root=self.args.checkpoint_root
            return model
        from scm_addon.models import AblationFoundation
        x,_ = old.bm.add_features(self.run.raw.iloc[fit],mode)
        print(f'  core fit: rows={len(fit)}, seed={seed}, prior={prior}, views={config["views"]}',flush=True)
        begin=time.monotonic()
        model=AblationFoundation(backend='xiaomi',config=config,seed=seed,device=self.args.device,
                 jobs=self.args.jobs,checkpoint_root=self.args.checkpoint_root,prior_kind=prior).fit(x,self.run.y[fit])
        old.dump(path,model)
        old.write_json(path.with_suffix('.fit.json'),{'fit_ids':np.asarray(fit,int).tolist(),
            'fit_groups':np.unique(self.run.groups[fit]).tolist(),'seed':int(seed),'config':config,
            'mode':mode,'prior':prior,'seconds':time.monotonic()-begin})
        self.fit_audits.append(np.asarray(fit).copy())
        return model

    def predict(self, fit, query, config, seed, mode='augmented', prior='linear', raw_override=None):
        fit,query=np.asarray(fit,int),np.asarray(query,int)
        if set(self.run.groups[fit]) & set(self.run.groups[query]):
            raise ValueError('Foundation context/query group overlap; refusing prediction.')
        path=self.model_path(fit,config,seed,mode,prior)
        raw=self.run.raw.iloc[query] if raw_override is None else raw_override
        query_key=hashlib.sha256(query.tobytes()+np.asarray(raw,float).tobytes()).hexdigest()
        cache=path.parent/f'prediction_{query_key}.csv'
        if cache.exists():
            frame=old.pd.read_csv(cache)
            if not np.array_equal(frame.row_index.to_numpy(),query):raise ValueError('Core cache alignment mismatch.')
            return frame.predicted_mpa.to_numpy(float)
        model=self.get_model(fit,config,seed,mode,prior)
        x,_=old.bm.add_features(raw,mode)
        pred=old.predict_batched(model,x,self.args.batch,f'Xiaomi {prior} seed {seed}')
        old.csv(cache,old.pd.DataFrame({'row_index':query,'predicted_mpa':pred}))
        old.release(model)
        return pred

    def oof(self, ids, config, seed):
        ids=np.asarray(ids,int);out=np.full(len(ids),np.nan);positions={int(i):k for k,i in enumerate(ids)}
        for fit,val in splits(ids,self.run.groups,self.run.benchmark['inner_folds']):
            p=self.predict(fit,val,config,seed)
            out[[positions[int(i)] for i in val]]=p
        if not np.isfinite(out).all():raise ValueError('Incomplete base cross-fitting.')
        return out


class AdapterBundle:
    def __init__(self, variant, config, seed, smoke=False):
        self.variant,self.config,self.seed,self.smoke=variant,config,seed,smoke

    def _train_components(self, store, ids):
        run=store.run;ids=np.asarray(ids,int)
        b1,b2,b3,_=VARIANTS[self.variant]['blocks']
        base_oof=store.oof(ids,self.config,self.seed)
        residual=run.y[ids]-base_oof
        self.memory_=GroupMemory(b1).fit(run.raw.iloc[ids],residual,run.groups[ids])
        base_features=np.column_stack([composition_features(run.raw.iloc[ids],b1),base_oof])
        if b2:
            # For every head-training query fold, donor residuals are cross-fitted
            # WITHOUT any labels from that query fold. This avoids indirect leakage.
            retrieved=np.full((len(ids),6),np.nan);positions={int(i):k for k,i in enumerate(ids)}
            audits=[]
            for donor,query in splits(ids,run.groups,run.benchmark['inner_folds']):
                donor_oof=store.oof(donor,self.config,self.seed)
                memory=GroupMemory(b1).fit(run.raw.iloc[donor],run.y[donor]-donor_oof,run.groups[donor])
                retrieved[[positions[int(i)] for i in query]]=memory.features(run.raw.iloc[query])
                audits.append({'donor_groups':np.unique(run.groups[donor]).tolist(),
                               'query_groups':np.unique(run.groups[query]).tolist()})
            if not np.isfinite(retrieved).all():raise ValueError('Incomplete honest retrieval features.')
            self.retrieval_audit_=audits
            base_features=np.column_stack([base_features,retrieved])
        else:self.retrieval_audit_=[]
        self.head_=ResidualHead(b3,self.seed,self.smoke).fit(base_features,residual)
        self.residual_limit_=3*max(float(np.std(residual)),1.)
        self.fit_ids_=ids.copy()
        # Ensure final frozen-context model exists before marking this bundle fitted.
        model=store.get_model(ids,self.config,self.seed);old.release(model)
        return self

    def parts(self, store, query, raw_override=None):
        run=store.run;query=np.asarray(query,int)
        raw=run.raw.iloc[query] if raw_override is None else raw_override
        base=store.predict(self.fit_ids_,query,self.config,self.seed,raw_override=raw_override)
        b1,b2,_,b4=VARIANTS[self.variant]['blocks']
        features=np.column_stack([composition_features(raw,b1),base])
        if b2:features=np.column_stack([features,self.memory_.features(raw)])
        correction=self.head_.predict(features)
        if b4:correction=np.clip(correction,-self.residual_limit_,self.residual_limit_)
        return base,correction,self.memory_.attenuation(raw)

    def fit(self, store, ids):
        ids=np.asarray(ids,int);run=store.run;b4=VARIANTS[self.variant]['blocks'][3]
        self.gate_=None;self.gate_audit_=None
        if b4:
            aa,bb=next(GroupShuffleSplit(n_splits=1,test_size=.2,
                random_state=252525+self.seed).split(ids,groups=run.groups[ids]))
            proper,gate=ids[aa],ids[bb]
            if set(run.groups[proper]) & set(run.groups[gate]):raise ValueError('Gate holdout overlaps training.')
            provisional=AdapterBundle(self.variant,self.config,self.seed,self.smoke)._train_components(store,proper)
            base,correction,atten=provisional.parts(store,gate)
            learned=DistanceGate().fit(base,correction,run.y[gate],atten)
            self.gate_audit_={'fit_groups':np.unique(run.groups[proper]).tolist(),
                             'gate_groups':np.unique(run.groups[gate]).tolist(),'alpha':learned.alpha_}
            self._train_components(store,ids)
            self.gate_=learned
        else:self._train_components(store,ids)
        return self

    def predict(self, store, query, raw_override=None):
        base,correction,atten=self.parts(store,query,raw_override)
        return self.gate_.apply(base,correction,atten) if self.gate_ is not None else base+correction


def pipeline_predict(store, bundle, variant, fit, query, config, seed, raw_override=None):
    spec=VARIANTS[variant]
    if 'blocks' not in spec:
        return store.predict(fit,query,config,seed,spec['mode'],spec['prior'],raw_override)
    return bundle.predict(store,query,raw_override)
