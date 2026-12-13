"""Real adapter/sklearn tests; the unavailable pretrained GPU core uses a test double."""
from pathlib import Path
import sys
PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT));sys.path.insert(0,str(PROJECT/'addons'));sys.path.insert(0,str(PROJECT/'xiaomi_research'))
import contextlib
import io
import json
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from scm_addon import workflow as old
from xcrg.blocks import composition_features,GroupMemory,ResidualHead,DistanceGate
from xcrg.models import FoundationStore,AdapterBundle,splits,VARIANTS
from xcrg import experiments as ex


class ToyCore:
    predictions=0
    def __init__(self,x,y):self.model=make_pipeline(StandardScaler(),Ridge(alpha=10.)).fit(x,y)
    def predict(self,x):
        ToyCore.predictions+=1
        return self.model.predict(x)


class ToyStore(FoundationStore):
    def __init__(self,*a):super().__init__(*a);self.core_models={};self.context_ids=[]
    def get_model(self,fit,config,seed,mode='augmented',prior='linear'):
        key=self.key(fit,config,seed,mode,prior)
        if key not in self.core_models:
            x,_=old.bm.add_features(self.run.raw.iloc[fit],mode)
            self.core_models[key]=ToyCore(x,self.run.y[fit]);self.context_ids.append(np.asarray(fit).copy())
        return self.core_models[key]


class ResearchTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);rng=np.random.default_rng(707)
        unique=rng.uniform(.8,1.2,(120,8))*np.array([300,150,900,750,70,15,40,5])
        raw=pd.DataFrame(np.repeat(unique,2,axis=0),columns=old.bm.RAW)
        raw.loc[raw.index%6==0,'fly_ash']=0.
        # Group labels intentionally remain explicit; no validation row enters fit.
        groups=np.repeat(np.arange(120),2);y=25+.08*raw.cement.to_numpy()+rng.normal(0,2,len(raw))
        x,_=old.bm.add_features(raw,'augmented');dev=np.arange(200);test=np.arange(200,240)
        self.run=SimpleNamespace(raw=raw,x=x,y=y,groups=groups,dev=dev,test=test,
             folds=splits(dev,groups,3),out=self.root/'out',base=self.root/'base',
             benchmark={'inner_folds':3,'folds':3,'split_seed':42,'seeds':[42,17],'ml_trials':1,
                        'data_sha256':'test','features':old.bm.add_features(raw,'augmented')[1]},
             protocol={'calibration_fraction':.2,'addon_sha256':old.original_signature(PROJECT),
                       'test_status':'Synthetic tests only'},mode='augmented')
        self.run.base.mkdir();self.run.out.mkdir()
        self.args=SimpleNamespace(device='cpu',jobs=1,batch=32,smoke=True,seeds=[42,17],
             configs=[{'views':1,'robust':False,'query_batch':64}],
             variants=['Raw8','LinearSCM','Full','No_B2_Retrieval'],bootstrap=50,
             checkpoint_root=str(self.root/'weights'),ablation_out=str(self.root/'old_ablation'))
        self.store=ToyStore(self.run,self.args,self.run.out/'core_cache')

    def test_composition_encoding_handles_zeros(self):
        raw=self.run.raw.iloc[:10].copy();raw.loc[:,'silica_fume']=0
        a=composition_features(raw,True);b=composition_features(raw,False)
        self.assertGreater(a.shape[1],b.shape[1]);self.assertTrue(np.isfinite(a).all())
        np.testing.assert_allclose(b,raw)

    def test_invalid_composition_is_rejected(self):
        raw=self.run.raw.iloc[:3].to_numpy().copy();raw[0,0]=0
        with self.assertRaises(ValueError):composition_features(raw)

    def test_group_memory_balances_groups_and_excludes_self(self):
        raw=self.run.raw.iloc[:40];groups=self.run.groups[:40]
        residual=np.repeat(np.arange(20,dtype=float),2)
        memory=GroupMemory().fit(raw,residual,groups)
        self.assertEqual(len(memory.groups_),20)
        f=memory.features(raw,excluded_groups=groups)
        self.assertEqual(f.shape,(40,6));self.assertTrue(np.isfinite(f).all())
        self.assertTrue((f[:,-2]>0).all())

    def test_gate_bounds_and_zero_correction(self):
        g=DistanceGate().fit([10,10],[0,0],[20,30],[1,1]);self.assertEqual(g.alpha_,0)
        g=DistanceGate().fit([10,10],[2,3],[20,30],[1,1]);self.assertTrue(0<=g.alpha_<=1)
        np.testing.assert_allclose(g.apply([10,10],[2,3],[0,0]),[10,10])

    def test_memory_gate_decays_for_far_queries(self):
        m=GroupMemory().fit(self.run.raw.iloc[:40],np.zeros(40),self.run.groups[:40])
        near=m.attenuation(self.run.raw.iloc[:2]);far=m.attenuation(self.run.raw.iloc[:2]*50)
        self.assertTrue((far<=near).all());self.assertTrue(((far>=0)&(far<=1)).all())

    def test_residual_head_serialization_both_branches(self):
        f=composition_features(self.run.raw.iloc[:100]);e=self.run.y[:100]-self.run.y[:100].mean()
        for nonlinear in [False,True]:
            m=ResidualHead(nonlinear,42,True).fit(f,e);p=m.predict(f[:5])
            path=self.root/f'head_{nonlinear}.joblib';old.dump(path,m)
            np.testing.assert_allclose(p,old.joblib.load(path).predict(f[:5]))

    def test_core_refuses_overlapping_groups(self):
        with self.assertRaisesRegex(ValueError,'group overlap'):
            self.store.predict([0,2,4],[1],self.args.configs[0],42)

    def test_core_prediction_cache_is_reused(self):
        ToyCore.predictions=0
        a=self.store.predict(self.run.dev,self.run.test,self.args.configs[0],42)
        count=ToyCore.predictions
        b=self.store.predict(self.run.dev,self.run.test,self.args.configs[0],42)
        np.testing.assert_allclose(a,b);self.assertEqual(ToyCore.predictions,count)

    def test_full_adapter_training_excludes_external_query_labels(self):
        m=AdapterBundle('Full',self.args.configs[0],42,True).fit(self.store,self.run.dev)
        a=m.predict(self.store,self.run.test)
        for ids in self.store.context_ids:self.assertTrue(set(ids).isdisjoint(self.run.test))
        self.run.y[self.run.test]+=10000
        b=m.predict(self.store,self.run.test);np.testing.assert_allclose(a,b)
        gate=m.gate_audit_;self.assertTrue(set(gate['fit_groups']).isdisjoint(gate['gate_groups']))
        for audit in m.retrieval_audit_:
            self.assertTrue(set(audit['donor_groups']).isdisjoint(audit['query_groups']))

    def test_full_and_all_component_removals_have_valid_predictions(self):
        for name in ['Full','No_B1_Composition','No_B2_Retrieval','No_B3_Nonlinear','No_B4_Gate']:
            m=AdapterBundle(name,self.args.configs[0],42,True).fit(self.store,self.run.dev)
            p=m.predict(self.store,self.run.test);self.assertEqual(len(p),40);self.assertTrue(np.isfinite(p).all())
            self.assertEqual(m.gate_ is None,name=='No_B4_Gate')

    def test_bundle_cache_and_full_training_test_pipeline(self):
        ex.train(self.store,self.args)
        before=ToyCore.predictions
        ex.train(self.store,self.args)
        self.assertEqual(ToyCore.predictions,before)
        selection=old.read(self.run.out/'point/selection.json');self.assertFalse(selection['test_used'])
        contexts=list(self.store.context_ids)
        for ids in contexts:self.assertTrue(set(ids).isdisjoint(self.run.test))
        ex.test(self.store,self.args)
        z=pd.read_csv(self.run.out/'point/test_summary.csv');self.assertEqual(len(z),4)
        self.assertEqual(len(pd.read_csv(self.run.out/'point/validation_paired_group_bootstrap.csv')),3)
        ex.robustness(self.store,self.args)
        self.assertEqual(len(pd.read_csv(self.run.out/'robustness/measurement_noise_metrics.csv')),12)

    def test_regime_evaluation_retunes_inside_training_only(self):
        ex.regime_test(self.store,self.args)
        for label in ['high_scm','high_water_binder']:
            meta=old.read(self.run.out/f'regime/{label}/membership.json')
            self.assertTrue(set(meta['train_ids']).isdisjoint(meta['heldout_ids']))
            self.assertTrue((self.run.out/f'regime/{label}/Full/tuning/selection.json').exists())
        self.assertEqual(len(pd.read_csv(self.run.out/'regime/regime_seed_metrics.csv')),12)

    def test_uq_uses_proper_training_only_and_original_selection_is_untouched(self):
        original=self.run.base/'uncertainty/chosen_uq_model.json'
        old.write_json(original,{'winner':{'model':'SCM_EXAONE'}});original_hash=old.sha(original)
        ex.uq_train(self.store,self.args)
        mem=pd.read_csv(self.run.out/'uncertainty/membership.csv')
        cal=set(mem.loc[mem.partition=='calibration','row_index'])
        for ids in self.store.context_ids:self.assertTrue(set(ids).isdisjoint(cal))
        self.assertEqual(old.sha(original),original_hash)
        ex.uq_test(self.store,self.args)
        summary=pd.read_csv(self.run.out/'uncertainty/coverage_summary.csv')
        self.assertEqual(len(summary),6)
        for q in old.read(self.run.out/'uncertainty/calibration.json')['quantiles'].values():self.assertTrue(np.isfinite(q))

    def test_profile_bypasses_prediction_csvs(self):
        self.args.variants=['LinearSCM'];ex.train(self.store,self.args);ex.test(self.store,self.args)
        before=ToyCore.predictions
        with patch.dict(sys.modules,{'torch':SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:False))}):ex.profile(self.store,self.args)
        self.assertGreater(ToyCore.predictions,before)
        z=pd.read_csv(self.run.out/'profile/inference_profile.csv');self.assertFalse(z.prediction_cache_used.any())

    def test_export_contains_results_but_not_pretrained_context_cache(self):
        old.write_json(self.run.out/'metadata.json',{'test':True})
        old.write_json(self.run.out/'core_cache/cache.json',{'test':True})
        ex.export(self.run)
        import zipfile
        with zipfile.ZipFile(self.run.out.parent/(self.run.out.name+'_results.zip')) as z:
            self.assertIn('metadata.json',z.namelist());self.assertNotIn('core_cache/cache.json',z.namelist())

    def test_single_seed_smoke_summary_can_be_saved_as_strict_json(self):
        score={'variant':'Full','seed':42,'r2':.8,'rmse':2.,'mae':1.,'a20':.9}
        s=ex.summarize(self.run.out,'validation',[score])
        self.assertTrue(np.isfinite(s.select_dtypes('number').to_numpy()).all())
        old.write_json(self.run.out/'selection.json',{'winner':s.iloc[0].to_dict()})

    def test_protocol_guard_refuses_changed_cache_settings(self):
        path=self.root/'data.fixture';path.write_bytes(b'synthetic tests only')
        self.args.data=str(path)
        old.write_json(self.run.base/'protocol.json',{'benchmark_protocol':self.run.benchmark})
        old.csv(self.run.base/'split_membership.csv',pd.DataFrame({'row_index':np.arange(len(self.run.y))}))
        ex.guard(self.args,self.run,PROJECT);ex.guard(self.args,self.run,PROJECT)
        self.args.batch+=1
        with self.assertRaisesRegex(ValueError,'settings changed'):ex.guard(self.args,self.run,PROJECT)


if __name__=='__main__':
    with threadpool_limits(limits=1),contextlib.redirect_stdout(io.StringIO()):
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ResearchTests))
    raise SystemExit(not result.wasSuccessful())
