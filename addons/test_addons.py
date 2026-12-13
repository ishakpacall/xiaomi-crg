"""Workflow tests use synthetic data and lightweight doubles, not real core inference."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / 'addons'))

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from scm_prx_models import ApplicabilityDomain
from scm_addon import workflow as w
from scm_addon.models import AblationFoundation


class LightweightModel:
    fits = []
    def fit(self, x, y):
        self.fits.append(np.asarray(x).copy())
        self.model = Ridge(alpha=1).fit(x, y)
        return self
    def predict(self, x): return self.model.predict(x)


class AddonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        rng = np.random.default_rng(19)
        raw = pd.DataFrame(rng.uniform(.8, 1.2, (60, 8)) *
                           np.array([300, 160, 900, 750, 70, 15, 40, 5]), columns=w.bm.RAW)
        self.raw = raw
        y = 20 + .08 * raw.cement.to_numpy() + .05 * raw.silica_fume.to_numpy()
        self.base, self.out = self.root / 'base', self.root / 'addons_output'
        self.base.mkdir()
        df = raw.copy(); df.insert(0, 'Mix', np.arange(60)); df['strength'] = y
        self.data = self.root / 'data.xlsx'; df.to_excel(self.data, index=False, startrow=1)
        b = {'data_sha256': w.sha(self.data), 'metadata_sha256': None, 'group_column': '',
             'features': w.bm.add_features(raw, 'augmented')[1], 'folds': 2, 'inner_folds': 2,
             'seeds': [42, 17], 'split_seed': 42, 'ml_trials': 1}
        _, x, yy, groups, _, _ = w.bm.load_data(SimpleNamespace(data=str(self.data), features='augmented',
                       group_column='', metadata='', folds=2))
        dev, test = np.arange(40), np.arange(40, 60)
        split = pd.DataFrame({'row_index': np.arange(60), 'excel_row': np.arange(60)+3,
              'group': groups, 'partition': ['development']*40 + ['test']*20,
              'validation_fold': [0]*20 + [1]*20 + [-1]*20})
        split.to_csv(self.base / 'split_membership.csv', index=False)
        self.protocol = {'benchmark_protocol': b, 'addon_sha256': w.original_signature(PROJECT),
                         'test_status': 'Synthetic workflow fixture'}
        w.write_json(self.base / 'protocol.json', self.protocol)
        w.write_json(self.base / 'recommended_model.json', {'winner': {'model': 'SCM_XiaomiTabLDM'}})
        root = self.base / 'uncertainty'
        w.write_json(root / 'chosen_uq_model.json', {'winner': {'model': 'SCM_EXAONE'}})
        w.write_json(root / 'complete.json', {'synthetic': True})
        proper = np.arange(30); cal = np.arange(30,40)
        pd.DataFrame({'excel_row': np.arange(40)+3, 'group': groups[:40],
                       'partition': ['proper_training']*30 + ['calibration']*10}).to_csv(root / 'calibration_membership.csv',index=False)
        w.dump(root / 'applicability.joblib', ApplicabilityDomain().fit(x[proper], groups[proper]))
        w.dump(root / 'SCM_EXAONE/error_scale.joblib', DummyRegressor(strategy='constant', constant=2).fit(x[proper], yy[proper]))
        for seed in b['seeds']:
            w.dump(root / f'SCM_EXAONE/fitted/seed_{seed}.joblib', DummyRegressor(strategy='constant',constant=50).fit(x[proper],yy[proper]))
        w.write_json(root / 'SCM_EXAONE/calibration.json', {'quantiles': {'0.1': 2, '0.05': 3}})
        pd.DataFrame({'row_index':cal, 'actual_mpa':yy[cal], 'predicted_mpa':50.,
                      'error_scale_mpa':2.}).to_csv(root/'SCM_EXAONE/calibration_predictions.csv',index=False)
        self.args = SimpleNamespace(base_out=str(self.base), out=str(self.out), data=str(self.data),
                     metadata='', checkpoint_root=str(self.root / 'weights'), device='cpu', jobs=1,
                     batch=16, target_strength=30., candidates=80, seed=5, constraints='', level=90,
                     external_csv='', external_manifest='', training_source_metadata='')
        self.run = w.load_run(self.args, PROJECT)

    def snapshot(self):
        return {str(p.relative_to(self.base)): w.sha(p) for p in self.base.rglob('*') if p.is_file()}

    def test_data_and_split_validation(self):
        report = w.audit(self.args, self.run, PROJECT)
        self.assertEqual(report['group_overlap'], 0)
        self.assertEqual(report['point_winner'], 'SCM_XiaomiTabLDM')
        self.assertEqual(report['uq_winner'], 'SCM_EXAONE')
        self.assertTrue(report['saved_models_available'])
        s = pd.read_csv(self.base / 'split_membership.csv'); s.loc[1,'group'] = -1
        s.to_csv(self.base / 'split_membership.csv',index=False)
        with self.assertRaisesRegex(ValueError, 'groups'): w.load_run(self.args, PROJECT)

    def test_guard_is_resumable_and_refuses_changed_settings(self):
        extra = {'variants': w.VARIANTS}
        w.guard(self.run, self.args, PROJECT, 'ablation', extra)
        w.guard(self.run, self.args, PROJECT, 'ablation', extra)
        with self.assertRaisesRegex(ValueError, 'changed'):
            w.guard(self.run, self.args, PROJECT, 'ablation', {'variants': {'x': ('raw','none')}})

    def test_audit_without_uncertainty_or_point_selection_reports_missing_files(self):
        before=self.snapshot()
        (self.base/'uncertainty/chosen_uq_model.json').unlink()
        (self.base/'recommended_model.json').unlink()
        report=w.audit(self.args,self.run,PROJECT)
        self.assertIsNone(report['uq_winner'])
        self.assertIsNone(report['point_winner'])
        self.assertFalse(report['saved_models_available'])
        self.assertFalse(report['uq_selection_available'])
        self.assertIn(str(self.base/'uncertainty/chosen_uq_model.json'),report['missing_saved_models'])
        with self.assertRaisesRegex(FileNotFoundError,'--base-out'):
            w.FrozenUQ(self.args,self.run)

    def test_discovery_finds_unique_complete_run_and_preserves_explicit_path(self):
        import shutil
        default=self.root/'outputs/scm_2026_nomamba'
        shutil.copytree(self.base,default)
        (default/'uncertainty/chosen_uq_model.json').unlink()
        self.args.base_out=''
        self.assertEqual(w.resolve_base(self.args,self.root),self.base)
        self.args.base_out=str(default)
        self.assertEqual(w.resolve_base(self.args,self.root),default)
        inventory=w.discover_runs(self.root,w.sha(self.data),default)
        self.assertEqual(len(inventory),2)
        self.assertEqual(sum(c['uq_ready'] for c in inventory),1)

    def test_discovery_does_not_choose_ambiguous_complete_runs(self):
        import shutil
        shutil.copytree(self.base,self.root/'another_complete_run')
        self.args.base_out=''
        with self.assertRaisesRegex(ValueError,'Multiple complete runs'):
            w.resolve_base(self.args,self.root)

    def test_raw_input_validation(self):
        bad = self.raw.copy(); bad.loc[0,'water'] = -1
        with self.assertRaises(ValueError): w.raw_numeric(bad)
        bad = self.raw.copy(); bad.loc[0,'cement'] = np.nan
        with self.assertRaises(ValueError): w.raw_numeric(bad)
        with self.assertRaises(ValueError): w.raw_numeric(self.raw.iloc[:0])

    def test_full_ablation_workflow_resumes_without_test_training(self):
        # Point ablation must work even if original UQ training/selection is absent.
        (self.base/'uncertainty/chosen_uq_model.json').unlink()
        before = self.snapshot(); LightweightModel.fits = []
        factory = lambda *a, **k: LightweightModel()
        with patch.object(w, 'new_ablation', side_effect=factory):
            w.ablation(self.args, self.run, PROJECT)
            count = len(LightweightModel.fits)
            w.ablation(self.args, self.run, PROJECT)
            self.assertEqual(len(LightweightModel.fits), count)
            for fit in LightweightModel.fits:
                test_cement = set(self.run.x[self.run.test,0])
                self.assertTrue(set(fit[:,0]).isdisjoint(test_cement))
            w.ablation(self.args, self.run, PROJECT, do_test=True)
            self.assertEqual(len(LightweightModel.fits), count)
        self.assertEqual(self.snapshot(), before)
        self.assertFalse(w.read(self.out / 'ablation/selection.json')['test_used'])
        self.assertEqual(len(pd.read_csv(self.out / 'ablation/test_summary.csv')), 8)

    def test_frozen_uq_reuses_saved_quantiles_and_selection(self):
        before = self.snapshot()
        uq = w.FrozenUQ(self.args, self.run)
        p = uq.predict(self.raw.iloc[:3])
        np.testing.assert_allclose(p.predicted_mpa,50)
        np.testing.assert_allclose(p.lower_90_mpa,46)
        np.testing.assert_allclose(p.lower_95_mpa,44)
        self.assertEqual(uq.name, 'SCM_EXAONE')
        self.assertEqual(self.snapshot(),before)

    def test_missing_saved_models_has_actionable_error(self):
        (self.base / 'uncertainty/SCM_EXAONE/fitted/seed_42.joblib').unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'results-only ZIP'):
            w.FrozenUQ(self.args, self.run)

    def test_source_mismatch_requires_successful_calibration_replay(self):
        self.run.protocol['addon_sha256']='historical-source-different'
        uq=w.FrozenUQ(self.args,self.run)
        with self.assertRaisesRegex(ValueError,'verify-saved'):
            w.require_replay_if_source_changed(self.args,self.run,PROJECT,uq)
        w.verify_saved(self.args,self.run,PROJECT)
        w.require_replay_if_source_changed(self.args,self.run,PROJECT,uq)
        p=self.base/'uncertainty/SCM_EXAONE/calibration_predictions.csv'
        df=pd.read_csv(p); df.predicted_mpa += 1; df.to_csv(p,index=False)
        with self.assertRaisesRegex(ValueError,'replay differs'):
            w.verify_saved(self.args,self.run,PROJECT)

    def test_inverse_uses_proper_only_and_does_not_mutate_base(self):
        before = self.snapshot()
        w.inverse(self.args,self.run,PROJECT)
        note = w.read(self.out / 'inverse/note.json')
        self.assertEqual(note['selected_model'],'SCM_EXAONE')
        proper = self.run.raw.iloc[:30]
        self.assertAlmostEqual(note['bounds']['lower']['cement'],proper.cement.min())
        self.assertFalse(note['model_retrained'])
        self.assertEqual(before,self.snapshot())
        self.assertTrue((pd.read_csv(self.out/'inverse/screened_candidates.csv').lower_90_mpa>=30).all())

    def test_pareto_duplicates_and_empty(self):
        np.testing.assert_array_equal(w.pareto_mask([[1,3],[2,2],[3,3],[1,3]]),[True,True,False,True])
        self.assertEqual(len(w.pareto_mask(np.empty((0,2)))),0)

    def external_fixture(self):
        df = self.raw.iloc[:5].copy(); df['water'] += .001
        df['actual_mpa'] = 50; df['source_id'] = 'NEW_STUDY'; df['age_days']=28
        self.args.external_csv = str(self.root / 'external.csv'); df.to_csv(self.args.external_csv,index=False)
        self.args.external_manifest = str(self.root / 'external.json')
        manifest = dict(dataset_name='Synthetic test only', citation_or_doi='test fixture',
             quantity_unit='kg/m3', strength_unit='MPa', strength_basis='TEST_BASIS', curing_age_days=28,
             training_strength_basis='TEST_BASIS', training_basis_reference='fixture', provenance_note='fixture',
             used_for_training_or_tuning=False)
        w.write_json(self.args.external_manifest,manifest)
        return df,manifest

    def test_external_validation_and_provenance_status(self):
        df,manifest = self.external_fixture(); before=self.snapshot()
        w.external(self.args,self.run,PROJECT)
        note=w.read(self.out/'external/note.json')
        self.assertFalse(note['source_independence_metadata_checked'])
        self.assertEqual(before,self.snapshot())
        self.assertEqual(note['selected_model'],'SCM_EXAONE')
        self.assertAlmostEqual(pd.read_csv(self.out/'external/metrics.csv').iloc[0].record_coverage,1.)

    def test_external_rejects_overlap_age_units_and_source_reuse(self):
        df,manifest=self.external_fixture()
        df.loc[0,w.bm.RAW] = self.raw.iloc[0].to_numpy()
        df.to_csv(self.args.external_csv,index=False)
        with self.assertRaisesRegex(ValueError,'overlap'): w.external_inputs(self.args,self.run)
        df,manifest=self.external_fixture(); manifest['curing_age_days']=7
        w.write_json(self.args.external_manifest,manifest)
        with self.assertRaisesRegex(ValueError,'28-day'): w.external_inputs(self.args,self.run)
        df,manifest=self.external_fixture(); manifest['quantity_unit']='kg'
        w.write_json(self.args.external_manifest,manifest)
        with self.assertRaisesRegex(ValueError,'kg/m3'): w.external_inputs(self.args,self.run)
        df,manifest=self.external_fixture()
        path=self.root/'sources.csv'; self.args.training_source_metadata=str(path)
        pd.DataFrame({'excel_row':np.arange(60)+3,'source_id':'NEW_STUDY'}).to_csv(path,index=False)
        with self.assertRaisesRegex(ValueError,'source IDs overlap'): w.external_inputs(self.args,self.run)

    def test_foundation_scaling_is_fit_only_and_pickle_discards_runtime(self):
        x=self.run.x[:20]; y=self.run.y[:20]
        fake_torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:False))
        with patch.dict(sys.modules,{'torch':fake_torch}), patch('scm_addon.models.checkpoint'):
            for prior in ['none','linear','spline']:
                model=AblationFoundation(prior_kind=prior).fit(x,y)
                np.testing.assert_allclose(model.scaler_.mean_,x.mean(axis=0,dtype=float))
                model._runtime_='temporary'
                self.assertNotIn('_runtime_',model.__getstate__())
                path=self.root/f'{prior}.joblib'; joblib.dump(model,path)
                self.assertIsNone(joblib.load(path)._runtime_)


if __name__ == '__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(AddonTests)
    with contextlib.redirect_stdout(io.StringIO()):
        result=unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
