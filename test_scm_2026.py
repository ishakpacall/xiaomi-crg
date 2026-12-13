"""Fit-only preprocessing, group isolation, integrity and serialization checks."""
import argparse
from pathlib import Path
import tempfile
import unittest
import joblib
import numpy as np
import torch
from sklearn.base import clone
from scm_2026_priors import EffectiveBinderPrior, MonotoneSplinePrior, make_prior
from scm_2026_models import AdvancedFusion, AdvancedNeural, TabSwiftResidual, swift_checkpoint, swift_model
from scm_2026_foundations import FoundationResidual
from scm_checkpoints import validate_file, checkpoint


def synthetic(n=36):
    rng = np.random.default_rng(27)
    x = rng.uniform(.5, 2., (n, 8))
    x[:, 0] *= 200
    x[:, 1] *= 100
    x[:, 2:4] *= 400
    x[:, 4:7] *= 30
    b = x[:, 0] + x[:, 4:7].sum(1)
    y = np.exp(5.0 - 2.2*x[:, 1]/b + .5*x[:, 5]/b)
    return x, y, np.arange(n)


class TestPriors(unittest.TestCase):
    def test_monotone_water_and_positive_prior(self):
        x, y, _ = synthetic()
        for kind in ['linear', 'effective', 'spline']:
            model = make_prior(kind).fit(x, y)
            scan = np.repeat(x[:1], 100, axis=0)
            scan[:, 1] = np.linspace(30, 300, 100)
            p = model.predict(scan)
            self.assertTrue((p > 0).all())
            self.assertTrue((np.diff(p) <= 1e-7).all(), kind)

    def test_spline_knots_fit_only_and_raw_columns(self):
        x, y, _ = synthetic()
        model = MonotoneSplinePrior().fit(x, y)
        before = model.knots_.copy()
        shifted = x.copy(); shifted[:, 1] *= 20
        model.predict(shifted)
        np.testing.assert_array_equal(before, model.knots_)
        np.testing.assert_allclose(model.predict(x), model.predict(np.c_[x, np.ones((len(x), 9))]))

    def test_invalid_target_and_composition(self):
        x, y, _ = synthetic()
        for cls in [EffectiveBinderPrior, MonotoneSplinePrior]:
            with self.assertRaises(ValueError):
                cls().fit(x, np.zeros_like(y))
            bad = x.copy(); bad[0, 1] = 0
            with self.assertRaises(ValueError):
                cls().fit(bad, y)

    def test_clone_and_serialization(self):
        x, y, _ = synthetic()
        models = [EffectiveBinderPrior(), MonotoneSplinePrior(), AdvancedFusion(),
                  AdvancedNeural(), TabSwiftResidual(), FoundationResidual()]
        for model in models:
            self.assertEqual(clone(model).get_params(), model.get_params())
        with tempfile.TemporaryDirectory() as directory:
            model = MonotoneSplinePrior().fit(x, y)
            path = Path(directory) / 'model.joblib'
            joblib.dump(model, path)
            np.testing.assert_array_equal(model.predict(x), joblib.load(path).predict(x))


class TestTraining(unittest.TestCase):
    def test_fusion_oof_groups_and_simplex(self):
        x, y, groups = synthetic()
        for prior in ['effective', 'spline']:
            model = AdvancedFusion({'n_estimators': 3, 'max_depth': 2},
                                   {'iterations': 3, 'depth': 2}, jobs=1, folds=2,
                                   prior_kind=prior).fit(x, y, groups)
            self.assertAlmostEqual(float(model.weights_.sum()), 1.)
            self.assertTrue((model.weights_ >= 0).all())
            for split in model.fit_audit_:
                self.assertFalse(set(split['fit_groups']) & set(split['validation_groups']))
            self.assertTrue(np.isfinite(model.predict(x)).all())

    def test_neural_group_stopping_and_refit(self):
        x, y, groups = synthetic()
        for arch in ['mlp', 'ple']:
            model = AdvancedNeural({'width': 32, 'dropout': 0}, max_epochs=2,
                                   patience=2, jobs=1, architecture=arch).fit(x, y, groups)
            audit = model.early_stop_audit_
            self.assertFalse(set(audit['fit_groups']) & set(audit['validation_groups']))
            self.assertIn(model.chosen_epochs_, [1, 2])
            self.assertTrue(np.isfinite(model.predict(x)).all())


class TestSwift(unittest.TestCase):
    def test_changed_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bad.ckpt'; path.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                swift_checkpoint(path)

    def test_fit_only_context_query_batch_and_serialization(self):
        swift_checkpoint('model_cache/swift.ckpt')
        x, y, _ = synthetic(24)
        model = TabSwiftResidual({'views': 1, 'query_batch': 4}, jobs=2).fit(x[:18], y[:18])
        self.assertFalse(any(p.requires_grad for p in swift_model(model.checkpoint, 'cpu').parameters()))
        self.assertEqual(len(model.context_y_), 18)
        np.testing.assert_allclose(model.scaler_.mean_, x[:18].mean(0))
        context, labels = model.context_x_.copy(), model.context_y_.copy()
        pred = model.predict(x[18:])
        model.config = {'views': 1, 'query_batch': 1}
        np.testing.assert_allclose(pred, model.predict(x[18:]), atol=1e-4, rtol=1e-5)
        np.testing.assert_array_equal(context, model.context_x_)
        np.testing.assert_array_equal(labels, model.context_y_)
        self.assertTrue(np.isfinite(pred).all())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'swift.joblib'; joblib.dump(model, path)
            np.testing.assert_allclose(pred, joblib.load(path).predict(x[18:]), atol=1e-4, rtol=1e-5)


class TestCandidateInput(unittest.TestCase):
    def test_empty_and_invalid_recipe_fail_before_loading_models(self):
        from types import SimpleNamespace
        import pandas as pd
        import scm_2026_nomamba as runner
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'recipes.csv'
            args = SimpleNamespace(candidates=str(path), features='augmented', out=directory)
            pd.DataFrame(columns=runner.bm.RAW).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'only headers'):
                runner.predict_candidates(args)
            x, _, _ = synthetic(1)
            for value in [-1., 0., np.nan]:
                x[0, 1] = value
                pd.DataFrame(x, columns=runner.bm.RAW).to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    runner.predict_candidates(args)


class TestFoundations(unittest.TestCase):
    def test_sha_invalid_and_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'bad.bin'
            with self.assertRaises(FileNotFoundError): validate_file(path, '0'*64)
            path.write_bytes(b'wrong')
            with self.assertRaises(ValueError): validate_file(path, '0'*64)

    def test_fit_only_transforms_context_and_lightweight_save(self):
        # No query labels passed to adapters; prediction leaves fitted context unchanged.
        x, y, _ = synthetic(24)
        for backend in ['tabicl', 'exaone', 'xiaomi', 'mitra']:
            model=FoundationResidual(backend, {'views':1}, jobs=2).fit(x[:18], y[:18])
            np.testing.assert_allclose(model.scaler_.mean_, x[:18].mean(0))
            self.assertEqual(model.context_y_.shape,(18,))
            xx, yy=model.context_x_.copy(), model.context_y_.copy()
            pred=model.predict(x[18:20])
            np.testing.assert_array_equal(xx,model.context_x_)
            np.testing.assert_array_equal(yy,model.context_y_)
            self.assertTrue(np.isfinite(pred).all())
            self.assertNotIn('_runtime_',model.__getstate__())
            with tempfile.TemporaryDirectory() as directory:
                path=Path(directory)/'model.joblib';joblib.dump(model,path)
                self.assertLess(path.stat().st_size,100000)
                model._runtime_=None
                restored=joblib.load(path)
                np.testing.assert_allclose(pred,restored.predict(x[18:20]),atol=.001,rtol=1e-5)
                restored._runtime_=None

    def test_ple_fit_bins_and_reload(self):
        x,y,g=synthetic()
        x=np.c_[x,np.ones(len(x))]
        model=AdvancedNeural({'bin_trees':4,'width':32,'n_breakpoints':16},
                             max_epochs=2,patience=2,jobs=2,architecture='ple').fit(x,y,g)
        self.assertNotIn(8,model.scaler_.ple_active_)
        before=[b.copy() for b in model.scaler_.ple_bins_]
        pred=model.predict(x[:3])
        shifted=x[:3].copy();shifted[:,0]*=2
        model.predict(shifted)
        for a,b in zip(before,model.scaler_.ple_bins_): np.testing.assert_array_equal(a,b)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'ple.joblib';joblib.dump(model,path)
            np.testing.assert_allclose(pred,joblib.load(path).predict(x[:3]),atol=1e-6)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
