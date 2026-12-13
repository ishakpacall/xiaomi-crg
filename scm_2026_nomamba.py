"""SCM reference configurations (tabular foundation models with empirical strength priors). See README.md."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import time
import zipfile

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, ParameterSampler
from threadpoolctl import threadpool_limits

import benchmark as bm
from resume_windows import atomic_write, output_lock, write_json
from scm_prx_models import (SCMPrior, ApplicabilityDomain, group_conformal_quantile)
from scm_v2_models import SCMVariant, SCMNeural, SCMFusion
from scm_2026_priors import make_prior
from scm_2026_models import AdvancedFusion, AdvancedNeural, TabSwiftResidual, swift_checkpoint, SWIFT_SHA256
from scm_2026_foundations import FoundationResidual
from scm_checkpoints import MANIFEST, checkpoint

FOUNDATION_NAMES = {'SCM_TabICLv2': 'tabicl', 'SCM_EXAONE': 'exaone',
                    'SCM_XiaomiTabLDM': 'xiaomi', 'SCM_MitraV2': 'mitra'}
MAIN_NAMES = ['SCM_FusionPRX', 'SCM_SplineFusion', 'SCM_SplineMLP', 'SCM_GuidedPLE',
              'SCM_TabSwift', *FOUNDATION_NAMES]
PRIOR_NAMES = ['Prior_Linear', 'Prior_Effective', 'Prior_Spline']
NAMES = MAIN_NAMES + PRIOR_NAMES
UQ_NAMES = MAIN_NAMES.copy()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_model(path, model):
    atomic_write(path, lambda stream: joblib.dump(model, stream, compress=3))


def save_csv(path, frame):
    payload = frame.to_csv(index=False).encode('utf-8')
    atomic_write(path, lambda stream: stream.write(payload))


def configs(args):
    values = list(ParameterSampler(bm.ml_space('XGBoost'), n_iter=args.ml_trials,
                                  random_state=args.split_seed))
    if args.smoke:
        for cfg in values:
            cfg['n_estimators'] = 8
    return values


def estimator(name, choice, seed, args):
    cfg = choice['config']
    if name in PRIOR_NAMES:
        return make_prior(name.split('_')[1].lower(), .01)
    if name == 'SCM_FusionPRX':
        return SCMFusion(cfg, choice['cat_config'], seed, args.jobs, args.inner_folds)
    if name == 'SCM_SplineFusion':
        return AdvancedFusion(cfg, choice['cat_config'], seed, args.jobs, args.inner_folds,
                              'spline', .01)
    if name in ['SCM_SplineMLP', 'SCM_GuidedPLE']:
        return AdvancedNeural(cfg, seed, args.device, args.nn_epochs, args.nn_patience,
                              args.jobs, 'ple' if name == 'SCM_GuidedPLE' else 'mlp', .01)
    if name == 'SCM_TabSwift':
        return TabSwiftResidual(cfg, seed, args.device, args.jobs, args.swift_checkpoint, .01)
    if name in FOUNDATION_NAMES:
        return FoundationResidual(FOUNDATION_NAMES[name], cfg, seed, args.device,
                                  args.jobs, args.checkpoint_root, .01)
    raise ValueError('Unknown model: ' + name)


def fit_model(model, x, y, groups):
    if isinstance(model, (SCMNeural, SCMFusion)):
        return model.fit(x, y, groups=groups)
    return model.fit(x, y)


def prepare(args):
    df, x, y, groups, features, grouping = bm.load_data(args)
    benchmark_protocol = bm.protocol(args, features, grouping)
    baseline_root = Path(args.baseline_out)
    args.baseline_verified = (baseline_root / 'protocol.json').exists()
    if args.baseline_verified:
        previous = read_json(baseline_root / 'protocol.json')
        # DL budgets do not affect the XGBoost comparison.
        keys = ['data_sha256', 'metadata_sha256', 'code_sha256', 'group_column',
                'grouping', 'features', 'folds', 'inner_folds', 'split_seed',
                'seeds', 'ml_trials', 'test_fraction', 'smoke']
        differences = [key for key in keys if previous.get(key) != benchmark_protocol.get(key)]
        if differences:
            raise ValueError('Baseline protocol differs: ' + ', '.join(differences) +
                             '. Match its arguments or set --baseline-out to the matching run.')
    source_root = Path(__file__).parent
    source_files = (sorted(source_root.glob('*.py')) + sorted((source_root / 'scm_swift_vendor').glob('*.py'))
                    + sorted((source_root / 'vendor').rglob('*.py')) + [source_root / 'CHECKPOINTS.json'])
    source = b''.join(str(p.relative_to(source_root)).encode() + p.read_bytes() for p in source_files)
    protocol = {
        'version': 'SCM-2026-NoMamba-v4.0', 'benchmark_protocol': benchmark_protocol,
        'addon_sha256': hashlib.sha256(source).hexdigest(),
        'prior': {'alpha': 0.01, 'log_target': True, 'water_binder_coefficient_nonnegative': True},
        'joint_trials_per_tree_model': args.ml_trials,
        'variants': NAMES, 'uq_variants': UQ_NAMES, 'correction_weight': 1.0,
        'swift_sha256': SWIFT_SHA256,
        'swift_checkpoint': str(Path(args.swift_checkpoint).resolve()),
        'architectures': {'guidance': 'Official GBDT-guided PLE, locally trained residual head',
                          'foundations': 'Frozen released cores with fit-only residual context; no gradient fine-tuning',
                          'mitra': 'Zero-shot core adapter, not official fine-tuning benchmark reproduction'},
        'foundation_checkpoints': MANIFEST,
        'checkpoint_root': str(Path(args.checkpoint_root).resolve()),
        'prior_ablation': 'Linear, effective binder, monotone WB spline; all alpha=0.01',
        'budget_note': '8 joint candidates per pipeline, 1 per fixed prior; not equal compute/parameter count',
        'neural': {'epochs': args.nn_epochs, 'patience': args.nn_patience, 'device': args.device},
        'fusion': 'Group-OOF convex XGBoost/CatBoost weights; fixed regularization 0.01',
        'calibration_fraction': args.calibration_fraction, 'calibration_seed': 314159,
        'uq_family_selection': 'Lowest proper-training OOF RMSE; calibration/test scores unused',
        'alphas': [0.1, 0.05], 'domain_quantile': 0.95,
        'bootstrap_groups': args.bootstrap, 'bootstrap_seed': 98765,
        'test_status': 'Exploratory: prior pilot and baseline test scores already observed.',
        'novelty_status': 'Candidate method, not an established novel or superior algorithm.',
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'protocol.json').exists():
        if read_json(out / 'protocol.json') != protocol:
            raise ValueError('SCM-PRX protocol/code/data changed. Use a new --out directory.')
    else:
        write_json(out / 'protocol.json', protocol)
    dev, test = next(GroupShuffleSplit(n_splits=1, test_size=args.test_fraction,
                                      random_state=args.split_seed).split(x, y, groups))
    folds = list(GroupKFold(n_splits=args.folds).split(x[dev], y[dev], groups[dev]))
    assert set(groups[dev]).isdisjoint(groups[test])
    membership = pd.DataFrame({'row_index': np.arange(len(y)), 'excel_row': np.arange(len(y)) + 3,
                               'group': groups, 'partition': 'test', 'validation_fold': -1})
    membership.loc[dev, 'partition'] = 'development'
    for k, (_, v) in enumerate(folds):
        membership.loc[dev[v], 'validation_fold'] = k
    old_split = baseline_root / 'split_membership.csv'
    if old_split.exists():
        old = pd.read_csv(old_split).sort_values('excel_row')
        for column in ['excel_row', 'group', 'partition', 'validation_fold']:
            if not np.array_equal(old[column].to_numpy(), membership[column].to_numpy()):
                raise ValueError('Baseline split mismatch in ' + column)
    save_csv(out / 'split_membership.csv', membership)
    if not (out / 'environment.json').exists():
        versions = {}
        for package in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'xgboost', 'xgboost-cpu', 'catboost', 'torch', 'joblib']:
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = 'not installed'
        write_json(out / 'environment.json', {'python': platform.python_version(),
                                             'platform': platform.platform(), 'versions': versions})
    print(f'SCM-2026 | development={len(dev)} test={len(test)} groups={len(np.unique(groups))}', flush=True)
    return x, y, groups, dev, test, folds


def trial_choices(name, args):
    if name in PRIOR_NAMES:
        yield {'config': {}, 'correction_weight': None}
        return
    trees = configs(args)
    cats = list(ParameterSampler(bm.ml_space('CatBoost'), n_iter=args.ml_trials,
                                 random_state=args.split_seed))
    if args.smoke:
        for cfg in cats:
            cfg['iterations'] = 8
    mlp = [dict(width=w, dropout=d, residual_penalty=r, learning_rate=.001, weight_decay=.0001)
           for w in [32, 64] for d in [0., .1] for r in [.001, .01]]
    ple = [dict(width=w, d_embedding=d, n_breakpoints=n, breakpoint_dropout=.1,
                dropout=.1, residual_penalty=.001, learning_rate=.001,
                weight_decay=.0001, bin_trees=8 if args.smoke else 32)
           for w in [64, 128] for d in [8, 16] for n in [32, 128]]
    swift = [dict(views=v, robust=r, query_batch=64) for v in [1, 2, 4, 8] for r in [False, True]]
    for trial in range(args.ml_trials):
        cfg = (mlp[trial] if name == 'SCM_SplineMLP' else
               ple[trial] if name == 'SCM_GuidedPLE' else
               swift[trial] if name == 'SCM_TabSwift' or name in FOUNDATION_NAMES else trees[trial])
        choice = {'config': cfg, 'correction_weight': 1.0}
        if name in ['SCM_FusionPRX', 'SCM_SplineFusion']:
            choice['cat_config'] = cats[trial]
        yield choice


def tune(name, x, y, groups, path, args, allow_baseline=None):
    path = Path(path)
    if (path / 'selection.json').exists():
        return read_json(path / 'selection.json')
    if allow_baseline is not None and name == 'XGBoost' and Path(allow_baseline).exists():
        choice = read_json(allow_baseline)
        choice['correction_weight'] = None
        choice['source'] = 'Verified baseline inner-CV selection'
        write_json(path / 'selection.json', choice)
        return choice
    splits = list(GroupKFold(n_splits=args.inner_folds).split(x, y, groups))
    records = []
    choices = list(trial_choices(name, args))
    for trial, choice in enumerate(choices):
        parts = []
        for inner, (fit, val) in enumerate(splits):
            assert set(groups[fit]).isdisjoint(groups[val])
            cache = path / f'trial_{trial:02d}_inner_{inner:02d}.json'
            if cache.exists():
                result = read_json(cache)
            else:
                model = fit_model(estimator(name, choice, args.split_seed + inner, args),
                                  x[fit], y[fit], groups[fit])
                result = bm.scores(y[val], model.predict(x[val]))
                write_json(cache, result)
            parts.append(result)
        mse = float(np.average([part['mse'] for part in parts], weights=[part['n'] for part in parts]))
        records.append({**choice, 'trial': trial, 'inner_mse': mse})
        print(f'  tune {name}: {trial + 1}/{len(choices)} inner RMSE={math.sqrt(mse):.3f}', flush=True)
    best = min(records, key=lambda row: (row['inner_mse'], row['trial']))
    write_json(path / 'search.json', records)
    write_json(path / 'selection.json', best)
    return best


def fit_cached(name, choice, x, y, path, args, seed, reference=None, groups=None):
    path = Path(path)
    if path.exists():
        return joblib.load(path)
    if reference is not None and Path(reference).exists():
        model = joblib.load(reference)
    else:
        model = fit_model(estimator(name, choice, seed, args), x, y, groups)
    save_model(path, model)
    audit = {'model': name, 'fit_rows': len(y), 'seed': seed}
    if isinstance(model, SCMFusion):
        audit['fusion_weights'] = model.weights_.tolist()
        audit['internal_group_overlap'] = max(len(set(r['fit_groups']) & set(r['validation_groups'])) for r in model.fit_audit_)
    if isinstance(model, SCMNeural):
        audit['chosen_epochs'] = model.chosen_epochs_
        audit['parameter_count'] = int(sum(array.size for array in model.state_.values()))
        audit['architecture'] = getattr(model, 'architecture', 'mlp')
        r = model.early_stop_audit_
        audit['internal_group_overlap'] = len(set(r['fit_groups']) & set(r['validation_groups']))
    write_json(path.with_suffix('.fit.json'), audit)
    return model


def prediction_frame(ids, y, groups, pred, **extra):
    if not np.isfinite(pred).all():
        raise FloatingPointError('Non-finite strength predictions.')
    return pd.DataFrame({'row_index': ids, 'excel_row': ids + 3, 'group': groups[ids],
                         'actual_mpa': y[ids], 'predicted_mpa': pred, **extra})


def train(args, x, y, groups, dev, folds):
    out = Path(args.out)
    for name in NAMES:
        print('\nMODEL ' + name, flush=True)
        root = out / 'models' / name
        if (root / 'complete.json').exists():
            print('  complete; skipped', flush=True)
            continue
        for k, (it, iv) in enumerate(folds):
            fit, val = dev[it], dev[iv]
            path = root / f'fold_{k:02d}'
            reference_root = Path(args.baseline_out) / 'models' / 'XGBoost' / f'fold_{k:02d}'
            reference_selection = reference_root / 'tuning' / 'selection.json' if name == 'XGBoost' and args.baseline_verified else None
            choice = tune(name, x[fit], y[fit], groups[fit], path / 'tuning', args, reference_selection)
            for seed in args.seeds:
                csv = path / f'validation_seed_{seed}.csv'
                if csv.exists() and csv.with_suffix('.json').exists():
                    continue
                start = time.monotonic()
                reference = reference_root / 'fitted' / f'seed_{seed}.joblib' if name == 'XGBoost' and args.baseline_verified else None
                model = fit_cached(name, choice, x[fit], y[fit], path / 'fitted' / f'seed_{seed}.joblib', args, seed, reference, groups=groups[fit])
                pred = model.predict(x[val])
                save_csv(csv, prediction_frame(val, y, groups, pred))
                result = {'model': name, 'fold': k, 'seed': seed, **bm.scores(y[val], pred),
                          'runtime_seconds': time.monotonic() - start}
                write_json(csv.with_suffix('.json'), result)
                print(f'  fold={k} seed={seed} R2={result["r2"]:.4f} RMSE={result["rmse"]:.3f}', flush=True)
        final = root / 'final'
        reference_root = Path(args.baseline_out) / 'models' / 'XGBoost' / 'final'
        reference_selection = reference_root / 'tuning' / 'selection.json' if name == 'XGBoost' and args.baseline_verified else None
        choice = tune(name, x[dev], y[dev], groups[dev], final / 'tuning', args, reference_selection)
        for seed in args.seeds:
            reference = reference_root / 'fitted' / f'seed_{seed}.joblib' if name == 'XGBoost' and args.baseline_verified else None
            fit_cached(name, choice, x[dev], y[dev], final / 'fitted' / f'seed_{seed}.joblib', args, seed, reference, groups=groups[dev])
        write_json(root / 'complete.json', {'model': name, 'final_choice': choice, 'seeds': args.seeds})
    summarize_cv(args, dev)


def aligned_predictions(args, name, ids, kind):
    chunks = []
    for seed in args.seeds:
        root = Path(args.out) / 'models' / name
        if kind == 'validation':
            frame = pd.concat([pd.read_csv(root / f'fold_{k:02d}' / f'validation_seed_{seed}.csv')
                               for k in range(args.folds)])
        else:
            frame = pd.read_csv(root / f'test_seed_{seed}.csv')
        if frame.row_index.duplicated().any() or set(frame.row_index) != set(ids):
            raise ValueError('Incomplete or duplicated prediction coverage: ' + name)
        chunks.append(frame.set_index('row_index').loc[ids])
    return chunks


def paired_bootstrap_reference(args, ids, kind, reference):
    baseline = aligned_predictions(args, reference, ids, kind)
    g = baseline[0]['group'].to_numpy()
    _, inverse = np.unique(g, return_inverse=True)
    n_groups = int(inverse.max()) + 1
    truth = baseline[0].actual_mpa.to_numpy()
    base_errors = np.array([(frame.predicted_mpa.to_numpy() - truth) ** 2 for frame in baseline])
    rows = []
    for name in [n for n in NAMES if n != reference]:
        frames = aligned_predictions(args, name, ids, kind)
        for frame in frames:
            if not np.array_equal(frame['group'].to_numpy(), g) or not np.allclose(frame.actual_mpa, truth):
                raise ValueError('Paired bootstrap truth/group mismatch.')
        errors = np.array([(frame.predicted_mpa.to_numpy() - truth) ** 2 for frame in frames])
        observed = float(np.sqrt(errors.mean(axis=1)).mean() - np.sqrt(base_errors.mean(axis=1)).mean())
        rng = np.random.default_rng(98765)
        differences = []
        for _ in range(args.bootstrap):
            counts = np.bincount(rng.integers(n_groups, size=n_groups), minlength=n_groups)
            weights = counts[inverse]
            other = np.sqrt((errors * weights).sum(axis=1) / weights.sum()).mean()
            base = np.sqrt((base_errors * weights).sum(axis=1) / weights.sum()).mean()
            differences.append(float(other - base))
        low, high = np.quantile(differences, [0.025, 0.975])
        rows.append({'model': name, 'reference': reference, 'delta_rmse_mpa': observed,
                     'ci95_low': low, 'ci95_high': high, 'groups': n_groups,
                     'bootstrap_replicates': args.bootstrap,
                     'interpretation': 'Negative favors candidate; exploratory percentile cluster bootstrap.'})
    return rows


def paired_bootstrap(args, ids, kind):
    rows = []
    for reference in ['SCM_FusionPRX', 'SCM_SplineMLP']:
        rows.extend(paired_bootstrap_reference(args, ids, kind, reference))
    save_csv(Path(args.out) / f'{kind}_paired_bootstrap.csv', pd.DataFrame(rows))


def summarize_cv(args, dev):
    out = Path(args.out)
    seed_rows, fold_rows, ranking = [], [], []
    for name in NAMES:
        frames = aligned_predictions(args, name, dev, 'validation')
        rows = []
        for seed, frame in zip(args.seeds, frames):
            row = {'model': name, 'seed': seed, **bm.scores(frame.actual_mpa, frame.predicted_mpa)}
            seed_rows.append(row)
            rows.append(row)
            for k in range(args.folds):
                fold_rows.append(read_json(out / 'models' / name / f'fold_{k:02d}' / f'validation_seed_{seed}.json'))
        aggregate = {'model': name}
        for metric in ['r2', 'mse', 'rmse', 'mae', 'a20']:
            values = [row[metric] for row in rows]
            aggregate['cv_' + metric + '_mean'] = float(np.mean(values))
            aggregate['cv_' + metric + '_sd'] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        ranking.append(aggregate)
    ranking = pd.DataFrame(ranking).sort_values(['cv_rmse_mean', 'cv_mae_mean', 'model']).reset_index(drop=True)
    ranking.insert(0, 'rank', np.arange(1, len(ranking) + 1))
    save_csv(out / 'validation_ranking.csv', ranking)
    save_csv(out / 'validation_seed_metrics.csv', pd.DataFrame(seed_rows))
    save_csv(out / 'validation_fold_metrics.csv', pd.DataFrame(fold_rows))
    write_json(out / 'recommended_model.json', {'winner': ranking[ranking.model.isin(MAIN_NAMES)].iloc[0].to_dict(),
                                               'selection': ('Functional smoke check only; not research model selection.' if args.smoke else 'Development OOF RMSE averaged across seeds; test unused.'),
                                               'candidates': NAMES, 'best_scm': ranking[ranking.model.isin(MAIN_NAMES)].iloc[0].to_dict(), 'prior_ablations': PRIOR_NAMES, 'exploratory_selection': True, 'smoke': args.smoke})
    paired_bootstrap(args, dev, 'validation')
    print(ranking[['rank', 'model', 'cv_r2_mean', 'cv_rmse_mean']].to_string(index=False), flush=True)


def test(args, x, y, groups, test_ids):
    out = Path(args.out)
    selection = read_json(out / 'recommended_model.json')
    rows, summary, ensembles = [], [], []
    for name in NAMES:
        root = out / 'models' / name
        if not (root / 'complete.json').exists():
            raise RuntimeError('Train all twelve candidates first.')
        predictions = []
        for seed in args.seeds:
            model = joblib.load(root / 'final' / 'fitted' / f'seed_{seed}.joblib')
            pred = model.predict(x[test_ids])
            predictions.append(pred)
            save_csv(root / f'test_seed_{seed}.csv', prediction_frame(test_ids, y, groups, pred))
            rows.append({'model': name, 'seed': seed, **bm.scores(y[test_ids], pred)})
        model_rows = [row for row in rows if row['model'] == name]
        aggregate = {'model': name}
        for metric in ['r2', 'mse', 'rmse', 'mae', 'a20']:
            values = [row[metric] for row in model_rows]
            aggregate[metric + '_mean'] = float(np.mean(values))
            aggregate[metric + '_sd'] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        summary.append(aggregate)
        pred = np.mean(predictions, axis=0)
        ensembles.append({'model': name, 'kind': 'mean_of_seed_models', **bm.scores(y[test_ids], pred)})
        save_csv(root / 'test_seed_ensemble.csv', prediction_frame(test_ids, y, groups, pred))
    save_csv(out / 'test_seed_metrics.csv', pd.DataFrame(rows))
    save_csv(out / 'test_summary.csv', pd.DataFrame(summary))
    save_csv(out / 'test_seed_ensemble_metrics.csv', pd.DataFrame(ensembles))
    write_json(out / 'test_evaluation_note.json', {'selection_before_test': selection,
                                                 'test_used_for_selection': False,
                                                 'exploratory': True})
    paired_bootstrap(args, test_ids, 'test')
    plot_results(args)
    print(pd.DataFrame(summary)[['model', 'r2_mean', 'mse_mean', 'rmse_mean', 'mae_mean']].to_string(index=False))


def plot_results(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = Path(args.out)
    figure, axes = plt.subplots(3, 3, figsize=(13, 12))
    axes = axes.ravel()
    for axis, name in zip(axes, UQ_NAMES):
        frame = pd.read_csv(out / 'models' / name / 'test_seed_ensemble.csv')
        axis.scatter(frame.actual_mpa, frame.predicted_mpa, s=14, alpha=0.7, color='#246a8a')
        low = min(frame.actual_mpa.min(), frame.predicted_mpa.min())
        high = max(frame.actual_mpa.max(), frame.predicted_mpa.max())
        axis.plot([low, high], [low, high], color='black', linestyle='--', linewidth=1)
        axis.set(xlabel='Measured strength (MPa)', ylabel='Predicted strength (MPa)',
                 title=name + ' | mean of seed models')
    figure.tight_layout()
    figure.savefig(out / 'test_parity_seed_ensemble.png', dpi=300)
    figure.savefig(out / 'test_parity_seed_ensemble.pdf')
    plt.close(figure)
    ranking = pd.read_csv(out / 'validation_ranking.csv')
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.barh(ranking.model, ranking.cv_rmse_mean, xerr=ranking.cv_rmse_sd,
              color='#246a8a', capsize=3)
    axis.invert_yaxis()
    axis.set(xlabel='Development OOF RMSE (MPa); bars: seed standard deviation')
    figure.tight_layout()
    figure.savefig(out / 'validation_rmse.png', dpi=300)
    figure.savefig(out / 'validation_rmse.pdf')
    plt.close(figure)


def uncertainty_train(args, x, y, groups, dev):
    root = Path(args.out) / 'uncertainty'
    proper_local, cal_local = next(GroupShuffleSplit(n_splits=1, test_size=args.calibration_fraction,
                                                    random_state=314159).split(x[dev], y[dev], groups[dev]))
    proper, cal = dev[proper_local], dev[cal_local]
    assert set(groups[proper]).isdisjoint(groups[cal])
    group_conformal_quantile(np.zeros(len(cal)), groups[cal], 0.05)
    membership = pd.DataFrame({'excel_row': np.r_[proper, cal] + 3,
                               'group': np.r_[groups[proper], groups[cal]],
                               'partition': ['proper_training'] * len(proper) + ['calibration'] * len(cal)})
    save_csv(root / 'calibration_membership.csv', membership)
    if (root / 'complete.json').exists():
        print('Uncertainty training already complete; skipped.', flush=True)
        return
    domain = ApplicabilityDomain().fit(x[proper], groups[proper])
    save_model(root / 'applicability.joblib', domain)
    proper_ranking = []
    for name in UQ_NAMES:
        path = root / name
        # Retune on proper training ONLY. Never reuse all-development selections here.
        choice = tune(name, x[proper], y[proper], groups[proper], path / 'tuning', args)
        models = [fit_cached(name, choice, x[proper], y[proper], path / 'fitted' / f'seed_{seed}.joblib', args, seed, groups=groups[proper])
                  for seed in args.seeds]
        inner_splits = list(GroupKFold(n_splits=args.inner_folds).split(x[proper], y[proper], groups[proper]))
        oof = np.full(len(proper), np.nan)
        for k, (fit, val) in enumerate(inner_splits):
            predictions = []
            for seed in args.seeds:
                model = fit_cached(name, choice, x[proper[fit]], y[proper[fit]],
                                   path / 'scale_oof_models' / f'fold_{k:02d}_seed_{seed}.joblib', args, seed, groups=groups[proper[fit]])
                predictions.append(model.predict(x[proper[val]]))
            oof[val] = np.mean(predictions, axis=0)
        assert np.isfinite(oof).all()
        proper_ranking.append({'model': name, **bm.scores(y[proper], oof)})
        # Error scale is a trained score function. Its tuning uses no calibration labels.
        scale = RandomForestRegressor(n_estimators=8 if args.smoke else 200, max_depth=3,
                                      min_samples_leaf=20, random_state=12345, n_jobs=args.jobs)
        scale.fit(x[proper], np.abs(y[proper] - oof))
        scale_values = np.maximum(scale.predict(x[cal]), 1.0)
        predicted = np.mean([model.predict(x[cal]) for model in models], axis=0)
        normalized = np.abs(y[cal] - predicted) / scale_values
        quantiles = {}
        for alpha in [0.1, 0.05]:
            q, n_groups = group_conformal_quantile(normalized, groups[cal], alpha)
            quantiles[str(alpha)] = q
        save_model(path / 'error_scale.joblib', scale)
        save_csv(path / 'proper_training_oof.csv', prediction_frame(proper, y, groups, oof))
        save_csv(path / 'calibration_predictions.csv', prediction_frame(cal, y, groups, predicted,
                                                                       error_scale_mpa=scale_values,
                                                                       normalized_score=normalized))
        write_json(path / 'calibration.json', {'quantiles': quantiles, 'calibration_groups': n_groups,
                                               'proper_training_rows': len(proper), 'calibration_rows': len(cal),
                                               'prediction_kind': 'Mean of proper-training seed models',
                                               'score': 'Per-group maximum of absolute error / training-only error scale',
                                               'min_error_scale_mpa': 1.0})
        print(f'  calibrated {name}: proper={len(proper)} calibration={len(cal)} groups={n_groups}', flush=True)
    proper_ranking = pd.DataFrame(proper_ranking).sort_values(['rmse', 'mae', 'model']).reset_index(drop=True)
    save_csv(root / 'proper_training_family_ranking.csv', proper_ranking)
    write_json(root / 'chosen_uq_model.json', {
        'winner': proper_ranking.iloc[0].to_dict(), 'smoke': args.smoke,
        'selection': 'Prespecified lowest proper-training OOF RMSE; no calibration or test score used',
        'ranking_limit': 'Hyperparameters were chosen on proper training; this ranking is not unbiased nested-CV evidence',
        'coverage_assumption': 'Exchangeable independent groups, fixed score function after proper-only selection',
        'distinct_from_point_winner': True})
    write_json(root / 'complete.json', {'models': UQ_NAMES, 'calibration_seed': 314159,
                                       'assumptions': 'Exchangeable calibration/new groups; observational exploratory evaluation.',
                                       'limits': 'No conditional coverage guarantee after filtering, under shift, or optimizer-selected designs.'})


def uncertainty_test(args, x, y, groups, test_ids):
    root = Path(args.out) / 'uncertainty'
    if not (root / 'complete.json').exists():
        raise RuntimeError('Run uncertainty-train first.')
    domain = joblib.load(root / 'applicability.joblib')
    distance = domain.distance(x[test_ids])
    accepted = domain.accepted(x[test_ids])
    rows = []
    for name in UQ_NAMES:
        path = root / name
        calibration = read_json(path / 'calibration.json')
        models = [joblib.load(path / 'fitted' / f'seed_{seed}.joblib') for seed in args.seeds]
        pred = np.mean([model.predict(x[test_ids]) for model in models], axis=0)
        scale = np.maximum(joblib.load(path / 'error_scale.joblib').predict(x[test_ids]), 1.0)
        frame = prediction_frame(test_ids, y, groups, pred, error_scale_mpa=scale,
                                 domain_distance=distance, in_domain=accepted)
        for alpha in [0.1, 0.05]:
            level = int(round(100 * (1 - alpha)))
            width = calibration['quantiles'][str(alpha)] * scale
            lower, upper = pred - width, pred + width
            # Leave negative bounds visible rather than hiding model failures.
            covered = (y[test_ids] >= lower) & (y[test_ids] <= upper)
            frame[f'lower_{level}_mpa'] = lower
            frame[f'upper_{level}_mpa'] = upper
            frame[f'covered_{level}'] = covered
            for label, mask in [('all', np.ones(len(test_ids), dtype=bool)),
                                ('in_domain', accepted), ('out_of_domain', ~accepted)]:
                selected_groups = np.unique(groups[test_ids][mask])
                all_group_covered = [bool(covered[mask & (groups[test_ids] == group)].all()) for group in selected_groups]
                result = {'model': name, 'nominal_coverage': 1 - alpha, 'subset': label,
                          'n': int(mask.sum()), 'groups': len(selected_groups),
                          'record_coverage': float(covered[mask].mean()) if mask.any() else None,
                          'group_all_records_coverage': float(np.mean(all_group_covered)) if len(selected_groups) else None,
                          'mean_interval_width_mpa': float((2 * width[mask]).mean()) if mask.any() else None,
                          'domain_acceptance_fraction': float(accepted.mean()),
                          'rmse_mpa': math.sqrt(float(np.mean((y[test_ids][mask] - pred[mask]) ** 2))) if mask.any() else None,
                          'negative_lower_bounds': int((lower[mask] < 0).sum()),
                          'nonpositive_predictions': int((pred[mask] <= 0).sum())}
                rows.append(result)
        save_csv(path / 'test_intervals.csv', frame)
    save_csv(Path(args.out) / 'uncertainty_summary.csv', pd.DataFrame(rows))
    write_json(root / 'test_note.json', {
        'point_protocol_differs': 'Intervals use less proper-training data than the all-development point benchmark.',
        'interpretation': 'Do not compare seed-ensemble interval predictions to single-seed point metrics without labeling.',
        'coverage_limits': 'Marginal group coverage requires exchangeable groups. The chosen_uq_model uses proper-only selection. The all-development point winner has used calibration labels for selection and has no corresponding selected-family guarantee. Filtering, distribution shift and optimizer-selected recipes have no coverage guarantee.',
        'domain_status': 'Nearest-group distance is a training-only heuristic, not laboratory feasibility validation.'})
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


def predict_candidates(args):
    """Screen supplied recipes; does not assert workability or volume feasibility."""
    if not args.candidates:
        raise ValueError('predict requires --candidates CSV.')
    raw = pd.read_csv(args.candidates)
    if not set(bm.RAW).issubset(raw.columns):
        raise ValueError('Candidate CSV requires these columns: ' + ', '.join(bm.RAW))
    if raw.empty:
        raise ValueError('Candidate CSV contains only headers. Fill the template with recipes or use candidate_example.csv for a functional check.')
    numeric = raw[bm.RAW].apply(pd.to_numeric, errors='raise').astype(float)
    if not np.isfinite(numeric.to_numpy()).all() or (numeric < 0).any().any():
        raise ValueError('Candidate quantities must be finite and nonnegative.')
    if (numeric.cement <= 0).any() or (numeric.water <= 0).any():
        raise ValueError('Candidate cement and water must be positive.')
    candidate_x, _ = bm.add_features(numeric, args.features)
    root = Path(args.out) / 'uncertainty'
    if not (root / 'complete.json').exists():
        raise RuntimeError('Run uncertainty-train before screening recipes.')
    domain = joblib.load(root / 'applicability.joblib')
    result = raw.copy()
    result['domain_distance'] = domain.distance(candidate_x)
    result['in_domain'] = domain.accepted(candidate_x)
    for name in UQ_NAMES:
        path = root / name
        models = [joblib.load(path / 'fitted' / f'seed_{seed}.joblib') for seed in args.seeds]
        pred = np.mean([model.predict(candidate_x) for model in models], axis=0)
        if not np.isfinite(pred).all():
            raise FloatingPointError('Non-finite candidate predictions.')
        scale = np.maximum(joblib.load(path / 'error_scale.joblib').predict(candidate_x), 1.0)
        calibration = read_json(path / 'calibration.json')
        result[name + '_predicted_mpa'] = pred
        for alpha in [0.1, 0.05]:
            level = int(round(100 * (1 - alpha)))
            width = calibration['quantiles'][str(alpha)] * scale
            result[f'{name}_lower_{level}_mpa'] = pred - width
            result[f'{name}_upper_{level}_mpa'] = pred + width
        if args.target_strength is not None:
            result[name + '_passes_screen_90'] = (
                result.in_domain & (result[f'{name}_lower_90_mpa'] >= args.target_strength))
    output = Path(args.out) / 'candidate_predictions.csv'
    save_csv(output, result)
    write_json(Path(args.out) / 'candidate_prediction_note.json', {
        'candidate_file_sha256': hashlib.sha256(Path(args.candidates).read_bytes()).hexdigest(),
        'target_strength_mpa': args.target_strength,
        'status': 'Exploratory screening, not validated mix design or a strength guarantee.',
        'missing_validation': 'Constituent densities, volume balance, workability, and independent laboratory strength.',
        'selection_limit': 'Conformal marginal coverage does not guarantee optimizer-selected candidate strength.'})
    print('Candidate screening saved: ' + str(output.resolve()), flush=True)


def export(args):
    out = Path(args.out)
    destination = out.parent / ('SCM_2026_NoMamba_smoke_results.zip' if args.smoke else 'SCM_2026_NoMamba_results.zip')
    files = [p for p in out.rglob('*') if p.is_file() and p.suffix in ['.csv', '.json', '.png', '.pdf']]
    temporary = destination.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(files):
            archive.write(path, Path('scm_2026_results') / path.relative_to(out))
    from resume_windows import replace_with_retry
    replace_with_retry(temporary, destination)
    print(f'Results archive: {destination.resolve()} ({len(files)} files; trained weights excluded)', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['train', 'test', 'uncertainty-train', 'uncertainty-test', 'predict', 'export'])
    ap.add_argument('--data', default='data/scm_concrete.xlsx')
    ap.add_argument('--out', default='outputs/scm_2026_nomamba')
    ap.add_argument('--baseline-out', default='outputs/main')
    ap.add_argument('--features', choices=['raw', 'augmented'], default='augmented')
    ap.add_argument('--metadata', default='')
    ap.add_argument('--group-column', default='')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--inner-folds', type=int, default=3)
    ap.add_argument('--split-seed', type=int, default=42)
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 17, 71, 101, 202])
    ap.add_argument('--test-fraction', type=float, default=0.2)
    ap.add_argument('--ml-trials', type=int, default=8)
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--calibration-fraction', type=float, default=0.2)
    ap.add_argument('--bootstrap', type=int, default=2000)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--swift-checkpoint', default='model_cache/swift.ckpt')
    ap.add_argument('--checkpoint-root', default='model_cache')
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    ap.add_argument('--nn-epochs', type=int, default=400)
    ap.add_argument('--nn-patience', type=int, default=35)
    ap.add_argument('--candidates', default='')
    ap.add_argument('--target-strength', type=float, default=None)
    args = ap.parse_args()
    # Fill fields used by the original benchmark's fingerprint; never edit it.
    args.dl_trials, args.max_epochs, args.patience, args.batch_size = 4, 400, 35, 64
    if args.smoke:
        if args.out == 'outputs/scm_2026_nomamba':
            args.out = 'outputs/scm_2026_nomamba_smoke'
        if args.baseline_out == 'outputs/main':
            args.baseline_out = 'outputs/smoke'
        args.folds, args.inner_folds, args.ml_trials, args.seeds, args.bootstrap = 2, 2, 1, [42], 100
        args.jobs = min(args.jobs, 2)
        args.nn_epochs, args.nn_patience = 2, 2
        args.dl_trials, args.max_epochs, args.patience = 1, 2, 2
    if min(args.folds, args.inner_folds) < 2 or min(args.ml_trials, args.jobs, args.bootstrap) < 1:
        ap.error('Invalid fold/trial/job/bootstrap budget.')
    if args.ml_trials > 8:
        ap.error('This version supports at most eight joint configurations per model.')
    if len(set(args.seeds)) != len(args.seeds):
        ap.error('Seeds must be unique.')
    if not 0 < args.test_fraction < 0.5 or not 0 < args.calibration_fraction < 0.5:
        ap.error('Split fractions must be between zero and 0.5.')
    if args.group_column and not args.metadata:
        ap.error('--metadata is required with --group-column.')
    if args.target_strength is not None and (not math.isfinite(args.target_strength) or args.target_strength <= 0):
        ap.error('--target-strength must be finite and positive.')
    if min(args.nn_epochs, args.nn_patience) < 1:
        ap.error('Neural epoch/patience budget must be positive.')
    if args.stage != 'export':
        try:
            import torch
            import catboost
            import xgboost
        except ImportError as exc:
            ap.error('Missing dependency. Run python check_scm_2026.py: ' + str(exc))
        if args.device == 'cuda' and not torch.cuda.is_available():
            ap.error('CUDA unavailable. Use --device cpu or fix the existing PyTorch installation.')
    if args.stage != 'export':
        swift_checkpoint(args.swift_checkpoint)
        for backend in FOUNDATION_NAMES.values():
            checkpoint(backend, args.checkpoint_root)
    # The XGBoost benchmark used CPU hist. Preserve that implementation for fair pairing.
    os.environ.setdefault('OMP_NUM_THREADS', str(args.jobs))
    with output_lock(args.out), threadpool_limits(limits=args.jobs):
        x, y, groups, dev, test_ids, folds = prepare(args)
        if args.stage == 'train':
            train(args, x, y, groups, dev, folds)
        elif args.stage == 'test':
            test(args, x, y, groups, test_ids)
        elif args.stage == 'uncertainty-train':
            uncertainty_train(args, x, y, groups, dev)
        elif args.stage == 'uncertainty-test':
            uncertainty_test(args, x, y, groups, test_ids)
        elif args.stage == 'predict':
            predict_candidates(args)
        else:
            export(args)


if __name__ == '__main__':
    main()
