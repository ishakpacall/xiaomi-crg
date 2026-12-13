"""Read-only original run; isolated, resumable feature/prior ablations and screening."""
import argparse
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import benchmark as bm
from resume_windows import atomic_write, output_lock, write_json

VARIANTS = {'raw8': ('raw', 'none'), 'derived17': ('augmented', 'none'),
            'linear_scm': ('augmented', 'linear'), 'spline_scm': ('augmented', 'spline')}
BACKENDS = {'SCM_EXAONE': 'exaone', 'SCM_XiaomiTabLDM': 'xiaomi'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def csv(path, frame):
    atomic_write(path, lambda stream: stream.write(frame.to_csv(index=False).encode('utf-8')))


def dump(path, model):
    atomic_write(path, lambda stream: joblib.dump(model, stream, compress=3))


def original_signature(project):
    files = (sorted(project.glob('*.py')) + sorted((project / 'scm_swift_vendor').glob('*.py'))
             + sorted((project / 'vendor').rglob('*.py')) + [project / 'CHECKPOINTS.json'])
    return hashlib.sha256(b''.join(str(p.relative_to(project)).encode() + p.read_bytes()
                                   for p in files)).hexdigest()


def raw_numeric(frame):
    if not set(bm.RAW).issubset(frame.columns):
        raise ValueError('Required raw columns: ' + ', '.join(bm.RAW))
    raw = frame[bm.RAW].apply(pd.to_numeric, errors='raise').astype(float)
    if raw.empty or not np.isfinite(raw.to_numpy()).all() or (raw < 0).any().any():
        raise ValueError('Nonempty finite nonnegative recipes required.')
    if (raw.cement <= 0).any() or (raw.water <= 0).any():
        raise ValueError('Cement and water must be positive.')
    if ((raw.coarse_aggregate + raw.fine_aggregate) <= 0).any():
        raise ValueError('Total aggregate must be positive.')
    return raw


def uq_status(base, seeds):
    """Inventory metadata and models without inventing a missing model selection."""
    root = Path(base) / 'uncertainty'
    required = [root / 'chosen_uq_model.json', root / 'complete.json',
                root / 'calibration_membership.csv', root / 'applicability.joblib']
    chosen_path = root / 'chosen_uq_model.json'
    name = None
    if chosen_path.is_file():
        chosen = read(chosen_path)
        name = chosen.get('winner', {}).get('model')
        if not isinstance(name, str) or not name or name != Path(name).name:
            raise ValueError('Invalid saved uncertainty model selection: ' + str(chosen_path))
        required += [root / name / 'error_scale.joblib', root / name / 'calibration.json',
                     root / name / 'calibration_predictions.csv']
        required += [root / name / 'fitted' / f'seed_{s}.joblib' for s in seeds]
    missing = [str(p) for p in required if not p.is_file()]
    return {'model': name, 'ready': name is not None and not missing,
            'selection_available': chosen_path.is_file(),
            'completion_record_available': (root / 'complete.json').is_file(),
            'missing_files': missing}


def discover_runs(project, data_hash=None, reference_base=None):
    """Find SCM runs inside this project; skip dependencies, data and weight trees."""
    ignored = {'.venv', 'venv', '.git', 'vendor', 'scm_swift_vendor', 'node_modules',
               '__pycache__', 'data', 'model_cache', 'addons', 'models', 'uncertainty'}
    split_hash = None
    reference_benchmark = None
    if reference_base and (Path(reference_base) / 'split_membership.csv').is_file():
        split_hash = sha(Path(reference_base) / 'split_membership.csv')
    if reference_base and (Path(reference_base) / 'protocol.json').is_file():
        reference_benchmark = read(Path(reference_base) / 'protocol.json').get('benchmark_protocol')
    candidates = []
    for directory, dirs, files in os.walk(project):
        dirs[:] = [d for d in dirs if d not in ignored and not d.startswith('.')]
        if 'protocol.json' not in files:
            continue
        base = Path(directory).resolve()
        try:
            protocol = read(base / 'protocol.json')
            b = protocol.get('benchmark_protocol')
            if not isinstance(b, dict) or 'seeds' not in b:
                continue
            matches_data = data_hash is None or b.get('data_sha256') == data_hash
            matches_split = split_hash is None or ((base / 'split_membership.csv').is_file()
                             and sha(base / 'split_membership.csv') == split_hash)
            status = uq_status(base, b['seeds'])
            candidates.append({'base_out': str(base), 'data_matches': matches_data,
                               'split_matches': matches_split, 'smoke': b.get('smoke', False),
                               'benchmark_matches': reference_benchmark is None or b == reference_benchmark,
                               'uq_model': status['model'], 'uq_ready': status['ready'],
                               'uq_selection_available': status['selection_available']})
        except (OSError, ValueError, TypeError):
            continue
    return sorted(candidates, key=lambda c: c['base_out'])


def resolve_base(args, project):
    if args.base_out:
        return Path(args.base_out).resolve()
    default = (project / 'outputs/scm_2026_nomamba').resolve()
    data_hash = sha(args.data)
    if (default / 'protocol.json').is_file():
        p = read(default / 'protocol.json')
        b = p.get('benchmark_protocol', {})
        if uq_status(default, b.get('seeds', []))['ready']:
            return default
    candidates = discover_runs(project, data_hash, default)
    ready = [c for c in candidates if c['data_matches'] and c['split_matches']
             and c['benchmark_matches'] and c['uq_ready'] and not c['smoke']]
    if len(ready) == 1:
        selected = Path(ready[0]['base_out'])
        print('Saved run located: ' + str(selected), flush=True)
        return selected
    if len(ready) > 1:
        raise ValueError('Multiple complete runs found. Select one with --base-out:\n' +
                         '\n'.join(c['base_out'] for c in ready))
    return default


def load_run(args, project):
    base = Path(args.base_out).resolve()
    out = Path(args.out).resolve()
    if out == base or out in base.parents:
        raise ValueError('Addon output must not equal or contain the original output folder.')
    p = read(base / 'protocol.json')
    b = p['benchmark_protocol']
    if sha(args.data) != b['data_sha256']:
        raise ValueError('Input data differs from recorded original run.')
    if b.get('group_column') and (not args.metadata or sha(args.metadata) != b['metadata_sha256']):
        raise ValueError('Pass original --metadata file; its hash must match the recorded run.')
    load_args = SimpleNamespace(data=args.data, features='augmented', metadata=args.metadata,
                                group_column=b['group_column'], folds=b['folds'])
    df, x, y, groups, names, grouping = bm.load_data(load_args)
    raw = raw_numeric(pd.DataFrame(x[:, :8], columns=bm.RAW))
    # Preserve original precision from Excel rather than the feature float32 conversion.
    raw = df.iloc[:, 1:9].copy(); raw.columns = bm.RAW; raw = raw_numeric(raw)
    split = pd.read_csv(base / 'split_membership.csv').sort_values('row_index')
    if not np.array_equal(split.row_index.to_numpy(), np.arange(len(y))):
        raise ValueError('Original split must cover each row exactly once.')
    if not np.array_equal(split.group.to_numpy(), groups):
        raise ValueError('Recorded groups do not match the input data.')
    dev = split.loc[split.partition == 'development', 'row_index'].to_numpy(int)
    test = split.loc[split.partition == 'test', 'row_index'].to_numpy(int)
    if len(dev) + len(test) != len(y) or set(groups[dev]) & set(groups[test]):
        raise ValueError('Invalid development/test partitions or overlapping groups.')
    folds = []
    for k in range(b['folds']):
        val = split.loc[(split.partition == 'development') & (split.validation_fold == k), 'row_index'].to_numpy(int)
        fit = np.setdiff1d(dev, val)
        if len(val) == 0 or set(groups[fit]) & set(groups[val]):
            raise ValueError('Missing fold or overlapping fold groups.')
        folds.append((fit, val))
    if sorted(np.concatenate([v for _, v in folds]).tolist()) != sorted(dev.tolist()):
        raise ValueError('Validation folds must cover development once.')
    mode = 'raw' if len(b['features']) == 8 else 'augmented'
    if bm.add_features(raw, mode)[1] != b['features']:
        raise ValueError('Unexpected recorded input features.')
    return SimpleNamespace(base=base, out=out, protocol=p, benchmark=b, raw=raw,
                           x=x, y=y, groups=groups, dev=dev, test=test, folds=folds, mode=mode)


def audit(args, run, project):
    status = uq_status(run.base, run.benchmark['seeds'])
    point_path = run.base / 'recommended_model.json'
    point = read(point_path).get('winner', {}).get('model') if point_path.is_file() else None
    current = original_signature(project)
    report = {'data_sha256_verified': True, 'rows': len(run.y), 'development_rows': len(run.dev),
              'test_rows': len(run.test), 'group_overlap': 0, 'original_folds_reused': True,
              'base_out': str(run.base), 'point_winner': point,
              'uq_winner': status['model'], 'original_source_sha256': current,
              'recorded_training_source_sha256': run.protocol['addon_sha256'],
              'source_matches_recorded_training': current == run.protocol['addon_sha256'],
              'saved_models_available': status['ready'],
              'uq_selection_available': status['selection_available'],
              'uq_completion_record_available': status['completion_record_available'],
              'missing_saved_models': status['missing_files'],
              'other_run_folders': discover_runs(project, run.benchmark['data_sha256'], run.base)
                                  if not status['ready'] else [],
              'original_test_status': run.protocol['test_status'],
              'external_validation_status': 'Awaiting compatible independent dataset and provenance.',
              'runtime_device_requested': args.device}
    write_json(run.out / 'audit.json', report)
    print(json.dumps(report, indent=2), flush=True)
    if not status['ready']:
        print('UQ records/models are incomplete in this folder. Check other_run_folders or pass --base-out. '
              'Ablation can run from the verified data/splits; verify-saved, inverse and external need the original complete UQ run.', flush=True)
    return report


def guard(run, args, project, label, extra):
    files = sorted((project / 'addons').rglob('*.py'))
    signature = hashlib.sha256(b''.join(str(f.relative_to(project)).encode() + f.read_bytes()
                                       for f in files)).hexdigest()
    protocol = {'version': 'SCM-addons-1.1', 'addon_code_sha256': signature,
                'current_original_code_sha256': original_signature(project),
                'original_protocol_sha256': sha(run.base / 'protocol.json'),
                'split_sha256': sha(run.base / 'split_membership.csv'),
                'data_sha256': sha(args.data), 'device': args.device, 'jobs': args.jobs,
                'checkpoint_root': str(Path(args.checkpoint_root).resolve()), **extra}
    protocol = json.loads(json.dumps(protocol, allow_nan=False))
    path = run.out / label / 'protocol.json'
    if path.exists() and read(path) != protocol:
        raise ValueError('Addon inputs/settings changed. Use a new --out directory; old cache retained.')
    if not path.exists():
        write_json(path, protocol)


def predict_batched(model, x, batch, label):
    parts = []
    for start in range(0, len(x), batch):
        begin = time.monotonic()
        print(f'{label}: predicting rows {start + 1}-{min(start + batch, len(x))}/{len(x)}', flush=True)
        p = np.asarray(model.predict(x[start:start + batch]), float).ravel()
        if len(p) != len(x[start:start + batch]) or not np.isfinite(p).all():
            raise ValueError('Invalid model predictions.')
        parts.append(p)
        print(f'{label}: batch completed in {time.monotonic() - begin:.1f}s', flush=True)
    return np.concatenate(parts) if parts else np.empty(0)


def release(model):
    if hasattr(model, '_runtime_'):
        model._runtime_ = None
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def new_ablation(args, name, variant, config, seed):
    from scm_addon.models import AblationFoundation
    return AblationFoundation(backend=BACKENDS[name], config=config, seed=seed,
                             device=args.device, jobs=args.jobs,
                             checkpoint_root=args.checkpoint_root, prior_kind=VARIANTS[variant][1])


def choices(run):
    configs = [dict(views=v, robust=r, query_batch=64) for v in [1, 2, 4, 8] for r in [False, True]]
    n = run.benchmark['ml_trials']
    if not 1 <= n <= 8:
        raise ValueError('Expected one to eight original foundation search trials.')
    return configs[:n]


def tune(args, run, name, variant, x, ids, root):
    selected = root / 'selection.json'
    if selected.exists():
        return read(selected)['config']
    records = []
    inner = GroupKFold(n_splits=run.benchmark['inner_folds'])
    for t, config in enumerate(choices(run)):
        parts = []
        for k, (a, b) in enumerate(inner.split(x[ids], run.y[ids], run.groups[ids])):
            fit, val = ids[a], ids[b]
            if set(run.groups[fit]) & set(run.groups[val]):
                raise ValueError('Inner-CV group overlap.')
            path = root / f'trial_{t:02d}_inner_{k:02d}.json'
            if path.exists():
                score = read(path)
            else:
                model = new_ablation(args, name, variant, config, run.benchmark['split_seed'] + k)
                model.fit(x[fit], run.y[fit])
                pred = predict_batched(model, x[val], args.batch, f'{name}/{variant} trial {t+1} inner {k+1}')
                score = bm.scores(run.y[val], pred)
                write_json(path, score)
                release(model)
            parts.append(score)
        mse = float(np.average([p['mse'] for p in parts], weights=[p['n'] for p in parts]))
        records.append({'trial': t, 'config': config, 'inner_mse': mse})
        print(f'{name}/{variant}: trial {t+1}/{len(choices(run))} RMSE={math.sqrt(mse):.4f}', flush=True)
    best = min(records, key=lambda p: (p['inner_mse'], p['trial']))
    write_json(root / 'search.json', records)
    write_json(selected, best)
    return best['config']


def frame(run, ids, pred):
    return pd.DataFrame({'row_index': ids, 'group': run.groups[ids], 'actual_mpa': run.y[ids],
                         'predicted_mpa': pred})


def fit_save(args, run, name, variant, config, x, ids, path, seed):
    if path.exists():
        model = joblib.load(path)
        model.device = args.device
        model.checkpoint_root = args.checkpoint_root
        model.jobs = args.jobs
        return model
    print(f'{name}/{variant}: fit seed {seed}, {len(ids)} rows', flush=True)
    model = new_ablation(args, name, variant, config, seed)
    model.fit(x[ids], run.y[ids])
    dump(path, model)
    write_json(path.with_suffix('.fit.json'), {'fit_rows': len(ids), 'seed': seed,
               'fit_ids_sha256': hashlib.sha256(ids.tobytes()).hexdigest(), 'config': config})
    return model


def ablation(args, run, project, do_test=False):
    guard(run, args, project, 'ablation', {'variants': VARIANTS, 'backends': BACKENDS,
          'batch': args.batch, 'seeds': run.benchmark['seeds'], 'trials': choices(run),
          'test_used_for_selection': False})
    root = run.out / 'ablation'
    rows = []
    for name in BACKENDS:
        for variant, (mode, prior) in VARIANTS.items():
            x, _ = bm.add_features(run.raw, mode)
            dest = root / name / variant
            for k, (fit, val) in enumerate(run.folds):
                if do_test:
                    break
                fold = dest / f'fold_{k:02d}'
                config = tune(args, run, name, variant, x, fit, fold / 'tuning')
                for seed in run.benchmark['seeds']:
                    path = fold / f'validation_seed_{seed}.csv'
                    if not path.exists():
                        model = fit_save(args, run, name, variant, config, x, fit,
                                         fold / 'fitted' / f'seed_{seed}.joblib', seed)
                        pred = predict_batched(model, x[val], args.batch, f'{name}/{variant} fold {k+1} seed {seed}')
                        csv(path, frame(run, val, pred)); release(model)
            if do_test:
                if not (root / 'selection.json').exists():
                    raise RuntimeError('Run ablation-train to completion before ablation-test.')
                config = read(dest / 'final/tuning/selection.json')['config']
            else:
                config = tune(args, run, name, variant, x, run.dev, dest / 'final/tuning')
            for seed in run.benchmark['seeds']:
                model_path = dest / 'final/fitted' / f'seed_{seed}.joblib'
                if do_test:
                    if not model_path.exists():
                        raise FileNotFoundError('Missing final ablation model: ' + str(model_path))
                    path = dest / f'test_seed_{seed}.csv'
                    if not path.exists():
                        model = joblib.load(model_path); model.device = args.device
                        model.jobs = args.jobs; model.checkpoint_root = args.checkpoint_root
                        pred = predict_batched(model, x[run.test], args.batch, f'{name}/{variant} test seed {seed}')
                        csv(path, frame(run, run.test, pred)); release(model)
                    result = pd.read_csv(path).sort_values('row_index')
                else:
                    model = fit_save(args, run, name, variant, config, x, run.dev, model_path, seed)
                    release(model)
                    result = pd.concat([pd.read_csv(dest / f'fold_{k:02d}/validation_seed_{seed}.csv')
                                        for k in range(len(run.folds))]).sort_values('row_index')
                    csv(dest / f'oof_seed_{seed}.csv', result)
                expected = run.test if do_test else run.dev
                if not np.array_equal(result.row_index.to_numpy(), np.sort(expected)):
                    raise ValueError('Prediction alignment differs from recorded split.')
                rows.append({'model': name, 'variant': variant, 'seed': seed,
                             **bm.scores(result.actual_mpa, result.predicted_mpa)})
    kind = 'test' if do_test else 'validation'
    metrics = pd.DataFrame(rows); csv(root / f'{kind}_seed_metrics.csv', metrics)
    summary = metrics.groupby(['model', 'variant'])[['r2', 'rmse', 'mae', 'a20']].agg(['mean', 'std']).reset_index()
    summary.columns = ['_'.join(c).strip('_') for c in summary.columns]
    csv(root / f'{kind}_summary.csv', summary)
    if not do_test:
        ranking = summary.sort_values(['rmse_mean', 'mae_mean', 'model', 'variant'])
        write_json(root / 'selection.json', {'winner': ranking.iloc[0].to_dict(),
                   'selection': 'Development nested group-CV RMSE averaged over recorded seeds.',
                   'test_used': False, 'original_uq_model_changed': False})
    else:
        write_json(root / 'test_note.json', {'selection_before_test': read(root / 'selection.json'),
                   'test_used_for_selection': False, 'exploratory': True,
                   'original_uq_model_changed': False})
    print(summary.to_string(index=False), flush=True)


class FrozenUQ:
    def __init__(self, args, run):
        self.args, self.run = args, run
        status = uq_status(run.base, run.benchmark['seeds'])
        if not status['ready']:
            raise FileNotFoundError('Saved original UQ metadata/models required; results-only ZIP is insufficient. '
                'Check the audit other_run_folders and --base-out. Missing files:\n' + '\n'.join(status['missing_files']))
        self.selection = read(run.base / 'uncertainty/chosen_uq_model.json')
        self.name = self.selection['winner']['model']
        root = run.base / 'uncertainty'
        if not (root / 'complete.json').is_file():
            raise FileNotFoundError('Original uncertainty training is not complete.')
        paths = [root / f'{self.name}/fitted/seed_{s}.joblib' for s in run.benchmark['seeds']]
        paths += [root / 'applicability.joblib', root / self.name / 'error_scale.joblib']
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError('Saved original models required; results-only ZIP is insufficient: ' + ', '.join(missing))
        self.models = []
        for path in paths[:-2]:
            model = joblib.load(path)
            if hasattr(model, 'device'): model.device = args.device
            if hasattr(model, 'jobs'): model.jobs = args.jobs
            if hasattr(model, 'checkpoint_root'): model.checkpoint_root = args.checkpoint_root
            self.models.append(model)
        self.domain, self.scale = joblib.load(paths[-2]), joblib.load(paths[-1])
        self.calibration = read(root / self.name / 'calibration.json')
        self.artifact_sha256 = {str(p.relative_to(run.base)): sha(p) for p in paths}
        for p in [root / 'chosen_uq_model.json', root / self.name / 'calibration.json',
                  root / 'calibration_membership.csv']:
            self.artifact_sha256[str(p.relative_to(run.base))] = sha(p)
        membership = pd.read_csv(root / 'calibration_membership.csv')
        if membership.excel_row.duplicated().any():
            raise ValueError('Duplicate calibration membership rows.')
        ids = membership.excel_row.to_numpy(int) - 3
        if not np.array_equal(np.sort(ids), np.sort(run.dev)):
            raise ValueError('Proper/calibration membership must cover development only.')
        if not np.array_equal(membership.group.to_numpy(), run.groups[ids]):
            raise ValueError('Calibration group alignment mismatch.')
        self.proper = membership.loc[membership.partition == 'proper_training', 'excel_row'].to_numpy(int) - 3
        cal = membership.loc[membership.partition == 'calibration', 'excel_row'].to_numpy(int) - 3
        if len(self.proper) + len(cal) != len(ids) or set(run.groups[self.proper]) & set(run.groups[cal]):
            raise ValueError('Proper/calibration groups overlap or partition invalid.')

    def predict(self, raw):
        raw = raw_numeric(raw)
        x, names = bm.add_features(raw, self.run.mode)
        if names != self.run.benchmark['features']:
            raise ValueError('Prediction columns differ from original protocol.')
        predictions = []
        for model, seed in zip(self.models, self.run.benchmark['seeds']):
            predictions.append(predict_batched(model, x, self.args.batch, f'{self.name} seed {seed}'))
            release(model)
        pred = np.mean(predictions, axis=0)
        scale = np.maximum(np.asarray(self.scale.predict(x), float), 1.0)
        if not np.isfinite(scale).all():
            raise ValueError('Invalid error scales.')
        distance = self.domain.distance(x)
        result = raw.reset_index(drop=True).copy()
        result['predicted_mpa'] = pred
        result['error_scale_mpa'] = scale
        result['domain_distance'] = distance
        result['in_domain'] = distance <= self.domain.threshold_ + 1e-12
        for alpha in [0.1, 0.05]:
            level = int(round((1 - alpha) * 100))
            q = self.calibration['quantiles'][str(alpha)]
            if not math.isfinite(q) or q < 0:
                raise ValueError('Invalid saved calibration quantile.')
            result[f'lower_{level}_mpa'] = pred - q * scale
            result[f'upper_{level}_mpa'] = pred + q * scale
        return result


def pareto_mask(values):
    """Minimize every objective; preserve equally good rows."""
    values = np.asarray(values, float)
    return np.array([not np.any(np.all(values <= row, axis=1) & np.any(values < row, axis=1))
                     for row in values], bool)


def verify_saved(args, run, project):
    """Replay stored calibration predictions to test saved-model runtime compatibility."""
    uq = FrozenUQ(args, run)
    stored = pd.read_csv(run.base / f'uncertainty/{uq.name}/calibration_predictions.csv').sort_values('row_index')
    ids = stored.row_index.to_numpy(int)
    expected_cal = np.setdiff1d(run.dev, uq.proper)
    if not np.array_equal(ids, expected_cal) or not np.allclose(stored.actual_mpa, run.y[ids], rtol=0, atol=1e-8):
        raise ValueError('Stored calibration predictions do not align with original calibration partition.')
    replay = uq.predict(run.raw.iloc[ids])
    delta = float(np.max(np.abs(replay.predicted_mpa.to_numpy() - stored.predicted_mpa.to_numpy())))
    scale_delta = float(np.max(np.abs(replay.error_scale_mpa.to_numpy() - stored.error_scale_mpa.to_numpy())))
    note = {'selected_model': uq.name, 'calibration_rows': len(ids),
            'maximum_prediction_difference_mpa': delta, 'maximum_scale_difference_mpa': scale_delta,
            'prediction_tolerance_mpa': .001, 'scale_tolerance_mpa': .000001,
            'passed': delta <= .001 and scale_delta <= .000001,
            'original_code_sha256': original_signature(project),
            'device': args.device, 'checkpoint_root': str(Path(args.checkpoint_root).resolve()),
            'frozen_artifacts': uq.artifact_sha256,
            'limit': 'Runtime replay check only; does not reconstruct historical training.'}
    write_json(run.out / 'saved_model_verification.json', note)
    if not note['passed']:
        raise ValueError('Saved model replay differs from recorded predictions. Resolve source/runtime version before screening.')
    print(json.dumps(note, indent=2), flush=True)


def require_replay_if_source_changed(args, run, project, uq):
    if original_signature(project) == run.protocol['addon_sha256']:
        return
    path = run.out / 'saved_model_verification.json'
    if not path.exists():
        raise ValueError('Original source differs from training record. Run verify-saved first with the same --out and device.')
    note = read(path)
    if (not note.get('passed') or note.get('original_code_sha256') != original_signature(project)
            or note.get('frozen_artifacts') != uq.artifact_sha256 or note.get('device') != args.device
            or note.get('checkpoint_root') != str(Path(args.checkpoint_root).resolve())):
        raise ValueError('Saved-model verification is stale or failed. Run verify-saved again.')


def generate_candidates(raw, count, seed, bounds=None):
    rng = np.random.default_rng(seed)
    # Local perturbations of proper-training recipes preserve sparsity and mixture context.
    anchors = raw.iloc[rng.integers(0, len(raw), size=count)].reset_index(drop=True).copy()
    candidates = anchors * rng.uniform(.85, 1.15, size=anchors.shape)
    lo, hi = raw.min(), raw.max()
    if bounds:
        if set(bounds) != set(bm.RAW):
            raise ValueError('bounds must define all eight raw constituents.')
        for key, pair in bounds.items():
            if len(pair) != 2 or not np.isfinite(pair).all() or not 0 <= pair[0] <= pair[1]:
                raise ValueError('Invalid explicit component bounds.')
            lo[key], hi[key] = max(lo[key], pair[0]), min(hi[key], pair[1])
            if lo[key] > hi[key]:
                raise ValueError('Requested bounds do not intersect proper-training bounds.')
    candidates = candidates.clip(lower=lo, upper=hi, axis=1)
    binder = candidates.cement + candidates[['fly_ash', 'silica_fume', 'ggbfs']].sum(axis=1)
    ref_binder = raw.cement + raw[['fly_ash', 'silica_fume', 'ggbfs']].sum(axis=1)
    wb = candidates.water / binder; ref_wb = raw.water / ref_binder
    keep = (wb >= ref_wb.min()) & (wb <= ref_wb.max()) & (binder >= ref_binder.min()) & (binder <= ref_binder.max())
    candidates = candidates.loc[keep].drop_duplicates().reset_index(drop=True)
    return raw_numeric(candidates), {'lower': lo.to_dict(), 'upper': hi.to_dict(),
                                     'water_binder': [float(ref_wb.min()), float(ref_wb.max())],
                                     'total_binder': [float(ref_binder.min()), float(ref_binder.max())]}


def inverse(args, run, project):
    if args.target_strength is None or not math.isfinite(args.target_strength) or args.target_strength <= 0:
        raise ValueError('inverse requires a positive --target-strength MPa.')
    uq = FrozenUQ(args, run)
    require_replay_if_source_changed(args, run, project, uq)
    spec = read(args.constraints) if args.constraints else {}
    candidates, bounds = generate_candidates(run.raw.iloc[uq.proper], args.candidates, args.seed, spec.get('bounds'))
    guard(run, args, project, 'inverse', {'target_strength': args.target_strength, 'candidates': args.candidates,
          'candidate_seed': args.seed, 'constraints': spec, 'frozen_model': uq.name,
          'frozen_artifacts': uq.artifact_sha256, 'batch': args.batch, 'level': args.level})
    result = uq.predict(candidates)
    result.insert(0, 'candidate_id', [f'C{i+1:05d}' for i in range(len(result))])
    result['total_binder_kg_m3'] = result.cement + result[['fly_ash', 'silica_fume', 'ggbfs']].sum(axis=1)
    result['passes_strength_screen'] = result[f'lower_{args.level}_mpa'] >= args.target_strength
    result['passes_screen'] = result.in_domain & result.passes_strength_screen
    accepted = result.loc[result.passes_screen].copy()
    accepted['pareto_cement_binder'] = pareto_mask(accepted[['cement', 'total_binder_kg_m3']])
    accepted = accepted.sort_values(['cement', 'total_binder_kg_m3', 'predicted_mpa'], ascending=[True, True, False])
    csv(run.out / 'inverse/all_candidates.csv', result)
    csv(run.out / 'inverse/screened_candidates.csv', accepted)
    csv(run.out / 'inverse/pareto_candidates.csv', accepted.loc[accepted.pareto_cement_binder])
    note = {'selected_model': uq.name, 'generated_candidates': len(result), 'screened_candidates': len(accepted),
            'target_strength_mpa': args.target_strength, 'lower_interval_level': args.level,
            'component_bounds_from': 'Proper training only, intersected with explicit bounds if supplied',
            'bounds': bounds, 'model_retrained': False, 'calibration_recomputed': False,
            'objectives': ['Minimize cement', 'Minimize total binder'],
            'interpretation': 'Exploratory model screening; no optimality or candidate-specific coverage guarantee.',
            'required_validation': 'Laboratory strength, workability and absolute-volume balance with measured densities.',
            'carbon_and_cost': 'Not calculated; documented material-specific coefficients were not supplied.'}
    write_json(run.out / 'inverse/note.json', note)
    print(json.dumps(note, indent=2), flush=True)


def external_inputs(args, run):
    if not args.external_csv or not args.external_manifest:
        raise ValueError('external requires --external-csv and --external-manifest.')
    df = pd.read_csv(args.external_csv)
    raw = raw_numeric(df)
    if len(raw) < 2 or not {'actual_mpa', 'source_id'}.issubset(df.columns):
        raise ValueError('External file requires at least two rows, actual_mpa and source_id.')
    actual = pd.to_numeric(df.actual_mpa, errors='raise').to_numpy(float)
    if not np.isfinite(actual).all() or (actual <= 0).any() or df.source_id.isna().any():
        raise ValueError('Positive finite strength and documented source_id required.')
    manifest = read(args.external_manifest)
    for key in ['dataset_name', 'citation_or_doi', 'quantity_unit', 'strength_unit',
                'strength_basis', 'curing_age_days', 'provenance_note', 'used_for_training_or_tuning']:
        if key not in manifest:
            raise ValueError('External manifest missing: ' + key)
    if not all(isinstance(manifest[k], str) and manifest[k].strip()
               for k in ['dataset_name', 'citation_or_doi', 'strength_basis', 'provenance_note']):
        raise ValueError('Document real dataset provenance and strength basis.')
    if manifest['quantity_unit'] != 'kg/m3' or manifest['strength_unit'] != 'MPa':
        raise ValueError('Convert external inputs to kg/m3 and strengths to MPa explicitly before use.')
    if manifest['curing_age_days'] != 28 or ('age_days' in df and not (pd.to_numeric(df.age_days) == 28).all()):
        raise ValueError('This fixed-age model requires documented 28-day strengths.')
    if manifest['used_for_training_or_tuning'] is not False:
        raise ValueError('External dataset must not have been used for fitting or selection.')
    # Require matching strength basis to be supported by both source records.
    if not isinstance(manifest.get('training_strength_basis'), str) or not manifest.get('training_basis_reference'):
        raise ValueError('Document training_strength_basis and training_basis_reference; do not infer specimen type.')
    if manifest['strength_basis'] != manifest['training_strength_basis']:
        raise ValueError('External and training specimen/test basis differ; no silent conversion.')
    # Avoid missing duplicates because Excel and CSV floating-point reads differ.
    original = run.raw.to_numpy(float)
    overlap = np.zeros(len(raw), bool)
    for start in range(0, len(raw), 128):
        same = np.isclose(raw.to_numpy(float)[start:start+128, None, :], original[None, :, :],
                          rtol=0, atol=1e-6).all(axis=2)
        overlap[start:start+128] = same.any(axis=1)
    if overlap.any():
        raise ValueError(f'{overlap.sum()} external recipes overlap original data within 1e-6 kg/m3; resolve provenance before evaluation.')
    independence = False
    if args.training_source_metadata:
        side = pd.read_csv(args.training_source_metadata)
        if not {'excel_row', 'source_id'}.issubset(side.columns) or side.excel_row.duplicated().any():
            raise ValueError('Training source metadata requires unique excel_row and source_id.')
        labels = side.set_index('excel_row').reindex(np.arange(len(run.y)) + 3).source_id
        if labels.isna().any():
            raise ValueError('Training source IDs must be known for every original row.')
        intersection = set(labels.astype(str)) & set(df.source_id.astype(str))
        if intersection:
            raise ValueError('External source IDs overlap training sources: ' + ', '.join(sorted(intersection)))
        independence = True
    status = {'recipe_overlap': 0, 'source_independence_metadata_checked': independence,
              'status': 'Source-disjoint external evaluation; provenance supplied by user.' if independence else
                        'External evaluation; source independence not established without training source metadata.',
              'manifest_sha256': sha(args.external_manifest), 'data_sha256': sha(args.external_csv),
              'training_source_metadata_sha256': sha(args.training_source_metadata) if args.training_source_metadata else None}
    return df, raw, actual, manifest, status


def external(args, run, project):
    df, raw, actual, manifest, status = external_inputs(args, run)
    uq = FrozenUQ(args, run)
    require_replay_if_source_changed(args, run, project, uq)
    guard(run, args, project, 'external', {'inputs': status, 'frozen_model': uq.name,
          'frozen_artifacts': uq.artifact_sha256, 'batch': args.batch})
    result = uq.predict(raw)
    result.insert(0, 'external_row', np.arange(len(result)))
    result['source_id'] = df.source_id.astype(str).to_numpy()
    result['actual_mpa'] = actual
    recipe_groups = pd.factorize(pd.MultiIndex.from_frame(raw))[0]
    rows = []
    for level in [90, 95]:
        covered = (actual >= result[f'lower_{level}_mpa']) & (actual <= result[f'upper_{level}_mpa'])
        result[f'covered_{level}'] = covered
        for subset, mask in [('all', np.ones(len(result), bool)),
                             ('in_domain', result.in_domain.to_numpy()), ('out_of_domain', ~result.in_domain.to_numpy())]:
            n = int(mask.sum())
            score = bm.scores(actual[mask], result.predicted_mpa.to_numpy()[mask]) if n >= 2 else {}
            rows.append({'model': uq.name, 'subset': subset, 'level': level, 'n': n, **score,
                         'record_coverage': float(covered[mask].mean()) if n else None,
                         'recipe_all_records_coverage': float(np.mean([covered[mask & (recipe_groups == g)].all()
                            for g in np.unique(recipe_groups[mask])])) if n else None,
                         'source_all_records_coverage': float(np.mean([covered[mask & (result.source_id == s)].all()
                            for s in result.source_id[mask].unique()])) if n else None,
                         'mean_width_mpa': float((result[f'upper_{level}_mpa'] - result[f'lower_{level}_mpa'])[mask].mean()) if n else None})
    csv(run.out / 'external/predictions.csv', result)
    csv(run.out / 'external/metrics.csv', pd.DataFrame(rows))
    write_json(run.out / 'external/note.json', {**status, 'manifest': manifest,
               'selected_model': uq.name, 'model_retrained': False, 'calibration_recomputed': False,
               'prediction_kind': 'Frozen mean of proper-training seed models; distinct from all-development benchmark',
               'coverage_limit': 'Empirical coverage under shift; original nominal coverage is not guaranteed on external sources.',
               'source_coverage_limit': 'Original calibration units were the recorded groups, not necessarily source studies.'})
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


def main(project):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=['locate', 'audit', 'verify-saved', 'ablation-train', 'ablation-test', 'inverse', 'external'])
    ap.add_argument('--base-out', default='', help='Original run folder; default discovers a unique complete matching run.')
    ap.add_argument('--out', default=str(project / 'outputs/scm_2026_addons'))
    ap.add_argument('--data', default=str(project / 'data/scm_concrete.xlsx'))
    ap.add_argument('--metadata', default='')
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    ap.add_argument('--checkpoint-root', default=str(project / 'model_cache'))
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--target-strength', type=float)
    ap.add_argument('--level', choices=[90, 95], type=int, default=90)
    ap.add_argument('--candidates', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=271828)
    ap.add_argument('--constraints', default='')
    ap.add_argument('--external-csv', default='')
    ap.add_argument('--external-manifest', default='')
    ap.add_argument('--training-source-metadata', default='')
    args = ap.parse_args()
    if min(args.jobs, args.batch, args.candidates) < 1:
        ap.error('jobs, batch and candidates must be positive.')
    # Resolve before reading; no original training/output file is rewritten.
    for key in ['data', 'base_out', 'out', 'checkpoint_root', 'metadata', 'constraints',
                'external_csv', 'external_manifest', 'training_source_metadata']:
        value = getattr(args, key)
        if value: setattr(args, key, str(Path(value).resolve()))
    if args.stage == 'locate':
        report = discover_runs(project, sha(args.data) if Path(args.data).is_file() else None)
        print(json.dumps(report, indent=2), flush=True)
        return
    args.base_out = str(resolve_base(args, project))
    run = load_run(args, project)
    with output_lock(run.out):
        audit(args, run, project)
        if args.stage == 'audit': return
        if args.stage in ['ablation-train', 'ablation-test']:
            ablation(args, run, project, do_test=args.stage == 'ablation-test')
        elif args.stage == 'verify-saved': verify_saved(args, run, project)
        elif args.stage == 'inverse': inverse(args, run, project)
        elif args.stage == 'external': external(args, run, project)
