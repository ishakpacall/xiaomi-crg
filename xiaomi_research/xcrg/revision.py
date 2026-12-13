"""Grouping designs, stress tests, attribution and cost profiling for Xiaomi-CRG.

All analyses reuse the Xiaomi-CRG code path (models.py, blocks.py and the
nested tuning in experiments.py). Outputs of earlier stages are only read.
Every stage is resumable: finished predictions are kept on disk and reused after
a power cut or restart.

Stages
  lock        Build and freeze the outer-fold assignment of every grouping design
              BEFORE any model is fitted on it. A SHA-256 lock file is written.
  cv          Nested grouped CV over all 1,006 records for the locked designs.
  noise       Correlated batching-error scenarios on the original holdout.
  physics     One-factor sweeps (water/binder, SCM replacement, binder content).
  attribution Grouped permutation importance on the original holdout.
  cost        End-to-end fitting time and peak memory of LinearSCM and Full.
  export      ZIP archive of all results without model caches.
"""
import argparse
import hashlib
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from scm_addon import workflow as old
from .models import VARIANTS, FoundationStore
from . import models as xmodels
from . import experiments as ex
from .blocks import GroupMemory

DESIGNS = ['composition', 'source', 'rowblock', 'neardup_rounding', 'neardup_batching']
# Short folder names keep Windows paths below the 260-character limit.
SHORT = {'composition': 'comp', 'source': 'src', 'rowblock': 'rb', 'neardup_rounding': 'ndr', 'neardup_batching': 'ndb'}
CV_VARIANTS = ['Raw8', 'LinearSCM', 'SplineSCM', 'Full']
INFER_VARIANTS = ['Raw8', 'LinearSCM', 'SplineSCM', 'Full']
RAW = old.bm.RAW
BINDER = ['cement', 'fly_ash', 'silica_fume', 'ggbfs']
AGGREGATE = ['coarse_aggregate', 'fine_aggregate']

# Near-duplicate tolerances. "rounding": differences that arise from reporting
# precision (1 kg/m3; 0.1 kg/m3 for superplasticizer). "batching": ASTM C94/C94M
# batching accuracy for ready-mixed concrete (cementitious materials 1%, batch
# water 1.5%, aggregates 2%, admixtures 3%).
TOLERANCES = {
    'neardup_rounding': {'abs': {c: 1.0 for c in RAW} | {'superplasticizer': 0.1},
                         'rel': {c: 0.0 for c in RAW}},
    'neardup_batching': {'abs': {c: 0.5 for c in RAW} | {'superplasticizer': 0.05},
                         'rel': {c: 0.01 for c in BINDER} | {'water': 0.015}
                                | {c: 0.02 for c in AGGREGATE} | {'superplasticizer': 0.03}},
}
# Correlated batching error: one draw per weigh group and record (SD = tolerance/2).
NOISE = {
    'correlated_astm': {'binder': .005, 'water': .0075, 'aggregate': .01, 'superplasticizer': .015},
    'correlated_2x_astm': {'binder': .01, 'water': .015, 'aggregate': .02, 'superplasticizer': .03},
    'common_batch_scale_2pct': {'common': .02},
}
PERMUTATION_BLOCKS = {
    'binder (cement, FA, SF, GGBFS)': BINDER, 'water': ['water'], 'aggregates': AGGREGATE,
    'superplasticizer': ['superplasticizer'], 'cement': ['cement'], 'fly_ash': ['fly_ash'],
    'silica_fume': ['silica_fume'], 'ggbfs': ['ggbfs']}


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def union_find(n):
    parent = list(range(n))

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def join(a, b):
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[rb] = ra
    return root, join


def recipe_ids(raw):
    return pd.factorize(pd.MultiIndex.from_frame(raw), sort=True)[0]


def source_groups(raw, metadata, column='source_study_id'):
    side = pd.read_csv(metadata)
    if 'excel_row' not in side or column not in side:
        raise ValueError(f'Metadata needs excel_row and {column}.')
    if side.excel_row.duplicated().any():
        raise ValueError('Duplicate excel_row in metadata.')
    labels = side.set_index('excel_row').reindex(np.arange(len(raw)) + 3)[column]
    if labels.isna().any():
        missing = (np.flatnonzero(labels.isna().to_numpy()) + 3).tolist()
        raise ValueError(f'{len(missing)} rows lack {column} (first Excel rows: {missing[:10]}). '
                         'No source IDs are guessed.')
    study = pd.factorize(labels.astype(str))[0]
    root, join = union_find(int(study.max()) + 1)
    rec = recipe_ids(raw)
    for r in np.unique(rec):
        s = np.unique(study[rec == r])
        for other in s[1:]:
            join(int(s[0]), int(other))
    groups = pd.factorize(np.array([root(int(v)) for v in study]))[0]
    return groups, labels.astype(str).to_numpy()


def neardup_groups(raw, design):
    tol = TOLERANCES[design]
    x = raw[RAW].to_numpy(float)
    n = len(x)
    root, join = union_find(n)
    for i in range(n):
        d = np.abs(x[i + 1:] - x[i])
        scale = np.maximum(x[i + 1:], x[i])
        limit = np.array([tol['abs'][c] for c in RAW]) + scale * np.array([tol['rel'][c] for c in RAW])
        for j in np.flatnonzero((d <= limit).all(axis=1)):
            join(i, i + 1 + int(j))
    return pd.factorize(np.array([root(i) for i in range(n)]))[0]


def naming_blocks(project_data):
    """Consecutive rows whose Mix ID follows the same naming pattern (digits replaced)."""
    ids = pd.read_excel(project_data, header=1).iloc[:, 0].astype(str)
    pattern = ids.str.replace(r'\d+(\.\d+)?', '#', regex=True)
    return (pattern != pattern.shift()).cumsum().to_numpy() - 1


def contiguous_folds(groups, k=5):
    """Assign whole groups to k folds in compilation order, balancing record counts."""
    order = pd.Series(np.arange(len(groups))).groupby(groups).mean().sort_values()
    sizes = pd.Series(groups).value_counts().reindex(order.index).to_numpy()
    cum = np.cumsum(sizes)
    target = cum[-1] / k
    fold_of_group = np.minimum((cum - sizes / 2) // target, k - 1).astype(int)
    lookup = dict(zip(order.index, fold_of_group))
    return np.array([lookup[g] for g in groups])


def build_design(base, design, metadata, data=None):
    raw = base.raw
    sources = None
    if design == 'composition':
        groups = recipe_ids(raw)
    elif design == 'rowblock':
        # Proxy for publication-disjoint folds when record-level source labels are
        # unavailable: records were compiled publication by publication, so whole
        # contiguous stretches of the compilation order are held out together.
        blocks = naming_blocks(data)
        rec = recipe_ids(raw)
        root, join = union_find(len(raw))
        for key in [blocks, rec]:
            first = {}
            for i, v in enumerate(key):
                if v in first:
                    join(first[v], i)
                else:
                    first[v] = i
        groups = pd.factorize(np.array([root(i) for i in range(len(raw))]))[0]
    elif design == 'source':
        if not metadata:
            raise ValueError('The source design needs --metadata (filled source_metadata_template.csv).')
        groups, sources = source_groups(raw, metadata)
    else:
        groups = neardup_groups(raw, design)
    # Exact repeated recipes must always stay together.
    rec = recipe_ids(raw)
    for r in np.unique(rec):
        if len(np.unique(groups[rec == r])) != 1:
            raise ValueError('An exact recipe was split across groups.')
    ids = np.arange(len(raw))
    if design == 'rowblock':
        fold = contiguous_folds(groups, 5)
    else:
        outer = [(ids[a], ids[b]) for a, b in GroupKFold(n_splits=5).split(ids, groups=groups)]
        fold = np.full(len(raw), -1)
        for k, (_, val) in enumerate(outer):
            fold[val] = k
    table = pd.DataFrame({'row_index': ids, 'excel_row': ids + 3, 'group': groups, 'outer_fold': fold,
                          'original_partition': np.where(np.isin(ids, base.test), 'holdout', 'development')})
    if sources is not None:
        table['source_study_id'] = sources
    return table


def lock(args, base):
    root = Path(args.out) / 'locks'
    root.mkdir(parents=True, exist_ok=True)
    report = []
    for design in args.designs:
        path = root / f'{design}_folds.csv'
        table = build_design(base, design, args.metadata, args.data)
        payload = table.to_csv(index=False).encode('utf-8')
        if path.is_file():
            if path.read_bytes() != payload:
                raise ValueError(f'{design}: locked folds differ from a fresh build; refusing to continue.')
        else:
            old.atomic_write(path, lambda stream: stream.write(payload))
            info = {'design': design, 'sha256': sha_bytes(payload),
                    'locked_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                    'data_sha256': old.sha(args.data),
                    'metadata_sha256': old.sha(args.metadata) if args.metadata and design == 'source' else None,
                    'rule': ('Contiguous compilation-order folds over naming blocks joined with exact recipes' if design == 'rowblock' else 'GroupKFold(5) over all records') + '; groups never span folds; fixed before any fit.'}
            if design in TOLERANCES:
                info['tolerances'] = TOLERANCES[design]
            old.write_json(root / f'{design}_lock.json', info)
        for k in range(5):
            part = table[table.outer_fold == k]
            row = {'design': design, 'fold': k, 'records': len(part), 'groups': part.group.nunique(),
                   'original_holdout_records': int((part.original_partition == 'holdout').sum())}
            if 'source_study_id' in part:
                row['sources'] = part.source_study_id.nunique()
            report.append(row)
        print(f'{design}: groups={table.group.nunique()} records={len(table)} locked', flush=True)
    summary = pd.DataFrame(report)
    old.csv(root / 'fold_summary.csv', summary)
    print(summary.to_string(index=False), flush=True)


def design_run(base, args, design):
    root = Path(args.out) / 'locks'
    path = root / f'{design}_folds.csv'
    if not path.is_file():
        raise ValueError(f'Run the lock stage for {design} first.')
    info = old.read(root / f'{design}_lock.json')
    if old.sha(path) != info['sha256']:
        raise ValueError(f'{design}: lock file hash changed.')
    table = pd.read_csv(path).sort_values('row_index')
    groups = table.group.to_numpy()
    ids = table.row_index.to_numpy(int)
    folds = []
    for k in range(5):
        val = ids[table.outer_fold.to_numpy() == k]
        fit = np.setdiff1d(ids, val)
        if set(groups[fit]) & set(groups[val]):
            raise ValueError('Locked fold overlap.')
        folds.append((fit, val))
    run = SimpleNamespace(**vars(base))
    run.groups, run.dev, run.test, run.folds = groups, ids, np.array([], int), folds
    run.out = Path(args.out) / 'cv' / SHORT[design]
    run.sources = table.source_study_id.to_numpy() if 'source_study_id' in table else None
    return run


class RecipeMemory(GroupMemory):
    """B2 memory keeps one centre per exact recipe, as described in the manuscript.

    Under coarser split groups (source or near-duplicate components) the folds,
    cross-fitting and gate holdout follow the coarser groups, while the retrieval
    memory still stores exact-recipe centres. With exact-recipe groups this is
    identical to the original implementation.
    """
    def fit(self, raw, residual, groups):
        recipes = pd.factorize(pd.MultiIndex.from_frame(pd.DataFrame(np.asarray(raw, float))), sort=True)[0]
        return super().fit(raw, residual, recipes)


def cv(args, base):
    xmodels.GroupMemory = RecipeMemory
    rows = []
    for design in args.designs:
        run = design_run(base, args, design)
        store = FoundationStore(run, args, run.out / 'cc')
        for variant in args.variants:
            for k, (fit, val) in enumerate(run.folds):
                folder = run.out / variant / f'fold_{k:02d}'
                config = ex.tune(store, args, fit, variant, folder / 'tuning')
                for seed in args.seeds:
                    file = folder / f'validation_seed_{seed}.csv'
                    if not file.is_file():
                        print(f'[{design}] {variant} fold {k} seed {seed}', flush=True)
                        p = ex.predict(store, args, fit, val, config, seed, variant)
                        old.csv(file, old.frame(run, val, p))
                    ex.fit_audit(store, args, fit, val, config, seed, variant,
                                 folder / f'seed_{seed}.audit.json')
            for seed in args.seeds:
                z = pd.concat([pd.read_csv(run.out / variant / f'fold_{k:02d}' / f'validation_seed_{seed}.csv')
                               for k in range(5)]).sort_values('row_index')
                if not np.array_equal(z.row_index.to_numpy(), run.dev):
                    raise ValueError('OOF does not cover every record once.')
                old.csv(run.out / variant / f'oof_seed_{seed}.csv', z)
                rows.append({'design': design, 'variant': variant, 'seed': seed,
                             **old.bm.scores(z.actual_mpa, z.predicted_mpa)})
        old.write_json(run.out / 'complete.json', {'variants': args.variants, 'seeds': args.seeds})
    if rows:
        df = pd.DataFrame(rows)
        old.csv(Path(args.out) / 'cv' / 'cv_seed_metrics.csv', df)
        summary = df.groupby(['design', 'variant'])[['rmse', 'mae', 'r2', 'a20']].agg(['mean', 'std'])
        summary.columns = ['_'.join(c) for c in summary.columns]
        old.csv(Path(args.out) / 'cv' / 'cv_summary.csv', summary.reset_index())
        print(summary.round(4).to_string(), flush=True)


def final_config(args, variant):
    return old.read(Path(args.xcrg_out) / 'point' / variant / 'final/tuning/selection.json')['config']


class ReadOnlySourceStore(FoundationStore):
    """Loads core models from the original run but writes every new file under --out.

    The original outputs/xiaomi_crg_v1 folder is only read, never written.
    """
    def __init__(self, run, args, source_root, own_root):
        super().__init__(run, args, own_root)
        self.source_root = Path(source_root)

    def model_path(self, fit, config, seed, mode='augmented', prior='linear'):
        key = self.key(fit, config, seed, mode, prior)
        source = self.source_root / key / 'model.joblib'
        return source if source.exists() else self.root / key / 'model.joblib'

    def predict(self, fit, query, config, seed, mode='augmented', prior='linear', raw_override=None):
        fit, query = np.asarray(fit, int), np.asarray(query, int)
        if set(self.run.groups[fit]) & set(self.run.groups[query]):
            raise ValueError('Foundation context/query group overlap; refusing prediction.')
        key = self.key(fit, config, seed, mode, prior)
        raw = self.run.raw.iloc[query] if raw_override is None else raw_override
        query_key = hashlib.sha256(query.tobytes() + np.asarray(raw, float).tobytes()).hexdigest()
        for folder in [self.source_root / key, self.root / key]:
            cache = folder / f'prediction_{query_key}.csv'
            if cache.exists():
                frame = old.pd.read_csv(cache)
                if not np.array_equal(frame.row_index.to_numpy(), query):
                    raise ValueError('Core cache alignment mismatch.')
                return frame.predicted_mpa.to_numpy(float)
        model = self.get_model(fit, config, seed, mode, prior)
        x, _ = old.bm.add_features(raw, mode)
        pred = old.predict_batched(model, x, self.args.batch, f'Xiaomi {prior} seed {seed}')
        old.csv(self.root / key / f'prediction_{query_key}.csv',
                old.pd.DataFrame({'row_index': query, 'predicted_mpa': pred}))
        old.release(model)
        return pred


def base_store(args, base):
    """Store bound to the original run; existing final models and bundles are reused read-only."""
    run = SimpleNamespace(**vars(base))
    run.out = Path(args.xcrg_out)
    return ReadOnlySourceStore(run, args, Path(args.xcrg_out) / 'core_cache', Path(args.out) / 'ic')


def final_predict(store, args, variant, seed, raw_override):
    """Prediction with the existing final development model of the original run (no refit)."""
    run = store.run
    config = final_config(args, variant)
    spec = VARIANTS[variant]
    if 'blocks' in spec:
        path = ex.scope_path(Path(args.xcrg_out), run.dev, config, seed, variant)
        if not path.exists():
            raise FileNotFoundError(f'Final bundle missing: {path}')
        bundle = ex.joblib.load(path)
        if not np.array_equal(bundle.fit_ids_, np.asarray(run.dev, int)):
            raise ValueError('Final bundle IDs changed.')
        p = bundle.predict(store, run.test, raw_override)
    else:
        p = store.predict(run.dev, run.test, config, seed, spec['mode'], spec['prior'], raw_override)
    if len(p) != len(run.test) or not np.isfinite(p).all():
        raise ValueError('Invalid predictions.')
    return p


def mean_prediction(store, args, variant, raw_override):
    return np.mean([final_predict(store, args, variant, s, raw_override) for s in args.seeds], axis=0)


def noise(args, base):
    store = base_store(args, base)
    run = store.run
    root = Path(args.out) / 'noise'
    original = run.raw.iloc[run.test].reset_index(drop=True)
    rows = []
    for variant in args.variants:
        clean = mean_prediction(store, args, variant, None)
        for scenario, sd in NOISE.items():
            for rep in range(3):
                file = root / variant / f'{scenario}_rep_{rep}.csv'
                if not file.is_file():
                    rng = np.random.default_rng(424242 + rep)
                    n = len(original)
                    factor = pd.DataFrame(1.0, index=original.index, columns=RAW)
                    if 'common' in sd:
                        e = np.exp(sd['common'] * rng.standard_normal(n) - sd['common'] ** 2 / 2)
                        factor = factor.mul(e, axis=0)
                    else:
                        for block, cols in [('binder', BINDER), ('water', ['water']),
                                            ('aggregate', AGGREGATE), ('superplasticizer', ['superplasticizer'])]:
                            e = np.exp(sd[block] * rng.standard_normal(n) - sd[block] ** 2 / 2)
                            factor[cols] = factor[cols].mul(e, axis=0)
                    perturbed = original * factor
                    p = mean_prediction(store, args, variant, perturbed)
                    old.csv(file, old.frame(run, run.test, p))
                z = pd.read_csv(file).sort_values('row_index')
                rows.append({'variant': variant, 'scenario': scenario, 'replicate': rep,
                             'mean_abs_prediction_shift_mpa': float(np.mean(np.abs(z.predicted_mpa - clean))),
                             **old.bm.scores(z.actual_mpa, z.predicted_mpa)})
        rows.append({'variant': variant, 'scenario': 'clean', 'replicate': 0,
                     'mean_abs_prediction_shift_mpa': 0.0, **old.bm.scores(run.y[run.test], clean)})
    df = pd.DataFrame(rows)
    old.csv(root / 'correlated_noise_metrics.csv', df)
    old.write_json(root / 'note.json', {'scenarios': NOISE, 'labels': 'Original holdout labels retained.',
                                        'models': 'Existing final models, mean of seed models; no refitting.'})
    print(df.groupby(['variant', 'scenario'])[['rmse', 'mean_abs_prediction_shift_mpa']].mean().round(3), flush=True)


def sweeps(raw):
    """One-factor sweeps around every holdout recipe. Returns frame and labels."""
    frames, labels = [], []
    b = raw[BINDER].sum(axis=1)
    for f in [.85, .9, .95, 1.0, 1.05, 1.1, 1.15]:
        z = raw.copy()
        z['water'] = raw.water * f
        frames.append(z)
        labels += [('water_binder', f, i) for i in range(len(raw))]
    for delta in [0, .05, .10, .15, .20]:
        z = raw.copy()
        moved = np.minimum(delta * b, raw.cement - .2 * b)  # keep at least 20% cement in the binder
        moved = np.maximum(moved, 0)
        z['cement'] = raw.cement - moved
        z['fly_ash'] = raw.fly_ash + moved
        frames.append(z)
        labels += [('fly_ash_replacement', delta, i) for i in range(len(raw))]
    for f in [.9, .95, 1.0, 1.05, 1.1]:
        z = raw.copy()
        for c in BINDER + ['water', 'superplasticizer']:
            z[c] = raw[c] * f
        frames.append(z)
        labels += [('binder_content', f, i) for i in range(len(raw))]
    return pd.concat(frames, ignore_index=True), pd.DataFrame(labels, columns=['sweep', 'level', 'recipe'])


def physics(args, base):
    store = base_store(args, base)
    run = store.run
    root = Path(args.out) / 'physics'
    original = run.raw.iloc[run.test].reset_index(drop=True)
    grid, labels = sweeps(original)
    rows = []
    for variant in args.variants:
        file = root / f'{variant}_sweeps.csv'
        if not file.is_file():
            preds = []
            for s in args.seeds:
                parts = []
                for start in range(0, len(grid), len(original)):
                    chunk = grid.iloc[start:start + len(original)].reset_index(drop=True)
                    parts.append(final_predict(store, args, variant, s, chunk))
                preds.append(np.concatenate(parts))
            out = labels.copy()
            out['predicted_mpa'] = np.mean(preds, axis=0)
            old.csv(file, out)
        z = pd.read_csv(file)
        for sweep, part in z.groupby('sweep'):
            wide = part.pivot(index='recipe', columns='level', values='predicted_mpa').sort_index(axis=1)
            steps = np.diff(wide.to_numpy(), axis=1)
            rows.append({'variant': variant, 'sweep': sweep, 'recipes': len(wide),
                         'mean_change_over_range_mpa': float((wide.iloc[:, -1] - wide.iloc[:, 0]).mean()),
                         'share_decreasing_overall': float((wide.iloc[:, -1] < wide.iloc[:, 0]).mean()),
                         'share_monotone_decreasing': float((steps <= 0.25).all(axis=1).mean()),
                         'share_any_rise_above_1mpa': float((steps > 1.0).any(axis=1).mean())})
    df = pd.DataFrame(rows)
    old.csv(root / 'physics_summary.csv', df)
    print(df.round(3).to_string(index=False), flush=True)


def attribution(args, base):
    store = base_store(args, base)
    run = store.run
    root = Path(args.out) / 'attribution'
    original = run.raw.iloc[run.test].reset_index(drop=True)
    y = run.y[run.test]
    rows = []
    for variant in args.variants:
        clean = mean_prediction(store, args, variant, None)
        base_rmse = math.sqrt(np.mean((y - clean) ** 2))
        for block, cols in PERMUTATION_BLOCKS.items():
            for rep in range(5):
                tag = block.split(' ')[0]
                file = root / variant / f'{tag}_rep_{rep}.csv'
                if not file.is_file():
                    rng = np.random.default_rng(777 + rep)
                    perm = rng.permutation(len(original))
                    z = original.copy()
                    z[cols] = original[cols].to_numpy()[perm]
                    p = mean_prediction(store, args, variant, z)
                    old.csv(file, old.frame(run, run.test, p))
                p = pd.read_csv(file).sort_values('row_index').predicted_mpa.to_numpy()
                rows.append({'variant': variant, 'block': block, 'replicate': rep,
                             'delta_rmse_mpa': math.sqrt(np.mean((y - p) ** 2)) - base_rmse})
    df = pd.DataFrame(rows)
    old.csv(root / 'grouped_permutation_importance.csv', df)
    print(df.groupby(['variant', 'block']).delta_rmse_mpa.agg(['mean', 'std']).round(3), flush=True)


def cost(args, base):
    import psutil
    import torch
    root = Path(args.out) / 'cost'
    rows = []
    proc = psutil.Process()
    for variant in ['LinearSCM', 'Full']:
        file = root / f'{variant}.json'
        if file.is_file():
            rows.append(old.read(file))
            continue
        run = SimpleNamespace(**vars(base))
        run.out = root / ('L' if variant == 'LinearSCM' else 'F')
        store = FoundationStore(run, args, run.out / 'cc')
        config = final_config(args, variant)
        seed = args.seeds[0]
        if args.device == 'cuda':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        rss0 = proc.memory_info().rss
        begin = time.perf_counter()
        ex.fit_bundle(store, args, run.dev, config, seed, variant)
        p = ex.predict(store, args, run.dev, run.test, config, seed, variant)
        if args.device == 'cuda':
            torch.cuda.synchronize()
        info = {'variant': variant, 'seed': seed, 'config': config,
                'fit_and_predict_seconds_from_empty_cache': time.perf_counter() - begin,
                'core_context_fits': len(store.fit_audits),
                'gpu_peak_allocated_mb': float(torch.cuda.max_memory_allocated() / 2 ** 20) if args.device == 'cuda' else None,
                'process_rss_increase_mb': (proc.memory_info().rss - rss0) / 2 ** 20,
                'process_rss_mb': proc.memory_info().rss / 2 ** 20,
                'holdout_rmse': math.sqrt(float(np.mean((run.y[run.test] - p) ** 2))),
                'gpu': torch.cuda.get_device_name(0) if args.device == 'cuda' else None,
                'cpu': platform.processor(), 'ram_total_gb': psutil.virtual_memory().total / 2 ** 30,
                'tuning_excluded': 'Uses the recorded final configuration; inner tuning repeats this for 8 configurations x 3 inner folds.'}
        old.write_json(file, info)
        rows.append(info)
    # Recorded compute of the original nested run (sum of logged fit times).
    xr = Path(args.xcrg_out)
    core = [old.read(f).get('seconds', 0.) for f in (xr / 'core_cache').rglob('model.fit.json')]
    head = [old.read(f).get('head_fit_seconds', 0.) for f in (xr / 'bundle_cache').rglob('bundle.fit.json')]
    summary = {'fresh_runs': rows, 'original_run_core_fits': len(core), 'original_run_core_fit_seconds': float(np.sum(core)),
               'original_run_adapter_fits': len(head), 'original_run_adapter_fit_seconds': float(np.sum(head)),
               'torch': torch.__version__, 'cuda': torch.version.cuda, 'python': platform.python_version(),
               'platform': platform.platform(), 'checkpoint': old.read(Path(args.project) / 'CHECKPOINTS.json').get('xiaomi')}
    old.write_json(root / 'cost_summary.json', summary)
    print(json.dumps(summary, indent=1, default=str)[:3000], flush=True)


def export(args):
    out = Path(args.out)
    target = out.parent / (out.name + '_results.zip')
    import zipfile
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.rglob('*')):
            if path.is_file() and not any(p in path.parts for p in ['core_cache', 'bundle_cache', 'cc', 'ic']) \
                    and not path.name.endswith(('.lock', '.joblib', '.tmp')):
                z.write(path, str(path.relative_to(out)))
    print('Results ZIP: ' + str(target.resolve()), flush=True)


def main(project):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['lock', 'cv', 'noise', 'physics', 'attribution', 'cost', 'export', 'all'])
    ap.add_argument('--designs', default='composition,rowblock,source,neardup_rounding,neardup_batching')
    ap.add_argument('--variants', default='')
    ap.add_argument('--metadata', default=str(project / 'data/source_metadata.csv'))
    ap.add_argument('--data', default=str(project / 'data/scm_concrete.xlsx'))
    ap.add_argument('--clean-data', default='',
                    help='Audited data file in the original layout; cv/lock then use only this file.')
    ap.add_argument('--base-out', default=str(project / 'outputs/scm_2026_nomamba'))
    ap.add_argument('--xcrg-out', default=str(project / 'outputs/xiaomi_crg_v1'))
    ap.add_argument('--out', default=str(project / 'outputs/xiaomi_crg_revision'))
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    ap.add_argument('--checkpoint-root', default=str(project / 'model_cache'))
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--seeds', default='')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    args.project = str(project)
    if args.clean_data:
        args.clean_data = str(Path(args.clean_data).resolve())
        if args.stage not in ['lock', 'cv', 'export']:
            ap.error('--clean-data supports only the lock, cv and export stages.')
    for key in ['metadata', 'data', 'base_out', 'xcrg_out', 'out', 'checkpoint_root']:
        setattr(args, key, str(Path(getattr(args, key)).resolve()))
    if not Path(args.metadata).is_file():
        args.metadata = ''
    args.designs = [d for d in args.designs.split(',') if d]
    if not args.metadata and 'source' in args.designs:
        print('NOTE: data/source_metadata.csv not found; the source design is skipped.', flush=True)
        args.designs.remove('source')
    unknown = set(args.designs) - set(DESIGNS)
    if unknown:
        ap.error(f'Unknown designs: {unknown}')
    load = SimpleNamespace(base_out=args.base_out, out=args.out, data=args.data, metadata='')
    base = old.load_run(load, project)
    if args.clean_data:
        # Protocol (seeds, tuning grid) comes from the original run; records come from the audited file.
        cd = SimpleNamespace(data=args.clean_data, features='augmented', metadata='', group_column='', folds=5)
        df, x, y, groups, _, _ = old.bm.load_data(cd)
        raw = df.iloc[:, 1:9].copy(); raw.columns = old.bm.RAW; raw = old.raw_numeric(raw)
        base = SimpleNamespace(**vars(base))
        base.raw, base.x, base.y, base.groups = raw, x, y, groups
        base.dev, base.test, base.folds = np.arange(len(y)), np.array([], int), []
        args.data = args.clean_data
        print(f'Audited data: {len(y)} records from {args.clean_data}', flush=True)
    seeds = [int(s) for s in args.seeds.split(',')] if args.seeds else base.benchmark['seeds']
    args.seeds = seeds[:1] if args.smoke else seeds
    args.configs = old.choices(base)[:1] if args.smoke else old.choices(base)
    args.bootstrap = 2000
    Path(args.out).mkdir(parents=True, exist_ok=True)
    stages = ['lock', 'cv', 'noise', 'physics', 'attribution', 'cost', 'export'] if args.stage == 'all' else [args.stage]
    if any(s not in ['lock', 'export'] for s in stages):
        import torch
        if args.device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA is not available in the current Python environment.')
        from scm_checkpoints import checkpoint
        checkpoint('xiaomi', args.checkpoint_root)
    with old.output_lock(Path(args.out)), threadpool_limits(limits=args.jobs):
        old.write_json(Path(args.out) / 'environment.json', {
            'python': platform.python_version(), 'platform': platform.platform(), 'numpy': np.__version__,
            'pandas': pd.__version__, 'device': args.device, 'seeds': args.seeds, 'smoke': args.smoke})
        for stage in stages:
            print('\nSTAGE: ' + stage, flush=True)
            log = Path(args.out) / 'logs' / f'{stage}.log'
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open('a', encoding='utf-8') as stream:
                saved = sys.stdout
                sys.stdout = ex.Tee(saved, stream)
                try:
                    if stage == 'lock':
                        lock(args, base)
                    elif stage == 'cv':
                        args.variants = args.variants.split(',') if isinstance(args.variants, str) and args.variants else CV_VARIANTS
                        cv(args, base)
                    elif stage == 'export':
                        export(args)
                    else:
                        args.variants = INFER_VARIANTS
                        globals()[stage](args, base)
                finally:
                    sys.stdout = saved
