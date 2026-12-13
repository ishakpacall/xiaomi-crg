"""Summary of the grouping-design, stress-test, attribution and cost results.
Usage: python analysis/revision_summary.py [outputs/xiaomi_crg_revision]
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'outputs' / 'xiaomi_crg_revision'
OUT = ROOT / 'outputs' / 'tables'; OUT.mkdir(parents=True, exist_ok=True)
CL = ROOT / 'outputs' / 'classical'; seeds = [42, 17, 71, 101, 202]


def rmse(z):
    return float(np.sqrt(((z.actual_mpa - z.predicted_mpa) ** 2).mean()))


def oof(design, variant):
    fs = sorted((R / 'cv' / design / variant).glob('oof_seed_*.csv'))
    return [pd.read_csv(f).sort_values('row_index') for f in fs]


def boot(design, a, b, groups_from, reps=2000):
    A, B = oof(design, a), oof(design, b)
    y = A[0].actual_mpa.to_numpy(); g = groups_from
    u, inv = np.unique(g, return_inverse=True)
    rng = np.random.default_rng(98765)
    W = np.array([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(reps)])[:, inv]
    den = W.sum(1)
    def e(L):
        sq = (np.array([z.predicted_mpa.to_numpy() for z in L]) - y) ** 2
        return np.sqrt(sq.mean(1)).mean(), np.sqrt((W @ sq.T) / den[:, None]).mean(1)
    fa, fb = e(A); ga, gb = e(B); d = fb - gb
    return fa - ga, *np.quantile(d, [.025, .975])


rows = []
LONG = {'comp': 'composition', 'src': 'source', 'rb': 'rowblock', 'ndr': 'neardup_rounding', 'ndb': 'neardup_batching'}
designs = [d.name for d in (R / 'cv').iterdir() if d.is_dir()]
for d in designs:
    lock = pd.read_csv(R / 'locks' / f'{LONG.get(d, d)}_folds.csv').sort_values('row_index')
    for v in ['Raw8', 'LinearSCM', 'SplineSCM', 'Full']:
        if not (R / 'cv' / d / v).exists():
            continue
        L = oof(d, v); r = [rmse(z) for z in L]
        mae = [float(np.mean(np.abs(z.actual_mpa - z.predicted_mpa))) for z in L]
        rows.append({'design': LONG.get(d, d), 'model': v, 'rmse_mean': np.mean(r), 'rmse_sd': np.std(r, ddof=1) if len(r) > 1 else 0., 'mae': np.mean(mae), 'seeds': len(r)})
    if (CL / LONG.get(d, d)).exists():
        sm = pd.read_csv(CL / LONG.get(d, d) / 'seed_metrics.csv')
        for m, z in sm[sm.kind == 'cv'].groupby('model'):
            rows.append({'design': LONG.get(d, d), 'model': m + ' (Eng17)', 'rmse_mean': z.rmse.mean(), 'rmse_sd': z.rmse.std(), 'mae': z.mae.mean()})
    if (R / 'cv' / d / 'Full').exists() and (R / 'cv' / d / 'LinearSCM').exists():
        delta, lo, hi = boot(d, 'Full', 'LinearSCM', lock.group.to_numpy())
        print(f'{d}: Full - LinearSCM = {delta:.3f} [{lo:.3f}, {hi:.3f}] (cluster = design groups)')
t = pd.DataFrame(rows); t.to_csv(OUT / 'cv_designs.csv', index=False)
print(t.pivot_table(index='model', columns='design', values='rmse_mean').round(3).to_string())
for f in ['noise/correlated_noise_metrics.csv', 'physics/physics_summary.csv', 'attribution/grouped_permutation_importance.csv',
          'cost/cost_summary.json', 'locks/fold_summary.csv']:
    p = R / f
    print('\n##', f)
    if not p.exists():
        print('missing'); continue
    if p.suffix == '.json':
        print(json.dumps(json.load(open(p)), indent=1)[:2500])
    else:
        z = pd.read_csv(p)
        if 'replicate' in z and 'scenario' in z:
            print(z.groupby(['variant', 'scenario'])[['rmse', 'mean_abs_prediction_shift_mpa']].mean().round(3).to_string())
        elif 'block' in z:
            print(z.groupby(['variant', 'block']).delta_rmse_mpa.agg(['mean', 'std']).round(3).to_string())
        else:
            print(z.round(3).to_string(index=False))
