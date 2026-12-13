"""Paired group-bootstrap contrasts for the four grouping designs on all records (Table 13)."""
import numpy as np, pandas as pd
from common import paths

_p = paths(__doc__)
R = str(_p.tables) + '/'
G = str(_p.revision / 'cv') + '/'
C = str(_p.classical) + '/'
L = str(_p.revision / 'locks') + '/'
SH = {'composition': 'comp', 'neardup_rounding': 'ndr', 'neardup_batching': 'ndb', 'rowblock': 'rb'}
CL = {'composition': ['composition'], 'neardup_rounding': ['neardup_rounding'],
      'neardup_batching': ['neardup_batching'], 'rowblock': ['rowblock']}
SEEDS = [42, 17, 71, 101, 202]
XV = ['Full', 'LinearSCM', 'SplineSCM', 'Raw8']
CM = ['CatBoost', 'XGBoost', 'LightGBM', 'ExtraTrees', 'RandomForest', 'MLP', 'Ridge']


def load_x(design, v):
    out = []
    for s in SEEDS:
        z = pd.read_csv(f'{G}{SH[design]}/{v}/oof_seed_{s}.csv').sort_values('row_index').reset_index(drop=True)
        out.append(z)
    return out


def load_c(design, m):
    for d in CL[design]:
        try:
            return [pd.read_csv(f'{C}{d}/{m}/oof_seed_{s}.csv').sort_values('row_index').reset_index(drop=True)
                    for s in SEEDS]
        except FileNotFoundError:
            continue
    raise FileNotFoundError(design + m)


rows, summ, folds = [], [], []
for design in SH:
    lock = pd.read_csv(f'{L}{design}_folds.csv').sort_values('row_index').reset_index(drop=True)
    P = {v: load_x(design, v) for v in XV}
    P.update({m: load_c(design, m) for m in CM})
    y = P['Full'][0].actual_mpa.to_numpy()
    for k, zz in P.items():
        for z in zz:
            assert (z.row_index.values == lock.row_index.values).all() and np.allclose(z.actual_mpa.values, y)
    g = lock.group.to_numpy(); fold = lock.outer_fold.to_numpy()
    u, inv = np.unique(g, return_inverse=True)
    rng = np.random.default_rng(98765)
    W = np.array([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(2000)])[:, inv]
    den = W.sum(1)
    pred = {k: np.asarray([z.predicted_mpa.to_numpy() for z in zz]) for k, zz in P.items()}

    def stat(k):
        sq = (pred[k] - y) ** 2
        return np.sqrt(sq.mean(1)).mean(), np.sqrt((W @ sq.T) / den[:, None]).mean(1)

    st = {k: stat(k) for k in pred}
    for k in pred:
        sq = (pred[k] - y) ** 2
        summ.append({'design': design, 'model': k, 'rmse': st[k][0], 'rmse_sd': np.sqrt(sq.mean(1)).std(ddof=1),
                     'groups': len(u)})
        for f in range(5):
            m = fold == f
            folds.append({'design': design, 'model': k, 'fold': f, 'rmse': np.sqrt(((pred[k][:, m] - y[m]) ** 2).mean(1)).mean()})
    best_c = min(CM, key=lambda k: st[k][0])
    pairs = [('Full', 'LinearSCM'), ('Full', 'Raw8'), ('Full', 'SplineSCM'), ('Full', best_c), ('LinearSCM', best_c)]
    for a, b in pairs:
        diff = st[a][1] - st[b][1]; lo, hi = np.quantile(diff, [.025, .975])
        p = min(1., 2 * min((diff >= 0).mean(), (diff <= 0).mean()))
        rows.append({'design': design, 'model': a, 'reference': b, 'delta': st[a][0] - st[b][0], 'ci_low': lo,
                     'ci_high': hi, 'p_boot': p, 'groups': len(u)})
o = pd.DataFrame(rows)
o['p_holm'] = np.nan
for d in o.design.unique():  # Holm over the five contrasts within each design
    m = o.design == d; p = o.loc[m, 'p_boot'].values; order = np.argsort(p); adj = np.empty_like(p); run = 0
    for r, i in enumerate(order):
        run = max(run, min(1, (len(p) - r) * p[i])); adj[i] = run
    o.loc[m, 'p_holm'] = adj
o.to_csv(R + 'design_contrasts.csv', index=False)
s = pd.DataFrame(summ); s.to_csv(R + 'design_summary.csv', index=False)
f = pd.DataFrame(folds); f.to_csv(R + 'design_folds.csv', index=False)
print(s.pivot(index='model', columns='design', values='rmse').round(3).to_string())
print(o.round(4).to_string(index=False))
fw = f.pivot_table(index=['design', 'fold'], columns='model', values='rmse')
print((fw.Full < fw.LinearSCM).groupby('design').sum())
print(fw[['Full', 'LinearSCM', 'CatBoost']].round(2).to_string())
