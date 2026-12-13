"""Write a synthetic dataset in the layout expected by the code.

The real dataset (1,006 records compiled from 65 published studies) is not distributed with this
repository. This script writes random mixtures with the same ten columns and Excel layout, so that every
stage can be run end to end. The strengths follow a simple water-to-binder relation with noise and carry
no information about real concrete; results obtained with this file must not be compared with the paper.

Usage: python data/make_synthetic_data.py [--records 400] [--out data/scm_concrete.xlsx] [--force]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ['Mix ID', 'Cement(kg/m3)', 'Water(kg/m3)', 'Coarse aggregate(kg/m3)', 'Fine aggregate(kg/m3)',
           'FA (kg/m3)', 'SF (kg/m3)', 'GGBFS (kg/m3)', 'SP (kg/m3)', 'Cylinder compressive strength (MPa)']


def synthesize(n, seed):
    rng = np.random.default_rng(seed)
    n_recipes = int(n * 0.9)
    binder = rng.uniform(300, 550, n_recipes)
    scm_share = rng.choice([0.0, 0.1, 0.2, 0.3, 0.4, 0.5], n_recipes, p=[.25, .15, .2, .2, .1, .1])
    split = rng.dirichlet([1, 0.4, 1], n_recipes) * (rng.random((n_recipes, 3)) < [0.6, 0.3, 0.5])
    split[split.sum(1) == 0, 0] = 1.0
    split = split / split.sum(1, keepdims=True)
    scm = binder[:, None] * scm_share[:, None] * split
    cement = binder - scm.sum(1)
    wb = rng.uniform(0.28, 0.65, n_recipes)
    water = wb * binder
    sp = np.where(wb < 0.45, rng.uniform(0.005, 0.02, n_recipes) * binder, 0.0)
    fine = rng.uniform(600, 900, n_recipes)
    coarse = rng.uniform(800, 1150, n_recipes)
    recipes = np.c_[cement, water, coarse, fine, scm, sp].round(1)
    index = np.r_[np.arange(n_recipes), rng.integers(0, n_recipes, n - n_recipes)]   # repeated recipes
    x = recipes[index]
    b = x[:, 0] + x[:, 4:7].sum(1)
    w_b = x[:, 1] / b
    efficiency = (x[:, 0] + 0.4 * x[:, 4] + 2.0 * x[:, 5] + 0.9 * x[:, 6]) / b
    strength = 100.0 * np.exp(-2.3 * w_b) * (0.6 + 0.5 * efficiency) * rng.lognormal(0, 0.08, n)
    frame = pd.DataFrame(x, columns=COLUMNS[1:9])
    frame.insert(0, COLUMNS[0], [f'SYN-{i + 1:04d}' for i in range(n)])
    frame[COLUMNS[9]] = np.clip(strength, 5, None).round(2)
    return frame


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--records', type=int, default=400)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--out', default=str(Path(__file__).resolve().parent / 'scm_concrete.xlsx'))
    ap.add_argument('--force', action='store_true', help='Overwrite an existing file.')
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and not a.force:
        raise SystemExit(f'{out} exists; use --force to overwrite it.')
    frame = synthesize(a.records, a.seed)
    banner = pd.DataFrame([[''] + ['Inputs'] + [''] * 7 + ['Output'], COLUMNS])   # two header rows as in the original file
    body = pd.DataFrame(frame.to_numpy())
    pd.concat([banner, body], ignore_index=True).to_excel(out, header=False, index=False)
    print(f'Synthetic dataset written: {out} ({len(frame)} records, {frame.iloc[:, 1:9].drop_duplicates().shape[0]} recipes)')


if __name__ == '__main__':
    main()
