"""Shared paths for the analysis scripts. All paths are relative to the repository root."""
import argparse
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [42, 17, 71, 101, 202]


def paths(description, extra=None):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument('--project', default=str(ROOT), help='Repository root (default: this repository).')
    ap.add_argument('--tables', default='', help='Output folder for tables (default: outputs/tables).')
    if extra:
        extra(ap)
    a = ap.parse_args()
    p = Path(a.project).resolve()
    t = Path(a.tables).resolve() if a.tables else p / 'outputs' / 'tables'
    t.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(
        args=a, project=p, tables=t,
        data=p / 'data' / 'scm_concrete.xlsx',
        base=p / 'outputs' / 'scm_2026_nomamba',           # reference configurations and split membership
        xcrg=p / 'outputs' / 'xiaomi_crg_v1',              # Xiaomi-CRG point, robustness, regime and uncertainty runs
        revision=p / 'outputs' / 'xiaomi_crg_revision',    # grouping designs, stress tests and cost profiling
        bench=p / 'outputs',                               # benchmark.py runs: outputs/main (Eng17) and outputs/main_raw (Raw8)
        classical=p / 'outputs' / 'classical',             # classical_locked_folds.py runs
    )
