"""Entry point for the audit and ablation add-ons; run python addons/run_scm_addons.py --help."""
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / 'addons'))

from scm_addon.workflow import main

if __name__ == '__main__':
    try:
        main(PROJECT)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit('ERROR: ' + str(exc)) from None
