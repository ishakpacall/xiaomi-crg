"""Grouping designs, stress tests and cost profiling for Xiaomi-CRG. See README.md."""
from pathlib import Path
import sys
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / 'addons'))
sys.path.insert(0, str(PROJECT / 'xiaomi_research'))
from xcrg.revision import main

if __name__ == '__main__':
    try:
        main(PROJECT)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise SystemExit('ERROR: ' + str(exc)) from None
