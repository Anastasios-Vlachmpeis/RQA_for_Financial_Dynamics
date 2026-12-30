"""Unified self-check runner for core RecPlay packages.

Run from repo root:
    PYTHONPATH=src python tests/test_selfchecks.py
or (after `pip install -e .`):
    pytest tests/test_selfchecks.py
"""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = str(ROOT / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)


def test_recplay_selfcheck():
    mod = importlib.import_module("recplay.selfcheck")
    results = mod.run()
    failed = [name for name, ok in results.items() if not ok]
    assert not failed, f"recplay.selfcheck failed: {failed}"


def test_learned_beta_plots_selfcheck():
    try:
        import torch  # noqa: F401
    except ImportError:
        return
    mod = importlib.import_module("learned_beta_plots.selfcheck")
    results = mod.run()
    failed = [name for name, ok in results.items() if not ok]
    assert not failed, f"learned_beta_plots.selfcheck failed: {failed}"


def test_parameter_selection_selfcheck():
    try:
        import torch  # noqa: F401
    except ImportError:
        return
    mod = importlib.import_module("parameter_selection.selfcheck")
    results = mod.run()
    failed = [name for name, ok in results.items() if not ok]
    assert not failed, f"parameter_selection.selfcheck failed: {failed}"


if __name__ == "__main__":
    for fn in (test_recplay_selfcheck, test_learned_beta_plots_selfcheck, test_parameter_selection_selfcheck):
        fn()
        print("ok  ", fn.__name__)
