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


def test_diffrp_selfcheck():
    try:
        import torch  # noqa: F401
    except ImportError:
        return
    mod = importlib.import_module("diffrp.selfcheck")
    results = mod.run()
    failed = [name for name, ok in results.items() if not ok]
    assert not failed, f"diffrp.selfcheck failed: {failed}"


if __name__ == "__main__":
    for fn in (test_recplay_selfcheck, test_diffrp_selfcheck):
        fn()
        print("ok  ", fn.__name__)
