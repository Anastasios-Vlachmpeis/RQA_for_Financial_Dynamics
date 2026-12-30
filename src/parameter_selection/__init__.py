"""RQA-adjusted ML parameter selection methods for delay embedding (m, tau) and non-uniform lag sets L.

Modules:
  common      - Shared causal state builders, directional beta-divergences, CRPS/QLIKE analogue
                scoring, Newey-West 1-SE parsimony selection, and banded-Theiler RQA batch features.
  uniform_lags_by_prediction - Purged causal analogue kernel / k-NN CV over uniform (m, tau).
  add_lags_one_by_one        - Sequential forward non-uniform lag selection (2A analogue CV, 2B KSG CMI).
  ridge_and_surrogate_tests  - Shuffled-controlled closed-form Ridge (3A) & contiguous-IAAFT probe (3B).
  benchmarks  - Sequential synthetic and European rv5 validation runners.
  selfcheck   - Fast deterministic unit tests for every invariant.
"""
from parameter_selection import (
    add_lags_one_by_one,
    benchmarks,
    common,
    ridge_and_surrogate_tests,
    selfcheck,
    uniform_lags_by_prediction,
)

__all__ = [
    'add_lags_one_by_one',
    'benchmarks',
    'common',
    'ridge_and_surrogate_tests',
    'selfcheck',
    'uniform_lags_by_prediction',
]
