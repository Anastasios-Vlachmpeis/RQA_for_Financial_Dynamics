"""RQA-adjusted ML parameter selection methods for delay embedding (m, tau) and non-uniform lag sets L.

Modules:
  common      - Shared causal state builders, directional beta-divergences, CRPS/QLIKE analogue
                scoring, Newey-West 1-SE parsimony selection, and banded-Theiler RQA batch features.
  method1     - Method 1: Purged causal analogue kernel / k-NN cross-validation over uniform (m, tau).
  method2     - Method 2: Sequential forward non-uniform lag selection (2A analogue CV, 2B KSG CMI).
  method3     - Method 3: Shuffled-controlled closed-form Ridge (3A) & contiguous-IAAFT probe (3B).
  benchmarks  - Sequential synthetic and European rv5 validation runners.
  selfcheck   - Fast deterministic unit tests for every invariant.
"""
from rqaselect import benchmarks, common, method1, method2, method3, selfcheck

__all__ = ['benchmarks', 'common', 'method1', 'method2', 'method3', 'selfcheck']
