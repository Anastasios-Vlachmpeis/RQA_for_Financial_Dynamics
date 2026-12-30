# Studies

Self-contained research studies added after the initial `Research/` + `src/` layout.

## Convention

Create one numbered ASCII folder per study (no spaces, no Greek characters):

```text
studies/
  01_<slug>/
    README.md      # Research question, protocol summary, current verdict
    notebooks/     # Analysis & figure notebooks
    scripts/       # Entry-point runners (or import shared code from src/recplay/)
```

Write generated tables, figures, and checkpoints to `outputs/<study_slug>/{tables,figures,checkpoints}/` (gitignored).

Existing frozen studies in `src/{geobench,rqadesc,harrqa,condpred}` and `Research/` stay in place so their SHA-256 protocol freezes and fingerprinted caches remain valid.
