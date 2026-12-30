"""Run the geometry benchmark with two-direction β plots. Everything except the plots comes from the frozen geobench
code. Use an output folder of its own: finished pieces are skipped if their file exists.

    python -m geobench_twoway.run <repo_root> <out_dir> sim [condition index ...]
    python -m geobench_twoway.run <repo_root> <out_dir> dev [market ...]        development folds, 2003-2014 only"""
import sys
from pathlib import Path

import torch

from geobench import phase_a, phase_b, sim
from geobench_twoway import arms

phase_a.arms = phase_b.arms = arms                        # the only change to the frozen code


def main(root, out, part, which):
    if part == 'sim':
        out = out / 'phase_a'
        out.mkdir(parents=True, exist_ok=True)
        for ci in [int(c) for c in which] or range(len(sim.CONDITIONS)):
            phase_a.run_condition(ci, out, 'shape')
    elif part == 'dev':
        out = out / 'phase_b'
        out.mkdir(parents=True, exist_ok=True)
        panel = phase_b.load(root, (2003, 2014))
        for symbol in which or phase_b.SYMBOLS:
            phase_b.run_market(symbol, panel, out, 'dev')
    else:
        raise ValueError(part)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4:])
