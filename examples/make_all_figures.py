"""
make_all_figures.py
===================

Regenerate every figure in ``images/`` from scratch.  Run from the repo root:

    python examples/make_all_figures.py

Each demo is self-contained and can also be run on its own.
"""

import os
import sys
import time

# make `import lse` work no matter where this is called from
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import concept_differential
import demo_2d_bend
import demo_3d_fold
import demo_coating
import demo_cylinder


def main() -> None:
    jobs = [
        ("concept figure", concept_differential.main),
        ("2-D bend", demo_2d_bend.main),
        ("3-D fold", demo_3d_fold.main),
        ("coating transfer", demo_coating.main),
        ("cylinder bend+twist", demo_cylinder.main),
    ]
    for name, fn in jobs:
        t = time.time()
        out = fn()
        if isinstance(out, list):
            out = ", ".join(os.path.basename(p) for p in out)
        else:
            out = os.path.basename(out)
        print(f"[{time.time() - t:5.1f}s] {name:22s} -> {out}")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
