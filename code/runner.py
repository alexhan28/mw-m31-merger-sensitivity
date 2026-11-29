"""Parallel driver: integrates arrays of parameter vectors in chunks."""
import os
import sys
import numpy as np
from multiprocessing import get_context

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lgic import PARAMS, phase_space   # noqa: E402
from lgsim import simulate             # noqa: E402

NPROC = int(os.environ.get("LG_NPROC", "8"))


def _work(args):
    theta, bodies, kw = args
    M, c, pos, vel = phase_space(theta, bodies=bodies)
    return simulate(M, c, pos, vel, **kw)


def run_theta(theta, bodies=("MW", "M31", "M33", "LMC"), chunk=2500, **kw):
    n = len(theta[PARAMS[0]])
    jobs = []
    for s in range(0, n, chunk):
        sub = {k: v[s:s + chunk] for k, v in theta.items()}
        jobs.append((sub, bodies, kw))
    if len(jobs) == 1 or NPROC == 1:
        res = [_work(j) for j in jobs]
    else:
        with get_context("fork").Pool(min(NPROC, len(jobs))) as pool:
            res = pool.map(_work, jobs)
    keys = [k for k in res[0] if k != "sep"]
    out = {k: np.concatenate([r[k] for r in res]) for k in keys}
    if "sep" in res[0]:
        out["sep"] = np.concatenate([r["sep"] for r in res], axis=1)
    return out
