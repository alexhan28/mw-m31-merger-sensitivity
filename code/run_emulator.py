"""Stage 4a: conditional merger probability as a function of the M31 proper
motion, P(merge < 10 Gyr | mu_a*, mu_d), marginalised over all other inputs.
M31 PMs are drawn uniformly over a wide box; all other inputs from the prior
(S25 or W26 'other' priors).  The map is obtained afterwards by kernel
regression (forecast.py).
usage: python run_emulator.py S25|W26 [N]"""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lgic import S25, W26, sample_prior   # noqa: E402
from runner import run_theta              # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
BOX = {"pmra_M31": (-25.0, 120.0), "pmdec_M31": (-85.0, 25.0)}   # micro-arcsec/yr
# (wide enough to cover +-2 sigma of the Rusterucci et al. 2024 stat+sys prior)

if __name__ == "__main__":
    tag = sys.argv[1]
    N = max(int(sys.argv[2]) if len(sys.argv) > 2 else 0, 240000)
    prior = {"S25": S25, "W26": W26}[tag]
    rng = np.random.default_rng({"S25": 11, "W26": 22}[tag])
    theta = sample_prior(prior, N, rng=rng)
    for k, (lo, hi) in BOX.items():
        theta[k] = rng.uniform(lo, hi, N)
    t0 = time.time()
    res = run_theta(theta, T=10.0)
    print(f"{tag}: {N} integrations in {time.time()-t0:.0f}s", flush=True)
    np.savez_compressed(os.path.join(OUT, f"emulator_{tag}.npz"), **theta, **res)
