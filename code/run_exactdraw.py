"""Check: integrate our model on the *same* Monte Carlo draws as the public S25
code (np.random.seed(k) before each truncnorm(...).rvs(N_s), parameters in the
S25 order), to separate sampling noise from model differences."""
import json
import os
import sys
import numpy as np
from scipy.stats import truncnorm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lgic import S25   # noqa: E402
from runner import run_theta   # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
ORDER = ["M_MW", "c_MW", "mu_M31", "pmra_M31", "pmdec_M31", "vlos_M31", "M_M31", "c_M31",
         "mu_LMC", "pmra_LMC", "pmdec_LMC", "vlos_LMC", "M_LMC", "c_LMC",
         "mu_M33", "pmra_M33", "pmdec_M33", "vlos_M33", "M_M33", "c_M33"]


def s25_draws(Ns, clip=2.0):
    th = {}
    for k, name in enumerate(ORDER):
        m, s = S25[name]
        np.random.seed(k)
        th[name] = truncnorm(-clip, clip, loc=m, scale=s).rvs(Ns)
    return th


out = {}
for Ns in (2500, 5000):
    th = s25_draws(Ns)
    for label, bodies in (("MW_M31", ("MW", "M31")), ("MW_M31_M33", ("MW", "M31", "M33")),
                          ("MW_M31_LMC", ("MW", "M31", "LMC")), ("all", ("MW", "M31", "M33", "LMC"))):
        res = run_theta(th, bodies=bodies, T=9.778)
        p = float(np.mean(res["t_mw_m31"] <= 9.778))
        out[f"Ns={Ns} {label}"] = p
        print(Ns, label, p, flush=True)
json.dump(out, open(os.path.join(OUT, "exactdraw.json"), "w"), indent=1)
