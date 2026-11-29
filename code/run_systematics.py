"""Stage 5: model-structure and numerical checks.  Each variant changes one
modelling choice relative to the baseline (S25 model, T = 10 Gyr); common
random numbers are used across variants for each prior."""
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lgic import PARAMS, S25, W26, sample_prior, RADEC   # noqa: E402
import lgic                                               # noqa: E402
from runner import run_theta                              # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
N = int(os.environ.get("LG_N", "4000"))

VARIANTS = {
    "baseline": {},
    "dt = 0.5 Myr": {"dt": 5e-4},
    "softening b = 10 kpc": {"b": 10.0},
    "softening b = 30 kpc": {"b": 30.0},
    "merger radius 10 kpc": {"r_merge": 10.0},
    "merger radius 30 kpc": {"r_merge": 30.0},
    "hierarchical DF": {"df_scheme": "hierarchical"},
    "clipped lnL, evolving haloes": {"s25_df": False},
    "no dynamical friction": {"df": False},
    "NFW enclosed-mass gravity": {"grav": "nfw"},
    "NFW gravity, clipped lnL": {"grav": "nfw", "s25_df": False},
}
SAMPLING = {"no truncation (8 sigma)": 8.0, "truncation 1 sigma": 1.0}

results = {}
for tag, prior in (("S25", S25), ("W26", W26)):
    rng = np.random.default_rng(31415)
    U = rng.uniform(size=(N, len(PARAMS)))
    theta = sample_prior(prior, N, u01=U)
    base = None
    for vname, kw in VARIANTS.items():
        res = run_theta(theta, T=10.0, **kw)
        y = (res["t_mw_m31"] <= 10.0).astype(float)
        if base is None:
            base = y
        d = y - base
        results[f"{tag} | {vname}"] = dict(
            P10=float(y.mean()), se=float(np.sqrt(y.var() / N)),
            dP=float(d.mean()), dP_se=float(d.std() / np.sqrt(N)),
            med_t=float(np.median(res["t_mw_m31"][np.isfinite(res["t_mw_m31"])]))
            if np.isfinite(res["t_mw_m31"]).any() else None,
            P_lmc=float(np.mean(np.isfinite(res["t_mw_lmc"]))),
            med_t_lmc=float(np.median(res["t_mw_lmc"][np.isfinite(res["t_mw_lmc"])]))
            if np.isfinite(res["t_mw_lmc"]).any() else None)
        print(tag, vname, results[f"{tag} | {vname}"], flush=True)
    for sname, tr in SAMPLING.items():
        th = sample_prior(prior, N, u01=U, trunc=tr)
        res = run_theta(th, T=10.0)
        y = (res["t_mw_m31"] <= 10.0).astype(float)
        results[f"{tag} | {sname}"] = dict(P10=float(y.mean()), se=float(np.sqrt(y.var() / N)))
        print(tag, sname, results[f"{tag} | {sname}"], flush=True)
    # LMC kinematic centre instead of SIMBAD centre
    old = RADEC["LMC"]
    lgic.RADEC["LMC"] = (78.76, -69.19)
    res = run_theta(theta, T=10.0)
    lgic.RADEC["LMC"] = old
    y = (res["t_mw_m31"] <= 10.0).astype(float)
    results[f"{tag} | LMC kinematic centre"] = dict(P10=float(y.mean()), dP=float((y - base).mean()),
                                                    dP_se=float((y - base).std() / np.sqrt(N)))
    print(tag, "LMC centre", results[f"{tag} | LMC kinematic centre"], flush=True)
json.dump(results, open(os.path.join(OUT, "systematics.json"), "w"), indent=1)
