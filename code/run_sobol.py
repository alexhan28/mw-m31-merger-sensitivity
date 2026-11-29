"""Stage 2: variance-based (Sobol) global sensitivity analysis.

Saltelli (2002, 2010) radial design with a scrambled Sobol' sequence:
  A, B (N x k), AB_i = A with column(s) i taken from B.
Estimators: first order  S_i  = mean(f_B (f_ABi - f_A)) / V      (Saltelli 2010)
            total order  ST_i = mean((f_A - f_ABi)^2) / (2V)     (Jansen 1999)
Indices are computed for single inputs and for groups of inputs (closed
first-order index of a group = variance removed if the whole group were
known exactly).
usage: python run_sobol.py S25|W26 [log2N]
"""
import json
import os
import sys
import time
import numpy as np
from scipy.stats import qmc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lgic import PARAMS, S25, W26, sample_prior   # noqa: E402
from runner import run_theta                       # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
GROUPS = {
    "M31 PM": ["pmra_M31", "pmdec_M31"],
    "M31 dist+vlos": ["mu_M31", "vlos_M31"],
    "MW+M31 masses": ["M_MW", "M_M31"],
    "MW+M31 conc.": ["c_MW", "c_M31"],
    "M33 PM": ["pmra_M33", "pmdec_M33"],
    "M33 all": ["M_M33", "c_M33", "mu_M33", "pmra_M33", "pmdec_M33", "vlos_M33"],
    "LMC all": ["M_LMC", "c_LMC", "mu_LMC", "pmra_LMC", "pmdec_LMC", "vlos_LMC"],
    "M31 PM+MW/M31 masses": ["pmra_M31", "pmdec_M31", "M_MW", "M_M31"],
    "M31 PM+MW/M31 masses+conc.": ["pmra_M31", "pmdec_M31", "M_MW", "M_M31", "c_MW", "c_M31"],
}


def design(n_log2, seed):
    k = len(PARAMS)
    sob = qmc.Sobol(d=2 * k, scramble=True, seed=seed)
    U = sob.random_base2(n_log2)
    U = np.clip(U, 1e-9, 1 - 1e-9)
    A, B = U[:, :k], U[:, k:]
    mats = {"A": A, "B": B}
    for i, p in enumerate(PARAMS):
        m = A.copy()
        m[:, i] = B[:, i]
        mats["AB:" + p] = m
    for g, cols in GROUPS.items():
        m = A.copy()
        idx = [PARAMS.index(c) for c in cols]
        m[:, idx] = B[:, idx]
        mats["ABg:" + g] = m
    return mats


def indices(fA, fB, fAB, nboot=500, seed=0):
    rng = np.random.default_rng(seed)
    n = len(fA)

    def est(ix):
        a, b, ab = fA[ix], fB[ix], fAB[ix]
        V = np.var(np.concatenate([a, b]))
        if V == 0:
            return np.nan, np.nan
        return np.mean(b * (ab - a)) / V, 0.5 * np.mean((a - ab) ** 2) / V

    S, ST = est(np.arange(n))
    bs = np.array([est(rng.integers(0, n, n)) for _ in range(nboot)])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
    return dict(S=S, S_lo=lo[0], S_hi=hi[0], ST=ST, ST_lo=lo[1], ST_hi=hi[1])


def outputs(res, T):
    t = res["t_mw_m31"]
    return {"merge10": (t <= T).astype(float),
            "merge7": (t <= 7.0).astype(float),
            "tmerge_cens": np.minimum(t, T),
            "logdmin": np.log10(np.maximum(res["dmin"], 1.0))}


if __name__ == "__main__":
    tag = sys.argv[1]
    nlog2 = int(sys.argv[2]) if len(sys.argv) > 2 else 13
    prior = {"S25": S25, "W26": W26}[tag]
    T = 10.0
    mats = design(nlog2, seed={"S25": 101, "W26": 202}[tag])
    n = 2 ** nlog2
    names = list(mats)
    U = np.concatenate([mats[k] for k in names])
    t0 = time.time()
    theta = sample_prior(prior, len(U), u01=U)
    res = run_theta(theta, T=T)
    print(f"{tag}: {len(U)} integrations in {time.time()-t0:.0f}s", flush=True)
    raw = {k: v for k, v in res.items()}
    np.savez_compressed(os.path.join(OUT, f"sobol_raw_{tag}.npz"), names=np.array(names),
                        n=n, **raw)
    summary = {}
    for oname in ["merge10", "merge7", "tmerge_cens", "logdmin"]:
        Y = outputs(res, T)[oname]
        blocks = {k: Y[i * n:(i + 1) * n] for i, k in enumerate(names)}
        fA, fB = blocks["A"], blocks["B"]
        d = {"mean_A": float(fA.mean()), "mean_B": float(fB.mean()),
             "var": float(np.var(np.concatenate([fA, fB])))}
        for k in names[2:]:
            d[k] = {kk: float(vv) for kk, vv in indices(fA, fB, blocks[k]).items()}
        summary[oname] = d
    json.dump(summary, open(os.path.join(OUT, f"sobol_{tag}.json"), "w"), indent=1)
    s = summary["merge10"]
    print(tag, "P10 =", 0.5 * (s["mean_A"] + s["mean_B"]))
    for k in names[2:]:
        print(f"  {k:40s} S={s[k]['S']:+.3f} [{s[k]['S_lo']:+.3f},{s[k]['S_hi']:+.3f}]"
              f"  ST={s[k]['ST']:.3f} [{s[k]['ST_lo']:.3f},{s[k]['ST_hi']:.3f}]")
