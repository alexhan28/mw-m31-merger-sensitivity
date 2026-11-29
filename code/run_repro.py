"""Stage 1: independent reproduction of S25 (Table of merger probabilities for
2-, 3- and 4-body models) and of the W26 fiducial result."""
import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lgic import S25, W26, S25_VDM19, sample_prior   # noqa: E402
from runner import run_theta              # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
N = int(os.environ.get("LG_N", "5000"))

configs = {
    "S25_MW_M31": (S25, ("MW", "M31")),
    "S25_MW_M31_M33": (S25, ("MW", "M31", "M33")),
    "S25_MW_M31_LMC": (S25, ("MW", "M31", "LMC")),
    "S25_all": (S25, ("MW", "M31", "M33", "LMC")),
    "W26_all": (W26, ("MW", "M31", "M33", "LMC")),
    "W26_MW_M31": (W26, ("MW", "M31")),
    "W26_MW_M31_M33": (W26, ("MW", "M31", "M33")),
    "W26_MW_M31_LMC": (W26, ("MW", "M31", "LMC")),
    "VDM19_MW_M31": (S25_VDM19, ("MW", "M31")),
    "VDM19_MW_M31_M33": (S25_VDM19, ("MW", "M31", "M33")),
    "VDM19_MW_M31_LMC": (S25_VDM19, ("MW", "M31", "LMC")),
    "VDM19_all": (S25_VDM19, ("MW", "M31", "M33", "LMC")),
}
which = sys.argv[1:] or list(configs)
T = float(os.environ.get("LG_T", "10.0"))
GRAV = os.environ.get("LG_GRAV", "plummer")
summary = {}
for name in which:
    prior, bodies = configs[name]
    t0 = time.time()
    theta = sample_prior(prior, N, rng=12345)
    out = run_theta(theta, bodies=bodies, T=T, grav=GRAV)
    t = out["t_mw_m31"]
    p10 = float(np.mean(t <= T))
    p5 = float(np.mean(t <= 5.0))
    med = float(np.median(t[np.isfinite(t)])) if np.isfinite(t).any() else None
    se = float(np.sqrt(p10 * (1 - p10) / N))
    name = name + f"_T{T:g}_{GRAV}"
    summary[name] = dict(N=N, T=T, grav=GRAV, P10=p10, P10_se=se, P5=p5, median_tmerge=med,
                         P_lmc_mw=float(np.mean(np.isfinite(out["t_mw_lmc"]))),
                         med_lmc_mw=float(np.median(out["t_mw_lmc"][np.isfinite(out["t_mw_lmc"])]))
                         if np.isfinite(out["t_mw_lmc"]).any() else None,
                         P_m33_m31=float(np.mean(np.isfinite(out["t_m31_m33"]))),
                         med_peri1_t=float(np.nanmedian(out["peri1_t"])),
                         med_peri1_d=float(np.nanmedian(out["peri1_d"])),
                         runtime_s=time.time() - t0)
    np.savez_compressed(os.path.join(OUT, f"repro_{name}.npz"),
                        **{k: v for k, v in theta.items()}, **out)
    print(name, json.dumps(summary[name]), flush=True)

path = os.path.join(OUT, "repro_summary.json")
old = json.load(open(path)) if os.path.exists(path) else {}
old.update(summary)
json.dump(old, open(path, "w"), indent=1)
