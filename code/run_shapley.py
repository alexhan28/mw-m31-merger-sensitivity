"""Stage 3: attribute the S25 -> W26 change in P(merger < 10 Gyr) to the five
input changes with an exact Shapley decomposition over all 2^5 = 32 hybrid
prior configurations.  Common random numbers: the same uniform deviates
(hence the same quantiles of every input) are used for every configuration,
so that differences between configurations are not dominated by MC noise."""
import itertools
import json
import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lgic import PARAMS, S25, W26, sample_prior   # noqa: E402
from runner import run_theta                       # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
N = int(os.environ.get("LG_N", "6000"))
T = 10.0

ING = {  # ingredient -> keys switched from S25 to W26 values
    "a: M31 mu_a* centre": [("pmra_M31", "mean")],
    "b: M31 mu_d centre": [("pmdec_M31", "mean")],
    "c: M31 PM errors": [("pmra_M31", "sd"), ("pmdec_M31", "sd")],
    "d: M33 PM": [("pmra_M33", "both"), ("pmdec_M33", "both")],
    "e: c_M31 prior": [("c_M31", "both")],
}
names = list(ING)


def hybrid(subset):
    pr = dict(S25)
    for ing in subset:
        for key, what in ING[ing]:
            m, s = pr[key]
            mw, sw = W26[key]
            if what == "mean":
                pr[key] = (mw, s)
            elif what == "sd":
                pr[key] = (m, sw)
            else:
                pr[key] = (mw, sw)
    return pr


rng = np.random.default_rng(777)
U = rng.uniform(size=(N, len(PARAMS)))
subsets = [frozenset(c) for r in range(len(names) + 1)
           for c in itertools.combinations(names, r)]
thetas = [sample_prior(hybrid(s), N, u01=U) for s in subsets]
big = {k: np.concatenate([th[k] for th in thetas]) for k in PARAMS}
res = run_theta(big, T=T)
Y = (res["t_mw_m31"] <= T).astype(float).reshape(len(subsets), N)
np.savez_compressed(os.path.join(OUT, "shapley_raw.npz"), Y=Y,
                    subsets=np.array([";".join(sorted(s)) for s in subsets]))


def shapley(Ymat):
    v = {s: Ymat[i].mean() for i, s in enumerate(subsets)}
    n = len(names)
    phi = {}
    for x in names:
        tot = 0.0
        for s in subsets:
            if x in s:
                continue
            w = math.factorial(len(s)) * math.factorial(n - len(s) - 1) / math.factorial(n)
            tot += w * (v[s | {x}] - v[s])
        phi[x] = tot
    return phi, v


phi, v = shapley(Y)
boots = []
for b in range(300):
    ix = rng.integers(0, N, N)
    boots.append([shapley(Y[:, ix])[0][x] for x in names])
boots = np.array(boots)
out = {"P_S25": v[frozenset()], "P_W26": v[frozenset(names)],
       "single_switch": {x: v[frozenset([x])] - v[frozenset()] for x in names},
       "leave_one_out": {x: v[frozenset(names)] - v[frozenset(names) - {x}] for x in names},
       "shapley": {x: phi[x] for x in names},
       "shapley_lo": dict(zip(names, np.percentile(boots, 2.5, axis=0))),
       "shapley_hi": dict(zip(names, np.percentile(boots, 97.5, axis=0))),
       "all_configs": {";".join(sorted(s)) or "S25": v[s] for s in subsets}, "N": N}
json.dump(out, open(os.path.join(OUT, "shapley.json"), "w"), indent=1)
print(json.dumps({k: out[k] for k in ["P_S25", "P_W26", "single_switch", "leave_one_out", "shapley"]}, indent=1))
