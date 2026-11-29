"""Appendix check: Sobol' indices from the first N/2 rows vs all N rows."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_sobol import indices
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
out = {}
for tag in ("S25", "W26"):
    raw = np.load(os.path.join(RES, f"sobol_raw_{tag}.npz"))
    names = list(raw["names"]); n = int(raw["n"])
    Y = (raw["t_mw_m31"] <= 10.0).astype(float)
    blocks = {k: Y[i * n:(i + 1) * n] for i, k in enumerate(names)}
    res = {}
    for key in ["ABg:M31 PM", "AB:pmdec_M31", "ABg:MW+M31 masses", "ABg:MW+M31 conc.", "AB:c_MW", "ABg:M33 all", "ABg:LMC all", "ABg:M31 PM+MW/M31 masses+conc."]:
        full = indices(blocks["A"], blocks["B"], blocks[key], nboot=200)
        half = indices(blocks["A"][: n // 2], blocks["B"][: n // 2], blocks[key][: n // 2], nboot=200)
        res[key] = dict(S_full=full["S"], S_half=half["S"], ST_full=full["ST"], ST_half=half["ST"])
        print(f"{tag} {key:34s} S {half['S']:+.3f} -> {full['S']:+.3f}   ST {half['ST']:.3f} -> {full['ST']:.3f}")
    out[tag] = res
json.dump(out, open(os.path.join(RES, "sobol_convergence.json"), "w"), indent=1)
