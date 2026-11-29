"""Stage 4b: conditional-probability maps P(merge<10 Gyr | M31 PM) and the
preposterior forecast for future M31 proper-motion measurements.

Map: Nadaraya-Watson kernel regression of the merger indicator on the M31 PM
(Gaussian kernel, bandwidth H), evaluated by binning on a fine grid and
Gaussian filtering numerator and denominator.

Preposterior: the 'true' PM is drawn from a current-knowledge distribution;
a future, independent measurement m ~ N(true, s_f^2 I) is simulated; the
updated probability is P_post(m) = int P(merge|x) N(x; m, s_f^2 I) dx (flat
prior, the future catalogue superseding the present one).
"""
import json
import os
import sys
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import truncnorm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_emulator import BOX   # noqa: E402

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
DX = 0.5          # grid spacing [uas/yr]
H = 2.5           # kernel bandwidth [uas/yr]

# current-knowledge distributions of the M31 PM (mean, sd) per component
PM_PRIORS = {
    "Salomon+21 (S25)": ((48.9, 10.5), (-36.9, 8.1)),
    "Wu+25 (W26)": ((45.9, 8.1), (-20.5, 6.6)),
    "vdM+19 HST+DR2": ((49.0, 11.0), (-38.0, 11.0)),
    # Rusterucci+24 favoured value; 90%-CL systematics converted to 1 sigma
    # (/1.645) and added in quadrature to the statistical errors
    "Rusterucci+24 stat+sys": ((46.9, float(np.hypot(11.7, 50.6 / 1.645))),
                               (-29.1, float(np.hypot(9.4, 35.6 / 1.645)))),
}
SIG_F = [8.0, 6.0, 4.0, 3.0, 2.0, 1.5, 1.0, 0.5, 0.0]


def build_map(tag):
    d = np.load(os.path.join(RES, f"emulator_{tag}.npz"))
    x, y = d["pmra_M31"], d["pmdec_M31"]
    z = (d["t_mw_m31"] <= 10.0).astype(float)
    ex = np.arange(BOX["pmra_M31"][0], BOX["pmra_M31"][1] + DX / 2, DX)
    ey = np.arange(BOX["pmdec_M31"][0], BOX["pmdec_M31"][1] + DX / 2, DX)
    num, _, _ = np.histogram2d(x, y, bins=[ex, ey], weights=z)
    den, _, _ = np.histogram2d(x, y, bins=[ex, ey])
    s = H / DX
    numf = gaussian_filter(num, s, mode="constant")
    denf = gaussian_filter(den, s, mode="constant")
    P = numf / np.maximum(denf, 1e-12)
    cx = 0.5 * (ex[1:] + ex[:-1])
    cy = 0.5 * (ey[1:] + ey[:-1])
    return cx, cy, P, denf, len(z)


def tn_draw(rng, m, s, n, trunc=2.0):
    return truncnorm.rvs(-trunc, trunc, loc=m, scale=s, size=n, random_state=rng)


def preposterior(cx, cy, P, prior, sig_f, n=20000, seed=1, trunc=2.0):
    """Bayesian pre-posterior: truth ~ p0 (truncated Gaussian), m ~ N(truth, sig_f^2),
    posterior ∝ p0(x) N(m; x, sig_f^2); P_post = E_post[pi(x)].  p0 and the
    likelihood are separable, so the grid sums factorise."""
    rng = np.random.default_rng(seed)
    (ma, sa), (md, sd) = prior
    ta, td = tn_draw(rng, ma, sa, n, trunc), tn_draw(rng, md, sd, n, trunc)
    interp = RegularGridInterpolator((cx, cy), P, bounds_error=False, fill_value=np.nan)
    # current-knowledge density on the grid (truncated Gaussians)
    p0a = truncnorm.pdf(cx, -trunc, trunc, loc=ma, scale=sa)
    p0d = truncnorm.pdf(cy, -trunc, trunc, loc=md, scale=sd)
    if sig_f == 0:
        post = interp(np.stack([ta, td], axis=1))
    else:
        mfa = ta + sig_f * rng.standard_normal(n)
        mfd = td + sig_f * rng.standard_normal(n)
        post = np.empty(n)
        for s0 in range(0, n, 2000):
            sl = slice(s0, s0 + 2000)
            Wa = p0a[None, :] * np.exp(-0.5 * ((cx[None, :] - mfa[sl, None]) / sig_f) ** 2)
            Wd = p0d[None, :] * np.exp(-0.5 * ((cy[None, :] - mfd[sl, None]) / sig_f) ** 2)
            num = np.einsum("na,ad,nd->n", Wa, P, Wd)
            den = Wa.sum(1) * Wd.sum(1)
            post[sl] = num / np.maximum(den, 1e-300)
    post = post[np.isfinite(post)]

    def H2(p):
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))

    p0 = float(np.mean(interp(np.stack([ta, td], axis=1))))
    return dict(sig_f=sig_f, P_prior=p0, mean_post=float(post.mean()),
                q05=float(np.percentile(post, 5)), q16=float(np.percentile(post, 16)),
                q50=float(np.median(post)), q84=float(np.percentile(post, 84)),
                q95=float(np.percentile(post, 95)),
                f_gt90=float(np.mean(post > 0.9)), f_lt10=float(np.mean(post < 0.1)),
                f_gt95=float(np.mean(post > 0.95)), f_lt05=float(np.mean(post < 0.05)),
                info_bits=float(H2(p0) - np.mean(H2(post))), H_prior=float(H2(p0)),
                var_frac=float(np.var(post) / (p0 * (1 - p0))))


if __name__ == "__main__":
    out = {}
    maps = {}
    for tag in ("W26", "S25"):
        if not os.path.exists(os.path.join(RES, f"emulator_{tag}.npz")):
            continue
        cx, cy, P, den, n = build_map(tag)
        maps[tag] = P
        np.savez_compressed(os.path.join(RES, f"pmap_{tag}.npz"), cx=cx, cy=cy, P=P, den=den)
        interp = RegularGridInterpolator((cx, cy), P)
        res = {"N_emulator": n, "central": {}, "forecast": {}}
        for name, pr in PM_PRIORS.items():
            res["central"][name] = float(interp([[pr[0][0], pr[1][0]]])[0])
            res["forecast"][name] = [preposterior(cx, cy, P, pr, s) for s in SIG_F]
        out[f"others={tag}"] = res
        print(f"== other inputs from {tag} prior (N={n})")
        for name, rows in res["forecast"].items():
            print(f"  {name}: P(central PM) = {res['central'][name]:.3f}")
            for r in rows:
                print(f"    sig_f={r['sig_f']:4.1f}  P_prior={r['P_prior']:.3f}  "
                      f"median={r['q50']:.3f} [{r['q05']:.3f},{r['q95']:.3f}]  "
                      f">0.9: {r['f_gt90']:.3f}  <0.1: {r['f_lt10']:.3f}  "
                      f"info={r['info_bits']:.3f}/{r['H_prior']:.3f} bits  varfrac={r['var_frac']:.3f}")
    json.dump(out, open(os.path.join(RES, "forecast.json"), "w"), indent=1)
