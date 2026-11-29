"""
lgsim.py -- vectorised semi-analytic orbit model of the Local Group
(Milky Way, M31, M33, LMC), written independently from the published
description of Sawala et al. (2025, Nat. Astron. 9, 1206; "S25").

Model (as described in S25 Methods):
  * each galaxy = spherical NFW halo (M200, c), truncated at r200;
  * pairwise gravity with a constant softening length b (default 20 kpc);
  * Chandrasekhar dynamical friction (DF) inside r200 of the more massive
    ("host") halo, Coulomb logarithm ln(r/eps) with eps(r_s) of the
    satellite, NFW velocity dispersion from Zentner & Bullock (2003),
    acceleration shared between the pair in proportion to mass
    (momentum conserving, "proportional" scheme);
  * pairs closer than r_merge (default 20 kpc) are merged at their centre
    of mass; remnant mass = sum, concentration = that of the heavier;
  * kick-drift-kick leapfrog, dt = 1 Myr, centre-of-mass frame.

Units: kpc, Gyr, Msun.  Many Monte Carlo realisations are integrated
simultaneously with numpy (axis 0 = realisation).
"""
import numpy as np
from scipy.special import erf

G = 4.498502151469554e-06          # kpc^3 Gyr^-2 Msun^-1
KMS = 1.0227121650537077           # (kpc/Gyr) per (km/s)
H0 = 67.66                         # km/s/Mpc (Planck 2018) -> only sets r200
H0_GYR = H0 / 1000.0 * KMS         # 1/Gyr
RHO_CRIT = 3 * H0_GYR**2 / (8 * np.pi * G)   # Msun / kpc^3

NAMES = ["MW", "M31", "M33", "LMC"]
MW, M31, M33, LMC = 0, 1, 2, 3


def mfun(x):
    return np.log1p(x) - x / (1.0 + x)


def r200_of(M):
    return np.cbrt(3.0 * M / (4.0 * np.pi * 200.0 * RHO_CRIT))


class Halo:
    """Derived NFW quantities for arrays of (M200, c)."""

    def __init__(self, M, c):
        self.M = M
        self.c = c
        self.r200 = r200_of(np.maximum(M, 1.0))
        self.rs = self.r200 / c
        self.mc = mfun(c)
        self.rho0 = M / (4 * np.pi * self.rs**3 * self.mc)
        v200 = np.sqrt(G * np.maximum(M, 1.0) / self.r200)
        self.vmax = v200 * np.sqrt(0.216 * c / self.mc)
        # DF softening scale of a satellite with this halo (S25 Eq. 2)
        self.eps = np.where(self.rs >= 8.0, 2.2 * self.rs - 14.0, 0.45 * self.rs)

    def menc(self, r):
        x = np.minimum(r, self.r200) / self.rs
        return self.M * mfun(x) / self.mc

    def rho(self, r):
        x = r / self.rs
        return self.rho0 / (x * (1 + x) ** 2)

    def sigma(self, r):
        # Zentner & Bullock (2003) fit to the NFW 1D dispersion
        x = r / self.rs
        return self.vmax * 1.4393 * x**0.354 / (1 + 1.1756 * x**0.725)


PAIRS = [(i, j) for i in range(4) for j in range(i + 1, 4)]


def accelerations(pos, vel, M, c, b, df=True, df_scheme="proportional",
                  grav="plummer", s25_df=True, prof=None):
    """grav='plummer': Plummer-softened point masses (as in the public S25
    code); grav='nfw': point satellite in the truncated NFW potential of the
    other halo (enclosed mass), also softened.
    s25_df=True reproduces the public S25 implementation details: r>=10 kpc,
    v>=5 km/s floors, unclipped Coulomb logarithm, halo shape parameters
    (r_s, r200, Vmax) frozen at their initial values (prof)."""
    N, K, _ = pos.shape
    acc = np.zeros_like(pos)
    for i, j in PAIRS:
        Mi, Mj = M[:, i], M[:, j]
        both = (Mi > 0) & (Mj > 0)
        if not both.any():
            continue
        dx = np.where(both[:, None], pos[:, j] - pos[:, i], 0.0)   # guard: no NaN from removed bodies
        r2 = np.einsum("nk,nk->n", dx, dx)
        r = np.sqrt(r2)
        soft = (r2 + b * b) ** -1.5
        if grav == "plummer":
            gi = np.where(both, G * Mj * soft, 0.0)
            gj = np.where(both, G * Mi * soft, 0.0)
        else:
            hi = Halo(Mi, c[:, i])
            hj = Halo(Mj, c[:, j])
            gi = np.where(both, G * hj.menc(r) * soft, 0.0)   # pull on i towards j
            gj = np.where(both, G * hi.menc(r) * soft, 0.0)
        acc[:, i] += gi[:, None] * dx
        acc[:, j] -= gj[:, None] * dx
        if not df:
            continue
        # host = heavier member of the pair
        s_is_j = Mj <= Mi
        Mh = np.where(s_is_j, Mi, Mj)
        Ms = np.where(s_is_j, Mj, Mi)
        if prof is None:
            ch = np.where(s_is_j, c[:, i], c[:, j])
            cs = np.where(s_is_j, c[:, j], c[:, i])
            host = Halo(Mh, ch)
            sat = Halo(Ms, cs)
            h_r200, h_rs, h_vmax, h_mc = host.r200, host.rs, host.vmax, host.mc
            s_eps = sat.eps
        else:   # frozen initial shape parameters, current mass (S25 code)
            pick = lambda a: (np.where(s_is_j, a[:, i], a[:, j]), np.where(s_is_j, a[:, j], a[:, i]))
            h_r200, _ = pick(prof["r200"])
            h_rs, _ = pick(prof["rs"])
            h_vmax, _ = pick(prof["vmax"])
            h_mc, _ = pick(prof["mc"])
            _, s_eps = pick(prof["eps"])
        inside = both & (r < h_r200) & (Mh > Ms)
        if not inside.any():
            continue
        u = vel[:, j] - vel[:, i]
        sgn = np.where(s_is_j, 1.0, -1.0)
        vrel = sgn[:, None] * u                         # v_sat - v_host
        v = np.sqrt(np.einsum("nk,nk->n", vrel, vrel)) + 1e-12
        if s25_df:
            rr = np.maximum(r, 10.0)
            veff = np.maximum(v, 5.0 * KMS)
        else:
            rr = np.maximum(r, 1e-3)
            veff = v
        xh = rr / h_rs
        sig = h_vmax * 1.4393 * xh**0.354 / (1 + 1.1756 * xh**0.725)
        X = v / (np.sqrt(2.0) * sig)
        lnL = np.log(np.where(inside, rr / s_eps, 1.0))
        if not s25_df:
            lnL = np.maximum(lnL, 0.0)
        kern = erf(X) - 2 * X / np.sqrt(np.pi) * np.exp(-X * X)
        rho = Mh / (4 * np.pi * h_mc * rr * (rr + h_rs) ** 2)
        amag = 4 * np.pi * G**2 * Ms * rho * lnL * kern * v / veff**3
        amag = np.where(inside, amag, 0.0)
        aDF = -(amag / v)[:, None] * vrel               # on the relative motion
        Mt = np.where(inside, Mh + Ms, 1.0)
        if df_scheme == "proportional":
            fs, fh = Mh / Mt, Ms / Mt
        else:  # "hierarchical": only the satellite is decelerated
            fs, fh = np.ones_like(Mt), np.zeros_like(Mt)
        acc[:, j] += np.where(s_is_j, fs, -fh)[:, None] * aDF
        acc[:, i] += np.where(s_is_j, -fh, fs)[:, None] * aDF
    return acc


def simulate(M0, c0, pos0, vel0, T=10.0, dt=1e-3, b=20.0, r_merge=20.0,
             df=True, df_scheme="proportional", grav="plummer", s25_df=True,
             track_sep=False, sep_every=10):
    """Integrate N realisations. Returns dict of per-realisation outputs."""
    M = M0.astype(float).copy()
    c = c0.astype(float).copy()
    pos = pos0.astype(float).copy()
    vel = vel0.astype(float).copy()
    N, K = M.shape
    group = np.tile((1 << np.arange(K)).astype(np.int64), (N, 1))
    group[M <= 0] = 0
    t_mw_m31 = np.full(N, np.inf)
    t_mw_lmc = np.full(N, np.inf)
    t_m31_m33 = np.full(N, np.inf)
    # MW-M31 separation diagnostics (before their merger)
    peri1_t = np.full(N, np.nan)
    peri1_d = np.full(N, np.nan)
    dmin = np.full(N, np.inf)
    d_prev2 = np.full(N, np.nan)
    d_prev = np.full(N, np.nan)
    seps = []
    nsteps = int(round(T / dt))
    prof = None
    if s25_df:
        h0 = Halo(np.where(M > 0, M, 1.0), c)
        prof = dict(r200=h0.r200, rs=h0.rs, vmax=h0.vmax, mc=h0.mc, eps=h0.eps)
    kw = dict(df=df, df_scheme=df_scheme, grav=grav, s25_df=s25_df, prof=prof)
    acc = accelerations(pos, vel, M, c, b, **kw)
    rows = np.arange(N)

    def slot_of(bit):
        return np.argmax((group & bit) != 0, axis=1)

    for step in range(1, nsteps + 1):
        t = step * dt
        vel += 0.5 * dt * acc
        pos += dt * vel
        # --- mergers ---
        for i, j in PAIRS:
            alive = (M[:, i] > 0) & (M[:, j] > 0)
            if not alive.any():
                continue
            dx = pos[:, j] - pos[:, i]
            r = np.sqrt(np.einsum("nk,nk->n", dx, dx))
            m = alive & (r < r_merge)
            if not m.any():
                continue
            idx = np.nonzero(m)[0]
            Mi, Mj = M[idx, i], M[idx, j]
            Mt = Mi + Mj
            xc = (Mi[:, None] * pos[idx, i] + Mj[:, None] * pos[idx, j]) / Mt[:, None]
            vc = (Mi[:, None] * vel[idx, i] + Mj[:, None] * vel[idx, j]) / Mt[:, None]
            heavy_i = Mi >= Mj
            keep = np.where(heavy_i, i, j)
            kill = np.where(heavy_i, j, i)
            cn = np.where(heavy_i, c[idx, i], c[idx, j])
            gn = group[idx, i] | group[idx, j]
            M[idx, keep] = Mt
            pos[idx, keep] = xc
            vel[idx, keep] = vc
            c[idx, keep] = cn
            group[idx, keep] = gn
            M[idx, kill] = 0.0
            group[idx, kill] = 0
            # bookkeeping of merger times
            for bits, arr in ((0b0011, t_mw_m31), (0b1001, t_mw_lmc), (0b0110, t_m31_m33)):
                new = ((gn & bits) == bits) & np.isinf(arr[idx])
                arr[idx[new]] = t
        # --- MW-M31 separation (until merged) ---
        notm = np.isinf(t_mw_m31)
        sm, sa = slot_of(1), slot_of(2)
        d = np.linalg.norm(pos[rows, sa] - pos[rows, sm], axis=1)
        d = np.where(notm, d, np.nan)
        dmin = np.where(notm, np.minimum(dmin, d), dmin)
        is_min = notm & (d_prev < d_prev2) & (d_prev <= d) & (d_prev < 300.0) & np.isnan(peri1_t)
        peri1_t = np.where(is_min, t - dt, peri1_t)
        peri1_d = np.where(is_min, d_prev, peri1_d)
        d_prev2, d_prev = d_prev, d
        if track_sep and step % sep_every == 0:
            seps.append(d.copy())
        acc = accelerations(pos, vel, M, c, b, **kw)
        vel += 0.5 * dt * acc
    # realisations that merged before a resolved pericentre
    late = np.isnan(peri1_t) & np.isfinite(t_mw_m31)
    peri1_t[late] = t_mw_m31[late]
    peri1_d[late] = r_merge
    n_nonfinite = int((~np.isfinite(pos[M > 0])).sum())
    if n_nonfinite:
        raise FloatingPointError(f"{n_nonfinite} non-finite coordinates of surviving galaxies")
    out = dict(t_mw_m31=t_mw_m31, t_mw_lmc=t_mw_lmc, t_m31_m33=t_m31_m33,
               peri1_t=peri1_t, peri1_d=peri1_d, dmin=dmin)
    if track_sep:
        out["sep"] = np.array(seps)
    return out
