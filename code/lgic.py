"""
lgic.py -- observables, priors and conversion of heliocentric observables to
centre-of-mass phase-space initial conditions.

Parameter vector (20 inputs, all independent truncated Gaussians):
  M_MW, M_M31, M_M33, M_LMC          [Msun]   (M200)
  c_MW, c_M31, c_M33, c_LMC
  mu_M31, mu_M33, mu_LMC             [mag]    distance moduli
  pmra_M31, pmdec_M31, pmra_M33, pmdec_M33, pmra_LMC, pmdec_LMC   [uas/yr]
  vlos_M31, vlos_M33, vlos_LMC       [km/s]   heliocentric
"""
import numpy as np
from scipy.stats import truncnorm
import astropy.units as u
from astropy.coordinates import (SkyCoord, Galactocentric, ICRS,
                                 CartesianDifferential)
from lgsim import KMS

PARAMS = ["M_MW", "M_M31", "M_M33", "M_LMC",
          "c_MW", "c_M31", "c_M33", "c_LMC",
          "mu_M31", "mu_M33", "mu_LMC",
          "pmra_M31", "pmdec_M31", "pmra_M33", "pmdec_M33",
          "pmra_LMC", "pmdec_LMC",
          "vlos_M31", "vlos_M33", "vlos_LMC"]

# Sky positions (ICRS, deg): SIMBAD centres (as resolved by name in the
# public S25 code).  Alternative LMC kinematic centre (Kallivayalil et al.
# 2013): (78.76, -69.19).
RADEC = {"M31": (10.68470833, 41.26875), "M33": (23.46206906, 30.66017511),
         "LMC": (80.89416667, -69.75611111)}

# Fiducial priors of Sawala et al. (2025) Extended Data Table 1
# (mean, sigma); masses in Msun, PMs in micro-arcsec/yr.
S25 = {
    "M_MW": (1.0e12, 0.2e12), "M_M31": (1.3e12, 0.4e12),
    "M_M33": (3.0e11, 1.0e11), "M_LMC": (1.5e11, 0.5e11),
    "c_MW": (10, 2), "c_M31": (10, 2), "c_M33": (10, 2), "c_LMC": (10, 2),
    "mu_M31": (24.407, 0.032), "mu_M33": (24.67, 0.07), "mu_LMC": (18.477, 0.026),
    "pmra_M31": (48.9, 10.5), "pmdec_M31": (-36.9, 8.1),
    "pmra_M33": (31.0, 19.0), "pmdec_M33": (-29.0, 16.0),
    "pmra_LMC": (1910.0, 20.0), "pmdec_LMC": (229.0, 47.0),
    "vlos_M31": (-301.0, 1.0), "vlos_M33": (-179.2, 1.8), "vlos_LMC": (262.2, 3.4),
}

# Wu et al. (2026, ApJL, arXiv:2603.22863) Table 1: differs from S25 in
# M31 PM (Wu et al. 2025, A&A 701, A265), M33 PM (Wu+2025 combined with
# VLBA, Brunthaler et al. 2005) and c_M31.
W26 = dict(S25)
W26.update({"c_M31": (15.0, 2.5),
            "pmra_M31": (45.9, 8.1), "pmdec_M31": (-20.5, 6.6),
            "pmra_M33": (30.6, 5.7), "pmdec_M33": (19.0, 5.7)})

# S25 alternative: HST + Gaia DR2 weighted M31 PM (van der Marel et al. 2019)
S25_VDM19 = dict(S25)
S25_VDM19.update({"pmra_M31": (49.0, 11.0), "pmdec_M31": (-38.0, 11.0)})

# Solar parameters used by S25 / W26
GC_FRAME = Galactocentric(galcen_coord=ICRS(ra=266.4051 * u.deg, dec=-28.936175 * u.deg),
                          galcen_distance=8.122 * u.kpc,
                          galcen_v_sun=CartesianDifferential([12.9, 245.6, 7.78] * u.km / u.s),
                          z_sun=20.8 * u.pc)


def sample_prior(prior, n, rng=None, trunc=2.0, u01=None):
    """Draw n samples (dict of arrays). If u01 (n x 20 in (0,1)) is given it is
    mapped through the truncated-normal inverse CDF (used for Sobol designs)."""
    rng = np.random.default_rng(rng)
    out = {}
    for k, name in enumerate(PARAMS):
        m, s = prior[name]
        if s == 0:
            out[name] = np.full(n, float(m))
            continue
        uu = rng.uniform(size=n) if u01 is None else u01[:, k]
        out[name] = truncnorm.ppf(uu, -trunc, trunc, loc=m, scale=s)
    return out


def phase_space(theta, bodies=("MW", "M31", "M33", "LMC")):
    """Return M (N,4), c (N,4), pos (N,4,3) [kpc], vel (N,4,3) [kpc/Gyr] in the
    centre-of-mass frame.  Bodies not listed get zero mass (excluded)."""
    n = len(theta["M_MW"])
    M = np.zeros((n, 4))
    c = np.ones((n, 4)) * 10.0
    pos = np.zeros((n, 4, 3))
    vel = np.zeros((n, 4, 3))
    names = ["MW", "M31", "M33", "LMC"]
    for k, g in enumerate(names):
        M[:, k] = theta["M_" + g]
        c[:, k] = theta["c_" + g]
        if g == "MW":
            continue  # MW at rest at the origin of the Galactocentric frame
        ra, dec = RADEC[g]
        dist = 10 ** (theta["mu_" + g] / 5.0 + 1.0) / 1e3   # kpc
        sc = SkyCoord(ra=np.full(n, ra) * u.deg, dec=np.full(n, dec) * u.deg,
                      distance=dist * u.kpc,
                      pm_ra_cosdec=theta["pmra_" + g] * 1e-3 * u.mas / u.yr,
                      pm_dec=theta["pmdec_" + g] * 1e-3 * u.mas / u.yr,
                      radial_velocity=theta["vlos_" + g] * u.km / u.s, frame="icrs")
        gc = sc.transform_to(GC_FRAME)
        pos[:, k] = np.stack([gc.x.to_value(u.kpc), gc.y.to_value(u.kpc),
                              gc.z.to_value(u.kpc)], axis=1)
        vel[:, k] = np.stack([gc.v_x.to_value(u.km / u.s), gc.v_y.to_value(u.km / u.s),
                              gc.v_z.to_value(u.km / u.s)], axis=1) * KMS
    for k, g in enumerate(names):
        if g not in bodies:
            M[:, k] = 0.0
    Mt = M.sum(axis=1)
    com_x = np.einsum("nk,nkd->nd", M, pos) / Mt[:, None]
    com_v = np.einsum("nk,nkd->nd", M, vel) / Mt[:, None]
    pos -= com_x[:, None, :]
    vel -= com_v[:, None, :]
    pos[M == 0] = 0.0
    vel[M == 0] = 0.0
    return M, c, pos, vel


def m31_relative(theta):
    """M31 position/velocity relative to the MW: distance, radial and
    tangential velocity [km/s]."""
    M, c, pos, vel = phase_space(theta, bodies=("MW", "M31", "M33", "LMC"))
    # undo COM shift: relative quantities are frame independent
    dx = pos[:, 1] - pos[:, 0]
    dv = (vel[:, 1] - vel[:, 0]) / KMS
    r = np.linalg.norm(dx, axis=1)
    vr = np.einsum("nk,nk->n", dx, dv) / r
    vt = np.sqrt(np.maximum(np.einsum("nk,nk->n", dv, dv) - vr**2, 0))
    return r, vr, vt
