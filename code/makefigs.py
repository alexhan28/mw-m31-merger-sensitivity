"""Figures for the paper (MNRAS column width 84 mm, page width 174 mm)."""
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from forecast import PM_PRIORS, SIG_F   # noqa: E402

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES, FIG = os.path.join(BASE, "results"), os.path.join(BASE, "figures")
MM = 1 / 25.4
plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "font.family": "serif",
                     "mathtext.fontset": "dejavuserif", "axes.linewidth": 0.6,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
# Okabe-Ito colour-blind-safe palette
OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "vermillion": "#D55E00",
      "purple": "#CC79A7", "sky": "#56B4E9", "yellow": "#F0E442", "black": "#000000"}
LAB = {"M_MW": r"$M_{\rm MW}$", "M_M31": r"$M_{\rm M31}$", "M_M33": r"$M_{\rm M33}$",
       "M_LMC": r"$M_{\rm LMC}$", "c_MW": r"$c_{\rm MW}$", "c_M31": r"$c_{\rm M31}$",
       "c_M33": r"$c_{\rm M33}$", "c_LMC": r"$c_{\rm LMC}$", "mu_M31": r"$\mu_{\rm M31}$",
       "mu_M33": r"$\mu_{\rm M33}$", "mu_LMC": r"$\mu_{\rm LMC}$",
       "pmra_M31": r"$\mu_{\alpha*,\rm M31}$", "pmdec_M31": r"$\mu_{\delta,\rm M31}$",
       "pmra_M33": r"$\mu_{\alpha*,\rm M33}$", "pmdec_M33": r"$\mu_{\delta,\rm M33}$",
       "pmra_LMC": r"$\mu_{\alpha*,\rm LMC}$", "pmdec_LMC": r"$\mu_{\delta,\rm LMC}$",
       "vlos_M31": r"$v_{\rm los,M31}$", "vlos_M33": r"$v_{\rm los,M33}$",
       "vlos_LMC": r"$v_{\rm los,LMC}$"}


def fig_sobol():
    data = {t: json.load(open(os.path.join(RES, f"sobol_{t}.json")))["merge10"] for t in ("S25", "W26")}
    singles = [k[3:] for k in data["S25"] if k.startswith("AB:")]
    # order by W26+S25 total index
    order = sorted(singles, key=lambda p: -(data["S25"]["AB:" + p]["ST"] + data["W26"]["AB:" + p]["ST"]))
    order = order[:12]
    fig, axes = plt.subplots(1, 2, figsize=(174 * MM, 62 * MM), sharey=True)
    y = np.arange(len(order))
    for ax, t, col in zip(axes, ("S25", "W26"), (OI["blue"], OI["vermillion"])):
        d = data[t]
        S = np.array([d["AB:" + p]["S"] for p in order])
        Slo = np.array([d["AB:" + p]["S_lo"] for p in order])
        Shi = np.array([d["AB:" + p]["S_hi"] for p in order])
        ST = np.array([d["AB:" + p]["ST"] for p in order])
        STlo = np.array([d["AB:" + p]["ST_lo"] for p in order])
        SThi = np.array([d["AB:" + p]["ST_hi"] for p in order])
        ax.barh(y + 0.2, ST, height=0.38, color=col, alpha=0.35, label=r"total $S_{\rm T}$")
        ax.errorbar(ST, y + 0.2, xerr=[ST - STlo, SThi - ST], fmt="none", ecolor="k", elinewidth=0.5, capsize=1)
        ax.barh(y - 0.2, S, height=0.38, color=col, label=r"first order $S$")
        ax.errorbar(S, y - 0.2, xerr=[S - Slo, Shi - S], fmt="none", ecolor="k", elinewidth=0.5, capsize=1)
        P = 0.5 * (d["mean_A"] + d["mean_B"])
        ax.set_title(f"{t} priors: $P_{{10}}={P:.2f}$", fontsize=7.5)
        ax.axvline(0, color="k", lw=0.5)
        ax.set_xlim(-0.05, max(0.75, ST.max() + 0.08))
        ax.set_xlabel("Sobol' index (fraction of Var$[Y]$)")
        ax.legend(loc="lower right", frameon=False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([LAB[p] for p in order])
    axes[0].invert_yaxis()
    fig.tight_layout(w_pad=0.6)
    fig.savefig(os.path.join(FIG, "fig_sobol.pdf"))
    plt.close(fig)


def fig_shapley():
    d = json.load(open(os.path.join(RES, "shapley.json")))
    names = list(d["shapley"])
    phi = np.array([d["shapley"][n] for n in names])
    lo = np.array([d["shapley_lo"][n] for n in names])
    hi = np.array([d["shapley_hi"][n] for n in names])
    one = np.array([d["single_switch"][n] for n in names])
    loo = np.array([d["leave_one_out"][n] for n in names])
    nice = {"a: M31 mu_a* centre": r"(a) M31 $\mu_{\alpha*}$ centroid",
            "b: M31 mu_d centre": r"(b) M31 $\mu_\delta$ centroid",
            "c: M31 PM errors": "(c) M31 PM errors",
            "d: M33 PM": "(d) M33 proper motion",
            "e: c_M31 prior": r"(e) $c_{\rm M31}$ prior"}
    fig, ax = plt.subplots(figsize=(84 * MM, 60 * MM))
    start = d["P_S25"]
    cum = start
    xs = np.arange(len(names) + 2)
    ax.bar(0, start, color="0.6", width=0.6)
    for k, (n, p) in enumerate(zip(names, phi)):
        ax.bar(k + 1, p, bottom=cum, color=OI["green"] if p >= 0 else OI["purple"], width=0.6)
        ax.errorbar(k + 1, cum + p, yerr=[[p - lo[k]], [hi[k] - p]], fmt="none", ecolor="k", elinewidth=0.6, capsize=1.5)
        ax.plot(k + 1 - 0.3, start + one[k], marker=">", color="k", ms=3, ls="none",
                label="one-at-a-time from S25" if k == 0 else None)
        ax.plot(k + 1 + 0.3, d["P_W26"] - loo[k], marker="<", color=OI["vermillion"], ms=3, ls="none",
                label="one-at-a-time from W26" if k == 0 else None)
        cum += p
    ax.bar(len(names) + 1, d["P_W26"], color=OI["vermillion"], width=0.6, alpha=0.8)
    short = {"a: M31 mu_a* centre": "M31\n$\\mu_{\\alpha*}$", "b: M31 mu_d centre": "M31\n$\\mu_\\delta$",
             "c: M31 PM errors": "M31 PM\nerror", "d: M33 PM": "M33\nPM", "e: c_M31 prior": "$c_{\\rm M31}$\nprior"}
    ax.set_xticks(xs)
    ax.set_xticklabels(["S25"] + [short[n] for n in names] + ["W26"], fontsize=6.3)
    ax.set_ylabel(r"$P(t_{\rm merge}\leq 10\,$Gyr$)$")
    ax.set_ylim(0, 1.0)
    for k, p in enumerate(phi):
        ax.text(k + 1, 0.03, f"{100*p:+.1f}", ha="center", va="bottom", fontsize=6, color="k")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=6)
    fig.savefig(os.path.join(FIG, "fig_shapley.pdf"))
    plt.close(fig)


def ellipse(ax, m, s, col, ls="-", lw=0.9, nsig=(1, 2), label=None):
    for k, ns in enumerate(nsig):
        e = Ellipse(xy=(m[0], m[1]), width=2 * ns * s[0], height=2 * ns * s[1], fill=False,
                    ec=col, ls=ls, lw=lw if k == 0 else lw * 0.7, alpha=1 if k == 0 else 0.7)
        ax.add_patch(e)
    ax.plot(m[0], m[1], marker="o", ms=2.5, color=col, label=label)


def fig_pmap():
    fig, axes = plt.subplots(1, 2, figsize=(174 * MM, 74 * MM), sharey=True)
    meas = [((48.9, -36.9), (10.5, 8.1), OI["blue"], "-", "Salomon+21 (EDR3 blue; S25)"),
            ((45.9, -20.5), (8.1, 6.6), OI["vermillion"], "-", "Wu+25 (DR3 5p; W26)"),
            ((49.0, -38.0), (11.0, 11.0), OI["green"], "--", "vdM+19 HST+DR2"),
            ((65.0, -57.0), (18.0, 15.0), OI["purple"], ":", "vdM+19 DR2"),
            ((46.9, -29.1), (32.9, 23.6), "0.35", "-.", "Rusterucci+24 stat+sys")]
    for ax, tag in zip(axes, ("S25", "W26")):
        d = np.load(os.path.join(RES, f"pmap_{tag}.npz"))
        cx, cy, P = d["cx"], d["cy"], d["P"]
        im = ax.pcolormesh(cx, cy, P.T, cmap="cividis", vmin=0, vmax=1, shading="auto", rasterized=True)
        cs = ax.contour(cx, cy, P.T, levels=[0.1, 0.5, 0.9], colors="w", linewidths=[0.6, 1.0, 0.6])
        ax.clabel(cs, fmt="%.1f", fontsize=5.5)
        for m, s, col, ls, lab in meas:
            ellipse(ax, m, s, col if col != "0.35" else "white", ls=ls, nsig=(1,) if "Rust" in lab else (1, 2),
                    label=lab + (r" (1$\sigma$)" if "Rust" in lab else r" (1, 2$\sigma$)"))
        ax.set_xlim(-10, 110)
        ax.set_ylim(-80, 20)
        ax.set_xlabel(r"$\mu_{\alpha*,\rm M31}$ [$\mu$as yr$^{-1}$]")
        ax.set_title(f"other inputs: {tag} priors", fontsize=7.5)
        ax.set_aspect("equal")
    axes[0].set_ylabel(r"$\mu_{\delta,\rm M31}$ [$\mu$as yr$^{-1}$]")
    leg = axes[1].legend(loc="lower left", fontsize=5.3, frameon=True, framealpha=0.9, facecolor="0.2", edgecolor="0.5")
    for t in leg.get_texts():
        t.set_color("white")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.01)
    cb.set_label(r"$P(t_{\rm merge}\le10\,{\rm Gyr}\mid\bm{\mu}_{\rm M31})$" if False else
                 r"$P(t_{\rm merge}\leq 10\,$Gyr$\,|\,\mu_{\rm M31})$")
    fig.savefig(os.path.join(FIG, "fig_pmap.pdf"), dpi=400)
    plt.close(fig)


def fig_forecast():
    F = json.load(open(os.path.join(RES, "forecast.json")))
    fig, axes = plt.subplots(1, 2, figsize=(174 * MM, 58 * MM))
    cases = [("Salomon+21 (S25)", "others=S25", OI["blue"], "-", "Salomon+21 PM, S25 others"),
             ("vdM+19 HST+DR2", "others=S25", OI["green"], "-", "vdM+19 HST+DR2 PM, S25 others"),
             ("Wu+25 (W26)", "others=W26", OI["vermillion"], "-", "Wu+25 PM, W26 others"),
             ("Rusterucci+24 stat+sys", "others=W26", "0.2", "-", "Rusterucci+24 stat+sys PM, W26 others"),
             ("Rusterucci+24 stat+sys", "others=S25", "0.2", "--", "Rusterucci+24 stat+sys PM, S25 others")]
    for name, oth, col, ls, lab in cases:
        rows = F[oth]["forecast"][name]
        sf = np.array([r["sig_f"] for r in rows])
        x = np.log2(np.maximum(sf, 0.25))
        dec = np.array([r["f_gt90"] + r["f_lt10"] for r in rows])
        inf = np.array([r["info_bits"] / r["H_prior"] for r in rows])
        axes[0].plot(x, dec, ls=ls, marker="o", ms=2.2, lw=0.9, color=col, label=lab)
        axes[1].plot(x, inf, ls=ls, marker="o", ms=2.2, lw=0.9, color=col, label=lab)
    for ax in axes:
        ax.set_xticks(np.log2([0.25, 0.5, 1, 2, 4, 8]))
        ax.set_xticklabels(["0", "0.5", "1", "2", "4", "8"])
        ax.set_xlim(np.log2(9.5), np.log2(0.2))
        ax.set_ylim(0, 1)
        ax.set_xlabel(r"future M31 PM error per component $\sigma_{\rm f}$ [$\mu$as yr$^{-1}$]")
        for v, lab in ((3.0, "DR4"), (1.0, "DR5")):
            ax.axvline(np.log2(v), color="0.6", ls=":", lw=0.7)
            ax.text(np.log2(v), 1.01, lab + " (stat.)", transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", fontsize=6, color="0.35")
    axes[0].set_ylabel(r"fraction with $P_{\rm post}>0.9$ or $<0.1$")
    axes[1].set_ylabel(r"expected information gain $I/H_2(P)$")
    axes[1].legend(loc="upper left", fontsize=5.6, frameon=False)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(FIG, "fig_forecast.pdf"))
    plt.close(fig)


def fig_time():
    fig, ax = plt.subplots(figsize=(84 * MM, 52 * MM))
    for tag, col in (("S25", OI["blue"]), ("W26", OI["vermillion"])):
        raw = np.load(os.path.join(RES, f"sobol_raw_{tag}.npz"))
        n = int(raw["n"])
        t = raw["t_mw_m31"][: 2 * n]   # matrices A and B = independent prior draws
        tt = np.linspace(0, 10, 501)
        ax.plot(tt, [np.mean(t <= x) for x in tt], color=col, lw=1.0, label=f"MW--M31, {tag}")
        tl = raw["t_mw_lmc"][: 2 * n]
        ax.plot(tt, [np.mean(tl <= x) for x in tt], color=col, lw=0.7, ls="--",
                label=f"MW--LMC, {tag}")
    ax.set_xlabel("time from now [Gyr]")
    ax.set_ylabel("cumulative merger probability")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="center right", frameon=False)
    fig.savefig(os.path.join(FIG, "fig_time.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1:] or ["sobol", "shapley", "pmap", "forecast", "time"]
    for w in which:
        globals()["fig_" + w]()
        print("made", w)
