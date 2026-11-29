"""Generate LaTeX tables directly from the JSON results (no hand transcription)."""
import json
import os

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(BASE, "results")
OUT = os.path.join(BASE, "paper", "sections")

GROUP_ROWS = [
    ("ABg:M31 PM", r"M31 proper motion ($\mu_{\alpha*},\mu_\delta$)"),
    ("AB:pmdec_M31", r"\quad M31 $\mu_\delta$ alone"),
    ("AB:pmra_M31", r"\quad M31 $\mu_{\alpha*}$ alone"),
    ("ABg:MW+M31 masses", r"$M_{\rm MW}$, $M_{\rm M31}$"),
    ("ABg:MW+M31 conc.", r"$c_{\rm MW}$, $c_{\rm M31}$"),
    ("ABg:M31 dist+vlos", r"M31 distance, $v_{\rm los}$"),
    ("ABg:M33 PM", r"M33 proper motion"),
    ("ABg:M33 all", r"M33 (all six inputs)"),
    ("ABg:LMC all", r"LMC (all six inputs)"),
    ("ABg:M31 PM+MW/M31 masses", r"M31 PM + $M_{\rm MW}$, $M_{\rm M31}$"),
    ("ABg:M31 PM+MW/M31 masses+conc.", r"\quad + $c_{\rm MW}$, $c_{\rm M31}$"),
]


def fmt(x, lo, hi):
    return f"${x:.2f}$\\,{{\\scriptsize[{lo:.2f},{hi:.2f}]}}"


def table_sobol():
    d = {t: json.load(open(os.path.join(RES, f"sobol_{t}.json")))["merge10"] for t in ("S25", "W26")}
    lines = [r"\begin{table*}", r"\centering",
             r"\caption{Closed first-order ($S_u$) and total ($S_{{\rm T},u}$) Sobol' indices of the merger indicator "
             r"$Y=\mathbb{1}[t_{\rm merge}\le10\,{\rm Gyr}]$ for single inputs and groups, with bootstrap 95 per cent intervals "
             r"($N=8192$ base samples, 253\,952 integrations per prior set). $S_u$ is the expected fraction of the outcome "
             r"variance $P(1-P)$ removed by learning $u$ exactly; $1-S_{{\rm T},u}$ is the fraction removed by learning everything except $u$.}",
             r"\label{tab:sobol}", r"\small", r"\begin{tabular}{lcccc}", r"\hline",
             r" & \multicolumn{2}{c}{S25 priors, $P_{10}=%.3f$} & \multicolumn{2}{c}{W26 priors, $P_{10}=%.3f$} \\"
             % (0.5 * (d["S25"]["mean_A"] + d["S25"]["mean_B"]), 0.5 * (d["W26"]["mean_A"] + d["W26"]["mean_B"])),
             r"Inputs $u$ & $S_u$ & $S_{{\rm T},u}$ & $S_u$ & $S_{{\rm T},u}$ \\", r"\hline"]
    for key, lab in GROUP_ROWS:
        row = [lab]
        for t in ("S25", "W26"):
            e = d[t][key]
            row += [fmt(e["S"], e["S_lo"], e["S_hi"]), fmt(e["ST"], e["ST_lo"], e["ST_hi"])]
        lines.append(" & ".join(row) + r" \\")
    # sums of single first-order indices
    sums = []
    for t in ("S25", "W26"):
        sums.append(sum(v["S"] for k, v in d[t].items() if k.startswith("AB:")))
    lines += [r"\hline",
              r"$\sum_i S_i$ over the 20 single inputs & $%.2f$ & & $%.2f$ & \\" % tuple(sums),
              r"\hline", r"\end{tabular}", r"\end{table*}"]
    open(os.path.join(OUT, "tab_sobol.tex"), "w").write("\n".join(lines) + "\n")
    return d, sums


def table_forecast():
    F = json.load(open(os.path.join(RES, "forecast.json")))
    rows = [("Wu+25 (W26)", "others=W26", r"\citet{Wu2025}"),
            ("Salomon+21 (S25)", "others=S25", r"\citet{Salomon2021}"),
            ("vdM+19 HST+DR2", "others=S25", r"\citet{vdM2019} \textit{HST}+DR2"),
            ("Rusterucci+24 stat+sys", "others=W26", r"\citet{Rusterucci2024} stat+sys")]
    keep = [8.0, 3.0, 1.0, 0.0]
    lines = [r"\begin{table*}", r"\centering",
             r"\caption{Pre-posterior forecast. For each current-knowledge distribution of the M31 proper motion "
             r"(other inputs from the indicated prior set) and future error $\sigma_{\rm f}$ per component, we give the current "
             r"probability $P$, the median and 5--95 per cent range of the updated probability $P_{\rm post}$, the fraction of "
             r"outcomes that would be decisive ($P_{\rm post}>0.9$ or $<0.1$), and the expected information gain $I$ as a "
             r"fraction of the current outcome entropy $H_2(P)$. $\sigma_{\rm f}\approx3$ and $1\,\muasyr$ correspond to "
             r"statistics-limited DR4 and DR5 (Section~\ref{sec:methods:forecast}); $\sigma_{\rm f}=0$ is perfect knowledge.}",
             r"\label{tab:forecast}", r"\begin{tabular}{llccccc}", r"\hline",
             r"Current PM & others & $\sigma_{\rm f}$ [$\muasyr$] & $P$ & $P_{\rm post}$ median [5--95\%] & decisive & $I/H_2(P)$ \\",
             r"\hline"]
    for name, oth, lab in rows:
        recs = {r["sig_f"]: r for r in F[oth]["forecast"][name]}
        for k, sf in enumerate(keep):
            r = recs[sf]
            first = lab if k == 0 else ""
            o = oth.split("=")[1] if k == 0 else ""
            lines.append(f"{first} & {o} & {sf:g} & {r['P_prior']:.2f} & {r['q50']:.2f} [{r['q05']:.2f}, {r['q95']:.2f}] & "
                         f"{r['f_gt90'] + r['f_lt10']:.2f} & {r['info_bits'] / r['H_prior']:.2f} \\\\")
        lines.append(r"\hline")
    lines += [r"\end{tabular}", r"\end{table*}"]
    open(os.path.join(OUT, "tab_forecast.tex"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["sobol", "forecast"]
    if "sobol" in which:
        d, sums = table_sobol()
        print("sobol table written; sum S_i:", sums)
    if "forecast" in which:
        table_forecast()
        print("forecast table written")
