# What controls the predicted Milky Way–Andromeda merger?

Code and results for a global sensitivity analysis of the predicted merger between the
Milky Way (MW) and Andromeda (M31) within 10 Gyr. The analysis has four parts:

* **Validation.** An independent, vectorised re-implementation of the semi-analytic four-body model
  (MW, M31, M33, LMC) of Sawala et al. (2025, *Nat. Astron.* 9, 1206), validated against
  Sawala et al. (2025) and Wu et al. (2026, ApJL, arXiv:2603.22863).
* **Sensitivity.** Variance-based (Sobol') first- and total-order indices of the merger outcome for both prior sets.
* **Attribution.** An exact Shapley attribution of the difference between the two published predictions.
* **Forecast.** A pre-posterior forecast for future (Gaia DR4/DR5-like) M31 proper motions, including model-structure variants.

All inputs are published values (see `code/lgic.py`). The public code of Sawala et al.
(<https://github.com/TillSawala/MW-M31>) was consulted, but not executed, to resolve implementation details.

## Requirements

Python 3.11, NumPy 1.26, SciPy 1.13, Astropy 7.0, Matplotlib 3.10. The scripts use 8 processes by default
(set `LG_NPROC` to change this). A full run takes about 1.5 h on a laptop.

## Layout

| Path | Content |
|---|---|
| `code/lgsim.py` | Integrator: Plummer-softened or NFW enclosed-mass gravity, Chandrasekhar dynamical friction, mergers |
| `code/lgic.py` | Priors (S25, W26, HST+DR2), sky positions, conversion to centre-of-mass phase space |
| `code/runner.py` | Parallel driver |
| `code/run_repro.py` | Validation against the published probabilities → `results/repro_summary.json` |
| `code/run_exactdraw.py` | Integration on the exact random draws of the public S25 code → `results/exactdraw.json` |
| `code/run_systematics.py` | Numerical and model-structure variants → `results/systematics.json` |
| `code/run_shapley.py` | Shapley attribution over 32 hybrid priors → `results/shapley.json` |
| `code/run_sobol.py` | Sobol' indices (Saltelli design, N = 8192) → `results/sobol_{S25,W26}.json` |
| `code/run_emulator.py` | Merger indicator on a wide M31 proper-motion box (240k runs each; raw output not stored here) |
| `code/forecast.py` | Probability maps `results/pmap_*.npz` and pre-posterior forecast `results/forecast.json` |
| `code/sobol_convergence.py` | Convergence check of the Sobol' estimates |
| `code/makefigs.py`, `code/maketables.py` | Figures (`figures/`) and LaTeX tables |
| `refs/` | Scripts and outputs used to verify every reference against Crossref |
| `results/obsolete_first_run_bug/` | Outputs of a first run affected by a since-fixed NaN bug (kept for the record; not used) |

## Reproducing

Run from `code/`:

```bash
python3 run_repro.py
python3 run_exactdraw.py
python3 run_systematics.py
python3 run_shapley.py
python3 run_sobol.py S25 13
python3 run_sobol.py W26 13
python3 run_emulator.py W26
python3 run_emulator.py S25
python3 forecast.py
python3 makefigs.py
python3 maketables.py
```

The reproduction runs use `LG_N=5000 LG_T=9.778` (the public S25 code's "10 Gyr" horizon in physical units).
All other analyses use a 10-Gyr horizon.
