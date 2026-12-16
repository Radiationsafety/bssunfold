# AGENTS.md — bssunfold

## Commands

```bash
uv sync --group dev          # install all deps including dev
uv run pytest tests/         # run all ~3750 tests (0 failures as of Oct 2026)
uv run pytest -v --tb=short  # verbose, short traceback
uv run pytest tests/test_coverage.py  # primary coverage test file
uv run pytest --cov=src/bssunfold --cov-report=term-missing --cov-fail-under=95
uv run ruff check src/ tests/  # sole linter (E,F,W,I,B); replaces flake8/black/autopep8
uv run bandit -r src/bssunfold                 # static security scan (src is clean)
uv run pip-audit --skip-editable -s osv -f json  # dependency vuln scan (needs network; -s osv dedupes)
uv run python tools/run_dynapyt.py             # DynaPyt dynamic analysis (BranchCoverage over a fast subset)
```

Run a single test: `uv run pytest tests/test_coverage.py::TestClass::test_name -v`

## Package layout

`src/bssunfold/` — all source code, installed as editable (`pip install -e .`).

- `core/detector.py` — main `Detector` class (245 stmts). The public API entry point.
- `core/regularization.py` — L-curve, GCV, discrepancy principle, cosine similarity (pytikhonov wrappers + fallbacks)
- `core/sisireg3d.py`, `core/sisireg_mlp.py` — Python ports of the remaining solver parts of the R package `sisireg` 1.2.1 (GPL>=2): spatial minimal-surface SSR regression (`ssr3d` family) and the two-layer perceptron trained with the partial sum criterion (`ssrMLP` family). Regression building blocks (not unfolding methods); fixture-tested against the original R output (`tests/data/sisireg3d/`, `tests/data/sisireg_mlp/`)
- `core/unfolding_methods.py` — all `solve_*` functions, ~222 stmts
- `core/unfold_interval.py` — interval family: `solve_interval` (2n-LP guaranteed bounds), `solve_interval_tol` (Shary's recognizing functional, exact LP `tolprog`, generators/generators_profile, per-reading `weights`, drop_infeasible, uss variant), `solve_interval_posterior` (MC extreme-point envelope), `solve_interval_center` (Askerkin-Sukhanov center + minimal-widening incompatibility LP), `solve_interval_pia` (Rutkowski PIA, Chebyshev/L1 corridor distance), `solve_interval_matrix` (interval response matrix: Rohn tolerable bounds, Belek united set, Khlebnikov inner box), `solve_interval_regularization` (Shary 2017: inflate point A via `_inflation_radius` shift/relative, argmax Tol = regularized spectrum, `tau_grid` sweep, `_smooth_on_max_face` smoothing variation/curvature on the max-Tol face), `interval_sev_variativity` and `interval_compatibility_report` diagnostics, plus `unfold_interval_*` wrappers and `*_intvalpy` backends
- `core/unfold_qpsolvers.py`, `unfold_cvxpy.py`, `unfold_landweber.py`, `unfold_mlem.py`, `unfold_mlem_odl.py`, `unfold_doroshenko.py`, `unfold_kaczmarz.py`, `unfold_lmfit.py`, `unfold_smt.py`, `unfold_combined.py`, `unfold_ferdor.py`, `unfold_rebunki.py`, `unfold_nsduaz.py` — one file per unfolding algorithm (unfold_smt.py is a port of the Haskell/SBV `linearEqSolver`, backed by optional z3-solver)
- `core/conditioning.py` — conditioning diagnostics: public `conditioning_diagnostics(A)` (cond_2 via SVD, cond(A^T A) = cond_2^2, effective rank at `rcond`, `ill_conditioned` flag with threshold `ILL_THRESHOLD=1e10`) + `conditioning_summary` renderer. Hooked into every unfolding result via `_base_unfolder._standardize_output` and `Detector._standardize_output` (adds the `conditioning` key + a UserWarning for ill-conditioned/rank-deficient response matrices); `Detector.conditioning_report(detector_names=..., max_neutron_energy=...)` inspects detector subsets **before** unfolding. `unfold_landweber`/`unfold_kaczmarz` additionally support `criterion="discrepancy"` (discrepancy-principle iterative regularization: stop when `||Ax-b|| <= tau * delta`, `delta = noise_level * ||b||` or auto-estimated via `regularization._discrepancy_target`); the numba kernels take an extra `target` argument (<= 0 disables the check).
- `core/initial_spectrum.py` — reference-spectrum library and GUESS-style initial-spectrum selection, reimplemented from the BUMS description (Sweezy et al. 2002) without BUMS source code. Public `list_reference_spectra`, `load_reference_spectrum(name, E_MeV=None)`, `rank_initial_spectra(...)` (top_k, scores) and `suggest_initial_spectrum(...)`; `PriorSuggestion` dataclass. Library data lives in `src/bssunfold/data/spectra/` (8 spectra: four IAEA-Compendium ISO sources + flat/1/E/Maxwellian/moderated mix), with `manifest.csv` and `PROVENANCE.md`. Log-space `_rebin_log` conserves bin-integrated fluence; candidates are folded, scaled by weighted least squares and ranked by chi-squared. `Detector.suggest_initial_spectrum` / `Detector.rank_initial_spectra` are thin wrappers — no `unfold_*` default behaviour changes.
- `core/maxiet.py` — MAXIET-style parametric prior: `maxiet_basis` (power-law `E**slope` + Maxwellian `E**1.5 exp(-E/T)` with optional `shape` tail flattening, thermal-bin tie), `maxiet_spectrum`, `fit_maxiet_system` (weighted NNLS over a temperature/slope/thermal grid), `MaxietFit`. Clean-room reimplementation of the BUMS MAXIET idea, no BUMS code. Included as an extra candidate in `rank_initial_spectra` by default (`include_maxiet=False` to disable); also exposed as `fit_maxiet_spectrum` and `Detector.fit_maxiet_spectrum`.
- `core/unfold_commercial.py` — license-required commercial QP solvers (`solve_gurobi`/`unfold_gurobi`, mosek, cplex, copt, xpress): five pre-bound wrappers over the general `solve_commercial`/`unfold_commercial`, driven through cvxpy interfaces **without open-source fallback** (missing engine/license → warn + zero spectrum). Shared QP backend in `core/_commercial_qp.py` (`commercial_solver_info`, `is_commercial_solver_available`); aliases match `Detector` methods and `pip install bssunfold[commercial]` extras. Results follow the canonical `solve_qpsolvers` convention (identity OR derivative Tikhonov penalty, never both). Availability is also reported by `platform_check.check_commercial_solvers_availability()`
- `core/unfold_gee.py` — GEE unfolding (R `gee` 4.13-30 analogue): working-correlation IRLS with Liang-Zeger robust/naive sandwich covariance estimates for the spectrum
- `core/unfold_uno.py` — Uno-style Lagrange-Newton constrained unfolding (R `Uno` analogue, Vanaret & Leyffer 2024): `filter_sqp` preset (exact Hessian QP sub-solve via scipy nnls + Fletcher-Leyffer filter) and `ipopt_like` (primal-dual interior point, exact/BFGS Hessian)
- `core/unfold_interpret.py` — public `interpret_qp`/`unfold_interpret` entry points for pyoptexplain-based interpretation of the unfolding QP (solve + robustness, shadow prices, detector sensitivity, regularization sweep, scenarios). Backed by `core/_interpret_pyopt.py` (QP build/solve + perturbation analyses, leaf) and `core/_interpret_report.py` (result dataclass + markdown report + metrics, leaf). Optional dep: `bssunfold[interpret]`
- `core/unfold_cascade.py`, `core/unfold_composite.py` — multi-method pipeline: sequential coarse-to-fine cascade (with optional `multi_resolution` coarse pre-solve) and adaptive ensemble (stacked generalization). Both wired as `Detector.unfold_cascade` / `Detector.unfold_composite`.
- `core/_multires.py` — shared coarse-to-fine helpers (`build_coarse_detector`, `prolongate_spectrum`, `_coarsen_columns`, `_split_coarse`), extracted from `unfold_genetic.py`.
- `core/unfold_parametric.py` — FRUIT solver backends (`solve_parametric_cvxpy`/`qpsolvers`/`combined`) + public `unfold_parametric`; model/fit lives in `core/_fruit.py`
- `core/unfold_fission_ga.py` — Fission-model GA+LM unfolding (`unfold_fission_ga`/`solve_fission_ga`, port of Ogorodnikov 2024 sections 4-5, `BonnerFinder()`): three-fraction Fission model (article eq. 4.29) + differential-evolution global search + bounded nonlinear least-squares refinement, with the article's validation criteria (`validation`) and fitted `model_params` (incl. `weight_fractions`); optional free scale `phi_scale` (`fit_scale=True`)
- `core/unfold_tikhonov_sobolev_dp.py` — Tikhonov with the generalized discrepancy principle (`unfold_tikhonov_sobolev_dp`/`solve_tikhonov_sobolev_dp`, port of Ogorodnikov 2024 sections 3/5, `alfaFinder()`): discrete Sobolev `W_2^1` penalty + `alpha*` from `rho(alpha) = ||Az-b||^2 - delta^2 = 0` (bracketing + Brent, article's Newton/chord analogue); standalone `alpha_finder_generalized_discrepancy` / `generalized_discrepancy` exported for reuse
- `core/unfold_lavrentiev.py` — Lavrentiev regularization with shift (`unfold_lavrentiev`/`solve_lavrentiev`): solves `(A^T A + alpha*I) x = A^T b + alpha*x0` (shifted Tikhonov), equivalent to minimizing `||Ax - b||^2 + alpha*||x - x0||^2`; works for rectangular matrices without zero-padding
- `core/unfold_fisher.py` — Minimum Fisher Information unfolding (`unfold_fisher_information`/`solve_fisher_information`, Miksuta-Michalik et al. 2026, Plasma Phys. Control. Fusion 68 105001, eqs. 3-6): Tikhonov-form penalty with the solution-dependent Fisher operator `B^T W B`, `W = diag(1/f_i)` capped at `W_max`; iterative weight updates from a positive initial guess (flat default), returns `iterations`/`converged`; `alpha=0` reduces to clipped least squares
- `core/unfold_osem_anlm.py` — OSEM-ANLM unfolding (`unfold_osem_anlm`/`solve_osem_anlm`, Jamaati et al. 2026, Sci. Rep.): ordered-subset EM interleaved with the two-stage asymptotic non-local means filter (`anlm_filter_1d` standalone 1D filter, `estimate_noise_1d` robust MAD noise estimate); `anlm_mode='subset'/'post'`, log-space filtering by default
- `core/unfold_louhi.py` — LOUHI78 unfolding (`unfold_louhi`/`solve_louhi`, Routti & Sandberg 1980): constrained weighted least squares with generalized smoothing solved by Hildreth's iterative coordinate QP; `louhi_smoothing_matrix` / `louhi_covariance` helpers, `auto_smooth=True` golden-section regression of the smoothing weight
- `core/unfold_vasin.py` — Hölder-space regularization (`unfold_vasin`/`solve_vasin`, Vasin & Serazhitnikova 2010): Tikhonov functional with the non-differentiable stabilizer `1/2 sum_j h_j x_j^2 + ||x||_inf + [x]_{mu,inf}` (Hölder seminorm `max_ij |x_i-x_j|/d_ij^mu`) and a Chebyshev discrepancy; minimized exactly via its epigraph (SOC) form with cvxpy instead of the article's prox/subgradient iteration, which does not converge at unfolding sizes; `holder_seminorm` evaluator, `mu` is the shape knob (`alpha` is inert on the exact-fit face of underdetermined data)
- `core/unfold_parametric2.py` — public BON95 `solve_parametric2`/`unfold_parametric2`; family logic lives in `core/_bon95.py`
- `core/unfold_nonextensive.py` — non-extensive (Tsallis) parametric unfolding (`unfold_nonextensive`/`solve_nonextensive`, port of ZhangSun et al., Applied Radiation and Isotopes 2026): three-component q-exponential spectrum `C exp_q(-(beta E^{-1/2} + g E)) E^{-n}` (thermal/intermediate/fast, 15 parameters, `E` in eV) fitted to the readings by minimizing the squared relative deviations; `search="global"` = `differential_evolution` + bounded `least_squares` (the paper's 1stOpt analogue), `search="local"` = least-squares only; `nonextensive_model`, `fit_model_to_spectrum` (fit eq. (8) to an a-priori spectrum for an informed start), `NONEXTENSIVE_PARAM_NAMES`/`NONEXTENSIVE_PARAM_BOUNDS`, `E_THERMAL_MAX_EV`/`E_FAST_MIN_EV`; `q -> 1` recovers the Boltzmann-Gibbs (plain exponential) limit
- `core/_matrix_utils.py` — SVD, derivative matrix, tikhonov system building
- `core/_base_unfolder.py`, `core/_montecarlo.py` — internal base class and Monte Carlo uncertainty
- `core/_solver_backends.py` — shared solver-backend resolution (`_parse_solver_backend`, `_resolve_cvxpy_solvers`, `_resolve_qpsolver_name`)
- `core/_parametric_shared.py` — shared constants/fit helpers for the parametric family, incl. the canonical `_check_fit_quality` (leaf, no cyclic deps)
- `core/_bon95.py` — BON95 parametric family (extracted from `unfold_parametric2.py`)
- `core/_fruit.py` — FRUIT parametric model + NLS fit (extracted from `unfold_parametric.py`)
- `core/_spectral_components.py` — four-component POU spectral model (thermal Maxwellian, FRUIT epithermal, fast/high-energy Reginatto general peak, Maxwellian or Watt; region masks and flat dotted-name parameter space) plus uniform parameter sampling
- `core/unfold_pou.py` — POU parametric-iterative unfolding (`unfold_pou`/`solve_pou`, Quero-Ballesteros et al., NIM A 1096 (2027) 172302): samples the parametric prior space, refines each default spectrum with MLEM, accepts iterates inside a chi-squared window around the theoretical median with chi-squared-consistency resampling, rejects solutions with per-detector deviation `xi_i > xi_max`, and returns the median spectrum, central uncertainty band, covariance and integral-quantity distributions; `chi2_statistic`, `chi2_acceptance_interval`, `em_chain`, `select_chi2_consistent`, `detector_deviations`, `aggregate_spectra`, `region_fluence`, `integral_diagnostics` are exported too
 - `utils/converters.py`, `interpolation.py`, `plotting.py`, `validators.py` — utility functions
 - `platform_check.py` — OS detection, solver availability checks
 - `constants.py` — ICRP116 dose coefficients, default response function data
 - `logging_config.py` — logger setup

`scripts/` — standalone IAEA analysis/benchmark scripts (NOT pytest modules,
excluded from ruff). They read datasets from and write reports to `tests/`
via a `TESTS_DIR` constant, e.g. `uv run python scripts/rank_methods.py`.

## Testing

### Test files (83 files, ~3750 tests)

| File | Focus |
|------|-------|
| `tests/test_coverage.py` | Primary coverage file: edge cases, error injection, fallbacks, ~205 tests |
| `tests/test_initial_spectrum.py` | Reference-spectrum library and GUESS-style prior selection: rebin invariants (integral conservation, identity, zero outside range), synthetic spectrum recovery, explicit uncertainties / energy masking, validation errors, Detector wrappers and MAXED smoke |
| `tests/test_maxiet.py` | MAXIET-style parametric prior: basis shapes, Maxwellian tail flattening, thermal-bin tie, linear combination, exact recovery of a pure power law, real-detector fit, ranking integration (`include_maxiet` on/off), Detector wrapper and validation |
| `tests/test_detector.py` | Detector class basics |
| `tests/test_all.py` | Broad test set |
| `tests/test_methods2.py` | Additional method tests |
| `tests/test_mlem.py` | MLEM-specific tests |
| `tests/test_readings.py` | Readings/effective readings tests |
| `tests/test_refactored_fixed.py` | Post-refactoring tests |
| `tests/test_new_methods_fixed.py` | New unfold_* method tests |
| `tests/test_smt.py` | SMT-based unfolding: exact solvers + solve_smt/unfold_smt (skipped if z3-solver not installed; `import z3` deferred behind `pytest.importorskip`) |
| `tests/test_interpret.py` | pyoptexplain interpretation: build_interpretation_qp/solve_interpret/interpret_qp + Detector.unfold_interpret/interpret_result (skipped if pyoptexplain not installed) |
| `tests/test_security.py` | bandit static security scan (no HIGH findings) |
| `tests/test_krylov_tv.py` | CGLS (`unfold_cgls`), GKS (`unfold_gks`) and Tikhonov-TV (`unfold_tikhonov_tv`): solver edge cases + Detector wrappers + combined pipeline |
| `tests/test_ferdor.py` | FERDOR (`unfold_ferdor`/`solve_ferdor`): wrapper + core solver, discrepancy-principle smoothing, error handling |
| `tests/test_rebunki.py` | ReBUNKI/SPUNIT (`unfold_rebunki`/`solve_rebunki`): wrapper + core solver, positivity/validation |
| `tests/test_nsduaz.py` | NSDUAZ (`unfold_nsduaz`/`solve_nsduaz`): wrapper + core solver, catalogue selection, validation |
| `tests/test_genetic_improvements.py` | Genetic extensions: two-step coarse-to-fine, NSGA-II/Pareto selection, smoothers, TGASU crossover/mutation, `extra_starting` injection, `_coarsen_columns`/`_split_coarse` helpers |
| `tests/test_ogorodnikov2024.py` | Ogorodnikov (2024) ports: Fission-model GA+LM (`unfold_fission_ga`) and Tikhonov + generalized discrepancy (`unfold_tikhonov_sobolev_dp`, `alpha_finder_generalized_discrepancy`) — quasi-real GSF experiments, DP property checks, IAEA Compendium data cases |
| `tests/test_osem_anlm.py` | OSEM-ANLM (`unfold_osem_anlm`/`solve_osem_anlm`, Jamaati et al. 2026): ANLM filter identity/smoothing properties, `estimate_noise_1d`, solver equivalence with plain OSEM for the identity filter, `post`-mode composition, subset variants, validation, Detector wrapper |
| `tests/test_louhi.py` | LOUHI78 (`unfold_louhi`/`solve_louhi`, Routti & Sandberg 1980): smoothing operators, Hildreth QP core, `auto_smooth` golden-section regression, `louhi_covariance` error propagation, validation, Detector integration |
| `tests/test_nonextensive.py` | Non-extensive (Tsallis) parametric unfolding (`unfold_nonextensive`/`solve_nonextensive`, ZhangSun et al. 2026): q-exponential and its `q -> 1` Boltzmann-Gibbs limit, 15-parameter layout / component windows / positivity, synthetic recovery, bounds, `relative` weighting, global/local search, seed reproducibility, `initial_params`, `Detector.unfold_nonextensive` (energy masking, Monte-Carlo), IAEA end-to-end |
| `tests/test_pou.py` | POU parametric-iterative unfolding (`unfold_pou`/`solve_pou`, Quero-Ballesteros et al. 2027): four-component model shapes and region masks, parameter sampling, chi-squared statistic and acceptance interval, EM chain, chi-squared-consistency selection with fallback and deduplication, ensemble median/band/covariance, integral diagnostics, `solve_pou` validation/reproducibility, `Detector.unfold_pou` (energy masking, reading uncertainties, Monte-Carlo) and the wrapper |
| `tests/test_lavrentiev.py` | Lavrentiev regularization with shift (`unfold_lavrentiev`/`solve_lavrentiev`): rectangular/square matrices, shift behaviour, Tikhonov equivalence at zero shift, Detector integration, IAEA end-to-end |
| `tests/test_conditioning.py` | Conditioning diagnostics (`conditioning_diagnostics`/`conditioning_summary`, `Detector.conditioning_report`): known condition numbers, effective rank/rank deficiency, ill-conditioning warnings, `conditioning` key in unfold results (landweber/kaczmarz/mlem), ill-conditioned-detector warning, MC composition |
| `tests/test_discrepancy_stopping.py` | Discrepancy-principle stopping (`criterion="discrepancy"` in `solve_landweber`/`solve_kaczmarz`, `regularization._discrepancy_target`): target scaling, early stopping at the noise level, warm starts, invalid params, numba-kernel vs numpy-fallback equivalence, backward compat of the default criterion, Detector/wrapper metadata + MC composition |
| `tests/test_fisher_information.py` | Minimum Fisher Information (`unfold_fisher_information`/`solve_fisher_information`, Miksuta-Michalik et al. 2026): validation, `alpha=0` least-squares equivalence, fixed-point stationarity, weight capping at `W_max`, smoothing vs alpha, derivative orders/grid-aware operator, damping, Detector integration + Monte-Carlo |
| `tests/test_vasin.py` | Hölder-space regularization (`unfold_vasin`/`solve_vasin`, Vasin & Serazhitnikova 2010): seminorm properties (range limit at `mu->0`, Lipschitz growth), independent functional/perturbation optimality checks, the paper's Model-2 box benchmark with the jump-sharpness contrast against Tikhonov, validation and edge cases, Detector integration |
| `tests/test_interval.py` | Interval family (`solve_interval*`/`unfold_interval*`): LP bounds, exact LP Tol (book-example validation + tolsolvty reference fixtures `tests/data/tolsolvty/1..7`), Tol weights/generators_profile, MC posterior envelope, center-of-uncertainty widening/repair, PIA norms, interval response matrix (Rohn/Belek/Khlebnikov inclusions), interval regularization (shift/relative inflation, tau sweep, max-Tol-face smoothing), SEV variativity, compatibility report, Detector wrappers (intvalpy tests skip when optional dep missing) |
| `tests/test_all_unfold_methods_api.py` | Single-gate API suite for every public `unfold_*`: import/`__all__` presence on Detector, canonical signature + common kwargs, smoke results (standardized keys, finiteness), non-default kwarg assignment, unexpected-kwarg TypeError, IAEA end-to-end subset, and nbconvert execution of the IAEA notebooks (`NOTEBOOKS` dict; skipped when an optional backend or nbconvert is missing) |

### IAEA notebooks (`examples/`)

Numbered `NN-<method>-iaea.ipynb` notebooks demonstrate each unfolding method on the IAEA Compendium benchmark spectrum (`t4-14-s.txt_1`): detector setup, reference-spectrum folding, unfolding with parameter sweeps, informed a-priori comparison, baselines (GRAVEL/MLEM) and quality metrics. `82-lavrentiev-iaea.ipynb` covers `unfold_lavrentiev`; `87`–`90` cover the interval family (center, PIA, matrix, regularization); `91-vasin-iaea.ipynb` covers `unfold_vasin`, including the discontinuous-spectrum edge comparison against the quadratic penalty; `92-nonextensive-iaea.ipynb` covers `unfold_nonextensive` (Tsallis q-exponentials, fitted parameters, relative-deviation chart, no-prior vs informed-prior comparison); `94-fisher-information-iaea.ipynb` covers `unfold_fisher_information` (MFI), reproducing the JT-60SA paper's TR/MFI/ME/ML comparison panel and the "average spectrum" averaging; `93-mfi-vs-tr-benchmark.ipynb` benchmarks MFI against Tikhonov regularization (TR) over an alpha grid with per-region quality metrics; `95-maxiet-iaea.ipynb` compares MAXIET-style, GUESS-selected library and flat starting spectra for `unfold_maxed` on the same benchmark (before-unfolding chi² ranking plus unfolded quality metrics); `98-pou-iaea.ipynb` demonstrates `unfold_pou` (parametric-prior ensemble + MLEM refinement, chi-squared acceptance, median/band/covariance and integral-quantity distributions) with a GRAVEL/MLEM comparison.

### Analysis tools

- **DynaPyt** (`tools/run_dynapyt.py`) — dynamic analysis. Instruments a throwaway
  copy of the repo (`.dynapyt/` via `git archive`, real `src/` is never touched),
  runs BranchCoverage over a fast subset (`test_detector.py`, `test_readings.py`),
  writes the report to `.dynapyt_report/`. Use `--keep` to debug, `--analysis` to
  swap in other analyses. ⚠️ `CallGraph` and `TraceAll` are extremely slow on this
  codebase — avoid. Requires the `PYTHONPATH` trick in the script: the copy's root
  must shadow the editable install so `import src.bssunfold` hits instrumented code.
- **bandit** — static security scan (`uv run bandit -r src/bssunfold`). `src/` is
  clean (no eval/exec/subprocess/pickle/assert). Config in `[tool.bandit]`.
- **vulture** — dead-code scan (`uv run vulture src/bssunfold tests/ tools/`).
  Run it with tests/ included: a src-only scan flags public methods and helpers
  that are only exercised from tests. Known false positives to ignore: the
  `*args`/`**kwargs` fallback signatures in `_numba_jit.py` (must accept any
  args before raising ImportError), the docplex `context.solver.log_output`
  API attribute, and the signature-compatibility parameters `log_steps` in
  `solve_nonextensive` (the response matrix already carries `d(ln E)`) and the
  unused `**kwargs` of the `solve_wrapper` closures (they must swallow the
  engine-supplied `x0`). Verify candidate findings with
  `grep -rn "<name>" src/ tests/`.
- **pip-audit** — dependency vulnerability scan. Needs network (OSV). Runs in the
  `security-analysis.yml` CI job, not the unit suite. Current allowlist:
  `CVE-2026-61632` (pymdown-extensions path traversal, dev-only docs tool,
  jupyter-book pins `<11`). Other dev-tool transitives were fixed by upgrading
  cryptography, jupyter-server, mistune, pillow, setuptools in `uv.lock`.

### Coverage quirks

- **pytikhonov IS installed** in CI/dev. To test fallback paths (except ImportError in `regularization.py`), patch `builtins.__import__` to raise `ImportError` only for `'pytikhonov'`. Simply popping from `sys.modules` does NOT work (reimport succeeds). Use:
  ```python
  import builtins
  orig = builtins.__import__
  def mock(name, *a, **kw):
      if name == 'pytikhonov': raise ImportError
      return orig(name, *a, **kw)
  with patch('builtins.__import__', side_effect=mock):
      ...
  ```
- **proxsuite IS installed on Unix**, so `check_proxsuite_availability()` returns `True`. To test the osqp path in `get_recommended_solver()`, also mock `check_proxsuite_availability`.
- **qpsolvers._solve_qp** is imported inside function bodies (`from qpsolvers import solve_qp`). Patch at `'qpsolvers.solve_qp'`, NOT at the module attribute.
- **cvxpy Problem** eagerly evaluates matrix expressions at construction. Patch before building the Problem.
- **Monte Carlo tests** use `n_montecarlo=10` for speed.
- **Plot tests** use matplotlib `'Agg'` backend.
- **ODL-dependent tests** (MLEM) are skipped if ODL not installed.
- **pyoptexplain IS installed** in dev. To test the ImportError fallback in `unfold_interpret.py`, patch `builtins.__import__` to raise for `'pyoptexplain'` AND reset the lazy namespace cache (`bssunfold.core.unfold_interpret._pyopt._loaded = None`) before/after — the cache survives otherwise. NOTE: `bssunfold.core.unfold_interpret` attribute shadows the submodule with the `unfold_interpret` function; use `sys.modules["bssunfold.core.unfold_interpret"]` to reach the module object. `QuadraticMatrixScenarioRepresentation` (returned by `handle.quadratic_representation()` for scenario runs) has NO `.quadratic_representation()` method — `_make_analyzer` must accept an already-built representation.
- **unfold_mcmc's lazy loader never evicts `sys.modules`** (`_load_pymc`). The `block_import` mock patches `builtins.__import__`, so it intercepts even cached `pymc`/`arviz` imports — a purge is unnecessary and was actively harmful: blocked-import fixtures (test_boost_part2.py) left `sys.modules['pymc']` evicted while submodules stayed cached, and the next real re-import built a cross-bound module whose internal `pm.NUTS` lookups crashed `pm.sample` on macOS with pymc >= 6 (uv.lock resolves pymc 6.3.2 on Python >= 3.12). Do not re-add `sys.modules.pop` to `_load_pymc`. `_run_nuts_pymc` additionally retries with an explicit `step=pymc.step_methods.NUTS(...)` if PyMC raises the `'NUTS'` AttributeError.

### Mocks for `platform_check` tests

Patch module-level attributes on the installed package path (e.g., `bssunfold.platform_check.PROXSUITE_AVAILABLE`), not the local file path.

## Python 3.15

- **Python 3.15** (3.15.0b3, Jun 2026): fully compatible — all 1123 tests pass (with all optional deps: odl, lmfit, qpsolvers, pytikhonov), ruff/flake8 clean.
- No binary wheels exist yet, so building from source is required. System -dev packages or extracted equivalents are needed for compilation of numpy, scipy, pandas, cvxpy, etc.
- **CI matrix covers 3.11–3.14 only** (`cross-platform-tests.yml`): a full `uv sync --group dev` on 3.15 still fails — `numba 0.65.1` (via `pymc` → `pytensor`) hard-rejects Python >=3.15, and `uv.lock` has no cp315 wheels for numpy/scipy/pandas/matplotlib/numba/llvmlite/cvxpy/osqp/highspy/pymoo (sdist builds only; scipy needs a system BLAS), while tensorflow/pyqubo/cplex ship no cp315 wheel in any version. The dev-group markers already exclude `pyqubo`/`tensorflow`/`zfit` on >=3.14 and `cplex` on >=3.15. Re-add 3.15 to the matrix after upgrading the lock.
- The `requires-python = ">=3.11"` constraint remains unchanged.
- Classifier `"Programming Language :: Python :: 3.15"` has been added.

## Architecture

- `bssunfold.Detector` is the only public class. Configure with response functions DataFrame or CSV.
- All `unfold_*` methods return a dict with `'spectrum'`, `'doserates'`, `'readings'`, `'conditioning'` (response-matrix diagnostics, see `core/conditioning.py`), optional `'spectrum_uncert_mean'`.
- Regularization parameter selection delegates to `pytikhonov` when available, with pure-numpy fallbacks.
- Response functions follow a standard CSV format: column `E_MeV` + one column per detector sphere.
- Interpretation (`unfold_interpret`/`interpret_result`) is backed by optional `pyoptexplain`; `Detector.unfold_interpret` returns the standard result dict plus `report` and `interpretation_metrics` keys.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

When the user types `/graphify`, invoke the `skill` tool with `skill: "graphify"` before doing anything else.

Rules:
- For codebase questions, first run `graphify query "<question>"` when graphify-out/graph.json exists. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- Dirty graphify-out/ files are expected after hooks or incremental updates; dirty graph files are not a reason to skip graphify. Only skip graphify if the task is about stale or incorrect graph output, or the user explicitly says not to use it.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).


# AGENTS.md

## Purpose
This repository is developed with AI-assisted workflows in OpenCode.
Agents working in this repo must prioritize:
- correctness
- maintainability
- explicit architecture
- testability
- safe incremental delivery
- business value per stage

Do not treat this repo as a one-shot generation task.
Work in small, reviewable increments.

---

## Working model

### Default execution model
For any non-trivial task:
1. Start with a plan.
2. Limit scope to the current stage only.
3. Implement the minimum viable increment.
4. Run relevant verification.
5. Produce a concise change report.

Do not attempt broad uncontrolled rewrites unless explicitly asked.

### Stage discipline
Work must be organized into stages.
Each stage should:
- produce demonstrable value
- be testable
- be reviewable
- have clear acceptance criteria
- have clear out-of-scope boundaries

### End-to-end preference
Prefer vertical slices over layer-by-layer delivery.
Do not build the whole backend first and postpone frontend/integration until later unless explicitly requested.
For product features, prefer:
- backend changes
- frontend changes
- DB changes
- integration
- tests
within the same stage.

---

## Planning rules

Before making large or risky changes, produce a plan that includes:
- objective
- scope
- out of scope
- impacted modules
- data model changes
- API changes
- frontend changes
- risks
- verification strategy
- rollout / migration notes if applicable

If the task is ambiguous, choose the simplest extensible design and state assumptions explicitly.

---

## Code quality rules

### General
- Prefer simple, explicit code over clever abstractions.
- Keep functions and modules cohesive.
- Avoid hidden side effects.
- Avoid premature generalization.
- Follow existing project conventions unless they are clearly harmful.

### Readability
- Write code for future maintainers.
- Use descriptive names.
- Keep files focused.
- Remove dead code when safe to do so.
- Do not leave unexplained hacks.

### Architecture
- Respect module boundaries.
- Do not introduce circular dependencies.
- Keep business logic out of UI glue code.
- Keep transport concerns separate from domain logic.
- Keep persistence concerns separate from application behavior where practical.

### Change safety
- Minimize blast radius.
- Avoid unnecessary rewrites.
- Preserve backward compatibility unless the task explicitly allows breaking changes.
- If a breaking change is introduced, document it clearly.

---

## Testing rules

Testing is required for meaningful changes.

### Minimum expectations
For each completed stage, add or update the appropriate level of tests:
- unit tests for isolated logic
- integration tests for contracts and boundaries
- end-to-end or smoke tests for critical user flows
- migration verification for DB changes
- type checks / lint / static analysis where applicable

### Required mindset
Do not say "done" if code was written but not verified.
If tests cannot be run, state exactly why.

### Test priority
Prioritize tests for:
- critical business flows
- auth / permissions
- money-related logic
- order / workflow transitions
- data integrity
- external integrations
- error handling

---

## Database and migrations

For any DB change:
- prefer explicit migrations
- make schema changes reversible when practical
- document data migration implications
- avoid destructive changes without explicit warning
- preserve production safety

If changing schema:
- update related models
- update seeds / fixtures if needed
- update integration tests
- mention rollout order if relevant

---

## API and contracts

For any API change:
- keep contracts explicit
- update request/response types
- update docs or examples if applicable
- preserve backward compatibility where possible
- document breaking changes clearly

When frontend and backend both change:
- keep payload contracts aligned
- do not leave frontend relying on stale mocks unless explicitly temporary
- state temporary mismatches clearly if they exist

---

## Frontend rules

Frontend changes must prioritize:
- clarity
- predictable state flow
- loading/error/empty states
- accessibility basics
- minimal but consistent UX

Do not build visual complexity before flow correctness.
Prefer working user paths over decorative completeness.

---

## Infrastructure and operations

Treat infra changes as production-sensitive.

### For infra-related tasks
- prefer configuration as code
- show intended changes explicitly
- mention rollout order
- mention rollback path
- do not run destructive commands unless explicitly authorized

### Secrets and safety
- never hardcode secrets
- do not expose credentials in logs or code
- prefer environment-based configuration
- preserve least privilege assumptions

---

## Expected final response format for implementation tasks

At the end of a task, provide:

1. Summary of changes
2. Files/modules affected
3. Verification performed
4. Known risks / tech debt / assumptions
5. Manual QA steps
6. Recommended next step

Do not claim verification that was not actually run.

---

## Review expectations

A review pass should look for:
- correctness issues
- edge cases
- missing tests
- risky migrations
- contract drift
- architecture drift
- unnecessary complexity
- maintainability issues

Review output should separate:
- critical issues
- important follow-ups
- optional improvements

---

## Delivery philosophy

The goal is not maximal code generation.
The goal is controlled delivery of working software.

Favor:
- small stages
- explicit assumptions
- visible progress
- stable contracts
- end-to-end validation
- maintainable code
over:
- giant rewrites
- implicit decisions
- hidden complexity
- unverified output

---

## If unsure

If unsure:
- inspect relevant code first
- propose a small safe plan
- choose the minimal extensible design
- document assumptions
- avoid pretending certainty