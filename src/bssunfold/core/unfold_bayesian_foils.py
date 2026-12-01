"""Parametric Bayesian unfolding for dosimetry foils.

Clean-room implementation of the method described in

    L. Butt et al., "Bayesian inference of fast neutron spectra with
    dosimetry foils", Nuclear Inst. and Methods in Physics Research A
    1096 (2027) 172265, doi:10.1016/j.nima.2026.172265 (CC BY 4.0).

The spectrum is parameterised as a sum of Gaussian direct-reaction peaks
and a Maxwellian / Weisskopf evaporation continuum.  A uniform prior on
the bounded parameters (times a physicality indicator) and a Gaussian
likelihood on the reaction rates are combined and sampled with an
affine-invariant ensemble sampler.  Uncertainty in the response matrix
is propagated by drawing a fresh response matrix for each ensemble batch
and pooling the resulting posteriors, as in the paper.

Differences from the paper (documented deliberately):

* the ensemble sampler (Goodman & Weare stretch move) is implemented in
  NumPy instead of relying on ``emcee``;
* subsequent response-matrix batches are initialised from the previous
  batch's posterior instead of re-drawing uniformly (the paper reports
  iteratively refined starting guesses);
* the response matrix in :mod:`bssunfold` already carries ``d(ln E)``,
  so the forward model is ``b = A @ phi`` without an extra bin-width
  factor.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np

from ._base_unfolder import _build_system, run_unfolding

__all__ = [
    "solve_bayesian_foils",
    "unfold_bayesian_foils",
    "bayesian_foils_fit_metrics",
    "bayesian_foils_sensitivity",
    "rebin_sensitivities",
    "PRESET_PRIOR_MODELS",
]

#: Built-in prior models.  A preset name is resolved against the energy
#: grid and the measured readings, so the same preset works on any group
#: structure.  ``None`` means "free within the energy range", ``"low"``
#: and ``"high"`` split the range in half for two-peak models, and a
#: number means a fixed peak centroid.
PRESET_PRIOR_MODELS: dict[str, dict[str, Any]] = {
    "weisskopf": {"continuum": {"kind": "weisskopf"}},
    "maxwellian": {"continuum": {"kind": "maxwellian"}},
    "1g+weisskopf": {
        "peaks": [{"mean": None}],
        "continuum": {"kind": "weisskopf"},
    },
    "1g+maxwellian": {
        "peaks": [{"mean": None}],
        "continuum": {"kind": "maxwellian"},
    },
    "2g+weisskopf": {
        "peaks": [{"mean": "low"}, {"mean": "high"}],
        "continuum": {"kind": "weisskopf"},
    },
    "2g+maxwellian": {
        "peaks": [{"mean": "low"}, {"mean": "high"}],
        "continuum": {"kind": "maxwellian"},
    },
}

_CONTINUUM_POWER = {"weisskopf": 2, "maxwellian": 1}
_TINY = 1e-30


@dataclass
class _ModelSpec:
    """Resolved parametric model: parameter names, bounds and layout."""

    bounds: np.ndarray
    names: list[str]
    peaks: list[dict[str, Any]]
    continuum: dict[str, Any] | None
    e_max: float

    @property
    def n_params(self) -> int:
        return len(self.names)


def _scale_cap(A: np.ndarray, b: np.ndarray) -> float:
    """Data-driven upper bound for component scale parameters."""
    col_sums = np.maximum(np.abs(A).sum(axis=1), _TINY)
    reference = float(np.max(np.abs(b)) / np.max(col_sums))
    return max(10.0 * reference, 1.0)


def _resolve_bounds(value: Any, default: tuple[float, float]) -> tuple[float, float]:
    """Resolve a user bound against a default ``(lower, upper)`` pair."""
    if value is None:
        candidate = default
    elif isinstance(value, (tuple, list, np.ndarray)) and len(value) == 2:
        candidate = (float(value[0]), float(value[1]))
    else:
        raise ValueError(
            "parameter bounds must be None or a (lower, upper) pair, "
            f"got {value!r}"
        )
    lower, upper = float(candidate[0]), float(candidate[1])
    if not (np.isfinite(lower) and np.isfinite(upper)) or lower >= upper:
        raise ValueError(f"invalid parameter bounds {candidate!r}")
    return lower, upper


def _normalize_prior_model(
    model: str | dict[str, Any],
    A: np.ndarray,
    b: np.ndarray,
    E: np.ndarray,
) -> _ModelSpec:
    """Turn a preset name or a model dict into a concrete parameter layout."""
    if isinstance(model, str):
        if model not in PRESET_PRIOR_MODELS:
            raise ValueError(
                f"unknown prior_model {model!r}; choose from "
                f"{sorted(PRESET_PRIOR_MODELS)} or pass a dict"
            )
        model = PRESET_PRIOR_MODELS[model]
    if not isinstance(model, dict):
        raise TypeError("prior_model must be a preset name or a dict")

    unknown = set(model) - {"peaks", "continuum", "e_max"}
    if unknown:
        raise ValueError(f"unknown prior_model keys: {sorted(unknown)}")

    E = np.asarray(E, dtype=float)
    if E.ndim != 1 or E.size < 2:
        raise ValueError("E must be a 1D array with at least two points")
    e_min, e_max_grid = float(E.min()), float(E.max())
    span = e_max_grid - e_min
    if span <= 0:
        raise ValueError("energy grid must be strictly increasing")
    mid = 0.5 * (e_min + e_max_grid)
    cap = _scale_cap(A, b)

    bounds: list[tuple[float, float]] = []
    names: list[str] = []
    peaks: list[dict[str, Any]] = []

    for index, raw_peak in enumerate(model.get("peaks", [])):
        if not isinstance(raw_peak, dict):
            raise TypeError("each peak specification must be a dict")
        extra = set(raw_peak) - {"mean", "width", "scale"}
        if extra:
            raise ValueError(f"unknown peak keys: {sorted(extra)}")
        mean = raw_peak.get("mean")
        mean_index: int | None = None
        mean_fixed: float | None = None
        if isinstance(mean, (int, float, np.integer, np.floating)):
            mean_fixed = float(mean)
            if not e_min <= mean_fixed <= e_max_grid:
                raise ValueError(
                    f"fixed peak mean {mean_fixed} outside the energy grid"
                )
        else:
            if mean not in (None, "low", "high"):
                raise ValueError(
                    "peak mean must be 'low', 'high', None or a number"
                )
            default = (e_min, mid) if mean == "low" else (mid, e_max_grid)
            if mean is None:
                default = (e_min, e_max_grid)
            mean_index = len(bounds)
            bounds.append(_resolve_bounds(None, default))
            names.append(f"peak{index}_mean")
        width = _resolve_bounds(
            raw_peak.get("width"), (0.01 * span, 0.5 * span)
        )
        width_index = len(bounds)
        bounds.append(width)
        names.append(f"peak{index}_width")
        scale = _resolve_bounds(raw_peak.get("scale"), (0.0, cap))
        scale_index = len(bounds)
        bounds.append(scale)
        names.append(f"peak{index}_scale")
        peaks.append(
            {
                "mean_index": mean_index,
                "mean_fixed": mean_fixed,
                "width_index": width_index,
                "scale_index": scale_index,
            }
        )

    raw_continuum = model.get("continuum")
    continuum: dict[str, Any] | None = None
    if raw_continuum is not None:
        if not isinstance(raw_continuum, dict):
            raise TypeError("continuum specification must be a dict")
        extra = set(raw_continuum) - {"kind", "temperature", "scale"}
        if extra:
            raise ValueError(f"unknown continuum keys: {sorted(extra)}")
        kind = raw_continuum.get("kind", "weisskopf")
        if kind not in _CONTINUUM_POWER:
            raise ValueError(
                f"continuum kind must be 'weisskopf' or 'maxwellian', got {kind!r}"
            )
        temperature = _resolve_bounds(
            raw_continuum.get("temperature"), (0.01 * span, 0.5 * span)
        )
        temp_index = len(bounds)
        bounds.append(temperature)
        names.append("evap_temperature")
        scale = _resolve_bounds(raw_continuum.get("scale"), (0.0, cap))
        scale_index = len(bounds)
        bounds.append(scale)
        names.append("evap_scale")
        continuum = {
            "kind": kind,
            "power": _CONTINUUM_POWER[kind],
            "temperature_index": temp_index,
            "scale_index": scale_index,
        }

    if not bounds:
        raise ValueError("prior_model must contain at least one component")
    e_max = float(model.get("e_max", e_max_grid))
    if not np.isfinite(e_max) or e_max <= e_min:
        raise ValueError("e_max must be a finite energy above the grid minimum")
    return _ModelSpec(
        bounds=np.asarray(bounds, dtype=float),
        names=names,
        peaks=peaks,
        continuum=continuum,
        e_max=e_max,
    )


def _spectrum_from_params(
    theta: np.ndarray, spec: _ModelSpec, E: np.ndarray
) -> np.ndarray:
    """Evaluate the parameterised differential fluence on ``E``."""
    phi = np.zeros_like(E, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        for peak in spec.peaks:
            mean = peak["mean_fixed"]
            if peak["mean_index"] is not None:
                mean = theta[peak["mean_index"]]
            width = theta[peak["width_index"]]
            scale = theta[peak["scale_index"]]
            phi += (
                scale
                / (width * np.sqrt(2.0 * np.pi))
                * np.exp(-0.5 * ((E - mean) / width) ** 2)
            )
        if spec.continuum is not None:
            temperature = theta[spec.continuum["temperature_index"]]
            scale = theta[spec.continuum["scale_index"]]
            phi += (
                scale
                * np.power(E, spec.continuum["power"])
                * np.exp(-np.clip(E / temperature, 0.0, 700.0))
            )
    phi = np.nan_to_num(phi, nan=0.0, posinf=0.0, neginf=0.0)
    phi[E > spec.e_max] = 0.0
    return np.maximum(phi, 0.0)


def _log_prior(theta: np.ndarray, spec: _ModelSpec) -> float:
    """Uniform bounded prior times a physicality indicator."""
    if np.any(theta < spec.bounds[:, 0]) or np.any(theta > spec.bounds[:, 1]):
        return -np.inf
    return float(-np.sum(np.log(np.diff(spec.bounds, axis=1)).ravel()))


def _log_posterior(
    theta: np.ndarray,
    spec: _ModelSpec,
    E: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    sigma: np.ndarray,
    log_prior_const: float,
) -> float:
    """Log posterior for one draw of the response matrix."""
    log_p = _log_prior(theta, spec)
    if not np.isfinite(log_p):
        return -np.inf
    residuals = (b - A @ _spectrum_from_params(theta, spec, E)) / sigma
    if not np.all(np.isfinite(residuals)):
        return -np.inf
    return log_p - 0.5 * float(np.sum(residuals**2))


def _sample_ensemble(
    log_prob,
    bounds: np.ndarray,
    n_walkers: int,
    n_steps: int,
    burn_in: int,
    rng: np.random.Generator,
    start: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Affine-invariant stretch move (Goodman & Weare, 2010).

    Returns post-burn-in samples with shape ``(n_kept, n_walkers, n_dim)``
    and the acceptance fraction over all proposals.
    """
    n_dim = bounds.shape[0]
    lower, upper = bounds[:, 0], bounds[:, 1]

    if start is not None and start.shape == (n_walkers, n_dim):
        positions = np.clip(np.array(start, dtype=float), lower, upper)
    else:
        positions = lower + rng.random((n_walkers, n_dim)) * (upper - lower)
    log_probs = np.array([log_prob(theta) for theta in positions], dtype=float)
    for _ in range(200):
        if np.all(np.isfinite(log_probs)):
            break
        bad = ~np.isfinite(log_probs)
        positions[bad] = lower + rng.random((int(bad.sum()), n_dim)) * (
            upper - lower
        )
        log_probs[bad] = np.array([log_prob(t) for t in positions[bad]])
    if not np.all(np.isfinite(log_probs)):
        raise RuntimeError("could not initialise ensemble walkers in the prior")

    half = n_walkers // 2
    splits = [np.arange(half), np.arange(half, n_walkers)]
    kept: list[np.ndarray] = []
    n_accepted = 0
    stretch = 2.0

    for step in range(n_steps):
        for active, complement in (splits, splits[::-1]):
            for i in active:
                j = int(rng.choice(complement))
                u = float(rng.random())
                z = (1.0 + (stretch - 1.0) * u) ** 2 / stretch
                proposal = positions[j] + z * (positions[i] - positions[j])
                if np.any(proposal < lower) or np.any(proposal > upper):
                    continue
                new_log_p = log_prob(proposal)
                if not np.isfinite(new_log_p):
                    continue
                log_accept = (n_dim - 1) * np.log(z) + new_log_p - log_probs[i]
                if np.log(rng.random()) < log_accept:
                    positions[i] = proposal
                    log_probs[i] = new_log_p
                    n_accepted += 1
        if step >= burn_in:
            kept.append(positions.copy())

    samples = np.asarray(kept, dtype=float)
    acceptance = n_accepted / float(n_steps * n_walkers)
    return samples, acceptance


def _autocorr_time(chain: np.ndarray) -> np.ndarray:
    """Crude integrated autocorrelation time per parameter via an FFT ACF."""
    chain = np.asarray(chain, dtype=float)
    if chain.ndim != 2 or chain.shape[0] < 8:
        return np.zeros(chain.shape[1] if chain.ndim == 2 else 1)
    centred = chain - chain.mean(axis=0)
    n = chain.shape[0]
    spectrum = np.fft.rfft(centred, n=2 * n, axis=0)
    acf = np.fft.irfft(spectrum * np.conjugate(spectrum), n=2 * n, axis=0)[:n]
    norm = acf[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        acf = np.where(norm > 0, acf / norm, 0.0)
    integrated = 1.0 + 2.0 * np.cumsum(acf[1:], axis=0)
    negative = np.argmax(acf[1:] < 0.0, axis=0)
    negative = np.where(np.any(acf[1:] < 0.0, axis=0), negative, n - 1)
    result = np.empty(chain.shape[1], dtype=float)
    for i, cut in enumerate(negative):
        result[i] = integrated[max(int(cut) - 1, 0), i]
    return np.maximum(result, 1.0)


def _draw_response(
    A: np.ndarray,
    relative: Any,
    chol: np.ndarray | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw one response matrix from the specified element-wise uncertainty."""
    noise = rng.standard_normal(A.size)
    if chol is not None:
        perturbation = (chol @ noise).reshape(A.shape)
    else:
        sigma_matrix = np.asarray(relative, dtype=float) * np.maximum(
            np.abs(A), _TINY
        )
        perturbation = noise.reshape(A.shape) * sigma_matrix
    return np.maximum(A + perturbation, 0.0)


def bayesian_foils_fit_metrics(
    A: np.ndarray,
    b: np.ndarray,
    sigma: np.ndarray,
    spectrum_samples: np.ndarray,
    n_params: int,
) -> dict[str, float]:
    """Reduced chi-squared and mean spectrum uncertainty of a solution.

    ``chi2_reduced`` uses the paper's ``1/(m - p)`` complexity penalty and
    ``sigma_phi_ave`` is the mean relative posterior spread in percent.
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    samples = np.atleast_2d(np.asarray(spectrum_samples, dtype=float))
    mean_spectrum = samples.mean(axis=0)
    residuals = (b - A @ mean_spectrum) / sigma
    chi2 = float(np.sum(residuals**2))
    dof = len(b) - int(n_params)
    chi2_reduced = chi2 / dof if dof > 0 else np.inf
    std_spectrum = samples.std(axis=0)
    safe_mean = np.where(np.abs(mean_spectrum) > _TINY, mean_spectrum, np.nan)
    with np.errstate(invalid="ignore"):
        relative = 100.0 * std_spectrum / safe_mean
    sigma_phi_ave = (
        float(np.nanmean(relative)) if np.any(np.isfinite(relative)) else 0.0
    )
    return {
        "chi2": chi2,
        "chi2_reduced": float(chi2_reduced),
        "sigma_phi_ave": sigma_phi_ave,
    }


def solve_bayesian_foils(
    A_matrix: np.ndarray,
    b_readings: np.ndarray,
    E: np.ndarray,
    *,
    prior_model: str | dict[str, Any] = "weisskopf",
    sigma: np.ndarray | float | None = None,
    response_uncertainty: float | np.ndarray = 0.0,
    response_covariance: np.ndarray | None = None,
    n_walkers: int = 32,
    n_steps: int = 400,
    burn_in: int = 100,
    n_response_samples: int = 1,
    random_state: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Sample the posterior of a parametric foil-unfolding spectrum.

    Parameters
    ----------
    A_matrix : np.ndarray
        Response matrix ``(m, n)`` (already includes ``d(ln E)``).
    b_readings : np.ndarray
        Measured reaction rates ``(m,)``.
    E : np.ndarray
        Energy bin centres in MeV ``(n,)``.
    prior_model : str or dict, optional
        Preset name from :data:`PRESET_PRIOR_MODELS` or an explicit
        component specification.
    sigma : array or float, optional
        Absolute 1-sigma measurement uncertainty per reading.  When None,
        a small relative uncertainty is assumed.
    response_uncertainty : float or array, optional
        Relative 1-sigma uncertainty of each response-matrix element:
        scalar, per-reading ``(m,)`` or per-element ``(m, n)``.  Ignored
        when ``response_covariance`` is supplied.
    response_covariance : np.ndarray, optional
        Full covariance of the flattened response matrix ``(m*n, m*n)``.
    n_walkers, n_steps, burn_in : int, optional
        Ensemble size, total steps and discarded warm-up steps.
    n_response_samples : int, optional
        Number of response-matrix draws (batches) to pool.
    random_state : int, optional
        Seed for reproducible sampling.

    Returns
    -------
    tuple[np.ndarray, dict]
        Posterior mean spectrum and a statistics dictionary containing
        parameter samples/covariance, spectrum credible bands, convergence
        diagnostics and the fit metrics from
        :func:`bayesian_foils_fit_metrics`.
    """
    A = np.asarray(A_matrix, dtype=float)
    b = np.asarray(b_readings, dtype=float)
    E = np.asarray(E, dtype=float)
    if A.ndim != 2 or b.ndim != 1 or E.ndim != 1:
        raise ValueError("A_matrix must be 2D and b_readings / E must be 1D")
    if A.shape[0] != b.size:
        raise ValueError("number of readings must match response matrix rows")
    if A.shape[1] != E.size:
        raise ValueError("energy grid length must match response matrix columns")
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(b))):
        raise ValueError("A_matrix and b_readings must be finite")

    if sigma is None:
        sigma_arr = np.maximum(np.abs(b), _TINY) * 0.05
    else:
        sigma_arr = np.broadcast_to(np.asarray(sigma, dtype=float), b.shape).copy()
        if np.any(~np.isfinite(sigma_arr)) or np.any(sigma_arr <= 0):
            raise ValueError("sigma must be finite and strictly positive")
    if n_walkers < 4 or n_walkers % 2:
        raise ValueError("n_walkers must be an even number >= 4")
    if n_steps <= burn_in or burn_in < 0:
        raise ValueError("n_steps must be larger than burn_in >= 0")
    if n_response_samples < 1:
        raise ValueError("n_response_samples must be at least 1")

    spec = _normalize_prior_model(prior_model, A, b, E)
    if n_walkers <= spec.n_params:
        raise ValueError(
            f"n_walkers={n_walkers} must be greater than the number of "
            f"parameters ({spec.n_params})"
        )
    if spec.n_params >= b.size:
        warnings.warn(
            "number of free parameters is >= number of measurements; "
            "the unfolding is underdetermined",
            UserWarning,
            stacklevel=2,
        )

    rel = np.asarray(response_uncertainty, dtype=float)
    if not np.all(np.isfinite(rel)) or np.any(rel < 0):
        raise ValueError("response_uncertainty must be finite and non-negative")
    if rel.ndim == 2 and rel.shape != A.shape:
        raise ValueError("response_uncertainty matrix must match A_matrix shape")
    if rel.ndim == 1 and rel.shape != (b.size,):
        raise ValueError("response_uncertainty vector must have m entries")
    if rel.ndim > 2:
        raise ValueError("response_uncertainty must be scalar, (m,) or (m, n)")

    chol: np.ndarray | None = None
    if response_covariance is not None:
        cov = np.asarray(response_covariance, dtype=float)
        if cov.shape != (A.size, A.size):
            raise ValueError(
                "response_covariance must have shape (m*n, m*n)"
            )
        try:
            chol = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError as exc:
            raise ValueError("response_covariance must be positive definite") from exc

    rng = np.random.default_rng(random_state)
    log_prior_const = _log_prior(np.mean(spec.bounds, axis=1), spec)
    batches: list[np.ndarray] = []
    acceptance: list[float] = []
    start: np.ndarray | None = None
    for _ in range(n_response_samples):
        A_sample = _draw_response(A, rel, chol, rng)
        if start is not None and start.size:
            pick = rng.integers(0, start.shape[0], size=n_walkers)
            start = start[pick]
        log_prob = partial(
            _log_posterior,
            spec=spec,
            E=E,
            A=A_sample,
            b=b,
            sigma=sigma_arr,
            log_prior_const=log_prior_const,
        )
        samples, accepted = _sample_ensemble(
            log_prob, spec.bounds, n_walkers, n_steps, burn_in, rng, start
        )
        batches.append(samples)
        acceptance.append(accepted)
        start = samples.reshape(-1, spec.n_params)

    flat = np.concatenate(
        [batch.reshape(-1, spec.n_params) for batch in batches], axis=0
    )
    n_show = min(500, flat.shape[0])
    chosen = rng.choice(flat.shape[0], size=n_show, replace=False)
    spectra = np.array([_spectrum_from_params(flat[i], spec, E) for i in chosen])
    mean_spectrum = spectra.mean(axis=0)
    std_spectrum = spectra.std(axis=0)
    lower, upper = np.percentile(spectra, [2.5, 97.5], axis=0)

    if spec.n_params == 1:
        parameter_cov = np.atleast_2d(np.var(flat, axis=0))
    else:
        parameter_cov = np.cov(flat, rowvar=False)
    chain = np.stack([batch.mean(axis=1) for batch in batches], axis=0)
    autocorr = np.mean(
        [_autocorr_time(batch.mean(axis=1)) for batch in batches], axis=0
    )
    metrics = bayesian_foils_fit_metrics(
        A, b, sigma_arr, spectra, spec.n_params
    )

    stats: dict[str, Any] = {
        "parameter_samples": {
            name: flat[:, i] for i, name in enumerate(spec.names)
        },
        "parameter_mean": flat.mean(axis=0),
        "parameter_std": flat.std(axis=0),
        "parameter_covariance": parameter_cov,
        "parameter_names": list(spec.names),
        "spectrum_samples": spectra,
        "spectrum_lower": lower,
        "spectrum_upper": upper,
        "spectrum_uncertainty": std_spectrum,
        "acceptance_fraction": float(np.mean(acceptance)),
        "autocorr_time": autocorr,
        "n_response_samples": int(n_response_samples),
        "n_walkers": int(n_walkers),
        "n_steps": int(n_steps),
        "burn_in": int(burn_in),
        "n_parameters": int(spec.n_params),
        "prior_model": list(spec.names),
        "response_uncertainty": rel.tolist() if rel.ndim else float(rel),
        "n_samples_total": int(flat.shape[0]),
        "chain_variance": float(np.mean(chain.var(axis=1))),
        **metrics,
    }
    return mean_spectrum, stats


def _align_sigma(
    reading_uncertainties: dict[str, float] | np.ndarray | None,
    selected: list[str],
    b: np.ndarray,
    relative_uncertainty: float,
) -> np.ndarray:
    """Map per-reading uncertainties onto the selected detector order."""
    fallback = np.maximum(np.abs(b), _TINY) * float(relative_uncertainty)
    if reading_uncertainties is None:
        return fallback
    if isinstance(reading_uncertainties, dict):
        values = np.array(
            [reading_uncertainties.get(name, np.nan) for name in selected],
            dtype=float,
        )
    else:
        values = np.asarray(reading_uncertainties, dtype=float)
        if values.ndim == 0:
            values = np.full(b.shape, float(values))
        elif values.shape != b.shape:
            raise ValueError(
                "reading_uncertainties must have one entry per reading"
            )
    sigma = np.where(np.isfinite(values), values, fallback)
    if np.any(~np.isfinite(sigma)) or np.any(sigma <= 0):
        raise ValueError("reading uncertainties must be finite and positive")
    return sigma


def _align_response_uncertainty(
    response_uncertainty: dict[str, float] | float | np.ndarray | None,
    selected: list[str],
    A: np.ndarray,
) -> np.ndarray:
    """Map response uncertainties onto the response matrix shape."""
    if response_uncertainty is None:
        return np.zeros(A.shape)
    if isinstance(response_uncertainty, dict):
        values = np.array(
            [response_uncertainty.get(name, 0.0) for name in selected],
            dtype=float,
        )
    else:
        values = np.asarray(response_uncertainty, dtype=float)
    if values.ndim == 0:
        return np.full(A.shape, float(values))
    if values.shape == (A.shape[0],):
        return np.broadcast_to(values[:, None], A.shape).copy()
    if values.shape != A.shape:
        raise ValueError(
            "response_uncertainty must be scalar, a dict per detector, "
            "(m,) or (m, n)"
        )
    return values


def unfold_bayesian_foils(
    detector_names: list[str],
    n_energy_bins: int,
    E_MeV: np.ndarray,
    sensitivities: dict[str, np.ndarray],
    cc_icrp116: dict[str, np.ndarray],
    save_result_callback,
    readings: dict[str, float],
    ln_steps: np.ndarray | None = None,
    initial_spectrum: np.ndarray | None = None,
    prior_model: str | dict[str, Any] = "weisskopf",
    relative_uncertainty: float = 0.05,
    response_uncertainty: dict[str, float] | float | np.ndarray | None = None,
    response_covariance: np.ndarray | None = None,
    n_walkers: int = 32,
    n_steps: int = 400,
    burn_in: int = 100,
    n_response_samples: int = 1,
    calculate_errors: bool = False,
    noise_level: float = 0.01,
    n_montecarlo: int = 100,
    save_result: bool = False,
    random_state: int | None = None,
    noise_model: str = "gaussian",
    measurement_time: float | None = None,
    reading_uncertainties: dict[str, float] | np.ndarray | None = None,
    reading_covariance: np.ndarray | None = None,
) -> dict[str, Any]:
    """Detector-facing wrapper for parametric Bayesian foil unfolding.

    Returns the standard result dictionary plus ``bayesian_foils_stats``
    with the full posterior and convergence diagnostics.
    """
    A, b, selected = _build_system(readings, detector_names, sensitivities)
    sigma = _align_sigma(
        reading_uncertainties, selected, b, relative_uncertainty
    )
    rel = _align_response_uncertainty(response_uncertainty, selected, A)

    holder: dict[str, Any] = {}

    def _solve(A_mat, b_vec, **kwargs):
        spectrum, stats = solve_bayesian_foils(
            A_mat,
            b_vec,
            E_MeV,
            prior_model=prior_model,
            sigma=sigma,
            response_uncertainty=rel,
            response_covariance=response_covariance,
            n_walkers=n_walkers,
            n_steps=n_steps,
            burn_in=burn_in,
            n_response_samples=n_response_samples,
            random_state=random_state,
        )
        holder.setdefault("stats", stats)
        return spectrum

    default_initial = np.ones(n_energy_bins) * np.mean(b) / max(
        float(np.abs(A).sum(axis=1).max()), _TINY
    )
    result = run_unfolding(
        detector_names=detector_names,
        n_energy_bins=n_energy_bins,
        E_MeV=E_MeV,
        sensitivities=sensitivities,
        cc_icrp116=cc_icrp116,
        save_result_callback=save_result_callback,
        ln_steps=ln_steps,
        readings=readings,
        initial_spectrum=initial_spectrum,
        default_initial=default_initial,
        solve_func=_solve,
        solve_kwargs={},
        method_name="bayesian_foils",
        extra_output={"prior_model": prior_model},
        calculate_errors=calculate_errors,
        noise_level=noise_level,
        n_montecarlo=n_montecarlo,
        random_state=random_state,
        save_result=False,
        reading_uncertainties=reading_uncertainties,
        reading_covariance=reading_covariance,
        noise_model=noise_model,
        measurement_time=measurement_time,
    )
    if "stats" in holder:
        stats = holder["stats"]
        result["spectrum_uncertainty"] = stats["spectrum_uncertainty"]
        result["spectrum_lower"] = np.maximum(stats["spectrum_lower"], 0.0)
        result["spectrum_upper"] = stats["spectrum_upper"]
        result["bayesian_foils_stats"] = stats
    if save_result and save_result_callback is not None:
        save_result_callback(result)
    return result


def _rebin_integrated(
    values: np.ndarray, edges_old: np.ndarray, edges_new: np.ndarray
) -> np.ndarray:
    """Conservatively redistribute bin-integrated values onto new edges."""
    result = np.zeros(edges_new.size - 1, dtype=float)
    for i, value in enumerate(values):
        left, right = edges_old[i], edges_old[i + 1]
        overlap = np.maximum(
            0.0,
            np.minimum(right, edges_new[1:]) - np.maximum(left, edges_new[:-1]),
        )
        total = right - left
        if total > 0:
            result += float(value) * overlap / total
    return result


def rebin_sensitivities(
    sensitivities: dict[str, np.ndarray],
    edges_old: np.ndarray,
    centers_new: np.ndarray,
) -> dict[str, np.ndarray]:
    """Rebin stored (dlnE-weighted) sensitivities onto a new energy grid.

    The returned arrays are per-MeV sensitivities suitable for constructing
    a new :class:`~bssunfold.Detector` on ``centers_new``.
    """
    from ._matrix_utils import compute_log_steps
    from .dose_calculation import energy_bin_edges

    centers_new = np.asarray(centers_new, dtype=float)
    edges_old = np.asarray(edges_old, dtype=float)
    reverse = edges_old[0] > edges_old[-1]
    if reverse:
        edges_old = edges_old[::-1]
    edges_new = energy_bin_edges(centers_new)
    ln_steps = compute_log_steps(centers_new, centers_new.size) * np.log(10.0)
    ln_steps = np.maximum(ln_steps, _TINY)
    rebinned: dict[str, np.ndarray] = {}
    for name, values in sensitivities.items():
        series = np.asarray(values, dtype=float)
        if reverse:
            series = series[::-1]
        integrated = _rebin_integrated(series, edges_old, edges_new)
        rebinned[name] = integrated / ln_steps
    return rebinned


def bayesian_foils_sensitivity(
    detector,
    readings: dict[str, float],
    *,
    prior_models: tuple[str | dict[str, Any], ...] = (
        "weisskopf",
        "1g+weisskopf",
        "2g+weisskopf",
    ),
    group_structures: tuple[int, ...] = (10, 20, 30, 40, 50),
    relative_uncertainty: float = 0.05,
    response_uncertainty: float = 0.0,
    n_walkers: int = 16,
    n_steps: int = 200,
    burn_in: int = 50,
    n_response_samples: int = 1,
    random_state: int | None = None,
    max_neutron_energy: float | None = None,
    reading_uncertainties: dict[str, float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Sweep prior models and group structures (structural uncertainty).

    Each combination is unfolded on the corresponding rebinned detector
    and scored with :func:`bayesian_foils_fit_metrics`, following the
    sensitivity analysis in Butt et al. (2026).  Returns ``runs`` (one
    entry per combination) and the index of the best reduced chi-squared
    fit under ``best``.
    """
    from .detector import Detector

    mask = detector._max_energy_mask(max_neutron_energy)
    centers = np.asarray(detector.E_MeV, dtype=float)[mask]
    # Rebuild edges from the masked centres so they stay aligned.
    from .dose_calculation import energy_bin_edges

    edges = energy_bin_edges(centers)
    sensitivities = {
        name: np.asarray(values, dtype=float)[mask]
        for name, values in detector.sensitivities.items()
    }
    runs: list[dict[str, Any]] = []
    for n_bins in group_structures:
        if n_bins < 2:
            raise ValueError("group structures need at least two bins")
        new_centers = np.linspace(centers.min(), centers.max(), n_bins)
        rebinned = rebin_sensitivities(sensitivities, edges, new_centers)
        sub_detector = Detector(
            E_MeV=new_centers,
            sensitivities=rebinned,
            cc_type=getattr(detector, "cc_type", "ICRP116"),
        )
        for prior in prior_models:
            result = sub_detector.unfold_bayesian_foils(
                readings,
                prior_model=prior,
                relative_uncertainty=relative_uncertainty,
                response_uncertainty=response_uncertainty,
                n_walkers=n_walkers,
                n_steps=n_steps,
                burn_in=burn_in,
                n_response_samples=n_response_samples,
                random_state=random_state,
                reading_uncertainties=reading_uncertainties,
            )
            stats = result["bayesian_foils_stats"]
            runs.append(
                {
                    "prior_model": prior,
                    "n_bins": int(n_bins),
                    "n_parameters": stats["n_parameters"],
                    "chi2": stats["chi2"],
                    "chi2_reduced": stats["chi2_reduced"],
                    "sigma_phi_ave": stats["sigma_phi_ave"],
                    "acceptance_fraction": stats["acceptance_fraction"],
                    "spectrum": result["spectrum"],
                    "spectrum_uncertainty": result["spectrum_uncertainty"],
                }
            )

    best = None
    finite = [
        (i, run["chi2_reduced"])
        for i, run in enumerate(runs)
        if np.isfinite(run["chi2_reduced"])
    ]
    if finite:
        best = min(finite, key=lambda pair: pair[1])[0]
    return {"runs": runs, "best": best}
