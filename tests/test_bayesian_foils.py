"""Tests for the parametric Bayesian foil unfolding method.

Covers the clean-room implementation of Butt et al. (2026), NIMA A
1096 172265: parametric model, bounded prior, Gaussian likelihood,
ensemble sampling, response-matrix uncertainty propagation, fit metrics
and the prior x group-structure sensitivity sweep.
"""

from __future__ import annotations

import numpy as np
import pytest

from bssunfold import RF_GSF, Detector
from bssunfold.core.unfold_bayesian_foils import (
    PRESET_PRIOR_MODELS,
    _ModelSpec,
    _normalize_prior_model,
    _spectrum_from_params,
    bayesian_foils_fit_metrics,
    rebin_sensitivities,
    solve_bayesian_foils,
)


@pytest.fixture(scope="module")
def detector() -> Detector:
    return Detector(RF_GSF)


@pytest.fixture(scope="module")
def readings(detector: Detector) -> dict[str, float]:
    e = detector.E_MeV
    truth = 1e6 * np.exp(-((e - 5.0) ** 2) / (2 * 0.8**2))
    truth += 5e4 * e * np.exp(-e / 1.5)
    raw = detector.Amat.T @ truth
    rng = np.random.default_rng(42)
    raw = raw * rng.normal(1.0, 0.03, size=raw.size)
    return dict(zip(detector.detector_names, raw, strict=True))


def test_preset_models_resolve(detector: Detector, readings: dict[str, float]):
    A, b, selected = detector._build_system(readings)
    for name in PRESET_PRIOR_MODELS:
        spec = _normalize_prior_model(name, A, b, detector.E_MeV)
        assert isinstance(spec, _ModelSpec)
        assert spec.n_params > 0
        assert spec.bounds.shape == (spec.n_params, 2)
        assert np.all(spec.bounds[:, 1] > spec.bounds[:, 0])


def test_spectrum_from_params_physically_bounded():
    E = np.linspace(0.1, 10.0, 50)
    spec = _ModelSpec(
        bounds=np.array([[0.1, 5.0], [0.1, 2.0], [0.0, 10.0], [0.1, 3.0], [0.0, 5.0]]),
        names=[
            "peak0_mean",
            "peak0_width",
            "peak0_scale",
            "evap_temperature",
            "evap_scale",
        ],
        peaks=[
            {"mean_index": 0, "mean_fixed": None, "width_index": 1, "scale_index": 2}
        ],
        continuum={
            "kind": "weisskopf",
            "power": 2,
            "temperature_index": 3,
            "scale_index": 4,
        },
        e_max=8.0,
    )
    theta = np.array([4.0, 0.5, 2.0, 1.0, 1.0])
    phi = _spectrum_from_params(theta, spec, E)
    assert phi.shape == E.shape
    assert np.all(np.isfinite(phi))
    assert np.all(phi >= 0)
    assert np.all(phi[E > 8.0] == 0.0)


def test_solve_bayesian_foils_smoke(detector: Detector, readings: dict[str, float]):
    A, b, _ = detector._build_system(readings)
    spectrum, stats = solve_bayesian_foils(
        A,
        b,
        detector.E_MeV,
        prior_model="1g+weisskopf",
        sigma=np.maximum(np.abs(b), 1e-6) * 0.05,
        n_walkers=12,
        n_steps=40,
        burn_in=10,
        random_state=0,
    )
    assert spectrum.shape == detector.E_MeV.shape
    assert np.all(np.isfinite(spectrum))
    assert np.all(spectrum >= 0)
    assert 0.0 <= stats["acceptance_fraction"] <= 1.0
    assert stats["n_parameters"] >= 4
    assert stats["chi2"] >= 0
    assert np.isfinite(stats["sigma_phi_ave"])
    assert "peak0_mean" in stats["parameter_samples"]
    assert stats["spectrum_lower"].shape == spectrum.shape
    assert stats["spectrum_upper"].shape == spectrum.shape


def test_response_uncertainty_propagation(
    detector: Detector, readings: dict[str, float]
):
    A, b, _ = detector._build_system(readings)
    common = dict(
        prior_model="1g+weisskopf",
        sigma=np.maximum(np.abs(b), 1e-6) * 0.05,
        n_walkers=12,
        n_steps=30,
        burn_in=10,
        random_state=1,
        n_response_samples=3,
    )
    _, stats_no = solve_bayesian_foils(
        A, b, detector.E_MeV, response_uncertainty=0.0, **common
    )
    _, stats_hi = solve_bayesian_foils(
        A, b, detector.E_MeV, response_uncertainty=0.2, **common
    )
    assert stats_hi["sigma_phi_ave"] >= 0.0
    # pooled samples should exist and have right count
    expected = 12 * (30 - 10) * 3
    assert stats_hi["n_samples_total"] == expected
    assert stats_no["n_samples_total"] == expected


def test_fit_metrics_complexity_penalty():
    A = np.eye(3)
    b = np.array([1.0, 2.0, 3.0])
    sigma = np.ones(3)
    samples = np.tile(b, (10, 1))
    m = bayesian_foils_fit_metrics(A, b, sigma, samples, n_params=1)
    assert m["chi2"] == pytest.approx(0.0)
    assert m["chi2_reduced"] == pytest.approx(0.0)
    # m-p shrinks -> reduced chi2 grows for same residual
    samples_off = samples + 0.1
    m1 = bayesian_foils_fit_metrics(A, b, sigma, samples_off, n_params=1)
    m2 = bayesian_foils_fit_metrics(A, b, sigma, samples_off, n_params=2)
    assert m2["chi2_reduced"] > m1["chi2_reduced"]


def test_rebin_sensitivities_shape(detector: Detector):
    from bssunfold.core.dose_calculation import energy_bin_edges

    edges = energy_bin_edges(detector.E_MeV)
    new_centers = np.linspace(detector.E_MeV.min(), detector.E_MeV.max(), 20)
    rebinned = rebin_sensitivities(detector.sensitivities, edges, new_centers)
    assert set(rebinned) == set(detector.sensitivities)
    for values in rebinned.values():
        assert values.shape == (20,)
        assert np.all(np.isfinite(values))
        assert np.all(values >= 0)


def test_detector_wrapper(detector: Detector, readings: dict[str, float]):
    result = detector.unfold_bayesian_foils(
        readings,
        prior_model="1g+weisskopf",
        relative_uncertainty=0.05,
        n_walkers=12,
        n_steps=30,
        burn_in=10,
        random_state=2,
    )
    for key in (
        "energy", "spectrum", "effective_readings", "residual_norm",
        "method", "doserates", "bayesian_foils_stats",
    ):
        assert key in result
    assert result["method"] == "bayesian_foils"
    assert np.all(np.isfinite(result["spectrum"]))
    assert np.all(result["spectrum"] >= 0)


def test_sensitivity_sweep(detector: Detector, readings: dict[str, float]):
    out = detector.bayesian_foils_sensitivity(
        readings,
        prior_models=("weisskopf", "1g+weisskopf"),
        group_structures=(10, 15),
        n_walkers=12,
        n_steps=20,
        burn_in=5,
        random_state=3,
    )
    assert len(out["runs"]) == 4
    assert out["best"] is None or 0 <= out["best"] < 4
    for run in out["runs"]:
        assert run["chi2"] >= 0
        assert "sigma_phi_ave" in run
        assert run["spectrum"].size == run["n_bins"]


def test_invalid_inputs(detector: Detector, readings: dict[str, float]):
    A, b, _ = detector._build_system(readings)
    with pytest.raises(ValueError, match="n_walkers"):
        solve_bayesian_foils(A, b, detector.E_MeV, n_walkers=3)
    with pytest.raises(ValueError, match="unknown prior_model"):
        solve_bayesian_foils(A, b, detector.E_MeV, prior_model="nope")
    with pytest.raises(ValueError, match="response_covariance"):
        solve_bayesian_foils(
            A, b, detector.E_MeV,
            prior_model="weisskopf",
            response_covariance=np.ones((3, 3)),
        )
