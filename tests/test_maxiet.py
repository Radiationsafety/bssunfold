"""Tests for the MAXIET-style parametric starting spectrum."""

import numpy as np
import pytest

from bssunfold.constants import RF_GSF
from bssunfold.core.detector import Detector
from bssunfold.core.maxiet import (
    DEFAULT_SLOPES,
    DEFAULT_TEMPERATURES,
    MaxietFit,
    fit_maxiet_system,
    maxiet_basis,
    maxiet_spectrum,
)

GRID_TEMPERATURE = float(DEFAULT_TEMPERATURES[8])
GRID_SLOPE = float(DEFAULT_SLOPES[6])


def _grid(n=40):
    return np.logspace(-9, 2, n)


def _synthetic_response(n_det=4, n_energy=40):
    E = np.logspace(-9, 2, n_energy)
    centers = np.log(E)
    sensitivities = {}
    for k in range(n_det):
        mu = -6.0 + 3.0 * k
        sensitivities[f"det_{k}"] = np.exp(-0.5 * ((centers - mu) / 2.5) ** 2)
    return E, sensitivities


def test_basis_shape_and_positivity():
    E = _grid()
    power, maxwell = maxiet_basis(E, 0.025, -1.0)
    assert power.shape == E.shape == maxwell.shape
    assert np.all(np.isfinite(power)) and np.all(np.isfinite(maxwell))
    assert np.all(power >= 0) and np.all(maxwell >= 0)
    assert np.max(power) > 0 and np.max(maxwell) > 0


def test_shape_flattens_maxwellian_tail():
    E = _grid()
    _, plain = maxiet_basis(E, 0.025, -1.0, shape=0.0)
    _, shaped = maxiet_basis(E, 0.025, -1.0, shape=0.5)
    # The tail above the peak must not be pushed down by the shape factor.
    assert np.all(shaped >= plain - 1e-15)
    assert np.max(shaped) > np.max(plain)


def test_thermal_ratio_scales_first_bin():
    E = _grid()
    for ratio in (0.0, 0.5, 3.0):
        p1, m1 = maxiet_basis(E, 0.025, -1.0, thermal_ratio=1.0)
        pr, mr = maxiet_basis(E, 0.025, -1.0, thermal_ratio=ratio)
        # BUMS convention: first bin is tied to the *second* bin of the
        # same basis, not to the unbumped first bin of the unit-ratio basis.
        np.testing.assert_allclose(pr[0], ratio * pr[1])
        np.testing.assert_allclose(mr[0], ratio * mr[1])
        if ratio == 1.0:
            np.testing.assert_allclose(pr, p1)
            np.testing.assert_allclose(mr, m1)


def test_spectrum_is_linear_combination_of_basis():
    E = _grid()
    p, m = maxiet_basis(E, 0.025, -1.0, thermal_ratio=2.0, shape=0.2)
    built = maxiet_spectrum(
        E,
        0.025,
        -1.0,
        thermal_ratio=2.0,
        shape=0.2,
        power_coefficient=1.3,
        maxwell_coefficient=0.7,
    )
    np.testing.assert_allclose(built, 1.3 * p + 0.7 * m)


def test_maxiet_validation():
    E = _grid()
    with pytest.raises(ValueError, match="temperature"):
        maxiet_spectrum(E, 0.0, -1.0)
    with pytest.raises(ValueError, match="shape"):
        maxiet_spectrum(E, 0.025, -1.0, shape=1.5)
    with pytest.raises(ValueError, match="E_MeV"):
        maxiet_spectrum(np.array([-1.0, 1.0]), 0.025, -1.0)


def test_fit_recovers_pure_power_law():
    E, sensitivities = _synthetic_response()
    phi = maxiet_spectrum(
        E, 0.025, -1.0, thermal_ratio=1.0, maxwell_coefficient=0.0
    )
    A = np.asarray([sensitivities[k] for k in sensitivities])
    b = A @ phi
    sigma = np.full(b.shape, 0.01 * np.max(np.abs(b)))

    fit = fit_maxiet_system(
        E,
        A,
        b,
        sigma,
        temperatures=[0.025],
        slopes=[-1.0],
        thermal_ratios=[1.0],
    )
    assert isinstance(fit, MaxietFit)
    assert fit.slope == pytest.approx(-1.0)
    assert fit.chi_squared < 1e-10
    np.testing.assert_allclose(fit.spectrum, phi, rtol=1e-6)
    assert fit.coefficients[1] == pytest.approx(0.0, abs=1e-8)


def test_fit_on_real_detector_and_rank_integration():
    detector = Detector(RF_GSF)
    E = detector.E_MeV
    phi = maxiet_spectrum(
        E, GRID_TEMPERATURE, GRID_SLOPE, maxwell_coefficient=0.3
    )
    readings = {
        name: float(np.dot(np.asarray(sens), phi))
        for name, sens in detector.sensitivities.items()
    }

    fit = detector.fit_maxiet_spectrum(
        readings,
        temperatures=[GRID_TEMPERATURE],
        slopes=[GRID_SLOPE],
        thermal_ratios=[1.0],
    )
    assert fit.spectrum.shape == E.shape
    assert fit.chi_squared < 1e-8

    ranked = detector.rank_initial_spectra(readings, top_k=10)
    names = [item.name for item in ranked]
    assert "maxiet" in names
    assert ranked[0].name == "maxiet"

    without = detector.rank_initial_spectra(readings, top_k=10, include_maxiet=False)
    assert "maxiet" not in [item.name for item in without]
    assert "maxiet" not in without[0].scores


def test_suggest_can_select_maxiet():
    detector = Detector(RF_GSF)
    E = detector.E_MeV
    phi = maxiet_spectrum(
        E, GRID_TEMPERATURE, GRID_SLOPE, maxwell_coefficient=0.3
    )
    readings = {
        name: float(np.dot(np.asarray(sens), phi))
        for name, sens in detector.sensitivities.items()
    }
    best = detector.suggest_initial_spectrum(readings)
    assert best.name == "maxiet"
    result = detector.unfold_maxed(
        readings, initial_spectrum=best.spectrum, max_iterations=50
    )
    assert result["spectrum"].shape == E.shape
    assert np.all(np.isfinite(result["spectrum"]))


def test_fit_validation_errors():
    E, sensitivities = _synthetic_response()
    A = np.asarray([sensitivities[k] for k in sensitivities])
    b = np.ones(A.shape[0])
    sigma = np.ones_like(b)
    with pytest.raises(ValueError, match="grids must not be empty"):
        fit_maxiet_system(E, A, b, sigma, slopes=[])
    with pytest.raises(ValueError, match="Inconsistent"):
        fit_maxiet_system(E, A, b[:-1], sigma[:-1])
