"""Tests for the reference-spectrum library and initial-spectrum ranking."""

import numpy as np
import pytest

from bssunfold.constants import RF_GSF
from bssunfold.core.detector import Detector
from bssunfold.core.dose_calculation import energy_bin_edges
from bssunfold.core.initial_spectrum import (
    PriorSuggestion,
    _rebin_log,
    list_reference_spectra,
    load_reference_spectrum,
    rank_initial_spectra,
    suggest_initial_spectrum,
)


def _log_grid(n=61, lo=1e-9, hi=631.0):
    return np.logspace(np.log10(lo), np.log10(hi), n)


def _synthetic_response(n_det=4, n_energy=40):
    E = np.logspace(-9, 2, n_energy)
    centers = np.log(E)
    sensitivities = {}
    for k in range(n_det):
        mu = -6.0 + 3.0 * k
        sensitivities[f"det_{k}"] = np.exp(-0.5 * ((centers - mu) / 2.5) ** 2)
    return E, sensitivities


def _readings_from(E, sensitivities, name, scale=3.0):
    _, phi = load_reference_spectrum(name, E)
    return {
        key: float(scale * np.dot(np.asarray(sens), phi))
        for key, sens in sensitivities.items()
    }


def test_library_is_nonempty_and_stable():
    names = list_reference_spectra()
    assert isinstance(names, tuple)
    assert names == tuple(sorted(names))
    assert {"flat", "one_over_e", "iso_cf252", "iso_ambe"} <= set(names)
    assert len(names) >= 8


def test_load_native_grid_is_physical():
    E, phi = load_reference_spectrum("iso_cf252")
    assert E.shape == phi.shape
    assert E.size == 61
    assert np.all(np.diff(E) > 0)
    assert np.all(np.isfinite(phi))
    assert np.all(phi >= 0)
    assert np.max(phi) > 0


def test_load_unknown_name_raises():
    with pytest.raises(ValueError, match="Unknown reference spectrum"):
        load_reference_spectrum("not_a_real_spectrum")


def test_rebin_identity_and_conservation():
    E = _log_grid()
    edges = energy_bin_edges(E)
    lo, hi = edges[:-1], edges[1:]
    phi = np.ones(E.size)
    fluence = phi * np.log(hi / lo)

    same = _rebin_log(lo, hi, fluence, lo, hi)
    np.testing.assert_allclose(same, fluence, rtol=1e-12, atol=0)

    # Coarser grid: half the bins, same log range.
    E_coarse = np.logspace(np.log10(E[0]), np.log10(E[-1]), 31)
    c_edges = energy_bin_edges(E_coarse)
    coarse = _rebin_log(lo, hi, fluence, c_edges[:-1], c_edges[1:])
    assert coarse.shape == (E_coarse.size,)
    assert np.all(coarse >= 0)
    integral_fine = np.sum(fluence)
    # `_rebin_log` returns bin-integrated fluence, not a density.
    integral_coarse = np.sum(coarse)
    assert integral_coarse == pytest.approx(integral_fine, rel=1e-10)


def test_rebin_zero_outside_source_range():
    src_lo = np.array([1.0, 10.0])
    src_hi = np.array([10.0, 100.0])
    tgt_lo = np.array([0.01, 100.0])
    tgt_hi = np.array([0.1, 1000.0])
    out = _rebin_log(src_lo, src_hi, np.array([1.0, 2.0]), tgt_lo, tgt_hi)
    np.testing.assert_allclose(out, [0.0, 0.0])


def test_load_onto_target_grid():
    E = np.logspace(-9, 2, 40)
    _, phi = load_reference_spectrum("iso_ambe", E)
    assert phi.shape == E.shape
    assert np.all(np.isfinite(phi))
    assert np.all(phi >= 0)
    assert np.max(phi) > 0


def test_selector_recovers_generating_spectrum():
    E, sensitivities = _synthetic_response()
    readings = _readings_from(E, sensitivities, "iso_ambe")
    result = suggest_initial_spectrum(
        readings,
        E,
        sensitivities,
        candidates=["iso_cf252", "iso_ambe", "maxwellian_thermal"],
    )
    assert isinstance(result, PriorSuggestion)
    assert result.name == "iso_ambe"
    assert result.chi_squared == pytest.approx(0.0, abs=1e-10)
    assert "iso_ambe" in result.scores
    assert "flat" in result.scores  # baseline always included
    assert result.spectrum.shape == E.shape
    assert result.source


def test_selector_ranking_and_top_k():
    E, sensitivities = _synthetic_response()
    readings = _readings_from(E, sensitivities, "iso_cf252")
    ranked = rank_initial_spectra(
        readings,
        E,
        sensitivities,
        candidates=["iso_ambe", "iso_cf252"],
        top_k=3,
    )
    assert len(ranked) == 3
    assert ranked[0].name == "iso_cf252"
    assert [r.chi_squared for r in ranked] == sorted(r.chi_squared for r in ranked)
    assert all(r.scores == ranked[0].scores for r in ranked)


def test_selector_with_explicit_uncertainties_and_energy_mask():
    E, sensitivities = _synthetic_response()
    mask = np.asarray(E) <= 1.0
    E_use = np.asarray(E)[mask]
    sens_use = {name: np.asarray(sens)[mask] for name, sens in sensitivities.items()}
    _, phi = load_reference_spectrum("iso_cf252", E_use)
    readings = {
        name: float(2.0 * np.dot(sens_use[name], phi)) for name in sens_use
    }
    errors = {name: 0.05 * value for name, value in readings.items()}
    result = suggest_initial_spectrum(
        readings,
        E,
        sensitivities,
        reading_uncertainties=errors,
        max_neutron_energy=1.0,
    )
    assert result.name == "iso_cf252"
    assert result.spectrum.shape == (int(mask.sum()),)


def test_selector_validation_errors():
    E, sensitivities = _synthetic_response()
    readings = _readings_from(E, sensitivities, "flat")
    with pytest.raises(ValueError, match="Unknown reference spectra"):
        suggest_initial_spectrum(readings, E, sensitivities, candidates=["bogus"])
    with pytest.raises(ValueError, match="relative_uncertainty"):
        suggest_initial_spectrum(readings, E, sensitivities, relative_uncertainty=0)
    with pytest.raises(ValueError, match="top_k"):
        rank_initial_spectra(readings, E, sensitivities, top_k=0)
    with pytest.raises(ValueError, match="No detectors"):
        suggest_initial_spectrum({}, E, sensitivities)
    with pytest.raises(ValueError, match="fewer than two energy bins"):
        suggest_initial_spectrum(readings, E, sensitivities, max_neutron_energy=1e-12)


def test_detector_wrapper_and_smoke_with_unfold():
    detector = Detector(RF_GSF)
    E = detector.E_MeV
    _, phi = load_reference_spectrum("iso_cf252", E)
    readings = {
        name: float(np.dot(np.asarray(sens), phi))
        for name, sens in detector.sensitivities.items()
    }
    before = detector.E_MeV.copy()

    best = detector.suggest_initial_spectrum(readings)
    assert isinstance(best, PriorSuggestion)
    assert best.name == "iso_cf252"
    assert best.spectrum.shape == E.shape
    np.testing.assert_array_equal(detector.E_MeV, before)

    ranked = detector.rank_initial_spectra(readings, top_k=2)
    assert len(ranked) == 2
    assert ranked[0].name == best.name

    result = detector.unfold_maxed(
        readings,
        initial_spectrum=best.spectrum,
        max_iterations=50,
    )
    assert result["spectrum"].shape == E.shape
    assert np.all(np.isfinite(result["spectrum"]))
