"""Tests for the POU parametric-iterative unfolding method.

Covers the four-component spectral model, the chi-squared acceptance
treatment, the EM chain, the ensemble statistics and the ``Detector``
integration, following Quero-Ballesteros et al., Nucl. Instrum. Methods A
1096 (2027) 172302.
"""

import numpy as np
import pytest
from scipy.stats import chi2 as chi2_dist

from bssunfold import Detector
from bssunfold.core import (
    aggregate_spectra,
    chi2_acceptance_interval,
    chi2_statistic,
    detector_deviations,
    em_chain,
    integral_diagnostics,
    region_fluence,
    select_chi2_consistent,
    solve_pou,
    unfold_pou,
)
from bssunfold.core._spectral_components import (
    DEFAULT_POU_PARAMETER_SPACE,
    component_shapes,
    epithermal_component,
    general_peak_component,
    maxwellian_component,
    pou_spectrum,
    sample_pou_parameters,
    watt_component,
)

# ---------------------------------------------------------------------------
# Synthetic problem helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def energy():
    return np.logspace(-9, 3, 120)  # MeV, meV-GeV


@pytest.fixture
def synthetic():
    """Small dense synthetic system with a peaked positive truth."""
    rng = np.random.default_rng(7)
    n, m = 120, 6
    A = rng.random((m, n)) + 0.1
    x_true = np.zeros(n)
    x_true[5:15] = np.linspace(1.0, 0.2, 10)
    x_true[20:26] = 0.4
    b = A @ x_true
    return A, b, x_true


@pytest.fixture
def default_params():
    return {
        name: 0.5 * (low + high)
        for name, (low, high) in DEFAULT_POU_PARAMETER_SPACE.items()
    }


# ---------------------------------------------------------------------------
# Four-component spectral model
# ---------------------------------------------------------------------------


class TestSpectralComponents:
    def test_maxwellian_peak_at_temperature(self):
        T = 2.53e-8
        E = np.logspace(-10, -6, 2000)
        phi = maxwellian_component(E, T)
        assert np.all(phi >= 0)
        assert E[np.argmax(phi)] == pytest.approx(T, rel=0.01)

    def test_epithermal_ideal_one_over_e(self):
        # Between Ed and beta the b=0 shape is ~1/E (the exp(-E/beta)
        # factor is negligible for E << beta).
        E = np.array([1e-5, 1e-4])
        phi = epithermal_component(E, b=0.0, beta=10.0)
        expected = E[0] / E[1]
        assert phi[1] / phi[0] == pytest.approx(expected, rel=1e-3)

    def test_epithermal_low_energy_cutoff(self):
        # Well below Ed the [1 - exp(-(E/Ed)^2)] factor suppresses the
        # shape with respect to the pure power law.
        E = np.array([1e-9, 1e-7])
        phi = epithermal_component(E, b=0.0, beta=1.0)
        cutoff_factor = phi[0] / (1.0 / E[0])
        assert cutoff_factor < 1e-3

    def test_general_peak_maximum_location(self):
        b_g, c_g = 2.0, 2.0
        E = np.logspace(-3, 2, 5000)
        phi = general_peak_component(E, b_g, c_g)
        expected = c_g * (b_g - 1.0) / b_g
        assert E[np.argmax(phi)] == pytest.approx(expected, rel=0.02)

    def test_general_peak_b_g_one_is_exponential(self):
        E = np.linspace(0.1, 5.0, 20)
        phi = general_peak_component(E, b_g=1.0, c_g=3.0)
        np.testing.assert_allclose(phi, np.exp(-E / 3.0))

    def test_watt_positive_and_finite(self):
        E = np.logspace(-2, 2, 200)
        phi = watt_component(E, 1.0, 2.0)
        assert np.all(np.isfinite(phi))
        assert np.all(phi >= 0)
        assert np.sum(phi) > 0

    def test_energy_validation(self):
        for bad in (np.array([0.0, 1.0]), np.array([-1.0, 1.0]), np.array([np.nan])):
            with pytest.raises(ValueError):
                maxwellian_component(bad, 2.5e-8)

    def test_parameter_validation(self):
        E = np.logspace(-3, 1, 20)
        with pytest.raises(ValueError):
            maxwellian_component(E, 0.0)
        with pytest.raises(ValueError):
            epithermal_component(E, b=0.0, beta=-1.0)
        with pytest.raises(ValueError):
            general_peak_component(E, b_g=0.0, c_g=1.0)
        with pytest.raises(ValueError):
            watt_component(E, b_w=1.0, c_w=0.0)

    def test_component_shapes_are_region_masked(self, energy, default_params):
        shapes = component_shapes(energy, default_params)
        assert set(shapes) == {"thermal", "epithermal", "fast", "high"}
        masks = {
            "thermal": energy < 3.5e-7,
            "epithermal": (energy >= 3.5e-7) & (energy < 0.1),
            "fast": (energy >= 0.1) & (energy < 20.0),
            "high": energy >= 20.0,
        }
        for name, mask in masks.items():
            assert np.all(shapes[name][~mask] == 0)
            assert np.any(shapes[name][mask] > 0)
        # The regions tile the grid: every bin belongs to one component.
        total = sum(shapes.values())
        assert np.all(total > 0)

    def test_component_shapes_without_high(self, energy, default_params):
        shapes = component_shapes(energy, default_params, include_high=False)
        assert "high" not in shapes

    def test_pou_spectrum_linear_in_amplitudes(self, energy, default_params):
        amps = {"thermal": 2.0, "epithermal": 0.5, "fast": 1.5, "high": 0.25}
        doubled = {name: 2.0 * value for name, value in amps.items()}
        base = pou_spectrum(energy, default_params, amplitudes=amps)
        twice = pou_spectrum(energy, default_params, amplitudes=doubled)
        np.testing.assert_allclose(twice, 2.0 * base)

    def test_unknown_peak_model_raises(self, energy, default_params):
        with pytest.raises(ValueError):
            component_shapes(energy, default_params, fast_model="nope")

    def test_sample_parameters_bounds_and_count(self):
        samples = sample_pou_parameters(n_samples=25, random_state=3)
        assert len(samples) == 25
        for sample in samples:
            assert set(sample) == set(DEFAULT_POU_PARAMETER_SPACE)
            for name, (low, high) in DEFAULT_POU_PARAMETER_SPACE.items():
                assert low <= sample[name] <= high

    def test_sample_parameters_reproducible(self):
        a = sample_pou_parameters(n_samples=5, random_state=11)
        b = sample_pou_parameters(n_samples=5, random_state=11)
        assert a == b

    def test_sample_parameters_validation(self):
        with pytest.raises(ValueError):
            sample_pou_parameters(n_samples=0)
        with pytest.raises(ValueError):
            sample_pou_parameters(parameter_space={"a": (2.0, 1.0)})
        with pytest.raises(ValueError):
            sample_pou_parameters(parameter_space={"a": (np.nan, 1.0)})
        with pytest.raises(ValueError):
            sample_pou_parameters(parameter_space={})


# ---------------------------------------------------------------------------
# Chi-squared statistics
# ---------------------------------------------------------------------------


class TestChi2Statistics:
    def test_perfect_fit_gives_zero(self, synthetic):
        A, _, x_true = synthetic
        assert chi2_statistic(A, A @ x_true, x_true) == pytest.approx(0.0)

    def test_chi2_scales_with_sigma(self, synthetic):
        A, b, x_true = synthetic
        sigma = np.full_like(b, 2.0)
        value = chi2_statistic(A, b, x_true, sigma)
        expected = np.sum(((b - A @ x_true) / sigma) ** 2)
        assert value == pytest.approx(expected)

    def test_acceptance_interval_matches_scipy(self):
        ndof, level = 5, 0.68
        low, high = chi2_acceptance_interval(ndof, level)
        expected = chi2_dist.ppf([0.5 - level / 2, 0.5 + level / 2], ndof)
        np.testing.assert_allclose([low, high], expected)
        assert low <= chi2_dist.ppf(0.5, ndof) <= high

    def test_acceptance_interval_validation(self):
        with pytest.raises(ValueError):
            chi2_acceptance_interval(0)
        with pytest.raises(ValueError):
            chi2_acceptance_interval(3, level=1.0)

    def test_detector_deviations(self):
        A = np.eye(3)
        b = np.array([1.0, 2.0, 3.0])
        x = np.array([1.0, 1.0, 3.0])
        sigma = np.array([1.0, 2.0, 0.5])
        np.testing.assert_allclose(
            detector_deviations(A, b, x, sigma), [0.0, 0.5, 0.0]
        )


# ---------------------------------------------------------------------------
# EM chain and solution selection
# ---------------------------------------------------------------------------


class TestEmChain:
    def test_records_iterates_and_improves_chi2(self, synthetic):
        A, b, _ = synthetic
        x0 = np.ones(A.shape[1])
        iterates, chi2_values, converged = em_chain(
            A, b, x0, max_iterations=200, tolerance=1e-6
        )
        assert iterates.shape == (len(chi2_values), A.shape[1])
        assert np.all(np.isfinite(iterates))
        assert np.all(iterates >= 0)
        assert chi2_values[-1] < chi2_values[0]
        assert isinstance(converged, bool)

    def test_converges_with_loose_tolerance(self, synthetic):
        A, b, _ = synthetic
        _, chi2_values, converged = em_chain(
            A, b, np.ones(A.shape[1]), max_iterations=500, tolerance=0.1
        )
        assert converged
        assert len(chi2_values) < 500

    def test_validation(self, synthetic):
        A, b, _ = synthetic
        with pytest.raises(ValueError):
            em_chain(A, b, np.ones(A.shape[1]), max_iterations=0)

    def test_selection_stays_in_interval(self, synthetic):
        A, b, _ = synthetic
        iterates, chi2_values, _ = em_chain(
            A, b, np.ones(A.shape[1]), max_iterations=300, tolerance=1e-6
        )
        interval = (float(np.min(chi2_values)), float(np.max(chi2_values)))
        selected, selected_chi2, targets = select_chi2_consistent(
            chi2_values,
            iterates,
            interval,
            ndof=A.shape[0],
            rng=np.random.default_rng(0),
        )
        assert selected.shape[0] == selected_chi2.shape[0] == len(targets)
        assert np.all(selected_chi2 >= interval[0])
        assert np.all(selected_chi2 <= interval[1])
        assert np.all(np.isfinite(selected))

    def test_selection_fallback_when_no_iterate_accepted(self, synthetic):
        A, _, _ = synthetic
        solutions = np.arange(20, dtype=float).reshape(2, 10)
        chi2_values = np.array([1e6, 2e6])
        selected, selected_chi2, _ = select_chi2_consistent(
            chi2_values, solutions, (10.0, 20.0), ndof=A.shape[0]
        )
        assert selected.shape == (1, 10)
        assert selected_chi2.shape == (1,)
        # The closest to the theoretical median is the smallest chi2 here.
        np.testing.assert_allclose(selected[0], solutions[0])

    def test_selection_reproducible(self, synthetic):
        A, b, _ = synthetic
        iterates, chi2_values, _ = em_chain(
            A, b, np.ones(A.shape[1]), max_iterations=100, tolerance=1e-6
        )
        interval = (float(np.min(chi2_values)), float(np.max(chi2_values)))
        first = select_chi2_consistent(
            chi2_values,
            iterates,
            interval,
            ndof=A.shape[0],
            rng=np.random.default_rng(5),
        )
        second = select_chi2_consistent(
            chi2_values,
            iterates,
            interval,
            ndof=A.shape[0],
            rng=np.random.default_rng(5),
        )
        np.testing.assert_allclose(first[0], second[0])
        np.testing.assert_allclose(first[2], second[2])

    def test_selection_deduplicate(self, synthetic):
        A, _, _ = synthetic
        solutions = np.arange(10, dtype=float).reshape(10, 1)
        # All iterates share the same target-nearest solution when targets
        # are identical; deduplicate keeps a single row.
        chi2_values = np.linspace(1.0, 2.0, 10)
        selected, _, _ = select_chi2_consistent(
            chi2_values,
            solutions,
            (0.0, 10.0),
            ndof=4,
            n_targets=10,
            rng=np.random.default_rng(1),
            deduplicate=True,
        )
        assert len(np.unique(selected)) == selected.shape[0]

    def test_selection_length_mismatch(self):
        with pytest.raises(ValueError):
            select_chi2_consistent(
                np.ones(3), np.ones((2, 4)), (0.0, 2.0), ndof=2
            )


# ---------------------------------------------------------------------------
# Ensemble aggregation and integral diagnostics
# ---------------------------------------------------------------------------


class TestAggregation:
    def test_known_median_and_band(self):
        solutions = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        summary = aggregate_spectra(solutions, level=0.68)
        np.testing.assert_allclose(summary["median"], [3.0, 4.0])
        assert np.all(summary["lower"] <= summary["median"])
        assert np.all(summary["median"] <= summary["upper"])
        assert summary["n_solutions"] == 3

    def test_covariance_shape_and_symmetry(self):
        rng = np.random.default_rng(0)
        solutions = rng.random((50, 12))
        summary = aggregate_spectra(solutions)
        cov = summary["covariance"]
        assert cov.shape == (12, 12)
        np.testing.assert_allclose(cov, cov.T)
        assert np.all(np.linalg.eigvalsh(cov) >= -1e-12)

    def test_single_solution(self):
        summary = aggregate_spectra(np.ones((1, 5)))
        np.testing.assert_allclose(summary["lower"], np.ones(5))
        np.testing.assert_allclose(summary["upper"], np.ones(5))
        np.testing.assert_allclose(summary["covariance"], np.zeros((5, 5)))

    def test_band_level_validation(self):
        with pytest.raises(ValueError):
            aggregate_spectra(np.ones((2, 3)), level=1.0)

    def test_region_fluence_partition(self, energy):
        spectrum = np.ones_like(energy)
        regions = region_fluence(spectrum, energy)
        assert regions["total"] == pytest.approx(
            regions["thermal"]
            + regions["epithermal"]
            + regions["fast"]
            + regions["high"]
        )

    def test_integral_diagnostics_keys(self, energy):
        spectrum = np.ones_like(energy)
        diag = integral_diagnostics(spectrum, energy)
        for key in (
            "fluence_thermal",
            "fluence_epithermal",
            "fluence_fast",
            "fluence_high",
            "fluence_total",
            "h10",
            "energy_fluence_averaged",
            "energy_dose_averaged",
        ):
            assert key in diag
            assert np.isfinite(diag[key])
        assert diag["energy_fluence_averaged"] > 0
        assert diag["energy_dose_averaged"] > 0


# ---------------------------------------------------------------------------
# solve_pou
# ---------------------------------------------------------------------------


@pytest.fixture
def pou_kwargs():
    return dict(n_spectra=12, max_iterations=60, tolerance=1e-4, random_state=1)


class TestSolvePou:
    def test_returns_finite_nonnegative_spectrum(self, synthetic, energy, pou_kwargs):
        A, b, _ = synthetic
        spectrum, diagnostics = solve_pou(A, b, None, energy, **pou_kwargs)
        assert spectrum.shape == (A.shape[1],)
        assert np.all(np.isfinite(spectrum))
        assert np.all(spectrum >= 0)

    def test_diagnostics_keys(self, synthetic, energy, pou_kwargs):
        A, b, _ = synthetic
        _, diagnostics = solve_pou(A, b, None, energy, **pou_kwargs)
        for key in (
            "spectrum_median",
            "spectrum_lower",
            "spectrum_upper",
            "spectrum_covariance",
            "pou_n_spectra",
            "pou_n_accepted",
            "pou_chi2_interval",
            "pou_chi2_median_theory",
            "pou_ndof",
            "pou_integrals",
        ):
            assert key in diagnostics
        assert diagnostics["pou_n_accepted"] >= 1
        assert diagnostics["pou_ndof"] == A.shape[0]

    def test_band_ordering_and_covariance(self, synthetic, energy, pou_kwargs):
        A, b, _ = synthetic
        spectrum, diagnostics = solve_pou(A, b, None, energy, **pou_kwargs)
        np.testing.assert_allclose(spectrum, diagnostics["spectrum_median"])
        assert np.all(diagnostics["spectrum_lower"] <= spectrum)
        assert np.all(spectrum <= diagnostics["spectrum_upper"])
        cov = diagnostics["spectrum_covariance"]
        assert cov.shape == (A.shape[1], A.shape[1])
        np.testing.assert_allclose(cov, cov.T)

    def test_reproducible(self, synthetic, energy, pou_kwargs):
        A, b, _ = synthetic
        first = solve_pou(A, b, None, energy, **pou_kwargs)
        second = solve_pou(A, b, None, energy, **pou_kwargs)
        np.testing.assert_allclose(first[0], second[0])
        np.testing.assert_allclose(
            first[1]["pou_chi2_accepted"], second[1]["pou_chi2_accepted"]
        )

    def test_parameter_space_override(self, synthetic, energy):
        A, b, _ = synthetic
        space = {"epithermal.b": (0.0, 0.0), "epithermal.beta": (1.0, 1.0)}
        _, diagnostics = solve_pou(
            A, b, None, energy, parameter_space=space, n_spectra=3,
            max_iterations=10, random_state=0,
        )
        assert diagnostics["pou_parameter_space"]["epithermal.b"] == (0.0, 0.0)

    def test_missing_required_parameters_raises(self, synthetic, energy):
        A, b, _ = synthetic
        with pytest.raises(ValueError, match="missing required keys"):
            solve_pou(
                A, b, None, energy, fast_model="watt", n_spectra=2,
                max_iterations=5,
            )

    def test_return_ensemble(self, synthetic, energy, pou_kwargs):
        A, b, _ = synthetic
        _, diagnostics = solve_pou(
            A, b, None, energy, return_ensemble=True, **pou_kwargs
        )
        ensemble = diagnostics["pou_ensemble"]
        assert ensemble.ndim == 2
        assert ensemble.shape[1] == A.shape[1]
        assert ensemble.shape[0] == diagnostics["pou_n_accepted"]

    def test_input_validation(self, synthetic, energy):
        A, b, _ = synthetic
        with pytest.raises(ValueError):
            solve_pou(A, b, None, energy[:-1])
        with pytest.raises(ValueError):
            solve_pou(A, b, None, energy, n_spectra=0)
        with pytest.raises(ValueError):
            solve_pou(A, b, None, energy, acceptance_level=1.5)
        with pytest.raises(ValueError):
            solve_pou(A, b, None, energy, band_level=0.0)
        with pytest.raises(ValueError):
            solve_pou(A, b, None, energy, xi_max=0.0)


# ---------------------------------------------------------------------------
# Detector integration
# ---------------------------------------------------------------------------


@pytest.fixture
def detector():
    return Detector()


@pytest.fixture
def readings(detector):
    return {
        name: 100.0 * (1.0 + 0.2 * index)
        for index, name in enumerate(detector.detector_names)
    }


class TestDetectorPou:
    def test_unfold_pou_structure(self, detector, readings):
        result = detector.unfold_pou(
            readings, n_spectra=6, max_iterations=25, random_state=0
        )
        for key in (
            "spectrum",
            "spectrum_lower",
            "spectrum_upper",
            "spectrum_covariance",
            "pou_stats",
            "doserates",
            "conditioning",
            "method",
        ):
            assert key in result
        assert result["method"] == "POU"
        assert result["spectrum"].shape == (detector.n_energy_bins,)
        assert result["spectrum_covariance"].shape == (
            detector.n_energy_bins,
            detector.n_energy_bins,
        )

    def test_unfold_pou_reproducible(self, detector, readings):
        first = detector.unfold_pou(
            readings, n_spectra=5, max_iterations=20, random_state=3
        )
        second = detector.unfold_pou(
            readings, n_spectra=5, max_iterations=20, random_state=3
        )
        np.testing.assert_allclose(first["spectrum"], second["spectrum"])

    def test_unfold_pou_max_neutron_energy(self, detector, readings):
        cutoff = float(detector.E_MeV[detector.n_energy_bins // 2])
        result = detector.unfold_pou(
            readings,
            n_spectra=5,
            max_iterations=20,
            max_neutron_energy=cutoff,
            random_state=0,
        )
        assert result["spectrum"].shape == (detector.n_energy_bins,)
        assert result["spectrum_covariance"].shape == (
            detector.n_energy_bins,
            detector.n_energy_bins,
        )
        assert np.all(result["spectrum"][detector.E_MeV > cutoff] == 0)

    def test_unfold_pou_reading_uncertainties(self, detector, readings):
        uncertainties = {name: 5.0 for name in readings}
        result = detector.unfold_pou(
            readings,
            reading_uncertainties=uncertainties,
            n_spectra=5,
            max_iterations=20,
            random_state=0,
        )
        assert result["sigma_source"] == "reading_uncertainties"

    def test_unfold_pou_monte_carlo(self, detector, readings):
        result = detector.unfold_pou(
            readings,
            n_spectra=4,
            max_iterations=15,
            calculate_errors=True,
            n_montecarlo=4,
            random_state=0,
        )
        assert "spectrum_uncert_mean" in result
        assert result["montecarlo_samples"] == 4

    def test_unfold_pou_empty_readings(self, detector):
        with pytest.raises(ValueError):
            detector.unfold_pou({}, n_spectra=2, max_iterations=5)


# ---------------------------------------------------------------------------
# Wrapper-level checks
# ---------------------------------------------------------------------------


class TestUnfoldPouWrapper:
    def test_wrapper_returns_standard_keys(self, detector, readings):
        sensitivities = detector.sensitivities
        cc = detector._get_interpolated_cc()
        result = unfold_pou(
            detector_names=detector.detector_names,
            n_energy_bins=detector.n_energy_bins,
            E_MeV=detector.E_MeV,
            sensitivities=sensitivities,
            cc_icrp116=cc,
            save_result_callback=lambda _: None,
            readings=readings,
            ln_steps=detector.ln_steps,
            n_spectra=4,
            max_iterations=10,
            random_state=0,
        )
        assert "spectrum" in result
        assert "pou_stats" in result
        assert result["pou_stats"]["pou_n_spectra"] >= 1
