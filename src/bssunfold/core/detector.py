"""Detector class for neutron spectrum unfolding.

This module contains the main Detector class which provides methods for
neutron spectrum unfolding using various algorithms.
"""

from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from ..constants import RF_GSF
from ..logging_config import get_logger
from ..utils.interpolation import discretize_spectra
from ..utils.plotting import plot_with_uncertainty
from ..utils.validators import validate_readings
from ._base_unfolder import _build_system
from .conditioning import (
    ILL_THRESHOLD,
    _attach_conditioning,
    conditioning_diagnostics,
    conditioning_summary,
)
from .dose_calculation import (
    INTEGRATION_RULE,
    SPECTRUM_DEFINITION,
    SPECTRUM_UNITS,
    calculate_dose_rates,
    get_coefficients,
    interpolate_coefficients,
)
from .dose_calculation import (
    energy_bin_edges as _bin_edges_from_centers,
)
from .initial_spectrum import (
    MaxietFit,
    PriorSuggestion,
)
from .initial_spectrum import (
    fit_maxiet_spectrum as _fit_maxiet_spectrum,
)
from .initial_spectrum import (
    rank_initial_spectra as _rank_initial_spectra,
)
from .initial_spectrum import (
    suggest_initial_spectrum as _suggest_initial_spectrum,
)
from .regularization import (
    compare_regularization_methods as compare_reg_util,
)
from .regularization import (
    randomization_experiment as rand_exp_util,
)
from .unfold_admm import unfold_admm as unfold_admm_impl
from .unfold_amaxed import unfold_amaxed as unfold_amaxed_impl
from .unfold_amaxed_regularization import (
    unfold_amaxed_regularization as unfold_amaxed_regularization_impl,
)
from .unfold_amg import unfold_amg as unfold_amg_impl
from .unfold_bayes import unfold_bayes as unfold_bayes_impl
from .unfold_bayes_spline_regularization import (
    unfold_bayes_spline_regularization as unfold_bayes_spline_impl,
)
from .unfold_bayesian_foils import (
    bayesian_foils_sensitivity as _bayesian_foils_sensitivity,
)
from .unfold_bayesian_foils import (
    unfold_bayesian_foils as unfold_bayesian_foils_impl,
)
from .unfold_bayesian_parametric import (
    unfold_bayesian_parametric as unfold_bayesian_parametric_impl,
)
from .unfold_bsrem import unfold_bsrem as unfold_bsrem_impl
from .unfold_bunki import unfold_bunki as unfold_bunki_impl
from .unfold_bunkiut import unfold_bunkiut as unfold_bunkiut_impl
from .unfold_cascade import (
    CascadeStage,
)
from .unfold_cascade import (
    unfold_cascade as unfold_cascade_impl,
)
from .unfold_cgls import unfold_cgls as unfold_cgls_impl
from .unfold_combined import unfold_combined as unfold_combined_impl
from .unfold_commercial import (
    unfold_copt as unfold_copt_impl,
)
from .unfold_commercial import (
    unfold_cplex as unfold_cplex_impl,
)
from .unfold_commercial import (
    unfold_gurobi as unfold_gurobi_impl,
)
from .unfold_commercial import (
    unfold_mosek as unfold_mosek_impl,
)
from .unfold_commercial import (
    unfold_xpress as unfold_xpress_impl,
)
from .unfold_composite import unfold_composite as unfold_composite_impl
from .unfold_coordinate_descent import (
    unfold_coordinate_descent as unfold_coordinate_descent_impl,
)
from .unfold_crystal_ball import unfold_crystal_ball as unfold_crystal_ball_impl
from .unfold_cs import unfold_cs as unfold_cs_impl
from .unfold_cuqi import unfold_cuqi as unfold_cuqi_impl
from .unfold_cvxpy import unfold_cvxpy as unfold_cvxpy_impl
from .unfold_directed_divergence import (
    unfold_directed_divergence as unfold_directed_divergence_impl,
)
from .unfold_docplex import unfold_docplex as unfold_docplex_impl
from .unfold_doroshenko import unfold_doroshenko as unfold_doroshenko_impl
from .unfold_eki import unfold_eki as unfold_eki_impl
from .unfold_ensemble import unfold_ensemble as unfold_ensemble_impl
from .unfold_epic import unfold_epic as unfold_epic_impl
from .unfold_express import unfold_express as unfold_express_impl
from .unfold_extragradient import (
    unfold_extragradient as unfold_extragradient_impl,
)
from .unfold_ferdor import unfold_ferdor as unfold_ferdor_impl
from .unfold_fisher import (
    unfold_fisher_information as unfold_fisher_information_impl,
)
from .unfold_fission_ga import unfold_fission_ga as unfold_fission_ga_impl
from .unfold_fista import unfold_fista as unfold_fista_impl
from .unfold_frank_wolfe import unfold_frank_wolfe as unfold_frank_wolfe_impl
from .unfold_fruit_like import unfold_fruit_like as unfold_fruit_like_impl
from .unfold_gee import unfold_gee as unfold_gee_impl
from .unfold_genetic import unfold_genetic as unfold_genetic_impl
from .unfold_gks import unfold_gks as unfold_gks_impl
from .unfold_gnowee import unfold_gnowee as unfold_gnowee_impl
from .unfold_gravel import unfold_gravel as unfold_gravel_impl
from .unfold_hybrid_gmres import unfold_hybrid_gmres as unfold_hybrid_gmres_impl
from .unfold_hybrid_parametric import (
    unfold_hybrid_parametric as unfold_hybrid_parametric_impl,
)
from .unfold_imaxed import unfold_imaxed as unfold_imaxed_impl
from .unfold_interpret import (
    interpret_qp as interpret_qp_impl,
)
from .unfold_interpret import (
    unfold_interpret as unfold_interpret_impl,
)
from .unfold_interval import (
    unfold_interval as unfold_interval_impl,
)
from .unfold_interval import (
    unfold_interval_center as unfold_interval_center_impl,
)
from .unfold_interval import (
    unfold_interval_intvalpy as unfold_interval_intvalpy_impl,
)
from .unfold_interval import (
    unfold_interval_matrix as unfold_interval_matrix_impl,
)
from .unfold_interval import (
    unfold_interval_pia as unfold_interval_pia_impl,
)
from .unfold_interval import (
    unfold_interval_posterior as unfold_interval_posterior_impl,
)
from .unfold_interval import (
    unfold_interval_regularization as unfold_interval_regularization_impl,
)
from .unfold_interval import (
    unfold_interval_tol as unfold_interval_tol_impl,
)
from .unfold_iterative_refinement import (
    unfold_iterative_refinement as unfold_iterative_refinement_impl,
)
from .unfold_kaczmarz import unfold_kaczmarz as unfold_kaczmarz_impl
from .unfold_lanczos import unfold_lanczos as unfold_lanczos_impl
from .unfold_landweber import unfold_landweber as unfold_landweber_impl
from .unfold_lavrentiev import unfold_lavrentiev as unfold_lavrentiev_impl
from .unfold_lbfgsb import unfold_lbfgsb as unfold_lbfgsb_impl
from .unfold_lmfit import unfold_lmfit as unfold_lmfit_impl
from .unfold_louhi import unfold_louhi as unfold_louhi_impl
from .unfold_maeo import unfold_maeo as unfold_maeo_impl
from .unfold_mapem import unfold_mapem as unfold_mapem_impl
from .unfold_maxed import unfold_maxed as unfold_maxed_impl
from .unfold_mcmc import unfold_mcmc as unfold_mcmc_impl
from .unfold_mirror_descent import (
    unfold_mirror_descent as unfold_mirror_descent_impl,
)
from .unfold_mlem import unfold_mlem as unfold_mlem_impl
from .unfold_mlem_bs import unfold_mlem_bs as unfold_mlem_bs_impl
from .unfold_mlem_odl import unfold_mlem_odl as unfold_mlem_odl_impl
from .unfold_mlem_stop import unfold_mlem_stop as unfold_mlem_stop_impl
from .unfold_mystic import unfold_mystic as unfold_mystic_impl
from .unfold_mystic import unfold_mystic_hybrid as unfold_mystic_hybrid_impl
from .unfold_nnksvd import unfold_nnksvd as unfold_nnksvd_impl
from .unfold_nnqp import unfold_nnqp as unfold_nnqp_impl
from .unfold_nonextensive import unfold_nonextensive as unfold_nonextensive_impl
from .unfold_nsduaz import unfold_nsduaz as unfold_nsduaz_impl
from .unfold_nspline import unfold_nspline as unfold_nspline_impl
from .unfold_odl_advanced import (
    unfold_odl_douglas_rachford as unfold_odl_douglas_rachford_impl,
)
from .unfold_odl_advanced import (
    unfold_odl_pdhg as unfold_odl_pdhg_impl,
)
from .unfold_osem import unfold_osem as unfold_osem_impl
from .unfold_osem_anlm import unfold_osem_anlm as unfold_osem_anlm_impl
from .unfold_parametric import unfold_parametric as unfold_parametric_impl
from .unfold_parametric2 import unfold_parametric2 as unfold_parametric2_impl
from .unfold_pfns_parametric import (
    unfold_pfns_parametric as unfold_pfns_parametric_impl,
)
from .unfold_pgd import unfold_pgd as unfold_pgd_impl
from .unfold_pou import unfold_pou as unfold_pou_impl
from .unfold_pspline_reml import (
    unfold_pspline_reml as unfold_pspline_reml_impl,
)
from .unfold_qpmad import unfold_qpmad as unfold_qpmad_impl
from .unfold_qpsolvers import unfold_qpsolvers as unfold_qpsolvers_impl
from .unfold_qubo import unfold_qubo as unfold_qubo_impl
from .unfold_randomized_kaczmarz import (
    unfold_randomized_kaczmarz as unfold_randomized_kaczmarz_impl,
)
from .unfold_rebunki import unfold_rebunki as unfold_rebunki_impl
from .unfold_reconst import unfold_reconst as unfold_reconst_impl
from .unfold_rfsp_jul import unfold_rfsp_jul as unfold_rfsp_jul_impl
from .unfold_sandii import unfold_sandii as unfold_sandii_impl
from .unfold_sart import unfold_sart as unfold_sart_impl
from .unfold_scip import unfold_scip as unfold_scip_impl
from .unfold_scipy_direct_method import (
    unfold_scipy_direct_method as unfold_scipy_direct_impl,
)
from .unfold_smt import unfold_smt as unfold_smt_impl
from .unfold_speckit import unfold_speckit as unfold_speckit_impl
from .unfold_ssr import unfold_ssr as unfold_ssr_impl
from .unfold_statreg import unfold_statreg as unfold_statreg_impl
from .unfold_staysl import unfold_staysl as unfold_staysl_impl
from .unfold_subgradient import (
    unfold_subgradient as unfold_subgradient_impl,
)
from .unfold_tikhonov_legendre import (
    unfold_tikhonov_legendre as unfold_tikhonov_legendre_impl,
)
from .unfold_tikhonov_sobolev_dp import (
    unfold_tikhonov_sobolev_dp as unfold_tikhonov_sobolev_dp_impl,
)
from .unfold_tikhonov_tv import unfold_tikhonov_tv as unfold_tikhonov_tv_impl
from .unfold_tsvd import unfold_tsvd as unfold_tsvd_impl
from .unfold_uno import unfold_uno as unfold_uno_impl
from .unfold_vasin import unfold_vasin as unfold_vasin_impl
from .unfold_zfit import unfold_zfit as unfold_zfit_impl

__all__ = ["Detector"]

logger = get_logger("detector")


class Detector:
    """
    Class for neutron detector operations and spectrum unfolding.

    This class provides methods for neutron spectrum unfolding using various
    algorithms and includes tools for dose rate calculations based on ICRP-116
    conversion coefficients.

    Parameters
    ----------
    response_functions : pd.DataFrame, dict, optional
        Response functions data. Can be:
        - pandas DataFrame with 'E_MeV' column and detector columns.
        - dict with 'E_MeV' key (array) and detector names as keys (arrays).
        If None, default GSF response functions are used.
    E_MeV : np.ndarray, optional
        Energy grid in MeV. Required if `response_functions` is not provided
        and `sensitivities` is provided.
    sensitivities : dict or np.ndarray, optional
        Detector sensitivities. If dict, keys are detector names and
        values are arrays of same length as E_MeV. If 2D array,
        shape (n_energy, n_detectors).
        Required if `response_functions` is not provided
        and `E_MeV` is provided.

    Attributes
    ----------
    Amat : np.ndarray
        Response matrix with logarithmic energy step corrections
    E_MeV : np.ndarray
        Energy grid in MeV
    detector_names : List[str]
        Names of available detectors/spheres
    log_steps : np.ndarray
        Logarithmic steps for each energy point
    sensitivities : Dict[str, np.ndarray]
        Dictionary mapping detector names to their sensitivity arrays
    cc_icrp116 : Dict[str, np.ndarray]
        Raw (non-interpolated) conversion coefficients for dose calculation
    cc_type : str
        Name of the dose conversion coefficient dataset (default: "ICRP116")
    n_detectors : int
        Number of available detectors (property)
    n_energy_bins : int
        Number of energy bins (property)

    Examples
    --------
    >>> from bssunfold import Detector
    >>> # Create detector with default GSF response functions
    >>> detector = Detector()
    >>> # Perform unfolding
    >>> readings = {'sphere_1': 100.5, 'sphere_2': 85.3}
    >>> result = detector.unfold_cvxpy(readings)
    """

    def __init__(
        self,
        response_functions: pd.DataFrame | dict | None = None,
        E_MeV: np.ndarray | None = None,
        sensitivities: dict | np.ndarray | None = None,
        cc_type: str = "ICRP116",
    ):
        """Initialize Detector with response functions.

        Parameters
        ----------
        response_functions : pd.DataFrame, dict, optional
            Response functions data.
        E_MeV : np.ndarray, optional
            Energy grid in MeV.
        sensitivities : dict or np.ndarray, optional
            Detector sensitivities.
        cc_type : str, optional
            Name of the dose conversion coefficient dataset to use.
            Options: "ICRP116", "ICRP74_effective", "NRB99_2009_effective",
            "ICRP74_operational". Default: "ICRP116".

        Raises
        ------
        ValueError
            If E_MeV is not a 1D array or has less than 2 energy points,
            or if input data is inconsistent.
        TypeError
            If response_functions has an unsupported type.
        """
        # Validate response_functions type early for clear error messages
        if response_functions is not None and not isinstance(
            response_functions, (pd.DataFrame, dict)
        ):
            raise TypeError(
                f"response_functions must be a pandas DataFrame, dict, or None, "
                f"got {type(response_functions).__name__}"
            )

        rf_df = self._process_input(response_functions, E_MeV, sensitivities)
        Amat, E_MeV, detector_names, log_steps = (
            self._convert_rf_to_matrix_variable_step(rf_df, Emin=1e-9)
        )

        self.Amat = Amat
        self.E_MeV = np.asarray(E_MeV, dtype=float)
        self.detector_names = detector_names
        self.log_steps = log_steps
        # Natural-logarithmic bin widths d(ln E)_i used by the forward model
        # (b = sum_i R_j(E_i) * phi_i * dlnE_i) and by dose integration.
        self.ln_steps = np.asarray(log_steps, dtype=float) * np.log(10.0)
        # Geometric bin edges consistent with the midpoint convention of
        # _convert_rf_to_matrix_variable_step (n_energy_bins + 1 edges).
        self.energy_bin_edges_MeV = _bin_edges_from_centers(self.E_MeV)

        if self.E_MeV.ndim != 1:
            raise ValueError("E_MeV must be a 1D array")
        if len(self.E_MeV) < 2:
            raise ValueError("At least 2 energy bins are required")

        self.sensitivities = {
            self.detector_names[i]: np.array(Amat[:, i])
            for i in range(len(self.detector_names))
        }
        self.cc_type = cc_type
        self.cc_icrp116 = get_coefficients(cc_type)

        # Initialize results storage
        self.results_history: dict[str, dict[str, Any]] = {}
        self.current_result: dict[str, Any] | None = None

    def _process_input(
        self,
        response_functions: pd.DataFrame | dict | None,
        E_MeV: np.ndarray | None,
        sensitivities: dict | np.ndarray | None,
    ) -> pd.DataFrame:
        """Convert various input formats to a unified DataFrame."""
        # Case 1: response_functions is a DataFrame
        if isinstance(response_functions, pd.DataFrame):
            return response_functions.copy()

        # Case 2: response_functions is a dict
        if isinstance(response_functions, dict):
            if "E_MeV" not in response_functions:
                raise ValueError("Dictionary must contain 'E_MeV' key")
            return pd.DataFrame(response_functions)

        # Case 3: E_MeV and sensitivities provided
        if E_MeV is not None and sensitivities is not None:
            if isinstance(sensitivities, dict):
                data = {"E_MeV": E_MeV}
                for det_name, sens_arr in sensitivities.items():
                    if len(sens_arr) != len(E_MeV):
                        raise ValueError(
                            f"Sensitivity array length for '{det_name}' "
                            f"must match E_MeV length"
                        )
                    data[det_name] = sens_arr
                return pd.DataFrame(data)
            if isinstance(sensitivities, np.ndarray):
                if sensitivities.ndim != 2:
                    raise ValueError(
                        "sensitivities must be 2D array (n_energy, n_detectors)"
                    )
                if sensitivities.shape[0] != len(E_MeV):
                    raise ValueError(
                        "Number of rows in sensitivities must match length of E_MeV"
                    )
                detector_names = [f"det_{i}" for i in range(sensitivities.shape[1])]
                data = {"E_MeV": E_MeV}
                for i, name in enumerate(detector_names):
                    data[name] = sensitivities[:, i]
                return pd.DataFrame(data)
            raise TypeError("sensitivities must be dict or np.ndarray")

        # Case 4: No arguments, use default
        if response_functions is None and E_MeV is None and sensitivities is None:
            return pd.DataFrame(RF_GSF)

        raise ValueError(
            "Invalid input combination. Provide either response_functions "
            "(DataFrame/dict) or both E_MeV and sensitivities."
        )

    def __str__(self) -> str:
        """User-friendly string representation."""
        energy_range = f"{self.E_MeV[0]:.3e} - {self.E_MeV[-1]:.3e} MeV"
        return (
            f"Detector(energy bins: {self.n_energy_bins}, "
            f"detectors: {self.n_detectors}, "
            f"range: {energy_range})"
        )

    def __repr__(self) -> str:
        """Technical string representation."""
        return (
            f"Detector(E_MeV={self.E_MeV.tolist()}, sensitivities={self.sensitivities})"
        )

    def __getattr__(self, name: str):
        """Provide helpful error for unrecognized unfold_* methods."""
        if name.startswith("unfold_"):
            available = [m for m in dir(self.__class__) if m.startswith("unfold_")]
            raise AttributeError(
                f"Unknown unfolding method 'Detector.{name}'. "
                f"Available methods: {available}"
            )
        raise AttributeError(f"'Detector' object has no attribute '{name}'")

    @property
    def n_detectors(self) -> int:
        """Number of available detectors."""
        return len(self.detector_names)

    @property
    def n_energy_bins(self) -> int:
        """Number of energy bins."""
        return len(self.E_MeV)

    def set_dose_coefficients(self, name: str) -> None:
        """Change the dose conversion coefficient dataset.

        Parameters
        ----------
        name : str
            Name of the coefficient dataset. Options:

            - ``"ICRP116"``: ICRP-116 effective dose (default)
            - ``"ICRP74_effective"``: ICRP-74 effective dose
            - ``"NRB99_2009_effective"``: NRB99-2009 effective dose
            - ``"ICRP74_operational"``: ICRP-74 operational quantities

        Raises
        ------
        ValueError
            If the coefficient name is not found.

        Examples
        --------
        >>> detector = Detector()
        >>> detector.set_dose_coefficients("ICRP74_effective")
        >>> detector.cc_type
        'ICRP74_effective'
        """
        self.cc_icrp116 = get_coefficients(name)
        self.cc_type = name

    def _get_interpolated_cc(self) -> dict[str, np.ndarray]:
        """Get conversion coefficients interpolated to this detector's energy grid.

        Returns
        -------
        Dict[str, np.ndarray]
            Interpolated conversion coefficients on self.E_MeV.
        """
        return interpolate_coefficients(self.cc_icrp116, self.E_MeV)

    def _validate_readings(self, readings: dict[str, float]) -> dict[str, float]:
        """Validate detector readings."""
        return validate_readings(readings, self.detector_names)

    def _build_system(
        self, readings: dict[str, float]
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Build response matrix A and measurement vector b."""
        selected = [name for name in self.detector_names if name in readings]
        b = np.array([readings[name] for name in selected], dtype=float)
        A = np.array([self.sensitivities[name] for name in selected], dtype=float)
        return A, b, selected

    def suggest_initial_spectrum(
        self,
        readings: dict[str, float],
        *,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        relative_uncertainty: float = 0.05,
        max_neutron_energy: float | None = None,
        candidates: Sequence[str] | None = None,
        include_maxiet: bool = True,
    ) -> PriorSuggestion:
        """Pick the best prior spectrum for ``readings``.

        The returned ``spectrum`` is on this detector's (optionally masked)
        energy grid and can be passed directly as ``initial_spectrum`` to any
        ``unfold_*`` method.  A MAXIET-style parametric candidate takes part
        in the ranking unless ``include_maxiet=False``.
        """
        return _suggest_initial_spectrum(
            self._validate_readings(readings),
            self.E_MeV,
            self.sensitivities,
            reading_uncertainties=reading_uncertainties,
            relative_uncertainty=relative_uncertainty,
            max_neutron_energy=max_neutron_energy,
            candidates=candidates,
            include_maxiet=include_maxiet,
        )

    def rank_initial_spectra(
        self,
        readings: dict[str, float],
        *,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        relative_uncertainty: float = 0.05,
        max_neutron_energy: float | None = None,
        candidates: Sequence[str] | None = None,
        top_k: int = 5,
        include_maxiet: bool = True,
    ) -> list[PriorSuggestion]:
        """Return the ``top_k`` reference spectra ranked by chi-squared."""
        return _rank_initial_spectra(
            self._validate_readings(readings),
            self.E_MeV,
            self.sensitivities,
            reading_uncertainties=reading_uncertainties,
            relative_uncertainty=relative_uncertainty,
            max_neutron_energy=max_neutron_energy,
            candidates=candidates,
            top_k=top_k,
            include_maxiet=include_maxiet,
        )

    def fit_maxiet_spectrum(
        self,
        readings: dict[str, float],
        *,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        relative_uncertainty: float = 0.05,
        max_neutron_energy: float | None = None,
        temperatures: Sequence[float] | None = None,
        slopes: Sequence[float] | None = None,
        thermal_ratios: Sequence[float] | None = None,
        shape: float = 0.0,
    ) -> MaxietFit:
        """Fit a MAXIET-style thermal + power-law spectrum to ``readings``."""
        return _fit_maxiet_spectrum(
            self._validate_readings(readings),
            self.E_MeV,
            self.sensitivities,
            reading_uncertainties=reading_uncertainties,
            relative_uncertainty=relative_uncertainty,
            max_neutron_energy=max_neutron_energy,
            temperatures=temperatures,
            slopes=slopes,
            thermal_ratios=thermal_ratios,
            shape=shape,
        )

    def _standardize_output(
        self,
        spectrum: np.ndarray,
        A: np.ndarray,
        b: np.ndarray,
        selected: list[str],
        method: str,
        **kwargs,
    ) -> dict[str, Any]:
        """Create standardized output dictionary."""
        spectrum_nonneg = np.maximum(spectrum, 0)
        computed_readings = A @ spectrum_nonneg
        residual = b - computed_readings

        doserates, dose_coverage = self._compute_doserates(spectrum_nonneg)

        output = {
            "energy": self.E_MeV.copy(),
            "spectrum": spectrum_nonneg.copy(),
            "spectrum_absolute": spectrum_nonneg.copy(),
            "spectrum_definition": SPECTRUM_DEFINITION,
            "spectrum_units": SPECTRUM_UNITS,
            "energy_bin_edges_MeV": self.energy_bin_edges_MeV.copy(),
            "integration_rule": INTEGRATION_RULE,
            "effective_readings": {
                name: float(val) for name, val in zip(selected, computed_readings)
            },
            "residual": residual.copy(),
            "residual_norm": float(np.linalg.norm(residual)),
            "method": method,
            "doserates": doserates,
            "dose_coverage_fraction": dose_coverage,
        }

        # Conditioning diagnostics of the response matrix.
        _attach_conditioning(output, A)

        output.update(kwargs)
        return output

    def _compute_doserates(
        self, spectrum: np.ndarray
    ) -> tuple[dict[str, float], float]:
        """Compute dose rates and the coefficient-coverage fraction.

        Uses the per-bin natural-logarithmic widths of this detector's
        energy grid for the lethargy integration and reports the fraction of
        the total fluence covered by the energy range of the selected dose
        conversion coefficient dataset.
        """
        cc = self._get_interpolated_cc()
        doserates = calculate_dose_rates(
            spectrum, cc, dlnE_array=self.ln_steps
        )
        out_mask = cc.get("_out_of_range_mask")
        if out_mask is not None:
            covered = float(np.sum(spectrum[~np.asarray(out_mask)]))
            total = float(np.sum(spectrum))
            coverage = covered / total if total > 0 else 1.0
            if coverage < 1.0:
                logger.warning(
                    "Dose conversion coefficients (%s) cover only "
                    "%.2f%% of the unfolded fluence; out-of-range bins "
                    "contribute zero dose (E range %.3g-%.3g MeV).",
                    self.cc_type,
                    100.0 * coverage,
                    self.cc_icrp116["E_MeV"][0],
                    self.cc_icrp116["E_MeV"][-1],
                )
        else:
            coverage = 1.0
        return doserates, float(coverage)

    def _convert_rf_to_matrix_variable_step(
        self, rf_df: pd.DataFrame, Emin: float = 1e-9
    ) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
        """Convert response functions to matrix with variable step correction."""
        if "E_MeV" in rf_df.columns:
            energies = rf_df["E_MeV"].values
            rf_data = rf_df.drop("E_MeV", axis=1)
        else:
            energies = rf_df.iloc[:, 0].values
            rf_data = rf_df.iloc[:, 1:]

        sphere_names = rf_data.columns.tolist()
        rf_array = rf_data.values

        log_energies = np.log10(energies / Emin)
        n_points = len(energies)
        log_steps = np.zeros(n_points)

        # Vectorized computation of logarithmic steps
        log_steps[0] = log_energies[1] - log_energies[0]
        log_steps[-1] = log_energies[-1] - log_energies[-2]
        # Central differences for interior points: (E[i+1] - E[i-1]) / 2
        log_steps[1:-1] = (log_energies[2:] - log_energies[:-2]) / 2

        ln_steps = log_steps * np.log(10)
        rf_matrix = rf_array * ln_steps[:, np.newaxis]

        return rf_matrix, energies, sphere_names, log_steps

    def _save_result(self, result: dict[str, Any]) -> str:
        """Save unfolding result to history."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        method = result.get("method", "unknown")
        key = f"{timestamp}_{method}"

        result["timestamp"] = timestamp
        result["saved_key"] = key
        self.results_history[key] = result.copy()
        self.current_result = result

        logger.info(f"Result saved with key: {key}")
        return key

    def get_result(self, key: str | None = None) -> dict[str, Any] | None:
        """Get unfolding result from history."""
        if key is None:
            return self.current_result
        return self.results_history.get(key)

    def list_results(self) -> list[str]:
        """List all saved result keys."""
        return sorted(self.results_history.keys())

    def clear_results(self) -> None:
        """Clear all saved results."""
        self.results_history.clear()
        self.current_result = None
        logger.info("All results cleared.")

    def _normalize_initial_spectrum(
        self,
        initial_spectrum: np.ndarray | dict | pd.DataFrame | None,
    ) -> np.ndarray | None:
        """Normalize initial spectrum to detector's energy grid."""
        if initial_spectrum is None:
            return None

        if isinstance(initial_spectrum, np.ndarray):
            if len(initial_spectrum) != self.n_energy_bins:
                raise ValueError(
                    f"Initial spectrum length ({len(initial_spectrum)}) "
                    f"must match number of energy bins ({self.n_energy_bins})"
                )
            return np.maximum(initial_spectrum, 0)

        if isinstance(initial_spectrum, (dict, pd.DataFrame)):
            discretized = self.discretize_spectra(initial_spectrum)
            if "Phi" in discretized.columns:
                spectrum_col = "Phi"
            else:
                non_energy_cols = [c for c in discretized.columns if c != "E_MeV"]
                if not non_energy_cols:
                    raise ValueError("No spectrum column found")
                spectrum_col = non_energy_cols[0]
            spectrum = discretized[spectrum_col].values
            return np.maximum(spectrum, 0)

        raise TypeError(
            f"initial_spectrum must be None, np.ndarray, dict, or "
            f"pd.DataFrame. Got {type(initial_spectrum)}"
        )

    def _cosine_similarity(self, spectrum1: np.ndarray, spectrum2: np.ndarray) -> float:
        """Compute cosine similarity between two spectra."""
        norm1 = np.linalg.norm(spectrum1)
        norm2 = np.linalg.norm(spectrum2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return float(np.dot(spectrum1, spectrum2) / (norm1 * norm2))

    def _add_noise(
        self,
        readings: dict[str, float],
        noise_level: float = 0.01,
        random_state: int | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, float]:
        """Add noise to readings for Monte-Carlo perturbation.

        The model composes a statistical part with an optional systematic
        part, mirroring
        :func:`bssunfold.core._montecarlo.monte_carlo_uncertainty`:

        - statistical: ``noise_model='poisson'`` (counting statistics,
          see ``measurement_time``) > ``reading_uncertainties`` (absolute
          1-sigma per reading) > ``noise_level`` (legacy i.i.d. relative
          Gaussian);
        - systematic: ``reading_covariance`` (absolute multivariate
          Gaussian perturbation, added on top of the statistical part).

        Parameters
        ----------
        readings : Dict[str, float]
            Original readings.
        noise_level : float, optional
            Relative noise level (default: 0.01). Ignored when
            ``noise_model='poisson'`` or ``reading_uncertainties`` is given.
        random_state : int, optional
            Random seed for reproducibility.
        reading_uncertainties : dict or np.ndarray, optional
            Absolute 1-sigma per reading (dict keyed by reading name or
            array in reading order).
        reading_covariance : np.ndarray, optional
            Absolute covariance matrix between the readings (m x m),
            added on top of the statistical noise.
        noise_model : str, optional
            ``'gaussian'`` (default) or ``'poisson'`` (counting
            statistics; requires non-negative readings).
        measurement_time : float, optional
            Counting time ``T`` for ``noise_model='poisson'`` when the
            readings are rates; expected counts are ``b_i * T`` and the
            sampled counts are rescaled back to rates.

        Returns
        -------
        Dict[str, float]
            Noisy readings.
        """
        from ._montecarlo import _covariance_factor

        rng = np.random.default_rng(random_state)
        keys = list(readings.keys())
        values = np.array([readings[k] for k in keys], dtype=float)

        if noise_model == "poisson":
            scale = float(measurement_time) if measurement_time is not None else 1.0
            if scale <= 0:
                raise ValueError(
                    f"measurement_time must be positive, got {measurement_time!r}"
                )
            counts = values * scale
            if np.any(counts < 0):
                raise ValueError(
                    "noise_model='poisson' requires non-negative readings "
                    f"(counts cannot be negative); got {dict(zip(keys, values))}"
                )
            noisy = rng.poisson(counts) / scale
        elif reading_uncertainties is not None:
            if isinstance(reading_uncertainties, dict):
                missing = [k for k in keys if k not in reading_uncertainties]
                if missing:
                    raise ValueError(
                        "reading_uncertainties is missing entries for: "
                        f"{missing}"
                    )
                sigma = np.array(
                    [float(reading_uncertainties[k]) for k in keys]
                )
            else:
                sigma = np.asarray(reading_uncertainties, dtype=float)
                if sigma.shape != (len(keys),):
                    raise ValueError(
                        f"reading_uncertainties must match the number of "
                        f"readings ({len(keys)}), got shape {sigma.shape}"
                    )
            noisy = values + rng.standard_normal(len(keys)) * sigma
        else:
            noisy = values * (1 + rng.normal(loc=0, scale=noise_level, size=len(keys)))

        if reading_covariance is not None:
            factor = _covariance_factor(reading_covariance)
            noisy = noisy + rng.standard_normal(len(keys)) @ factor.T

        return {k: float(v) for k, v in zip(keys, noisy)}

    def _max_energy_mask(self, max_neutron_energy: float | None) -> np.ndarray:
        """Boolean mask of energy bins with ``E_MeV <= max_neutron_energy``.

        Returns an all-True mask when ``max_neutron_energy`` is ``None``
        (i.e. no upper cutoff is applied and the full grid is used).
        """
        if max_neutron_energy is None:
            return np.ones(self.n_energy_bins, dtype=bool)
        return self.E_MeV <= float(max_neutron_energy)

    def _subdetector(self, mask: np.ndarray) -> "Detector":
        """Return a new Detector restricted to the bins selected by ``mask``."""
        sub = Detector(
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_type=self.cc_type,
        )
        return sub

    def conditioning_report(
        self,
        detector_names: list[str] | None = None,
        max_neutron_energy: float | None = None,
        rcond: float = 1e-12,
        ill_threshold: float = ILL_THRESHOLD,
    ) -> dict[str, Any]:
        """Conditioning diagnostics of the response matrix (no unfolding).

        The conditioning depends only on the detector set (and the energy
        grid), not on the readings, so this can be used to compare detector
        subsets before running an unfolding.

        Parameters
        ----------
        detector_names : List[str], optional
            Subset of detectors to use. If None, all detectors of this
            Detector instance are used.
        max_neutron_energy : float, optional
            Upper cutoff on the energy grid (MeV), same semantics as in the
            ``unfold_*`` methods. If None, the full grid is used.
        rcond : float, optional
            Relative singular-value cutoff for the effective rank
            (default: 1e-12).
        ill_threshold : float, optional
            Threshold on ``cond_2`` above which the problem is flagged as
            ill-conditioned (default: 1e10).

        Returns
        -------
        Dict[str, Any]
            Conditioning diagnostics (see conditioning_diagnostics) plus
            the ``detector_names`` used and the number of energy bins.
        """
        if detector_names is None:
            selected = list(self.detector_names)
        else:
            unknown = [n for n in detector_names if n not in self.sensitivities]
            if unknown:
                raise ValueError(f"Unknown detector names: {unknown}")
            if len(detector_names) == 0:
                raise ValueError("detector_names must be a non-empty list")
            selected = list(detector_names)

        mask = self._max_energy_mask(max_neutron_energy)
        A = np.array(
            [self.sensitivities[name][mask] for name in selected], dtype=float
        )

        diag = conditioning_diagnostics(A, rcond=rcond, ill_threshold=ill_threshold)
        diag["detector_names"] = selected
        diag["n_energy_bins"] = int(mask.sum())
        logger.info(
            "Conditioning report for %d detectors: %s",
            len(selected),
            conditioning_summary(diag),
        )
        return diag

    def _expand_result(
        self,
        result: dict[str, Any],
        mask: np.ndarray,
        readings: dict[str, float],
    ) -> dict[str, Any]:
        """Expand a reduced-grid unfolding result back to the full energy grid.

        Bins excluded by ``mask`` (i.e. ``E_MeV > max_neutron_energy``) are set
        to zero. Dose rates, effective readings and the residual are recomputed
        on the full grid so that all downstream quantities stay consistent.
        When ``mask`` is all ``True`` (no cutoff) the result is left unchanged
        apart from a consistent recomputation of the derived quantities.
        """

        if result is None:
            return None

        n_full = self.n_energy_bins
        n_active = int(mask.sum())
        spectrum_keys = (
            "spectrum",
            "spectrum_absolute",
            "spectrum_uncert_mean",
            "spectrum_uncert_std",
            "spectrum_uncert_min",
            "spectrum_uncert_max",
            "spectrum_uncert_median",
            "spectrum_uncert_percentile_5",
            "spectrum_uncert_percentile_16",
            "spectrum_uncert_percentile_84",
            "spectrum_uncert_percentile_95",
            "ci_low",
            "ci_high",
            "bootstrap_mean",
            "bootstrap_std",
            "spectrum_lower",
            "spectrum_upper",
        )
        if n_active != n_full:
            for key in spectrum_keys:
                val = result.get(key)
                if isinstance(val, np.ndarray) and val.shape[0] == n_active:
                    full = np.zeros(n_full, dtype=float)
                    full[mask] = np.asarray(val, dtype=float)
                    result[key] = full
            all_samples = result.get("spectrum_uncert_all")
            if isinstance(all_samples, np.ndarray) and all_samples.ndim == 2:
                if all_samples.shape[1] == n_active:
                    full = np.zeros((all_samples.shape[0], n_full), dtype=float)
                    full[:, mask] = all_samples
                    result["spectrum_uncert_all"] = full
            ensemble = result.get("pou_ensemble")
            if isinstance(ensemble, np.ndarray) and ensemble.ndim == 2:
                if ensemble.shape[1] == n_active:
                    full = np.zeros((ensemble.shape[0], n_full), dtype=float)
                    full[:, mask] = ensemble
                    result["pou_ensemble"] = full
            for covariance_key in (
                "spectrum_covariance",
                "spectrum_uncert_covariance",
            ):
                covariance = result.get(covariance_key)
                if isinstance(covariance, np.ndarray) and covariance.shape == (
                    n_active,
                    n_active,
                ):
                    full_cov = np.zeros((n_full, n_full), dtype=float)
                    full_cov[np.ix_(mask, mask)] = covariance
                    result[covariance_key] = full_cov

        spectrum = result.get("spectrum")
        if spectrum is None:
            return result

        spectrum = np.asarray(spectrum, dtype=float)
        result["energy"] = self.E_MeV.copy()
        result.setdefault("spectrum_definition", SPECTRUM_DEFINITION)
        result.setdefault("spectrum_units", SPECTRUM_UNITS)
        result.setdefault(
            "energy_bin_edges_MeV", self.energy_bin_edges_MeV.copy()
        )
        result.setdefault("integration_rule", INTEGRATION_RULE)

        eff = result.get("effective_readings")
        if isinstance(eff, dict) and eff:
            selected = list(eff.keys())
            A = np.array([self.sensitivities[name] for name in selected], dtype=float)
            b_measured = np.array([readings[name] for name in selected], dtype=float)
            computed = A @ spectrum
            result["effective_readings"] = {
                name: float(v) for name, v in zip(selected, computed)
            }
            residual = b_measured - computed
            result["residual"] = residual
            result["residual_norm"] = float(np.linalg.norm(residual))

        doserates, dose_coverage = self._compute_doserates(spectrum)
        result["doserates"] = doserates
        result["dose_coverage_fraction"] = dose_coverage
        return result

    # Public methods delegated to unfolding modules
    def unfold_cvxpy(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        regularization: float = 1e-4,
        norm: int = 2,
        solver: str = "default",
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        regularization_method: str = "manual",
        noise_var: float | None = None,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using convex optimization (cvxpy).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess.
        regularization : float, optional
            Regularization parameter (default: 1e-4).
        norm : int, optional
            Norm type (1 for L1, 2 for L2), default: 2.
        solver : str, optional
            Solver to use ('ECOS' or 'default').
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        regularization_method : str, optional
            Method for selecting regularization parameter.
        noise_var : float, optional
            Noise variance for discrepancy principle.
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_cvxpy_impl(
            detector_names=self.detector_names,
            n_energy_bins=self.n_energy_bins,
            E_MeV=self.E_MeV,
            sensitivities=self.sensitivities,
            cc_icrp116=self._get_interpolated_cc(),
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps,
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            max_neutron_energy=max_neutron_energy,
            initial_spectrum=initial_spectrum,
            regularization=regularization,
            norm=norm,
            solver=solver,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            regularization_method=regularization_method,
            noise_var=noise_var,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_landweber(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int = 1000,
        tolerance: float = 1e-6,
        criterion: str = "tolerance",
        tau: float = 1.1,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold using Landweber iteration method.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess.
        max_iterations : int, optional
            Maximum iterations (default: 1000).
        tolerance : float, optional
            Convergence tolerance (default: 1e-6).
        criterion : str, optional
            Stopping criterion: ``"tolerance"`` (default) or
            ``"discrepancy"`` (iterative regularization; stops when the
            residual reaches the noise level ``tau * noise_level * ||b||``).
        tau : float, optional
            Discrepancy safety factor (> 1 recommended, default: 1.1).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Relative noise level of the readings; used for both the
            Monte-Carlo uncertainty and the discrepancy criterion
            (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_landweber_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            tolerance=tolerance,
            criterion=criterion,
            tau=tau,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_mlem(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int = 1000,
        tolerance: float = 1e-6,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold using MLEM algorithm.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess.
        max_iterations : int, optional
            Maximum iterations (default: 1000).
        tolerance : float, optional
            Convergence tolerance (default: 1e-6).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_mlem_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            tolerance=tolerance,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_pou(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        parameter_space: dict[str, tuple[float, float]] | None = None,
        fast_model: str = "general_peak",
        high_model: str = "general_peak",
        include_high: bool = True,
        n_spectra: int = 100,
        max_iterations: int = 500,
        tolerance: float = 1e-3,
        acceptance_level: float = 0.68,
        ndof: int | None = None,
        xi_max: float = 3.0,
        n_targets: int | None = None,
        band_level: float = 0.68,
        amplitude_strategy: str = "nnls",
        include_initial: bool = True,
        return_ensemble: bool = False,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold using the POU parametric-iterative algorithm.

        POU (Prior Optimizer for Unfolding) samples the parameter space of a
        four-component parametric spectrum model, refines every default
        spectrum with EM (MLEM), keeps the iterates inside a chi-squared
        acceptance window and summarizes the accepted ensemble with a median
        spectrum, a central uncertainty band and a covariance matrix
        (Quero-Ballesteros et al., Nucl. Instrum. Methods A 1096 (2027)
        172302).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Extra starting spectrum (the flat/user default of the paper).
        parameter_space : dict, optional
            Mapping ``name -> (low, high)`` merged over the POU defaults.
            Names are dotted component parameters such as
            ``"thermal.temperature"``, ``"epithermal.b"``, ``"fast.b_g"``
            or ``"high.c_g"``.
        fast_model : str, optional
            Fast-component shape: ``"general_peak"`` (default),
            ``"maxwellian"`` or ``"watt"``.
        high_model : str, optional
            High-energy component shape, same options.
        include_high : bool, optional
            Include the high-energy component (default: True).
        n_spectra : int, optional
            Number of sampled default spectra (default: 100).
        max_iterations : int, optional
            Maximum EM iterations per chain (default: 500).
        tolerance : float, optional
            Relative chi-squared change for convergence (default: 1e-3,
            i.e. 0.1 % as in the paper).
        acceptance_level : float, optional
            Probability content of the chi-squared acceptance interval
            (default: 0.68).
        ndof : int, optional
            Degrees of freedom of the theoretical chi-squared. Defaults to
            the number of detectors.
        xi_max : float, optional
            Maximum per-detector deviation (default: 3.0).
        n_targets : int, optional
            Chi-squared targets drawn per chain.
        band_level : float, optional
            Probability content of the uncertainty band (default: 0.68).
        amplitude_strategy : str, optional
            ``"nnls"`` (default) or ``"unit"`` amplitude initialization.
        include_initial : bool, optional
            Include the initial spectrum as an extra start (default: True).
        return_ensemble : bool, optional
            Include the accepted ensemble under ``"pou_ensemble"``.
        calculate_errors : bool, optional
            Run the standard Monte-Carlo uncertainty propagation.
        noise_level : float, optional
            Relative noise level for the Monte-Carlo propagation.
        n_montecarlo : int, optional
            Number of Monte-Carlo samples.
        save_result : bool, optional
            Save the result to the detector history.
        random_state : int, optional
            Random seed for reproducibility.
        max_neutron_energy : float, optional
            Upper cutoff on the energy grid (MeV).
        reading_uncertainties : dict or np.ndarray, optional
            Absolute reading uncertainties used by the chi-squared and by
            the Monte-Carlo propagation.
        reading_covariance : np.ndarray, optional
            Reading covariance; its diagonal is used by the chi-squared.
        noise_model : str, optional
            Monte-Carlo noise model (``"gaussian"`` or ``"poisson"``).
        measurement_time : float, optional
            Counting time for the Poisson noise model.

        Returns
        -------
        Dict[str, Any]
            Unfolding result with the standard keys plus
            ``"spectrum_lower"``, ``"spectrum_upper"``,
            ``"spectrum_covariance"`` and ``"pou_stats"``.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_pou_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
            reading_uncertainties=reading_uncertainties,
            reading_covariance=reading_covariance,
            noise_model=noise_model,
            measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            parameter_space=parameter_space,
            fast_model=fast_model,
            high_model=high_model,
            include_high=include_high,
            n_spectra=n_spectra,
            max_iterations=max_iterations,
            tolerance=tolerance,
            acceptance_level=acceptance_level,
            ndof=ndof,
            xi_max=xi_max,
            n_targets=n_targets,
            band_level=band_level,
            amplitude_strategy=amplitude_strategy,
            include_initial=include_initial,
            return_ensemble=return_ensemble,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_amg(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        method: str = "cg",
        preconditioner: str = "amg",
        omega: float = 1.0,
        max_iterations: int = 200,
        tolerance: float = 1e-10,
        outer_iterations: int = 3,
        nonnegativity: bool = True,
        regularization: float | None = None,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold using AMG/stationary-preconditioned Krylov iteration.

        Python analogue of the ``Rlinsolve`` iterative-solver family and
        of algebraic multigrid preconditioning: the normal equations of
        the least-squares unfolding problem are solved with
        ``cg``/``bicgstab``/``gmres`` accelerated by a preconditioner
        approximating ``(A^T A)^-1`` -- algebraic multigrid (optional
        ``pyamg`` dependency) or one sweep of a classical stationary
        iteration (Jacobi, Gauss-Seidel, SOR, SSOR).  Non-negativity is
        enforced with projected outer restarts.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial guess for the Krylov iteration.
        method : str, optional
            Krylov solver: ``"cg"`` (default), ``"bicgstab"`` or
            ``"gmres"``.
        preconditioner : str, optional
            ``"amg"`` (default), ``"jacobi"``, ``"gs"``, ``"sor"``,
            ``"ssor"`` or ``"none"``.  ``"amg"`` falls back to Jacobi
            with a warning when ``pyamg`` is not installed.
        omega : float, optional
            Relaxation factor for SOR/SSOR (default: 1.0).
        max_iterations : int, optional
            Maximum Krylov iterations per restart (default: 200).
        tolerance : float, optional
            Relative residual tolerance (default: 1e-10).
        outer_iterations : int, optional
            Number of projected non-negativity restarts (default: 3).
        nonnegativity : bool, optional
            Clamp between restarts (default: True).
        regularization : float or None, optional
            Tikhonov damping for the normal equations; ``None``
            (default) selects ``1e-4 * mean(diag(A^T A))``
            automatically, ``0.0`` disables the damping.
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Relative noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_amg_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            method=method,
            preconditioner=preconditioner,
            omega=omega,
            max_iterations=max_iterations,
            tolerance=tolerance,
            outer_iterations=outer_iterations,
            nonnegativity=nonnegativity,
            regularization=regularization,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_pspline_reml(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        n_basis: int | None = None,
        spline_order: int = 4,
        diff_order: int = 2,
        knot_spacing: str = "auto",
        weights: str | np.ndarray | None = "uniform",
        lam_relative: float | None = None,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold using P-spline mixed-model REML smoothing selection.

        Python analogue of the R package ``LMMsolver`` (Boer 2023): the
        spectrum is represented as a P-spline, the spline coefficients
        are split into an unpenalised fixed part (polynomial trend, the
        null space of the difference penalty) and a penalised random
        part (the range space), and the smoothing parameter is the
        variance ratio estimated by maximising the REML profile
        likelihood of the resulting linear mixed model.  The Henderson
        mixed model equations are then solved for the final spectrum.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Unused (kept for API compatibility).
        n_basis : Optional[int], optional
            Dimension of the B-spline space (default: ``min(n//2, 30)``).
        spline_order : int, optional
            B-spline order (default: 4, cubic).
        diff_order : int, optional
            Difference order of the P-spline penalty (default: 2).
        knot_spacing : str, optional
            Interior knot placement: ``"auto"`` (default), ``"uniform"``
            or ``"log"``.
        weights : str or np.ndarray, optional
            ``"uniform"`` (default), ``"poisson"`` (``w_i = 1 / b_i``)
            or an explicit positive weight array.
        lam_relative : Optional[float], optional
            Fixed *relative* smoothing parameter; skips REML selection.
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Relative noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary with additional keys ``lam``,
            ``lam_relative``, ``reml_loglik``, ``sigma2``, ``ed`` and
            ``ed_norm``.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_pspline_reml_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            n_basis=n_basis,
            spline_order=spline_order,
            diff_order=diff_order,
            knot_spacing=knot_spacing,
            weights=weights,
            lam_relative=lam_relative,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_gee(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        family: str = "gaussian",
        corstr: str = "exchangeable",
        regularization: float = 1e-4,
        max_iterations: int = 100,
        tolerance: float = 1e-6,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold by generalized estimating equations (R ``gee`` port).

        The detector spheres are treated as a correlated cluster of
        observations of the measurement vector ``b = A x``; the GEE
        score equations ``A^T R(alpha)^{-1} (b - A x) - lam G x = 0``
        are solved by iterated reweighted least squares with an
        exchangeable / AR-1 working correlation, and robust
        Liang-Zeger sandwich uncertainties are reported for the
        spectrum.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess (used as starting point).
        family : str, optional
            Quasi-likelihood family: ``"gaussian"`` (default),
            ``"poisson"`` or ``"gamma"``.
        corstr : str, optional
            Working correlation: ``"exchangeable"`` (default),
            ``"ar1"`` or ``"independence"``.
        regularization : float, optional
            Relative ridge on the second-difference roughness penalty
            (default: 1e-4).
        max_iterations : int, optional
            Maximum GEE iterations (default: 100).
        tolerance : float, optional
            Relative convergence tolerance (default: 1e-6).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Relative noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary with additional keys
            ``alpha``, ``phi``, ``family``, ``corstr``, ``robust_se``,
            ``naive_se``, ``spectrum_uncert_robust``,
            ``pearson_chi2`` and ``gee_converged``.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_gee_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            family=family,
            corstr=corstr,
            regularization=regularization,
            max_iterations=max_iterations,
            tolerance=tolerance,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_uno(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        preset: str = "filter_sqp",
        weights: str | np.ndarray | None = "uniform",
        regularization: float = 1e-3,
        hessian: str = "exact",
        max_iterations: int = 300,
        tolerance: float = 1e-10,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold with an Uno-style Lagrange-Newton NLP preset.

        Python analogue of the R package ``Uno`` (Vanaret & Leyffer
        2024): the unfolding problem is solved as the constrained
        non-linear program ``min 1/2||W(Ax-b)||^2 + lam/2||D2 x||^2
        s.t. x >= 0`` either by the ``filterSQP`` preset (exact Hessian,
        filter globalisation; the convex objective is solved exactly in
        one QP sub-problem) or by the IPOPT-like primal-dual
        interior-point method (exact or BFGS Hessian).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess (interior-point start).
        preset : str, optional
            ``"filter_sqp"`` (default) or ``"ipopt_like"``.
        weights : str or np.ndarray, optional
            ``"uniform"`` (default), ``"poisson"`` or an explicit array.
        regularization : float, optional
            Relative roughness ridge (default: 1e-3).
        hessian : str, optional
            ``"exact"`` (default) or ``"bfgs"`` (interior-point preset).
        max_iterations : int, optional
            Maximum iterations (default: 300).
        tolerance : float, optional
            KKT tolerance (default: 1e-10).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Relative noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary with additional keys
            ``uno_preset``, ``objective``, ``constraint_violation``,
            ``dual_infeasibility`` and ``uno_converged``.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_uno_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            preset=preset,
            weights=weights,
            regularization=regularization,
            hessian=hessian,
            max_iterations=max_iterations,
            tolerance=tolerance,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_qpsolvers(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        regularization: float = 1e-4,
        norm: int = 2,
        solver: str = "osqp",
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        regularization_method: str = "manual",
        noise_var: float | None = None,
        smoothness_order: int = 0,
        smoothness_weight: float = 1.0,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold using qpsolvers with regularization selection.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : np.ndarray, optional
            Initial spectrum guess.
        regularization : float, optional
            Regularization parameter, default: 1e-4.
        norm : int, optional
            Norm type (1 for L1, 2 for L2), default: 2.
        solver : str, optional
            QP solver name, default: 'osqp'.
        calculate_errors : bool, optional
            If True, calculate Monte-Carlo uncertainty, default: False.
        noise_level : float, optional
            Noise level for Monte-Carlo, default: 0.01.
        n_montecarlo : int, optional
            Number of Monte-Carlo samples, default: 100.
        save_result : bool, optional
            Save result to history, default: False.
        regularization_method : str, optional
            Method for selecting regularization parameter.
            Options: 'manual', 'cosine', 'gcv', 'lcurve', 'dp'.
        noise_var : float, optional
            Noise variance for discrepancy principle ('dp' method).
        smoothness_order : int, optional
            Smoothness constraint order (0, 1, or 2), default: 0.
        smoothness_weight : float, optional
            Weight for smoothness term, default: 1.0.
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results including spectrum, residuals, and metadata.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_qpsolvers_impl(
            detector_names=self.detector_names,
            n_energy_bins=self.n_energy_bins,
            E_MeV=self.E_MeV,
            sensitivities=self.sensitivities,
            cc_icrp116=self._get_interpolated_cc(),
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps,
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            max_neutron_energy=max_neutron_energy,
            initial_spectrum=initial_spectrum,
            regularization=regularization,
            norm=norm,
            solver=solver,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            regularization_method=regularization_method,
            noise_var=noise_var,
            smoothness_order=smoothness_order,
            smoothness_weight=smoothness_weight,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_nnqp(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        regularization: float = 1e-4,
        smoothness_order: int = 0,
        smoothness_weight: float = 1.0,
        tol: float = 1e-6,
        max_iterations: int = 10_000,
        floor: float = 1e-6,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold using NNQP (non-negative QP by coordinate descent).

        Solves ``min 0.5 ||A x - b||^2 + alpha/2 ||L x||^2 + alpha0/2 ||x||^2``
        subject to ``x >= 0`` using the NNQP coordinate-descent solver of
        Giovannucci & Pehlevan
        (https://github.com/simonsfoundation/NNQP).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : np.ndarray, optional
            Warm-start spectrum. If None, the NNQP solver uses a uniform
            random initial guess.
        regularization : float, optional
            Tikhonov / smoothness regularization weight, default 1e-4.
        smoothness_order : int, optional
            Smoothness penalty order (0, 1 or 2), default 0.
        smoothness_weight : float, optional
            Weight for the smoothness term, default 1.0.
        tol : float, optional
            Convergence tolerance, default 1e-6.
        max_iterations : int, optional
            Iteration cap, default 10 000.
        floor : float, optional
            Diagonal regularization floor added to Q to guarantee strict
            positive-definiteness, default 1e-6.
        calculate_errors : bool, optional
            If True, calculate Monte-Carlo uncertainty, default False.
        noise_level : float, optional
            Noise level for Monte-Carlo, default 0.01.
        n_montecarlo : int, optional
            Number of Monte-Carlo samples, default 100.
        save_result : bool, optional
            Save result to history, default False.
        random_state : int, optional
            Random seed for reproducibility.
        max_neutron_energy : float, optional
            Truncate the energy grid above this value (MeV).

        Returns
        -------
        Dict[str, Any]
            Unfolding results including spectrum, residuals, and metadata.
        """
        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_nnqp_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            regularization=regularization,
            smoothness_order=smoothness_order,
            smoothness_weight=smoothness_weight,
            tol=tol,
            max_iterations=max_iterations,
            floor=floor,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_qpmad(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        regularization: float = 1e-4,
        smoothness_order: int = 0,
        smoothness_weight: float = 1.0,
        floor: float = 1e-6,
        lb: np.ndarray | None = None,
        ub: np.ndarray | None = None,
        backend: str = "python",
        tol: float = 1e-9,
        max_iterations: int = 10_000,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold using qpmad (Goldfarb-Idnani dual active-set QP).

        Solves ``min 0.5 ||A x - b||^2 + alpha/2 ||L x||^2 + alpha0/2 ||x||^2``
        subject to ``lb <= x <= ub`` (default: ``x >= 0``) using the qpmad
        algorithm of Sherikov (https://github.com/asherikov/qpmad).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : np.ndarray, optional
            Accepted for API compatibility (Goldfarb-Idnani starts from
            the unconstrained minimum, not from ``x0``).
        regularization : float, optional
            Tikhonov / smoothness regularization weight, default 1e-4.
        smoothness_order : int, optional
            Smoothness penalty order (0, 1 or 2), default 0.
        smoothness_weight : float, optional
            Weight for the smoothness term, default 1.0.
        floor : float, optional
            Diagonal regularization floor added to H to guarantee strict
            positive-definiteness, default 1e-6.
        lb, ub : np.ndarray, optional
            Simple bounds on the spectrum. If both are None (default) the
            method enforces ``x >= 0``.
        backend : str, optional
            'python' (default) uses a pure-NumPy port of Goldfarb-Idnani;
            'qpmad' calls the upstream C++ library if available.
        tol : float, optional
            Numerical tolerance, default 1e-9.
        max_iterations : int, optional
            Iteration cap for the Python backend, default 10 000.
        calculate_errors : bool, optional
            If True, calculate Monte-Carlo uncertainty, default False.
        noise_level : float, optional
            Noise level for Monte-Carlo, default 0.01.
        n_montecarlo : int, optional
            Number of Monte-Carlo samples, default 100.
        save_result : bool, optional
            Save result to history, default False.
        random_state : int, optional
            Random seed for reproducibility.
        max_neutron_energy : float, optional
            Truncate the energy grid above this value (MeV).

        Returns
        -------
        Dict[str, Any]
            Unfolding results including spectrum, residuals, and metadata.
        """
        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_qpmad_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            regularization=regularization,
            smoothness_order=smoothness_order,
            smoothness_weight=smoothness_weight,
            floor=floor,
            lb=lb,
            ub=ub,
            backend=backend,
            tol=tol,
            max_iterations=max_iterations,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_mystic(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        regularization: float = 1e-4,
        norm: int = 2,
        solver: str = "fmin_powell",
        maxiter: int | None = 2000,
        maxfun: int | None = 20000,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        regularization_method: str = "manual",
        noise_var: float | None = None,
        smoothness_order: int = 0,
        smoothness_weight: float = 1.0,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold using mystic with regularization selection.

        Solves ``min ||A x - b||^2 + alpha * ||x||_norm`` subject to
        ``x >= 0`` with the constrained-optimization framework `mystic`.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : np.ndarray, optional
            Initial spectrum guess.
        regularization : float, optional
            Regularization parameter, default: 1e-4.
        norm : int, optional
            Norm type (1 for L1, 2 for L2), default: 2.
        solver : str, optional
            Mystic solver name: 'fmin', 'fmin_powell', 'diffev' or
            'diffev2', default: 'fmin_powell'.
        maxiter : int, optional
            Maximum number of solver iterations, default: 2000.
        maxfun : int, optional
            Maximum number of function evaluations, default: 20000.
        calculate_errors : bool, optional
            If True, calculate Monte-Carlo uncertainty, default: False.
        noise_level : float, optional
            Noise level for Monte-Carlo, default: 0.01.
        n_montecarlo : int, optional
            Number of Monte-Carlo samples, default: 100.
        save_result : bool, optional
            Save result to history, default: False.
        regularization_method : str, optional
            Method for selecting regularization parameter.
            Options: 'manual', 'cosine', 'gcv', 'lcurve', 'dp'.
        noise_var : float, optional
            Noise variance for discrepancy principle ('dp' method).
        smoothness_order : int, optional
            Smoothness constraint order (0, 1, or 2), default: 0.
        smoothness_weight : float, optional
            Weight for smoothness term, default: 1.0.
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results including spectrum, residuals, and metadata.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_mystic_impl(
            detector_names=self.detector_names,
            n_energy_bins=self.n_energy_bins,
            E_MeV=self.E_MeV,
            sensitivities=self.sensitivities,
            cc_icrp116=self._get_interpolated_cc(),
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps,
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            max_neutron_energy=max_neutron_energy,
            initial_spectrum=initial_spectrum,
            regularization=regularization,
            norm=norm,
            solver=solver,
            maxiter=maxiter,
            maxfun=maxfun,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            regularization_method=regularization_method,
            noise_var=noise_var,
            smoothness_order=smoothness_order,
            smoothness_weight=smoothness_weight,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_mystic_hybrid(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        regularization: float = 1e-4,
        norm: int = 2,
        global_solver: str = "diffev2",
        local_solver: str = "fmin_powell",
        global_maxiter: int | None = None,
        global_maxfun: int | None = None,
        local_maxiter: int | None = None,
        local_maxfun: int | None = None,
        npop: int | None = None,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        regularization_method: str = "manual",
        noise_var: float | None = None,
        smoothness_order: int = 0,
        smoothness_weight: float = 1.0,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
    ) -> dict[str, Any]:
        """Two-stage hybrid unfolding: global search + local refinement.

        Stage 1 uses a population-based solver (``diffev2`` by default)
        with automatically derived bounds to robustly locate the basin of
        the global minimum.  Stage 2 feeds that result as ``x0`` into a
        local direct-search solver (``fmin_powell`` by default) for precise
        final convergence.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : np.ndarray, optional
            Initial spectrum guess for the global stage.
        regularization : float, optional
            Regularization parameter, default: 1e-4.
        norm : int, optional
            Norm type (1 for L1, 2 for L2), default: 2.
        global_solver : str, optional
            Population-based solver for stage 1 (``'diffev'`` or
            ``'diffev2'``), default: ``'diffev2'``.
        local_solver : str, optional
            Local solver for stage 2 (``'fmin'`` or ``'fmin_powell'``),
            default: ``'fmin_powell'``.
        global_maxiter : int, optional
            Maximum iterations for the global stage (default: 200).
        global_maxfun : int, optional
            Maximum function evaluations for the global stage.
        local_maxiter : int, optional
            Maximum iterations for the local stage (default: 2000).
        local_maxfun : int, optional
            Maximum function evaluations for the local stage.
        npop : int, optional
            Population size for the global stage.
        calculate_errors : bool, optional
            If True, calculate Monte-Carlo uncertainty, default: False.
        noise_level : float, optional
            Noise level for Monte-Carlo, default: 0.01.
        n_montecarlo : int, optional
            Number of Monte-Carlo samples, default: 100.
        save_result : bool, optional
            Save result to history, default: False.
        regularization_method : str, optional
            Method for selecting regularization parameter.
            Options: 'manual', 'cosine', 'gcv', 'lcurve', 'dp'.
        noise_var : float, optional
            Noise variance for discrepancy principle ('dp' method).
        smoothness_order : int, optional
            Smoothness constraint order (0, 1, or 2), default: 0.
        smoothness_weight : float, optional
            Weight for smoothness term, default: 1.0.
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results including spectrum, residuals, and metadata.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_mystic_hybrid_impl(
            detector_names=self.detector_names,
            n_energy_bins=self.n_energy_bins,
            E_MeV=self.E_MeV,
            sensitivities=self.sensitivities,
            cc_icrp116=self._get_interpolated_cc(),
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps,
            readings=readings,
            max_neutron_energy=max_neutron_energy,
            initial_spectrum=initial_spectrum,
            regularization=regularization,
            norm=norm,
            global_solver=global_solver,
            local_solver=local_solver,
            global_maxiter=global_maxiter,
            global_maxfun=global_maxfun,
            local_maxiter=local_maxiter,
            local_maxfun=local_maxfun,
            npop=npop,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            regularization_method=regularization_method,
            noise_var=noise_var,
            smoothness_order=smoothness_order,
            smoothness_weight=smoothness_weight,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_genetic(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        solver: str = "pso",
        epoch: int = 500,
        pop_size: int = 50,
        regularization: float = 1e-2,
        norm: int = 2,
        smoothness_order: int = 2,
        smoothness_weight: float = 1.0,
        entropy_weight: float = 0.0,
        n_runs: int = 1,
        early_stop: int | None = None,
        half_range: float = 2.0,
        two_step: bool = False,
        n_coarse: int | None = None,
        smoother: str = "none",
        sigma_smooth: float = 2.0,
        crossover: str = "single",
        mutation: str = "random",
        pareto_select: str = "knee",
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        verbose: bool = False,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold using a meta-heuristic (evolutionary) algorithm.

        The optimizer searches in log space seeded with a Landweber
        warm-start solution (or the provided ``initial_spectrum``), bounded
        to ``log(seed) +/- half_range`` decades, with a scale-consistent
        objective. Inspired by the genetic / PSO unfolding works of
        Shahabinejad & Sohrabpour (2017), Suman & Sarkar (2012), Woo et al.
        (2019) and Mukherjee (2004).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : np.ndarray, optional
            Initial spectrum guess. If None, a Landweber warm-start solution
            is used to seed the population.
        solver : str, optional
            Meta-heuristic algorithm: 'pso', 'ga', 'de', 'es', 'ep', 'abc',
            'gwo', 'cmaes' or 'nsga2', default: 'pso'.
        epoch : int, optional
            Maximum number of generations, default: 500.
        pop_size : int, optional
            Population size, default: 50.
        regularization : float, optional
            Tikhonov regularization weight, default: 1e-2.
        norm : int, optional
            Norm for the regularization term (1 or 2), default: 2.
        smoothness_order : int, optional
            Smoothness constraint order (0, 1, or 2), default: 2.
        smoothness_weight : float, optional
            Weight for the smoothness term, default: 1.0.
        entropy_weight : float, optional
            Weight of the negative Shannon-entropy objective (0 disables it).
        n_runs : int, optional
            Number of independent runs whose results are averaged,
            default: 1. Not used by the 'nsga2' solver.
        early_stop : int, optional
            Stop if the global best does not improve for this many
            consecutive epochs.
        half_range : float, optional
            Half-width of the log-space search bounds in decades around the
            seed, default: 2.0.
        two_step : bool, optional
            Run the two-step genetic scheme (TGASU-style): a coarse first
            step seeds the full-resolution population, default: False.
        n_coarse : int, optional
            Number of coarse bins for ``two_step`` mode (default: None, i.e.
            ``max(8, n // 4)``).
        smoother : str, optional
            Post-processing smoother: 'none', 'gaussian', 'mbc',
            'gaussian_mbc' or 'second_difference', default: 'none'.
        sigma_smooth : float, optional
            Gaussian filter sigma for the smoothers, default: 2.0.
        crossover : str, optional
            GA crossover operator: 'single' or 'arithmetic' (TGASU); used by
            the numpy GA engine, default: 'single'.
        mutation : str, optional
            GA mutation operator: 'random' or 'iterative' (TGASU, decreasing
            step); used by the numpy GA engine, default: 'random'.
        pareto_select : str, optional
            Selection from the Pareto front for the 'nsga2' solver: 'knee',
            'min_residual' or 'max_entropy', default: 'knee'.
        calculate_errors : bool, optional
            If True, calculate Monte-Carlo uncertainty, default: False.
        noise_level : float, optional
            Noise level for Monte-Carlo, default: 0.01.
        n_montecarlo : int, optional
            Number of Monte-Carlo samples, default: 100.
        save_result : bool, optional
            Save result to history, default: False.
        random_state : int, optional
            Random seed for reproducibility.
        verbose : bool, optional
            If True, print the MEALPY optimization progress.

        Returns
        -------
        Dict[str, Any]
            Unfolding results including spectrum, residuals, and metadata.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_genetic_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            solver=solver,
            epoch=epoch,
            pop_size=pop_size,
            regularization=regularization,
            norm=norm,
            smoothness_order=smoothness_order,
            smoothness_weight=smoothness_weight,
            entropy_weight=entropy_weight,
            n_runs=n_runs,
            early_stop=early_stop,
            half_range=half_range,
            two_step=two_step,
            n_coarse=n_coarse,
            smoother=smoother,
            sigma_smooth=sigma_smooth,
            crossover=crossover,
            mutation=mutation,
            pareto_select=pareto_select,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
            verbose=verbose,
        )
        return self._expand_result(result, mask, readings)

    def unfold_gnowee(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        population: int = 25,
        max_gens: int = 200,
        max_fevals: int = 5_000,
        stall_limit: int = 200,
        conv_tol: float = 1e-6,
        opt_conv_tol: float = 1e-2,
        frac_elite: float = 0.2,
        frac_levy: float = 1.0,
        frac_mutation: float = 0.2,
        alpha_levy: float = 1.5,
        gamma_levy: float = 1.0,
        n_levy: int = 1,
        scaling_factor: float = 10.0,
        init_sampling: str = "lhc",
        regularization: float = 1e-2,
        norm: int = 2,
        smoothness_order: int = 2,
        smoothness_weight: float = 1.0,
        entropy_weight: float = 0.0,
        half_range: float = 2.0,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        verbose: bool = False,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold using the Gnowee hybrid metaheuristic optimizer.

        Gnowee (Bevins & Parsons, https://github.com/SlaybaughLab/Gnowee)
        combines LГ©vy flights (Cuckoo Search), golden-ratio crossover
        (Modified Cuckoo Search), scatter search (Egea 2009) and
        differential-evolution mutation in an elitist population with
        Metropolis-Hastings acceptance and stall-driven restarts.

        The optimizer searches in log space seeded with a Landweber
        warm-start solution (or the provided ``initial_spectrum``),
        bounded to ``log(seed) В± half_range`` decades, with a
        scale-consistent objective combining the relative L2 residual,
        Tikhonov regularisation, second-difference smoothness and
        (optionally) negative Shannon entropy.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : np.ndarray, optional
            Initial spectrum guess. If None, a Landweber warm-start solution
            is used to seed the population.
        population : int, optional
            Population size, default 25 (Gnowee's recommended value).
        max_gens : int, optional
            Maximum number of generations, default 200.
        max_fevals : int, optional
            Maximum fitness evaluations, default 5_000.
        stall_limit : int, optional
            Stall-based termination threshold (evaluations), default 200.
        conv_tol : float, optional
            Relative improvement tolerance for timeline extension,
            default 1e-6.
        opt_conv_tol : float, optional
            Tolerance on the optimum value for fitness convergence,
            default 1e-2.
        frac_elite : float, optional
            Elite fraction (crossover / scatter search), default 0.2.
        frac_levy : float, optional
            LГ©vy flight fraction, default 1.0.
        frac_mutation : float, optional
            Mutation discovery probability, default 0.2.
        alpha_levy : float, optional
            LГ©vy exponent, default 1.5.
        gamma_levy : float, optional
            LГ©vy scale, default 1.0.
        n_levy : int, optional
            Number of independent LГ©vy samples, default 1.
        scaling_factor : float, optional
            LГ©vy step length scale, default 10.0.
        init_sampling : str, optional
            Initial sampler: ``'lhc'`` or ``'random'``, default ``'lhc'``.
        regularization : float, optional
            Tikhonov regularisation weight, default 1e-2.
        norm : int, optional
            Norm for the regularisation term (1 or 2), default 2.
        smoothness_order : int, optional
            Smoothness penalty order (0, 1 or 2), default 2.
        smoothness_weight : float, optional
            Weight for the smoothness term, default 1.0.
        entropy_weight : float, optional
            Weight of the negative Shannon-entropy objective (0 disables it).
        half_range : float, optional
            Half-width of the log-space search bounds in decades around the
            seed, default 2.0.
        calculate_errors : bool, optional
            If True, calculate Monte-Carlo uncertainty, default False.
        noise_level : float, optional
            Noise level for Monte-Carlo, default 0.01.
        n_montecarlo : int, optional
            Number of Monte-Carlo samples, default 100.
        save_result : bool, optional
            Save result to history, default False.
        random_state : int, optional
            Random seed for reproducibility.
        verbose : bool, optional
            Print Gnowee progress every 10 generations.
        max_neutron_energy : float, optional
            Truncate the energy grid above this value (MeV).

        Returns
        -------
        Dict[str, Any]
            Unfolding results including spectrum, residuals, and metadata.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_gnowee_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            population=population,
            max_gens=max_gens,
            max_fevals=max_fevals,
            stall_limit=stall_limit,
            conv_tol=conv_tol,
            opt_conv_tol=opt_conv_tol,
            frac_elite=frac_elite,
            frac_levy=frac_levy,
            frac_mutation=frac_mutation,
            alpha_levy=alpha_levy,
            gamma_levy=gamma_levy,
            n_levy=n_levy,
            scaling_factor=scaling_factor,
            init_sampling=init_sampling,
            regularization=regularization,
            norm=norm,
            smoothness_order=smoothness_order,
            smoothness_weight=smoothness_weight,
            entropy_weight=entropy_weight,
            half_range=half_range,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
            verbose=verbose,
        )
        return self._expand_result(result, mask, readings)

    def unfold_smt(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        nonneg: bool = True,
        timeout_ms: int = 10000,
        objective: str = "l2",
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold a neutron spectrum using an SMT solver.

        Minimizes ``||A x - b||_2`` and then the total fluence ``sum(x)``
        over the non-negative orthant using the Z3 optimizer
        (z3-solver package, optional dependency). Falls back to the L1
        residual on non-converging solves.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : np.ndarray, optional
            Initial spectrum guess (accepted for API compatibility).
        nonneg : bool, optional
            Constrain the spectrum to be non-negative, default: True.
        timeout_ms : int, optional
            SMT solver timeout in milliseconds, default: 10000.
        objective : str, optional
            Residual objective: ``'l2'`` (default) or ``'l1'``.
        calculate_errors : bool, optional
            If True, calculate Monte-Carlo uncertainty, default: False.
        noise_level : float, optional
            Noise level for Monte-Carlo, default: 0.01.
        n_montecarlo : int, optional
            Number of Monte-Carlo samples, default: 100.
        save_result : bool, optional
            Save result to history, default: False.
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results including spectrum, residuals, and metadata.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_smt_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            nonneg=nonneg,
            timeout_ms=timeout_ms,
            objective=objective,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_scip(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        regularization: float = 1e-4,
        norm: int = 2,
        timeout: float = 10.0,
        smoothness_order: int = 0,
        smoothness_weight: float = 1.0,
        nonneg: bool = True,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        regularization_method: str = "manual",
        noise_var: float | None = None,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold a neutron spectrum using the SCIP optimizer.

        Minimizes the Tikhonov-regularized least-squares objective
        ``0.5 * ||A x - b||^2 + penalty(x)`` with the SCIP Optimization
        Suite (pyscipopt package, optional dependency).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : np.ndarray, optional
            Initial spectrum guess, used as a warm start.
        regularization : float, optional
            Regularization parameter, default: 1e-4.
        norm : int, optional
            Norm type (1 for L1, 2 for L2), default: 2.
        timeout : float, optional
            Time limit in seconds, default: 10.0.
        smoothness_order : int, optional
            Smoothness constraint order (0, 1, or 2), default: 0.
        smoothness_weight : float, optional
            Weight for the smoothness term, default: 1.0.
        nonneg : bool, optional
            Constrain the spectrum to be non-negative, default: True.
        calculate_errors : bool, optional
            If True, calculate Monte-Carlo uncertainty, default: False.
        noise_level : float, optional
            Noise level for Monte-Carlo, default: 0.01.
        n_montecarlo : int, optional
            Number of Monte-Carlo samples, default: 100.
        save_result : bool, optional
            Save result to history, default: False.
        regularization_method : str, optional
            Method for selecting the regularization parameter
            ('manual', 'cosine', 'lcurve', 'gcv', 'dp'), default: 'manual'.
        noise_var : float, optional
            Noise variance for discrepancy principle ('dp' method).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results including spectrum, residuals, and metadata.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_scip_impl(
            detector_names=self.detector_names,
            n_energy_bins=self.n_energy_bins,
            E_MeV=self.E_MeV,
            sensitivities=self.sensitivities,
            cc_icrp116=self._get_interpolated_cc(),
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps,
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            max_neutron_energy=max_neutron_energy,
            initial_spectrum=initial_spectrum,
            regularization=regularization,
            norm=norm,
            timeout=timeout,
            smoothness_order=smoothness_order,
            smoothness_weight=smoothness_weight,
            nonneg=nonneg,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            regularization_method=regularization_method,
            noise_var=noise_var,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_docplex(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        regularization: float = 1e-4,
        norm: int = 2,
        timeout: float = 10.0,
        smoothness_order: int = 0,
        smoothness_weight: float = 1.0,
        nonneg: bool = True,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        regularization_method: str = "manual",
        noise_var: float | None = None,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold a neutron spectrum using CPLEX (docplex).

        Minimizes the Tikhonov-regularized least-squares objective
        ``0.5 * ||A x - b||^2 + penalty(x)`` with IBM Decision Optimization
        CPLEX Modeling for Python (docplex + cplex packages, optional
        dependencies).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : np.ndarray, optional
            Initial spectrum guess (accepted for API compatibility).
        regularization : float, optional
            Regularization parameter, default: 1e-4.
        norm : int, optional
            Norm type (1 for L1, 2 for L2), default: 2.
        timeout : float, optional
            Time limit in seconds, default: 10.0.
        smoothness_order : int, optional
            Smoothness constraint order (0, 1, or 2), default: 0.
        smoothness_weight : float, optional
            Weight for the smoothness term, default: 1.0.
        nonneg : bool, optional
            Constrain the spectrum to be non-negative, default: True.
        calculate_errors : bool, optional
            If True, calculate Monte-Carlo uncertainty, default: False.
        noise_level : float, optional
            Noise level for Monte-Carlo, default: 0.01.
        n_montecarlo : int, optional
            Number of Monte-Carlo samples, default: 100.
        save_result : bool, optional
            Save result to history, default: False.
        regularization_method : str, optional
            Method for selecting the regularization parameter
            ('manual', 'cosine', 'lcurve', 'gcv', 'dp'), default: 'manual'.
        noise_var : float, optional
            Noise variance for discrepancy principle ('dp' method).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results including spectrum, residuals, and metadata.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_docplex_impl(
            detector_names=self.detector_names,
            n_energy_bins=self.n_energy_bins,
            E_MeV=self.E_MeV,
            sensitivities=self.sensitivities,
            cc_icrp116=self._get_interpolated_cc(),
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps,
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            max_neutron_energy=max_neutron_energy,
            initial_spectrum=initial_spectrum,
            regularization=regularization,
            norm=norm,
            timeout=timeout,
            smoothness_order=smoothness_order,
            smoothness_weight=smoothness_weight,
            nonneg=nonneg,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            regularization_method=regularization_method,
            noise_var=noise_var,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_gurobi(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        regularization: float = 1e-4,
        norm: int = 2,
        timeout: float = 10.0,
        smoothness_order: int = 0,
        smoothness_weight: float = 1.0,
        nonneg: bool = True,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        regularization_method: str = "manual",
        noise_var: float | None = None,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        ln_steps: np.ndarray | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold a neutron spectrum using Gurobi (**license required**).

        Solves the Tikhonov-regularized least-squares QP
        ``0.5 * ||A x - b||^2 + penalty(x)`` exclusively with the Gurobi
        engine through its cvxpy interface.  Gurobi is proprietary
        software: the ``gurobipy`` package with a valid license must be
        installed (``pip install bssunfold[gurobi]``); none is shipped
        with bssunfold.  If the engine or license is missing the method
        warns and returns a zero spectrum (no open-source fallback).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : np.ndarray, optional
            Initial spectrum guess (warm start when supported).
        regularization : float, optional
            Regularization parameter, default: 1e-4.
        norm : int, optional
            Norm type (1 for L1, 2 for L2), default: 2.
        timeout : float, optional
            Time limit in seconds, default: 10.0.
        smoothness_order : int, optional
            Smoothness constraint order (0, 1, or 2), default: 0.
        smoothness_weight : float, optional
            Weight for the smoothness term, default: 1.0.
        nonneg : bool, optional
            Constrain the spectrum to be non-negative, default: True.
        calculate_errors : bool, optional
            If True, calculate Monte-Carlo uncertainty, default: False.
        noise_level : float, optional
            Noise level for Monte-Carlo, default: 0.01.
        n_montecarlo : int, optional
            Number of Monte-Carlo samples, default: 100.
        save_result : bool, optional
            Save result to history, default: False.
        regularization_method : str, optional
            Method for selecting the regularization parameter
            ('manual', 'cosine', 'lcurve', 'gcv', 'dp'), default: 'manual'.
        noise_var : float, optional
            Noise variance for discrepancy principle ('dp' method).
        random_state : int, optional
            Random seed for reproducibility.
        max_neutron_energy : float, optional
            Upper bound on neutron energy for the spectrum support.

        Returns
        -------
        Dict[str, Any]
            Unfolding results including spectrum, residuals, and metadata
            (``license_required: True``).
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_gurobi_impl(
            detector_names=self.detector_names,
            n_energy_bins=self.n_energy_bins,
            E_MeV=self.E_MeV,
            sensitivities=self.sensitivities,
            cc_icrp116=self._get_interpolated_cc(),
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps,
            reading_uncertainties=reading_uncertainties,
            reading_covariance=reading_covariance,
            noise_model=noise_model,
            measurement_time=measurement_time,
            readings=readings,
            max_neutron_energy=max_neutron_energy,
            initial_spectrum=initial_spectrum,
            regularization=regularization,
            norm=norm,
            timeout=timeout,
            smoothness_order=smoothness_order,
            smoothness_weight=smoothness_weight,
            nonneg=nonneg,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            regularization_method=regularization_method,
            noise_var=noise_var,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_mosek(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        regularization: float = 1e-4,
        norm: int = 2,
        timeout: float = 10.0,
        smoothness_order: int = 0,
        smoothness_weight: float = 1.0,
        nonneg: bool = True,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        regularization_method: str = "manual",
        noise_var: float | None = None,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        ln_steps: np.ndarray | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold a neutron spectrum using MOSEK (**license required**).

        Solves the Tikhonov-regularized least-squares QP
        ``0.5 * ||A x - b||^2 + penalty(x)`` exclusively with the MOSEK
        engine through its cvxpy interface.  MOSEK is proprietary
        software: the ``mosek`` package with a valid license (free for
        students and academics) must be installed
        (``pip install bssunfold[mosek]``).  If the engine or license is
        missing the method warns and returns a zero spectrum (no
        open-source fallback).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : np.ndarray, optional
            Initial spectrum guess (warm start when supported).
        regularization : float, optional
            Regularization parameter, default: 1e-4.
        norm : int, optional
            Norm type (1 for L1, 2 for L2), default: 2.
        timeout : float, optional
            Time limit in seconds, default: 10.0.
        smoothness_order : int, optional
            Smoothness constraint order (0, 1, or 2), default: 0.
        smoothness_weight : float, optional
            Weight for the smoothness term, default: 1.0.
        nonneg : bool, optional
            Constrain the spectrum to be non-negative, default: True.
        calculate_errors : bool, optional
            If True, calculate Monte-Carlo uncertainty, default: False.
        noise_level : float, optional
            Noise level for Monte-Carlo, default: 0.01.
        n_montecarlo : int, optional
            Number of Monte-Carlo samples, default: 100.
        save_result : bool, optional
            Save result to history, default: False.
        regularization_method : str, optional
            Method for selecting the regularization parameter
            ('manual', 'cosine', 'lcurve', 'gcv', 'dp'), default: 'manual'.
        noise_var : float, optional
            Noise variance for discrepancy principle ('dp' method).
        random_state : int, optional
            Random seed for reproducibility.
        max_neutron_energy : float, optional
            Upper bound on neutron energy for the spectrum support.

        Returns
        -------
        Dict[str, Any]
            Unfolding results including spectrum, residuals, and metadata
            (``license_required: True``).
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_mosek_impl(
            detector_names=self.detector_names,
            n_energy_bins=self.n_energy_bins,
            E_MeV=self.E_MeV,
            sensitivities=self.sensitivities,
            cc_icrp116=self._get_interpolated_cc(),
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps,
            reading_uncertainties=reading_uncertainties,
            reading_covariance=reading_covariance,
            noise_model=noise_model,
            measurement_time=measurement_time,
            readings=readings,
            max_neutron_energy=max_neutron_energy,
            initial_spectrum=initial_spectrum,
            regularization=regularization,
            norm=norm,
            timeout=timeout,
            smoothness_order=smoothness_order,
            smoothness_weight=smoothness_weight,
            nonneg=nonneg,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            regularization_method=regularization_method,
            noise_var=noise_var,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_cplex(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        regularization: float = 1e-4,
        norm: int = 2,
        timeout: float = 10.0,
        smoothness_order: int = 0,
        smoothness_weight: float = 1.0,
        nonneg: bool = True,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        regularization_method: str = "manual",
        noise_var: float | None = None,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        ln_steps: np.ndarray | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold a neutron spectrum using IBM ILOG CPLEX (**license required**).

        Solves the Tikhonov-regularized least-squares QP
        ``0.5 * ||A x - b||^2 + penalty(x)`` exclusively with the CPLEX
        engine through its cvxpy interface (``pip install
        bssunfold[cplex]``; IBM Academic Program or Community Edition
        license required).  For the docplex modeling-layer path use
        :meth:`unfold_docplex`, which is functionally equivalent.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : np.ndarray, optional
            Initial spectrum guess (warm start when supported).
        regularization : float, optional
            Regularization parameter, default: 1e-4.
        norm : int, optional
            Norm type (1 for L1, 2 for L2), default: 2.
        timeout : float, optional
            Time limit in seconds, default: 10.0.
        smoothness_order : int, optional
            Smoothness constraint order (0, 1, or 2), default: 0.
        smoothness_weight : float, optional
            Weight for the smoothness term, default: 1.0.
        nonneg : bool, optional
            Constrain the spectrum to be non-negative, default: True.
        calculate_errors : bool, optional
            If True, calculate Monte-Carlo uncertainty, default: False.
        noise_level : float, optional
            Noise level for Monte-Carlo, default: 0.01.
        n_montecarlo : int, optional
            Number of Monte-Carlo samples, default: 100.
        save_result : bool, optional
            Save result to history, default: False.
        regularization_method : str, optional
            Method for selecting the regularization parameter
            ('manual', 'cosine', 'lcurve', 'gcv', 'dp'), default: 'manual'.
        noise_var : float, optional
            Noise variance for discrepancy principle ('dp' method).
        random_state : int, optional
            Random seed for reproducibility.
        max_neutron_energy : float, optional
            Upper bound on neutron energy for the spectrum support.

        Returns
        -------
        Dict[str, Any]
            Unfolding results including spectrum, residuals, and metadata
            (``license_required: True``).
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_cplex_impl(
            detector_names=self.detector_names,
            n_energy_bins=self.n_energy_bins,
            E_MeV=self.E_MeV,
            sensitivities=self.sensitivities,
            cc_icrp116=self._get_interpolated_cc(),
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps,
            reading_uncertainties=reading_uncertainties,
            reading_covariance=reading_covariance,
            noise_model=noise_model,
            measurement_time=measurement_time,
            readings=readings,
            max_neutron_energy=max_neutron_energy,
            initial_spectrum=initial_spectrum,
            regularization=regularization,
            norm=norm,
            timeout=timeout,
            smoothness_order=smoothness_order,
            smoothness_weight=smoothness_weight,
            nonneg=nonneg,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            regularization_method=regularization_method,
            noise_var=noise_var,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_copt(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        regularization: float = 1e-4,
        norm: int = 2,
        timeout: float = 10.0,
        smoothness_order: int = 0,
        smoothness_weight: float = 1.0,
        nonneg: bool = True,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        regularization_method: str = "manual",
        noise_var: float | None = None,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        ln_steps: np.ndarray | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold a neutron spectrum using COPT (**license required**).

        Solves the Tikhonov-regularized least-squares QP
        ``0.5 * ||A x - b||^2 + penalty(x)`` exclusively with the COPT
        engine (Cardinal Optimizer) through its cvxpy interface.  COPT is
        proprietary software: the ``coptpy`` package with a valid license
        (free academic licenses available) must be installed
        (``pip install bssunfold[copt]``).  If the engine or license is
        missing the method warns and returns a zero spectrum (no
        open-source fallback).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : np.ndarray, optional
            Initial spectrum guess (warm start when supported).
        regularization : float, optional
            Regularization parameter, default: 1e-4.
        norm : int, optional
            Norm type (1 for L1, 2 for L2), default: 2.
        timeout : float, optional
            Time limit in seconds, default: 10.0.
        smoothness_order : int, optional
            Smoothness constraint order (0, 1, or 2), default: 0.
        smoothness_weight : float, optional
            Weight for the smoothness term, default: 1.0.
        nonneg : bool, optional
            Constrain the spectrum to be non-negative, default: True.
        calculate_errors : bool, optional
            If True, calculate Monte-Carlo uncertainty, default: False.
        noise_level : float, optional
            Noise level for Monte-Carlo, default: 0.01.
        n_montecarlo : int, optional
            Number of Monte-Carlo samples, default: 100.
        save_result : bool, optional
            Save result to history, default: False.
        regularization_method : str, optional
            Method for selecting the regularization parameter
            ('manual', 'cosine', 'lcurve', 'gcv', 'dp'), default: 'manual'.
        noise_var : float, optional
            Noise variance for discrepancy principle ('dp' method).
        random_state : int, optional
            Random seed for reproducibility.
        max_neutron_energy : float, optional
            Upper bound on neutron energy for the spectrum support.

        Returns
        -------
        Dict[str, Any]
            Unfolding results including spectrum, residuals, and metadata
            (``license_required: True``).
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_copt_impl(
            detector_names=self.detector_names,
            n_energy_bins=self.n_energy_bins,
            E_MeV=self.E_MeV,
            sensitivities=self.sensitivities,
            cc_icrp116=self._get_interpolated_cc(),
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps,
            reading_uncertainties=reading_uncertainties,
            reading_covariance=reading_covariance,
            noise_model=noise_model,
            measurement_time=measurement_time,
            readings=readings,
            max_neutron_energy=max_neutron_energy,
            initial_spectrum=initial_spectrum,
            regularization=regularization,
            norm=norm,
            timeout=timeout,
            smoothness_order=smoothness_order,
            smoothness_weight=smoothness_weight,
            nonneg=nonneg,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            regularization_method=regularization_method,
            noise_var=noise_var,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_xpress(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        regularization: float = 1e-4,
        norm: int = 2,
        timeout: float = 10.0,
        smoothness_order: int = 0,
        smoothness_weight: float = 1.0,
        nonneg: bool = True,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        regularization_method: str = "manual",
        noise_var: float | None = None,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        ln_steps: np.ndarray | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold a neutron spectrum using FICO Xpress (**license required**).

        Solves the Tikhonov-regularized least-squares QP
        ``0.5 * ||A x - b||^2 + penalty(x)`` exclusively with the Xpress
        engine through its cvxpy interface.  Xpress is proprietary
        software: the ``xpress`` package with a valid license (community
        edition available) must be installed (``pip install
        bssunfold[xpress]``).  If the engine or license is missing the
        method warns and returns a zero spectrum (no open-source fallback).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : np.ndarray, optional
            Initial spectrum guess (warm start when supported).
        regularization : float, optional
            Regularization parameter, default: 1e-4.
        norm : int, optional
            Norm type (1 for L1, 2 for L2), default: 2.
        timeout : float, optional
            Time limit in seconds, default: 10.0.
        smoothness_order : int, optional
            Smoothness constraint order (0, 1, or 2), default: 0.
        smoothness_weight : float, optional
            Weight for the smoothness term, default: 1.0.
        nonneg : bool, optional
            Constrain the spectrum to be non-negative, default: True.
        calculate_errors : bool, optional
            If True, calculate Monte-Carlo uncertainty, default: False.
        noise_level : float, optional
            Noise level for Monte-Carlo, default: 0.01.
        n_montecarlo : int, optional
            Number of Monte-Carlo samples, default: 100.
        save_result : bool, optional
            Save result to history, default: False.
        regularization_method : str, optional
            Method for selecting the regularization parameter
            ('manual', 'cosine', 'lcurve', 'gcv', 'dp'), default: 'manual'.
        noise_var : float, optional
            Noise variance for discrepancy principle ('dp' method).
        random_state : int, optional
            Random seed for reproducibility.
        max_neutron_energy : float, optional
            Upper bound on neutron energy for the spectrum support.

        Returns
        -------
        Dict[str, Any]
            Unfolding results including spectrum, residuals, and metadata
            (``license_required: True``).
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_xpress_impl(
            detector_names=self.detector_names,
            n_energy_bins=self.n_energy_bins,
            E_MeV=self.E_MeV,
            sensitivities=self.sensitivities,
            cc_icrp116=self._get_interpolated_cc(),
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps,
            reading_uncertainties=reading_uncertainties,
            reading_covariance=reading_covariance,
            noise_model=noise_model,
            measurement_time=measurement_time,
            readings=readings,
            max_neutron_energy=max_neutron_energy,
            initial_spectrum=initial_spectrum,
            regularization=regularization,
            norm=norm,
            timeout=timeout,
            smoothness_order=smoothness_order,
            smoothness_weight=smoothness_weight,
            nonneg=nonneg,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            regularization_method=regularization_method,
            noise_var=noise_var,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_cs(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        n_atoms: int | None = None,
        sparsity: int | None = None,
        dictionary: np.ndarray | None = None,
        n_dictionary_iterations: int = 20,
        sigma_min: float = 0.01,
        sigma_decrease_factor: float = 0.5,
        mu_0: float = 1.0,
        L: int = 3,
        max_iterations: int = 1000,
        tolerance: float = 1e-6,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using Compressive Sensing (CS).

        The spectrum is represented sparsely in a learned dictionary (K-SVD),
        sparse coding is performed with OMP, and reconstruction is done with
        the SL0 algorithm. This method is well suited for the highly
        underdetermined problem where the number of energy groups greatly
        exceeds the number of detector readings.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess.
        n_atoms : int, optional
            Number of dictionary atoms.
        sparsity : int, optional
            Target sparsity for dictionary learning.
        dictionary : np.ndarray, optional
            Pre-learned dictionary (n x n_atoms).
        n_dictionary_iterations : int, optional
            Number of K-SVD iterations (default: 20).
        sigma_min : float, optional
            SL0 minimum sigma (default: 0.01).
        sigma_decrease_factor : float, optional
            SL0 sigma decrease factor (default: 0.5).
        mu_0 : float, optional
            SL0 step-size factor (default: 1.0).
        L : int, optional
            SL0 inner iterations per sigma (default: 3).
        max_iterations : int, optional
            SL0 maximum outer iterations (default: 1000).
        tolerance : float, optional
            Convergence tolerance (default: 1e-6).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_cs_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            n_atoms=n_atoms,
            sparsity=sparsity,
            dictionary=dictionary,
            n_dictionary_iterations=n_dictionary_iterations,
            sigma_min=sigma_min,
            sigma_decrease_factor=sigma_decrease_factor,
            mu_0=mu_0,
            L=L,
            max_iterations=max_iterations,
            tolerance=tolerance,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_nnksvd(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        n_atoms: int = 15,
        sparsity: int = 2,
        dictionary: np.ndarray | None = None,
        training_signals: np.ndarray | None = None,
        n_dictionary_iterations: int = 80,
        lambda_tik: float = 0.01,
        prior_wt: float = 0.5,
        sparse_coder: str = "nnls_topk",
        tolerance: float = 1e-6,
        n_nnls_iter: int | None = None,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using Non-negative K-SVD (NN-KSVD).

        Implements the BNCT epithermal neutron spectrum unfolding method
        of Xu et al. (NIMA 2026,
        https://doi.org/10.1016/j.nima.2026.172070).  A non-negative
        dictionary is learned with non-negative K-SVD (non-negative
        truncation of dictionary atoms during the rank-1 SVD update),
        the spectrum is then represented as ``phi = D @ alpha`` where
        ``alpha`` is a non-negative K-sparse coefficient vector
        recovered on the equivalent (column-normalized) detection
        dictionary ``M_norm = normalize(R @ D)``.

        Three sparse-coding strategies are supported:

        * ``"nnls_topk"`` (default, the article's proposed method):
          global NNLS coarse solution в†’ top-K atom screening в†’ local
          NNLS fine optimization.  Achieves ~0.97 correlation and
          ~12.5% relative flux error with the article's optimal
          configuration (15 atoms, K=2).
        * ``"omp"`` вЂ” classic Orthogonal Matching Pursuit (greedy).
        * ``"nn_omp"`` вЂ” OMP with non-negativity constraint on the
          support LS step (solved as NNLS).

        The reconstruction objective is a Tikhonov-regularized
        non-negative least-squares (Eq. 2.5/2.6 of the article) solved
        via augmented-matrix NNLS, with an optional training-sample
        prior constraint (``prior_wt > 0``).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess.  Used to seed training signals when
            no ``training_signals`` is supplied.
        n_atoms : int, optional
            Number of dictionary atoms (default: 15, the article's
            optimum).
        sparsity : int, optional
            Target sparsity ``K`` (default: 2, the article's optimum).
        dictionary : np.ndarray, optional
            Pre-learned non-negative dictionary (n x n_atoms).  Bypasses
            online K-SVD training.
        training_signals : np.ndarray, optional
            Training signals for online K-SVD (n x m).  If not provided,
            log-spaced Gaussian bumps on the energy grid are used.
        n_dictionary_iterations : int, optional
            K-SVD iterations (default: 80, as in the article).
        lambda_tik : float, optional
            Tikhonov smoothing regularization weight (default: 0.01).
        prior_wt : float, optional
            Training-sample-driven prior weight (default: 0.5).
        sparse_coder : str, optional
            Sparse-coding strategy: ``"nnls_topk"``, ``"omp"`` or
            ``"nn_omp"`` (default: ``"nnls_topk"``).
        tolerance : float, optional
            Convergence tolerance (default: 1e-6).
        n_nnls_iter : int, optional
            Maximum NNLS iterations.
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.
        max_neutron_energy : float, optional
            Optional upper energy cutoff (MeV).

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary with standard fields plus
            ``n_atoms``, ``sparsity``, ``sparse_coder``, ``lambda_tik``,
            ``prior_wt``.
        """
        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_nnksvd_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            n_atoms=n_atoms,
            sparsity=sparsity,
            dictionary=dictionary,
            training_signals=training_signals,
            n_dictionary_iterations=n_dictionary_iterations,
            lambda_tik=lambda_tik,
            prior_wt=prior_wt,
            sparse_coder=sparse_coder,
            tolerance=tolerance,
            n_nnls_iter=n_nnls_iter,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_reconst(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        pp: float = 1e-3,
        alpha: float = -1.0,
        beta: float = 0.0,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using Turchin's statistical regularization.

        Pure numpy port of the RECONST.FOR algorithm (STREG1).
        Solves  (B * beta + Omega * alpha) * f = A_vec * beta
        with automatic alpha/beta selection.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Ignored (for API compatibility).
        pp : float, optional
            PP parameter for the smoothing matrix (default: 1e-3).
        alpha : float, optional
            Regularization parameter. >0 fixed, <0 auto-select absolute value
            (default: -1).
        beta : float, optional
            Data fidelity weight. >0 fixed, <=0 auto-select (default: 0).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_reconst_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            pp=pp,
            alpha=alpha,
            beta=beta,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_lmfit(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        method: str = "lbfgsb",
        model_name: str = "elastic",
        regularization: float = 1e-4,
        regularization2: float = 1e-4,
        l1_weight: float = 0.5,
        regularization_method: str = "manual",
        lambda_range: tuple[float, float] = (1e-6, 1e-1),
        n_lambda: int = 30,
        verbose: bool = True,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using lmfit with L1/L2/Elastic regularization.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings (counts or dose rates)
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess.
        method : str, optional
            lmfit solver name (leastsq, lbfgsb, etc.), default: "lbfgsb".
        model_name : str, optional
            Regularization model: elastic, lasso, ridge, default: "elastic".
        regularization : float, optional
            L1 regularization strength, default: 1e-4.
        regularization2 : float, optional
            L2 regularization strength for elastic net, default: 1e-4.
        l1_weight : float, optional
            L1 weight for elastic net (0=pure L2, 1=pure L1), default: 0.5.
        regularization_method : str, optional
            How to choose the regularization parameter. Options: 'manual'
            (use the supplied ``regularization``/``regularization2``), or an
            information criterion 'aic', 'aicc' or 'bic'. For non-manual
            selection the regularization parameter is swept over
            ``lambda_range`` and the candidate minimizing the chosen
            criterion is used. Default: 'manual'.
        lambda_range : Tuple[float, float], optional
            Log-spaced range of lambda candidates for information-criterion
            selection, default: (1e-6, 1e-1).
        n_lambda : int, optional
            Number of lambda candidates for information-criterion selection,
            default: 30.
        verbose : bool, optional
            Print the regularization selection summary, default: True.
        calculate_errors : bool, optional
            Flag to calculate uncertainty via Monte-Carlo, default: False.
        noise_level : float, optional
            Noise level for Monte-Carlo uncertainty calculation, default: 0.01.
        n_montecarlo : int, optional
            Number of Monte-Carlo samples for error estimation, default: 100.
        save_result : bool, optional
            If True, save result to internal history, default: False.
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Dictionary containing unfolding results.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_lmfit_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            method=method,
            model_name=model_name,
            regularization=regularization,
            regularization2=regularization2,
            l1_weight=l1_weight,
            regularization_method=regularization_method,
            lambda_range=lambda_range,
            n_lambda=n_lambda,
            verbose=verbose,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_mlem_bs(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        n_basis: int | None = None,
        spline_order: int = 4,
        beta: float | None = None,
        beta_relative: float | None = None,
        knot_spacing: str = "auto",
        max_iterations: int = 1000,
        tolerance: float = 1e-6,
        auto_params: bool = False,
        bootstrap_ci: bool = False,
        n_bootstrap: int = 100,
        ci_alpha: float = 0.05,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold using the B-spline MLEM method with regularization.

        Implements the MLEM-BS algorithm of Mazankova et al.
        (CNDGS'2026, https://doi.org/10.47459/cndcgs.2026.61): the
        spectrum is represented as a non-negative combination of
        B-splines (B-spline sieve, Szkutik 2005) and the coefficients
        are found with the regularized MLEM iteration (Eq. 4 of the
        paper) using the second-derivative penalty
        ``P(b) = ||D^(2) b||_2^2`` (Eq. 5).  The iteration count, the
        B-spline space dimension ``N_s`` and the penalty strength can be
        selected automatically by minimizing the ``K_S`` goodness-of-fit
        statistic (Eq. 6).  Confidence intervals of the unfolded
        spectrum can be estimated with the Poisson bootstrap of Eqs. 7-9.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess; projected onto the non-negative
            B-spline sieve.  A flat spectrum is used when ``None``.
        n_basis : Optional[int], optional
            Dimension ``N_s`` of the B-spline space (default: ``None``
            selects ``max(spline_order + 1, min(n_bins // 2, 40))``).
            The paper optimizes ``N_s`` via the first local minimum of
            ``K_S``; enable ``auto_params`` to reproduce that.
        spline_order : int, optional
            B-spline order ``p`` (degree ``p - 1``); the paper uses
            ``p = 4`` (cubic).  Default: 4.
        beta : Optional[float], optional
            Absolute penalty strength of Eq. 4 (problem-scale
            dependent; the paper uses 1.0e-17 for its counting setup).
        beta_relative : Optional[float], optional
            Scale-aware penalty strength: effective ``beta =
            beta_relative * mean column sum of RB``.  Mutually exclusive
            with ``beta``; default (both ``None``) disables the penalty.
        knot_spacing : str, optional
            Interior knot placement: ``"auto"`` (default; log knots for
            grids spanning more than two decades, uniform knots
            otherwise), ``"uniform"`` or ``"log"``.
        max_iterations : int, optional
            Iteration budget (default: 1000).
        tolerance : float, optional
            Relative coefficient-change convergence tolerance
            (default: 1e-6).
        auto_params : bool, optional
            Select the iteration count, ``N_s`` and the penalty
            strength by minimizing ``K_S`` (Eq. 6), following the
            paper's parameter-optimization procedure (default: False).
        bootstrap_ci : bool, optional
            Estimate percentile confidence intervals with the Poisson
            bootstrap (Eqs. 7-9).  Default: False.
        n_bootstrap : int, optional
            Number of bootstrap replicates (default: 100).
        ci_alpha : float, optional
            Significance level; 0.05 gives a 95% interval (default).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for the bootstrap resampling.
        max_neutron_energy : Optional[float], optional
            Truncate the energy grid at this value (default: None).

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary enriched with ``ks_history``,
            ``ks_final``, ``chi2_pearson``, ``n_basis``,
            ``spline_order``, ``knot_spacing``, ``interior_knots``,
            ``beta_effective``, ``beta_relative``, ``coefficients``
            and, when requested, ``auto_selection``, ``ci_low`` and
            ``ci_high`` keys.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_mlem_bs_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            n_basis=n_basis,
            spline_order=spline_order,
            beta=beta,
            beta_relative=beta_relative,
            knot_spacing=knot_spacing,
            max_iterations=max_iterations,
            tolerance=tolerance,
            auto_params=auto_params,
            bootstrap_ci=bootstrap_ci,
            n_bootstrap=n_bootstrap,
            ci_alpha=ci_alpha,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_mlem_odl(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        tolerance: float = 1e-6,
        max_iterations: int = 1000,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold using MLEM with ODL (Operator Discretization Library).

        Requires the 'odl' package to be installed.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum approximation.
        tolerance : float, optional
            Convergence tolerance. Default is 1e-6.
        max_iterations : int, optional
            Maximum number of iterations. Default is 1000.
        calculate_errors : bool, optional
            Flag for calculating restoration errors. Default is False.
        noise_level : float, optional
            Noise level for error calculation. Default is 0.01.
        n_montecarlo : int, optional
            Number of Monte Carlo samples for error calculation. Default is 100.
        save_result : bool, optional
            If True, save result to internal history. Default is False.
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict
            Dictionary containing the spectrum restoration results.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_mlem_odl_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            tolerance=tolerance,
            max_iterations=max_iterations,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_imaxed(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        sigma_factor: float = 0.1,
        max_iterations: int = 5000,
        tolerance: float = 1e-8,
        line_search_tol: float = 1e-6,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold using the IMAXED algorithm (Wong 2024)."""

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_imaxed_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            sigma_factor=sigma_factor,
            max_iterations=max_iterations,
            tolerance=tolerance,
            line_search_tol=line_search_tol,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_amaxed(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        sigma_factor: float = 0.1,
        target_chi2: float | None = None,
        max_iterations: int = 5000,
        tolerance: float = 1e-8,
        line_search_tol: float = 1e-6,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold using the AMAXED algorithm (Wong 2024)."""

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_amaxed_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            sigma_factor=sigma_factor,
            target_chi2=target_chi2,
            max_iterations=max_iterations,
            tolerance=tolerance,
            line_search_tol=line_search_tol,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_amaxed_regularization(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        sigma_factor: float = 0.1,
        tau: float = 1.0,
        max_iterations: int = 5000,
        tolerance: float = 1e-8,
        line_search_tol: float = 1e-6,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold using the AMAXED-Regularization algorithm (Wong 2024)."""

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_amaxed_regularization_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            sigma_factor=sigma_factor,
            tau=tau,
            max_iterations=max_iterations,
            tolerance=tolerance,
            line_search_tol=line_search_tol,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_odl_pdhg(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int = 100,
        tau: float | None = None,
        sigma: float | None = None,
        use_tv: bool = True,
        tv_weight: float = 0.1,
        nonnegativity: bool = True,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
    ) -> dict[str, Any]:
        """Unfold using the Primal-Dual Hybrid Gradient (PDHG) algorithm."""

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_odl_pdhg_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            tau=tau,
            sigma=sigma,
            use_tv=use_tv,
            tv_weight=tv_weight,
            nonnegativity=nonnegativity,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_odl_douglas_rachford(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int = 100,
        use_tv: bool = True,
        tv_weight: float = 0.1,
        nonnegativity: bool = True,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
    ) -> dict[str, Any]:
        """Unfold using Douglas-Rachford splitting."""

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_odl_douglas_rachford_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            use_tv=use_tv,
            tv_weight=tv_weight,
            nonnegativity=nonnegativity,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_qubo(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        n_bits: int = 6,
        max_value: float | None = None,
        regularization: float = 0.01,
        max_iterations: int = 1000,
        annealing_time: int = 1000,
        num_reads: int = 10,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 50,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold using a QUBO formulation with quantum-inspired annealing."""

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_qubo_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            n_bits=n_bits,
            max_value=max_value,
            regularization=regularization,
            max_iterations=max_iterations,
            annealing_time=annealing_time,
            num_reads=num_reads,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_zfit(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int = 100,
        use_mcmc: bool = False,
        n_samples: int = 1000,
        regularization: float = 0.1,
        smoothness_weight: float = 0.01,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold using zfit Bayesian inference."""

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_zfit_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            use_mcmc=use_mcmc,
            n_samples=n_samples,
            regularization=regularization,
            smoothness_weight=smoothness_weight,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_mlem_stop(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int = 15000,
        cps_crossover: float = 30000.0,
        j_threshold: float | None = None,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold using MLEM-STOP with J-factor early stopping criterion.

        Uses the modified MLEM-STOP method from Montgomery et al. (2020).
        The J-factor indicator (Bouallegue et al. 2013) is computed at each
        iteration: J = sum((meas - est)^2) / sum(est). The algorithm stops
        when J falls below the threshold (mean(measurements) / cps_crossover).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess.
        max_iterations : int, optional
            Maximum iterations (default: 15000).
        cps_crossover : float, optional
            Crossover CPS value for automatic J threshold (default: 30000).
        j_threshold : float, optional
            Explicit J threshold. If None, computed from cps_crossover.
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_mlem_stop_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            cps_crossover=cps_crossover,
            j_threshold=j_threshold,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_epic(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        target_sigmas: np.ndarray | None = None,
        sigma_frac: float = 0.1,
        regularization_order: int = 1,
        non_neg: bool = True,
        noise_var: float | None = None,
        homogeneous_step: bool = True,
        regularize: dict[str, Any] | None = None,
        beta_shift_k: float = 0,
        beta_distance: float = 2,
        EPIC_bool: np.ndarray | None = None,
        V: np.ndarray | None = None,
        LSQpar: dict[str, Any] | None = None,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold a neutron spectrum using EPIC Tikhonov regularization.

        Selects the prior variances of the regularization operator such that the
        a posteriori variances of the model parameters match the target sigmas
        (Equal Posterior Information Condition), then solves the weighted least
        squares problem. Port of the EPIC_LS method of Ortega-Culaciati et al.
        (2021), https://github.com/frortega/EPIC_LS.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : np.ndarray, optional
            Initial spectrum guess (unused by this method).
        target_sigmas : np.ndarray, optional
            Target a posteriori standard deviations of the model parameters. If
            None, derived as ``sigma_frac`` times the magnitude of the naive
            least-squares solution.
        sigma_frac : float, optional
            Fraction used to derive the default target sigmas, default: 0.1.
        regularization_order : int, optional
            Regularization operator order: 0 (identity), 1 (first derivative,
            default) or 2 (second derivative).
        non_neg : bool, optional
            Constrain the spectrum to be non-negative, default: True.
        noise_var : float, optional
            Variance of the i.i.d. misfit errors used to build Cx, default:
            None (identity Cx).
        homogeneous_step : bool, optional
            Run a preliminary homogeneous Ch search, default: True.
        regularize : dict, optional
            If given (can be empty), damp the EPIC weights towards a
            minimum-norm solution.
        beta_shift_k : float, optional
            Center shift for the beta bounds, default: 0.
        beta_distance : float, optional
            Distance kept from the representability limit, default: 2.
        EPIC_bool : np.ndarray, optional
            Boolean mask of which parameters are subject to the EPIC.
        V : np.ndarray, optional
            Matrix mapping the searched betas to the regularization rows,
            beta = V @ y (shape (H.shape[0], len(y))).
        LSQpar : dict, optional
            Tuning parameters for the nonlinear least-squares solver.
        calculate_errors : bool, optional
            If True, calculate Monte-Carlo uncertainty, default: False.
        noise_level : float, optional
            Noise level for Monte-Carlo, default: 0.01.
        n_montecarlo : int, optional
            Number of Monte-Carlo samples, default: 100.
        save_result : bool, optional
            Save result to history, default: False.
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results including spectrum, residuals, and metadata.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_epic_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            target_sigmas=target_sigmas,
            sigma_frac=sigma_frac,
            regularization_order=regularization_order,
            non_neg=non_neg,
            noise_var=noise_var,
            homogeneous_step=homogeneous_step,
            regularize=regularize,
            beta_shift_k=beta_shift_k,
            beta_distance=beta_distance,
            EPIC_bool=EPIC_bool,
            V=V,
            LSQpar=LSQpar,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_combined(
        self,
        readings: dict[str, float],
        pipeline: list[dict[str, Any]],
        calculate_errors: bool = False,
        verbose: bool = True,
        max_neutron_energy: float | None = None,
    ) -> dict[str, Any] | None:
        """Combined unfolding method applying multiple methods sequentially.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings
        pipeline : List[Dict[str, Any]]
            List of methods for sequential application.
        calculate_errors : bool, optional
            Flag to calculate errors for the last method.
        verbose : bool, optional
            Flag to print debug information.

        Returns
        -------
        Dict
            Dictionary with unfolding results.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_combined_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
            pipeline=pipeline,
            calculate_errors=calculate_errors,
            verbose=verbose,
        )
        return self._expand_result(result, mask, readings)

    def unfold_cascade(
        self,
        readings: dict[str, float],
        cascade_stages: list[CascadeStage] | None = None,
        calculate_errors: bool = False,
        verbose: bool = True,
        save_result: bool = False,
        multi_resolution: bool = False,
        coarse_bins: int | None = None,
        max_neutron_energy: float | None = None,
    ) -> dict[str, Any]:
        """Cascade unfolding with sequential method refinement.

        Applies unfolding methods in sequence; each stage may use the previous
        result as an initial guess, a prior/reference spectrum, or a
        regularization target, and the cascade may stop early when a stage
        reaches its quality threshold. With ``multi_resolution=True`` the
        first stage runs on a coarse energy grid and its prolongated solution
        seeds the fine-grid stages. See
        :func:`bssunfold.core.unfold_cascade.unfold_cascade`.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_cascade_impl(
            self,
            readings,
            cascade_stages=cascade_stages,
            calculate_errors=calculate_errors,
            verbose=verbose,
            save_result=save_result,
            multi_resolution=multi_resolution,
            coarse_bins=coarse_bins,
        )
        return self._expand_result(result, mask, readings)

    def unfold_composite(
        self,
        readings: dict[str, float],
        n_methods: int = 5,
        timeout_per_method: float = 30.0,
        save_result: bool = False,
        spectrum: np.ndarray | None = None,
        energy: np.ndarray | None = None,
        method_names: list[str] | None = None,
        ensemble_weights: dict[str, float] | None = None,
        max_neutron_energy: float | None = None,
    ) -> dict[str, Any]:
        """Adaptive ensemble of unfolding methods with confidence-weighted combination.

        Classifies the unknown spectrum by hardness, runs a pool of suitable
        individual methods, and combines their results. See
        :func:`bssunfold.core.unfold_composite.unfold_composite`.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_composite_impl(
            self,
            readings,
            n_methods=n_methods,
            timeout_per_method=timeout_per_method,
            save_result=save_result,
            spectrum=spectrum,
            energy=energy,
            method_names=method_names,
            ensemble_weights=ensemble_weights,
        )
        return self._expand_result(result, mask, readings)

    def unfold_binned(
        self,
        readings: dict[str, float],
        bin_lookup: dict[str, Any] | None = None,
        lookup_path: str | None = None,
        timeout_per_method: float = 30.0,
        save_result: bool = False,
        max_neutron_energy: float | None = None,
    ) -> dict[str, Any]:
        """Bin-wise adaptive unfolding: best method per energy bin.

        For each of the 60 energy bins, selects the unfolding method that
        performed best in that bin during benchmarking, and assembles the
        final spectrum by picking the winning value at every bin.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        bin_lookup : dict, optional
            Pre-computed per-bin method ranking.  If *None*, loaded from
            *lookup_path* (or the built-in default shipped with the package).
        lookup_path : str, optional
            Path to a JSON lookup file.  Ignored when *bin_lookup* is given.
        timeout_per_method : float
            Wall-clock timeout per individual method (seconds).
        save_result : bool
            Persist result to detector history.
        max_neutron_energy : float, optional
            Upper cut-off for the energy grid.

        Returns
        -------
        dict
            Standard bssunfold result dict with extra keys ``method_map``,
            ``successful_methods``, ``individual_spectra``.

        See Also
        --------
        unfold_composite : Confidence-weighted ensemble of methods.
        """
        from .unfold_binned import unfold_binned as _unfold_binned

        mask = self._max_energy_mask(max_neutron_energy)
        result = _unfold_binned(
            self,
            readings,
            bin_lookup=bin_lookup,
            lookup_path=lookup_path,
            timeout_per_method=timeout_per_method,
            save_result=save_result,
        )
        return self._expand_result(result, mask, readings)

    def unfold_interpret(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        regularization: float = 1e-4,
        norm: int = 2,
        smoothness_order: int = 0,
        smoothness_weight: float = 1.0,
        enforce_norm: bool = False,
        norm_value: float = 1.0,
        regularization_method: str = "manual",
        noise_var: float | None = None,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        tolerance: float = 1e-8,
        interpret_options: dict[str, Any] | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold a neutron spectrum and interpret the solution with pyoptexplain.

        Solves the same unfolding QP as :meth:`unfold_qpsolvers` through
        pyoptexplain and attaches an interpretation report. The returned dict is
        the standard bssunfold result with two extra keys:

        - ``report``                 -- Markdown interpretation report.
        - ``interpretation_metrics`` -- JSON-friendly metrics dictionary.
        - ``interpretation_spectrum`` -- interpreted (zeroed) spectrum.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : np.ndarray, optional
            Initial spectrum guess (used by the 'cosine' regularization
            method).
        regularization : float, optional
            Regularization parameter (default: 1e-4).
        norm : int, optional
            Penalty norm, 1 or 2 (default: 2).
        smoothness_order : int, optional
            Smoothness derivative order, 0, 1 or 2 (default: 0).
        smoothness_weight : float, optional
            Weight of the smoothness term (default: 1.0).
        enforce_norm : bool, optional
            Add ``sum(x) == norm_value`` (default: False).
        norm_value : float, optional
            Target total fluence (default: 1.0).
        regularization_method : str, optional
            Method for selecting the regularization parameter.
        noise_var : float, optional
            Noise variance for the discrepancy principle ('dp' method).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.
        tolerance : float, optional
            Solver feasibility/optimality tolerance (default: 1e-8). Relax it
            (e.g. 1e-5) if pyoptexplain's backend reports ``iteration_limit``.
        interpret_options : dict, optional
            Extra keyword arguments forwarded to :func:`interpret_qp`.

        Returns
        -------
        Dict[str, Any]
            Standardized unfolding result plus ``report`` and
            ``interpretation_metrics`` keys.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_interpret_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            regularization=regularization,
            norm=norm,
            smoothness_order=smoothness_order,
            smoothness_weight=smoothness_weight,
            enforce_norm=enforce_norm,
            norm_value=norm_value,
            regularization_method=regularization_method,
            noise_var=noise_var,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
            tolerance=tolerance,
            interpret_options=interpret_options,
        )
        return self._expand_result(result, mask, readings)

    def unfold_interval(
        self,
        readings: dict[str, float],
        tv_bound: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        noise_level: float = 0.05,
        max_neutron_energy: float | None = None,
        save_result: bool = False,
        compatibility_report: bool = False,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using interval linear programming.

        Computes guaranteed bounds on the spectrum by solving, for each
        energy bin, two linear programs (min and max) subject to interval
        constraints on the readings and an optional Total Variation (TV)
        smoothness bound.

        Parameters
        ----------
        readings : dict[str, float]
            Detector readings.
        tv_bound : float, optional
            Total Variation bound for regularization. If None, no TV
            regularization is applied (intervals may be wide).
        reading_uncertainties : dict or np.ndarray, optional
            Absolute 1-sigma uncertainty per reading. Takes precedence over
            ``noise_level``.
        noise_level : float, optional
            Relative noise level for interval construction (default: 0.05).
        max_neutron_energy : float, optional
            Upper energy cutoff in MeV.
        save_result : bool, optional
            Save result to history (default: False).
        compatibility_report : bool, optional
            If True, add a ``compatibility`` key with pairwise corridor
            compatibility diagnostics (Jaccard indices, maximal
            compatible subsets, outlier candidates).

        Returns
        -------
        dict[str, Any]
            Standardized unfolding result with additional keys:

            - ``spectrum_lower`` -- lower bounds on the spectrum (n,)
            - ``spectrum_upper`` -- upper bounds on the spectrum (n,)
            - ``tv_bound`` -- TV bound used (or None)
        """
        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_interval_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
            reading_uncertainties=reading_uncertainties,
            noise_level=noise_level,
            tv_bound=tv_bound,
            save_result=save_result,
            compatibility_report=compatibility_report,
        )
        return self._expand_result(result, mask, readings)

    def unfold_interval_tol(
        self,
        readings: dict[str, float],
        tv_bound: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        noise_level: float = 0.05,
        max_neutron_energy: float | None = None,
        save_result: bool = False,
        max_iter: int = 1000,
        tol: float = 1e-6,
        drop_infeasible: int = 0,
        functional: str = "tol",
        variativity: bool = False,
        weights: dict[str, float] | np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using Shary's recognizing functional.

        Maximizes the recognizing functional Tol (or Uss) exactly with a
        single linear program, then computes guaranteed componentwise
        bounds of the information set with 2n LPs. A negative ``tol_max``
        certifies incompatible readings; ``generators`` then marks the
        most restrictive readings and ``drop_infeasible`` iteratively
        removes the worst offenders.

        Parameters
        ----------
        readings : dict[str, float]
            Detector readings.
        tv_bound : float, optional
            Total Variation bound for regularization.
        reading_uncertainties : dict or np.ndarray, optional
            Absolute 1-sigma uncertainty per reading.
        noise_level : float, optional
            Relative noise level for interval construction (default: 0.05).
        max_neutron_energy : float, optional
            Upper energy cutoff in MeV.
        save_result : bool, optional
            Save result to history (default: False).
        max_iter : int, optional
            Legacy parameter, unused by the LP core.
        tol : float, optional
            Legacy parameter, unused by the LP core.
        drop_infeasible : int, optional
            Number of worst-violating readings to drop while the system
            stays incompatible (default: 0).
        functional : str, optional
            "tol" (default) or "uss"; for a point matrix they coincide.
        variativity : bool, optional
            If True, also compute the X-variativity (SEV) scalar measure
            of the information-set size.
        weights : dict or np.ndarray, optional
            Positive per-reading weights for the recognizing functional
            (value of each equation, as in tolsolvty); a dict is keyed
            by detector name, unlisted readings default to 1.

        Returns
        -------
        dict[str, Any]
            Standardized unfolding result with additional keys:

            - ``spectrum_lower`` -- lower bounds on the spectrum (n,)
            - ``spectrum_upper`` -- upper bounds on the spectrum (n,)
            - ``tol_max`` -- maximum value of the recognizing functional
            - ``x_pseudo`` -- pseudo-solution point
            - ``converged`` -- whether the LP converged
            - ``n_iter`` -- number of LPs solved
            - ``generators`` -- indices of the most restrictive readings
            - ``generators_profile`` -- all generator values, ascending
            - ``dropped_readings`` -- names of dropped readings
        """
        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_interval_tol_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
            reading_uncertainties=reading_uncertainties,
            noise_level=noise_level,
            tv_bound=tv_bound,
            save_result=save_result,
            max_iter=max_iter,
            tol=tol,
            drop_infeasible=drop_infeasible,
            functional=functional,
            variativity=variativity,
            weights=weights,
        )
        return self._expand_result(result, mask, readings)

    def unfold_interval_posterior(
        self,
        readings: dict[str, float],
        tv_bound: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        noise_level: float = 0.05,
        max_neutron_energy: float | None = None,
        save_result: bool = False,
        n_samples: int = 100,
        normalize: bool = False,
        random_state: int | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum with posterior Monte-Carlo analysis.

        Computes guaranteed componentwise bounds with interval LP and
        supplements them with a Monte-Carlo sample cloud inside the
        information set; the empirical envelope (``spectrum_mc_lower`` /
        ``spectrum_mc_upper``) is a statistical inner approximation that
        typically tightens the guaranteed box.

        Parameters
        ----------
        readings : dict[str, float]
            Detector readings.
        tv_bound : float, optional
            Total Variation bound for regularization.
        reading_uncertainties : dict or np.ndarray, optional
            Absolute 1-sigma uncertainty per reading.
        noise_level : float, optional
            Relative noise level for interval construction (default: 0.05).
        max_neutron_energy : float, optional
            Upper energy cutoff in MeV.
        save_result : bool, optional
            Save result to history (default: False).
        n_samples : int, optional
            Number of Monte Carlo samples for posterior refinement.
        normalize : bool, optional
            If True, normalize the spectrum to match the total fluence.
        random_state : int, optional
            Seed for the random Monte-Carlo objectives (reproducibility).

        Returns
        -------
        dict[str, Any]
            Standardized unfolding result with additional keys:

            - ``spectrum_lower`` -- guaranteed lower bounds (n,)
            - ``spectrum_upper`` -- guaranteed upper bounds (n,)
            - ``spectrum_mc_lower`` -- Monte-Carlo inner envelope (n,)
            - ``spectrum_mc_upper`` -- Monte-Carlo inner envelope (n,)
            - ``n_samples`` -- number of samples used
            - ``sensitivity`` -- sensitivity vector
            - ``residuals`` -- residual vector
            - ``normalize`` -- whether normalization was applied
        """
        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_interval_posterior_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
            reading_uncertainties=reading_uncertainties,
            noise_level=noise_level,
            tv_bound=tv_bound,
            save_result=save_result,
            n_samples=n_samples,
            normalize=normalize,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_interval_intvalpy(
        self,
        readings: dict[str, float],
        tv_bound: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        noise_level: float = 0.05,
        max_neutron_energy: float | None = None,
        save_result: bool = False,
        method: str = "rohn",
        normalize: bool = False,
        regularization: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using interval analysis with intvalpy.

        This method uses the intvalpy package for interval analysis.
        It finds a pseudo-solution using Tol.maximize, then computes
        bounds using LP for each variable. If the tolerance set is empty,
        uses the pseudo-solution as the best approximation.

        Parameters
        ----------
        readings : dict[str, float]
            Detector readings.
        tv_bound : float, optional
            Total Variation bound for regularization.
        reading_uncertainties : dict or np.ndarray, optional
            Absolute 1-sigma uncertainty per reading.
        noise_level : float, optional
            Relative noise level for interval construction (default: 0.05).
        max_neutron_energy : float, optional
            Upper energy cutoff in MeV.
        save_result : bool, optional
            Save result to history (default: False).
        method : str, optional
            Method for finding bounds: "rohn" (default) or "shary".
        normalize : bool, optional
            If True, normalize the spectrum to match the total fluence.
        regularization : float, optional
            Regularization parameter for Tikhonov regularization.

        Returns
        -------
        dict[str, Any]
            Standardized unfolding result with additional keys:

            - ``spectrum_lower`` -- lower bounds on the spectrum (n,)
            - ``spectrum_upper`` -- upper bounds on the spectrum (n,)
            - ``tol_max`` -- maximum of the recognizing functional
            - ``x_pseudo`` -- pseudo-solution point
            - ``n_iter`` -- number of iterations
            - ``n_calls`` -- number of function calls
            - ``exit_code`` -- exit code of the algorithm
            - ``method`` -- method used
            - ``normalize`` -- whether normalization was applied
            - ``regularization`` -- regularization parameter used
        """
        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_interval_intvalpy_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
            reading_uncertainties=reading_uncertainties,
            noise_level=noise_level,
            tv_bound=tv_bound,
            save_result=save_result,
            method=method,
            normalize=normalize,
            regularization=regularization,
        )
        return self._expand_result(result, mask, readings)

    def unfold_interval_center(
        self,
        readings: dict[str, float],
        tv_bound: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        noise_level: float = 0.05,
        max_neutron_energy: float | None = None,
        save_result: bool = False,
        weights: dict[str, float] | np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum with the center-of-uncertainty method.

        Implements the Askerkin-Sukhanov approach: guaranteed componentwise
        bounds plus, when the readings are incompatible (empty information
        set), a minimal data-widening linear program that quantifies the
        incompatibility per reading (``epsilon``) and repairs the intervals
        before recomputing the bounds.

        Parameters
        ----------
        readings : dict[str, float]
            Detector readings.
        tv_bound : float, optional
            Total Variation bound for regularization.
        reading_uncertainties : dict or np.ndarray, optional
            Absolute 1-sigma uncertainty per reading.
        noise_level : float, optional
            Relative noise level for interval construction (default: 0.05).
        max_neutron_energy : float, optional
            Upper energy cutoff in MeV.
        save_result : bool, optional
            Save result to history (default: False).
        weights : dict or np.ndarray, optional
            Positive widening weights gamma per reading; default all ones.

        Returns
        -------
        dict[str, Any]
            Standardized unfolding result with additional keys:

            - ``spectrum_lower`` -- lower bounds on the spectrum (n,)
            - ``spectrum_upper`` -- upper bounds on the spectrum (n,)
            - ``tol_max`` -- compatibility reserve of the pseudo-solution
            - ``x_pseudo`` -- center-of-uncertainty pseudo-solution
            - ``epsilon`` -- minimal widening per reading
            - ``incompatibility`` -- total widening (0 for compatible data)
            - ``compatible`` -- whether the information set is non-empty
            - ``b_lo_effective`` / ``b_hi_effective`` -- repaired intervals
        """
        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_interval_center_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
            reading_uncertainties=reading_uncertainties,
            noise_level=noise_level,
            tv_bound=tv_bound,
            save_result=save_result,
            weights=weights,
        )
        return self._expand_result(result, mask, readings)

    def unfold_interval_pia(
        self,
        readings: dict[str, float],
        tv_bound: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        noise_level: float = 0.05,
        max_neutron_energy: float | None = None,
        save_result: bool = False,
        norm: str = "inf",
        weights: dict[str, float] | np.ndarray | None = None,
        compute_bounds: bool = False,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum by simple interval approximation (PIA).

        Fits a spectrum minimizing the distance of the folded readings to
        the interval corridors (Rutkowski's PIA): Chebyshev-type (``norm``
        "inf") or weighted L1. A robust point estimate for possibly
        incompatible readings; for compatible data the residual distances
        vanish.

        Parameters
        ----------
        readings : dict[str, float]
            Detector readings.
        tv_bound : float, optional
            Total Variation bound for regularization.
        reading_uncertainties : dict or np.ndarray, optional
            Absolute 1-sigma uncertainty per reading.
        noise_level : float, optional
            Relative noise level for interval construction (default: 0.05).
        max_neutron_energy : float, optional
            Upper energy cutoff in MeV.
        save_result : bool, optional
            Save result to history (default: False).
        norm : str, optional
            ``"inf"`` (default) for Chebyshev-type or ``"one"`` for
            weighted L1 distance to the interval corridors.
        weights : dict or np.ndarray, optional
            Positive weights per reading for the L1 norm.
        compute_bounds : bool, optional
            If True, also compute guaranteed componentwise bounds with
            interval LP (default False, the PIA estimate is a point).

        Returns
        -------
        dict[str, Any]
            Standardized unfolding result with additional keys:

            - ``spectrum_lower`` / ``spectrum_upper`` -- bounds (PIA
              estimate mirrored unless ``compute_bounds`` is True)
            - ``norm`` -- norm used
            - ``distances`` -- per-reading distance to its interval
            - ``max_distance`` / ``total_distance`` / ``mean_distance``
        """
        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_interval_pia_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
            reading_uncertainties=reading_uncertainties,
            noise_level=noise_level,
            tv_bound=tv_bound,
            save_result=save_result,
            norm=norm,
            weights=weights,
            compute_bounds=compute_bounds,
        )
        return self._expand_result(result, mask, readings)

    def unfold_interval_matrix(
        self,
        readings: dict[str, float],
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        noise_level: float = 0.05,
        max_neutron_energy: float | None = None,
        save_result: bool = False,
        sensitivity_uncertainties: (
            dict[str, float] | np.ndarray | float | None
        ) = None,
        A_lo: np.ndarray | None = None,
        A_hi: np.ndarray | None = None,
        tv_bound: float | None = None,
        functional: str = "tol",
        inner_box: bool = False,
        variativity: bool = True,
    ) -> dict[str, Any]:
        """Unfold with an interval response matrix (uncertain sensitivities).

        Encloses the tolerable (``functional="tol"``, Rohn's LP reduction of
        the ∀-solution set) or united (``"uss"``, Belek's polyhedron)
        solution set of the interval system ``**A x = **b`` componentwise
        via 2n LPs. Optionally adds Khlebnikov's inner box (for small bin
        counts) and the X-variativity (SEV) scalar uncertainty measure.

        Parameters
        ----------
        readings : dict[str, float]
            Detector readings.
        reading_uncertainties : dict or np.ndarray, optional
            Absolute 1-sigma uncertainty per reading.
        noise_level : float, optional
            Relative noise level for reading interval construction.
        max_neutron_energy : float, optional
            Upper energy cutoff in MeV.
        save_result : bool, optional
            Save result to history (default: False).
        sensitivity_uncertainties : dict, np.ndarray or float, optional
            Relative 1-sigma uncertainty per detector (0.1 = 10%) used to
            build ``A_lo = A(1-u)``, ``A_hi = A(1+u)``.
        A_lo : np.ndarray, optional
            Explicit lower bound of the interval response matrix.
        A_hi : np.ndarray, optional
            Explicit upper bound of the interval response matrix.
        tv_bound : float, optional
            Total Variation bound for the enclosure LPs.
        functional : str, optional
            "tol" (default) or "uss".
        inner_box : bool, optional
            Compute the Khlebnikov inner box (tol only, n <= 10 bins).
        variativity : bool, optional
            Compute the SEV variativity (default True).

        Returns
        -------
        dict[str, Any]
            Standardized unfolding result with additional keys:

            - ``spectrum_lower`` / ``spectrum_upper`` -- enclosure bounds
            - ``tol_max`` -- max recognizing functional (LP certificate)
            - ``x_pseudo`` -- pseudo-solution
            - ``functional`` -- which set was enclosed
            - ``sev`` -- X-variativity (or None)
            - ``inner_lower`` / ``inner_upper`` -- Khlebnikov inner box
              (None unless requested and small)
        """
        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_interval_matrix_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
            reading_uncertainties=reading_uncertainties,
            noise_level=noise_level,
            save_result=save_result,
            sensitivity_uncertainties=sensitivity_uncertainties,
            A_lo=A_lo,
            A_hi=A_hi,
            tv_bound=tv_bound,
            functional=functional,
            inner_box=inner_box,
            variativity=variativity,
        )
        return self._expand_result(result, mask, readings)

    def unfold_interval_regularization(
        self,
        readings: dict[str, float],
        tv_bound: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        noise_level: float = 0.05,
        max_neutron_energy: float | None = None,
        save_result: bool = False,
        tau: float = 0.05,
        inflation: str = "shift",
        functional: str = "tol",
        inner_box: bool = False,
        tau_grid: list[float] | None = None,
        smoothing: str = "none",
        face_slack: float = 0.0,
    ) -> dict[str, Any]:
        """Unfold via Shary's interval regularization of the point matrix.

        Embeds the ill-conditioned response matrix into an interval
        family by inflating it — ``inflation="shift"`` adds ``tau I`` on
        the diagonal (the Lavrentiev shift in all directions at once),
        ``inflation="relative"`` widens each element by ``tau * |a_ij|``
        — and takes the exact LP maximizer of the recognizing functional
        Tol (or Uss) as the regularized spectrum. ``spectrum_lower`` /
        ``spectrum_upper`` enclose the tolerable solution set of the
        inflated system. ``tau`` is the regularization parameter:
        ``tau -> 0`` recovers the Chebyshev solution; ``tau_grid``
        reports a per-level sweep for choosing it.

        Parameters
        ----------
        readings : dict[str, float]
            Detector readings.
        tv_bound : float, optional
            Total Variation bound for the enclosure LPs.
        reading_uncertainties : dict or np.ndarray, optional
            Absolute 1-sigma uncertainty per reading.
        noise_level : float, optional
            Relative noise level for reading interval construction.
        max_neutron_energy : float, optional
            Upper energy cutoff in MeV.
        save_result : bool, optional
            Save result to history (default: False).
        tau : float, optional
            Inflation level / regularization parameter (default: 0.05).
        inflation : str, optional
            "shift" (default) or "relative".
        functional : str, optional
            "tol" (default) or "uss".
        inner_box : bool, optional
            Compute the Khlebnikov inner box (tol only, n <= 10 bins).
        tau_grid : list[float], optional
            Inflation levels to sweep (one LP per level).
        smoothing : str, optional
            "none" (default) keeps the spiky LP vertex; "curvature" or
            "variation" return a smooth representative of the max-Tol
            face as ``spectrum``.
        face_slack : float, optional
            Relative slack in [0, 1) of the face constraint when
            smoothing (default 0).

        Returns
        -------
        dict[str, Any]
            Standardized unfolding result whose ``spectrum`` is the
            regularized pseudo-solution, with additional keys:

            - ``spectrum_lower`` / ``spectrum_upper`` -- enclosure bounds
            - ``tol_max`` -- max recognizing functional (inflation level
              dependent; shrinks with tau for "tol")
            - ``x_pseudo`` -- regularized estimate
            - ``tau`` / ``inflation`` -- regularization settings
            - ``tau_sweep`` -- list of per-level dicts when requested
            - ``x_smoothed`` -- smooth face point when smoothing was
              requested and succeeded (then also the ``spectrum``)
        """
        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_interval_regularization_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
            reading_uncertainties=reading_uncertainties,
            noise_level=noise_level,
            save_result=save_result,
            tau=tau,
            inflation=inflation,
            tv_bound=tv_bound,
            functional=functional,
            inner_box=inner_box,
            tau_grid=tau_grid,
            smoothing=smoothing,
            face_slack=face_slack,
        )
        return self._expand_result(result, mask, readings)

    def interpret_result(
        self,
        readings: dict[str, float],
        alpha: float = 1e-4,
        norm: int = 2,
        smoothness_order: int = 0,
        smoothness_weight: float = 1.0,
        enforce_norm: bool = False,
        norm_value: float = 1.0,
        max_neutron_energy: float | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Interpret a set of detector readings without unfolding.

        Builds the response matrix from ``readings`` and runs
        :func:`interpret_qp` directly, returning the report, metrics, tables and
        interpreted spectrum.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        alpha : float, optional
            Regularization parameter (default: 1e-4).
        norm : int, optional
            Penalty norm, 1 or 2 (default: 2).
        smoothness_order : int, optional
            Smoothness derivative order, 0, 1 or 2 (default: 0).
        smoothness_weight : float, optional
            Weight of the smoothness term (default: 1.0).
        enforce_norm : bool, optional
            Add ``sum(x) == norm_value`` (default: False).
        norm_value : float, optional
            Target total fluence (default: 1.0).
        max_neutron_energy : float, optional
            Maximum neutron energy (MeV). Bins with ``E_MeV >
            max_neutron_energy`` are excluded from the interpretation.
        **kwargs
            Extra keyword arguments forwarded to :func:`interpret_qp`.

        Returns
        -------
        Dict[str, Any]
            Dictionary with ``report``, ``metrics``, ``tables`` and
            ``spectrum`` keys.
        """
        mask = self._max_energy_mask(max_neutron_energy)
        A, b, selected = _build_system(
            readings, self.detector_names, self.sensitivities
        )
        if not mask.all():
            A = A[:, mask]
        result = interpret_qp_impl(
            A,
            b,
            alpha,
            norm=norm,
            smoothness_order=smoothness_order,
            smoothness_weight=smoothness_weight,
            enforce_norm=enforce_norm,
            norm_value=norm_value,
            E_MeV=self.E_MeV[mask],
            detector_names=selected,
            **kwargs,
        )
        spectrum = np.asarray(result.spectrum, dtype=float)
        full_spectrum = np.zeros(self.n_energy_bins, dtype=float)
        full_spectrum[mask] = spectrum
        return {
            "report": result.report,
            "metrics": result.metrics,
            "tables": result.tables,
            "spectrum": full_spectrum,
        }

    # Utility methods
    def discretize_spectra(self, spectra: pd.DataFrame | dict) -> pd.DataFrame:
        """Interpolate spectra onto target energy grid."""
        return discretize_spectra(spectra, self.E_MeV)

    def get_effective_readings_for_spectra(
        self, spectra: pd.DataFrame | dict
    ) -> dict[str, float]:
        """Calculate effective readings for a given spectrum."""
        if isinstance(spectra, dict):
            spectra_df = pd.DataFrame(spectra)
        elif isinstance(spectra, pd.DataFrame):
            spectra_df = spectra.copy()
        else:
            raise TypeError(
                f"Input spectra must be DataFrame or dict. Got type: {type(spectra)}"
            )

        if "E_MeV" in spectra_df.columns:
            input_energies = spectra_df["E_MeV"].values
        else:
            input_energies = spectra_df.iloc[:, 0].values

        need_interpolation = not np.array_equal(
            np.round(input_energies, 12), np.round(self.E_MeV, 12)
        )

        if need_interpolation:
            interp_spectra_df = self.discretize_spectra(spectra)
            if "Phi" in interp_spectra_df.columns:
                spectrum_values = interp_spectra_df["Phi"].values
            else:
                spectrum_values = interp_spectra_df.iloc[:, 1].values
        else:
            if "Phi" in spectra_df.columns:
                spectrum_values = spectra_df["Phi"].values
            else:
                spectrum_values = spectra_df.iloc[:, 1].values

        if len(spectrum_values) != len(self.E_MeV):
            raise ValueError(
                f"Spectrum length ({len(spectrum_values)}) must match "
                f"energy grid length ({len(self.E_MeV)})"
            )

        effective_readings = {}
        for i, detector_name in enumerate(self.detector_names):
            response_func = self.Amat[:, i]
            reading = np.sum(spectrum_values * response_func)
            reading = max(0.0, reading)
            effective_readings[detector_name] = float(reading)

        return effective_readings

    @staticmethod
    def _import_optional(module_name: str, purpose: str) -> Any:
        """Import optional dependency with informative error message."""
        try:
            return __import__(module_name)
        except ImportError as e:
            raise ImportError(
                f"{module_name} is required for {purpose}. "
                f"Install with: pip install {module_name}"
            ) from e

    def _save_figure(
        self,
        fig: "Any",
        save_to: str | None = None,
        dpi: int = 300,
        bbox_inches: str = "tight",
        **savefig_kwargs,
    ) -> None:
        """Save figure to file with support for multiple formats."""
        if save_to is None:
            return
        allowed_extensions = (".png", ".jpg", ".jpeg", ".eps", ".pdf")
        if not any(save_to.lower().endswith(ext) for ext in allowed_extensions):
            raise ValueError(
                f"Unsupported file extension. Allowed: {allowed_extensions}"
            )
        fig.savefig(
            save_to,
            dpi=dpi,
            bbox_inches=bbox_inches,
            **savefig_kwargs,
        )
        logger.info(f"Figure saved to: {save_to}")

    def unfold_doroshenko(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int = 1000,
        tolerance: float = 1e-6,
        regularization: float = 0.0,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using the Doroshenko coordinate update method.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings (counts or dose rates)
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess. If None, uniform spectrum is used
        max_iterations : int, optional
            Maximum number of iterations, default: 1000
        tolerance : float, optional
            Convergence tolerance for solution change, default: 1e-6
        regularization : float, optional
            Regularization strength to prevent division by zero, default: 0.0
        calculate_errors : bool, optional
            Flag to calculate uncertainty via Monte-Carlo, default: False
        noise_level : float, optional
            Noise level for Monte-Carlo uncertainty calculation, default: 0.01
        n_montecarlo : int, optional
            Number of Monte-Carlo samples for error estimation, default: 100
        save_result : bool, optional
            If True, save result to internal history, default: False
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Dictionary containing unfolding results.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_doroshenko_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            tolerance=tolerance,
            regularization=regularization,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_directed_divergence(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int = 200,
        tol_chi2: float = 1.0,
        tol_rel: float = 1e-6,
        relative_uncertainty: float = 0.05,
        smoothness_order: int = 0,
        smoothness_weight: float = 0.0,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold sphere readings with the directed-divergence iteration."""
        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_directed_divergence_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            tol_chi2=tol_chi2,
            tol_rel=tol_rel,
            relative_uncertainty=relative_uncertainty,
            smoothness_order=smoothness_order,
            smoothness_weight=smoothness_weight,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_express(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        n_groups: int = 6,
        interval_boundaries: np.ndarray | None = None,
        max_iterations: int = 3,
        tol_iteration: float = 0.05,
        relative_uncertainty: float = 0.05,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold sphere readings with the piecewise-exponential Express model."""
        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_express_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            n_groups=n_groups,
            interval_boundaries=interval_boundaries,
            max_iterations=max_iterations,
            tol_iteration=tol_iteration,
            relative_uncertainty=relative_uncertainty,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_kaczmarz(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int = 1000,
        omega: float = 1.0,
        tolerance: float = 1e-6,
        criterion: str = "tolerance",
        tau: float = 1.1,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using the Kaczmarz algorithm (ART).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings (counts or dose rates)
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess. If None, zero spectrum is used
        max_iterations : int, optional
            Maximum number of iterations, default: 1000
        omega : float, optional
            Relaxation parameter (0 < omega <= 2), default: 1.0
        tolerance : float, optional
            Convergence tolerance for solution change, default: 1e-6
        criterion : str, optional
            Stopping criterion: ``"tolerance"`` (default) or
            ``"discrepancy"`` (stops when the residual reaches the noise
            level ``tau * noise_level * ||b||``; checked per sweep)
        tau : float, optional
            Discrepancy safety factor (> 1 recommended, default: 1.1)
        calculate_errors : bool, optional
            Flag to calculate uncertainty via Monte-Carlo, default: False
        noise_level : float, optional
            Relative noise level of the readings; used for both the
            Monte-Carlo uncertainty and the discrepancy criterion,
            default: 0.01
        n_montecarlo : int, optional
            Number of Monte-Carlo samples for error estimation, default: 100
        save_result : bool, optional
            If True, save result to internal history, default: False
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Dictionary containing unfolding results.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_kaczmarz_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            omega=omega,
            tolerance=tolerance,
            criterion=criterion,
            tau=tau,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_randomized_kaczmarz(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int = 1000,
        omega: float = 1.0,
        tolerance: float = 1e-6,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using the Randomized Kaczmarz algorithm.

        Row selection is probabilistic with probability proportional to the
        squared row norm, achieving faster convergence than the cyclic variant
        for ill-conditioned systems (Strohmer & Vershynin, 2009).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess.
        max_iterations : int, optional
            Maximum number of iterations (default: 1000).
        omega : float, optional
            Relaxation parameter (default: 1.0).
        tolerance : float, optional
            Convergence tolerance (default: 1e-6).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.
        max_neutron_energy : float, optional
            Maximum neutron energy cutoff.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_randomized_kaczmarz_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            omega=omega,
            tolerance=tolerance,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_gravel(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        tolerance: float = 1e-8,
        max_iterations: int = 1000,
        regularization: float = 0.0,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using the GRAVEL algorithm.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess. If None, default initial spectrum is used.
        tolerance : float, optional
            Convergence tolerance (default: 1e-8).
        max_iterations : int, optional
            Maximum iterations (default: 1000).
        regularization : float, optional
            Regularization parameter (default: 0.0).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_gravel_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            tolerance=tolerance,
            max_iterations=max_iterations,
            regularization=regularization,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_maxed(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        sigma_factor: float = 0.01,
        max_iterations: int = 5000,
        tolerance: float = 1e-6,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using the MAXED algorithm.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Reference spectrum. If None, a flat reference is used.
        sigma_factor : float, optional
            Relative measurement uncertainty (default: 0.01).
        max_iterations : int, optional
            Maximum L-BFGS-B iterations (default: 5000).
        tolerance : float, optional
            Convergence tolerance (default: 1e-6).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_maxed_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            sigma_factor=sigma_factor,
            max_iterations=max_iterations,
            tolerance=tolerance,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_tikhonov_legendre(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        delta: float = 0.05,
        n_polynomials: int = 15,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using Tikhonov regularization with Legendre basis.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Not used (provided for API consistency).
        delta : float, optional
            Regularization parameter (default: 0.05).
        n_polynomials : int, optional
            Number of Legendre polynomials (default: 15).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_tikhonov_legendre_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            delta=delta,
            n_polynomials=n_polynomials,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_lavrentiev(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        alpha: float = 0.05,
        form: str = "gram",
        q: float = 0.5,
        n_iterations: int = 5,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using Lavrentiev (identity) regularization.

        Solves the regularized system
        ``(A^T A + alpha * I) z = A^T b`` (the default ``"normal"`` form,
        equivalent to zeroth-order Tikhonov with ``L = I``) or, when
        ``form="direct"`` and ``A`` is square, the classical Lavrentiev
        scheme ``(A + alpha * I) z = b``.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Not used (provided for API consistency).
        alpha : float, optional
            Regularization parameter (default: 0.05).
        form : {"gram", "direct", "padded", "iterated"}, optional
            Which Lavrentiev system to solve (default: ``"gram"``).
            See :func:`solve_lavrentiev` for details.
        q : float, optional
            Geometric decay rate of α in the iterated form
            (default: ``0.5``). Only used when ``form="iterated"``.
        n_iterations : int, optional
            Number of defect-correction iterations in the iterated
            form (default: ``5``). Only used when
            ``form="iterated"``.
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.
        max_neutron_energy : float, optional
            Truncate the energy grid above this value (MeV).

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary, with extra keys ``alpha``,
            ``form``, ``q`` and ``n_iterations``.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_lavrentiev_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
            reading_uncertainties=reading_uncertainties,
            reading_covariance=reading_covariance,
            noise_model=noise_model,
            measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            alpha=alpha,
            form=form,
            q=q,
            n_iterations=n_iterations,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_fisher_information(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        alpha: float = 0.01,
        derivative_order: int = 1,
        w_max: float | None = None,
        max_iterations: int = 50,
        tolerance: float = 1e-6,
        damping: float = 1.0,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using minimum Fisher information (MFI).

        Implements the MFI method of Miksuta-Michalik et al. (2026),
        eqs. (3)-(6): Tikhonov-form regularization with the Fisher
        information operator ``L = B^T W B``, ``W = diag(1/f_i)``
        (capped at ``w_max``), solved by iterating the weights from a
        positive initial guess (default: flat spectrum).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Positive initial guess (default: flat unit spectrum).
        alpha : float, optional
            Regularization strength lambda^2 (default: 0.01).
        derivative_order : {1, 2}, optional
            Order of the difference operator B (default: 1).
        w_max : float, optional
            Upper bound of the Fisher weights (default: None —
            adaptive cap at 1e-4 of the current peak flux).
        max_iterations : int, optional
            Maximum weight-update iterations (default: 50).
        tolerance : float, optional
            Relative-change convergence threshold (default: 1e-6).
        damping : float, optional
            Relaxation factor in (0, 1] (default: 1.0).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.
        max_neutron_energy : float, optional
            Truncate the energy grid above this value (MeV).

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary, with extra keys ``alpha``,
            ``derivative_order``, ``w_max``, ``tolerance``,
            ``damping``, ``iterations`` and ``converged``.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_fisher_information_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
            reading_uncertainties=reading_uncertainties,
            reading_covariance=reading_covariance,
            noise_model=noise_model,
            measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            alpha=alpha,
            derivative_order=derivative_order,
            w_max=w_max,
            max_iterations=max_iterations,
            tolerance=tolerance,
            damping=damping,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_bayes(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int = 4000,
        tolerance: float = 1e-3,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using Bayesian iterative unfolding (D'Agostini).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Prior spectrum. If None, uniform prior is used.
        max_iterations : int, optional
            Maximum iterations (default: 4000).
        tolerance : float, optional
            Convergence tolerance (default: 1e-3).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_bayes_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            tolerance=tolerance,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_bayes_spline_regularization(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int = 4000,
        tolerance: float = 1e-3,
        spline_degree: int = 3,
        spline_smooth: float = 1e-2,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using Bayesian iterative unfolding with
        spline regularization.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Prior spectrum. If None, uniform prior is used.
        max_iterations : int, optional
            Maximum iterations (default: 4000).
        tolerance : float, optional
            Convergence tolerance (default: 1e-3).
        spline_degree : int, optional
            Spline degree (default: 3).
        spline_smooth : float, optional
            Spline smoothing parameter (default: 1e-2).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_bayes_spline_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
            reading_uncertainties=reading_uncertainties,
            reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            tolerance=tolerance,
            spline_degree=spline_degree,
            spline_smooth=spline_smooth,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_statreg(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        unfoldermethod: str = "EmpiricalBayes",
        regularization: float | None = None,
        basis_name: str = "CubicSplines",
        boundary: str | None = None,
        derivative_degree: int = 2,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using Turchin's method of statistical regularization.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess.
        unfoldermethod : str, optional
            Regularization method: 'EmpiricalBayes' or 'User'
            (default: 'EmpiricalBayes').
        regularization : float, optional
            Regularization parameter for 'User' method.
        basis_name : str, optional
            Basis type (default: 'CubicSplines').
        boundary : str, optional
            Boundary condition, None or 'dirichlet'.
        derivative_degree : int, optional
            Derivative degree (1, 2, 3), default: 2.
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_statreg_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            unfoldermethod=unfoldermethod,
            regularization=regularization,
            basis_name=basis_name,
            boundary=boundary,
            derivative_degree=derivative_degree,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_scipy_direct_method(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        tolerance: float = 1e-8,
        max_iterations: int = 4000,
        method: str = "cg",
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using scipy linear solvers.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess.
        tolerance : float, optional
            Solver tolerance (default: 1e-8).
        max_iterations : int, optional
            Maximum solver iterations (default: 4000).
        method : str, optional
            Solver method: 'cg', 'cgs', 'bicgstab', 'gmres', etc. (default: 'cg').
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_scipy_direct_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
            reading_uncertainties=reading_uncertainties,
            reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            tolerance=tolerance,
            max_iterations=max_iterations,
            method=method,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_tsvd(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        method: str = "discrepancy",
        k: int | None = None,
        threshold: float | None = None,
        noise_level: float | None = None,
        svd_solver: str = "full",
        calculate_errors: bool = False,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using Truncated SVD (TSVD).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess.
        method : str, optional
            K-selection method: 'discrepancy', 'l_curve', 'gcv', 'energy',
            'threshold_ratio', 'median_threshold', 'donoho' (default: 'discrepancy').
        k : int, optional
            Fixed number of singular values to keep.
        threshold : float, optional
            Threshold ratio for singular value truncation.
        noise_level : float, optional
            Noise level for discrepancy principle.
        svd_solver : str, optional
            SVD backend: ``'full'`` (dense LAPACK, default), ``'arpack'``
            (implicit restarted Lanczos, the ``rARPACK`` analogue) or
            ``'propack'`` (Lanczos bidiagonalization, the R ``svd``
            PROPACK analogue).  The iterative backends are used when a
            fixed ``k`` is provided; automatic k-selection always uses
            the dense solver.
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_tsvd_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            method=method,
            k=k,
            threshold=threshold,
            noise_level=noise_level,
            svd_solver=svd_solver,
            calculate_errors=calculate_errors,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_lanczos(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        regularization_method: str = "gcv",
        max_iterations: int | None = None,
        regularization: float = 1e-8,
        noise_level: float | None = None,
        calculate_errors: bool = False,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using the Lanczos-hybrid (Krylov) method.

        Performs Golub-Kahan (Lanczos-type) bidiagonalization of the
        response matrix, building a sequence of Krylov subspaces. At each
        iteration a new approximation is obtained by solving the projected
        Tikhonov problem, with the regularization parameter selected
        automatically on the projected problem by Generalized Cross
        Validation (GCV). No a-priori spectrum is required.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess (accepted for API compatibility).
        regularization_method : str, optional
            Method for selecting the regularization parameter. Only
            ``'gcv'`` is supported (default: 'gcv').
        max_iterations : int, optional
            Maximum Krylov dimension. Defaults to
            ``min(n_detectors, n_energy_bins)``.
        regularization : float, optional
            Fallback regularization parameter (default: 1e-8).
        noise_level : float, optional
            Relative noise level used for discrepancy-principle early
            stopping.
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_lanczos_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            regularization_method=regularization_method,
            max_iterations=max_iterations,
            regularization=regularization,
            noise_level=noise_level,
            calculate_errors=calculate_errors,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_cgls(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int = 100,
        tolerance: float = 1e-12,
        regularization: float = 0.0,
        smoothness_order: int = 0,
        grid_aware: bool = False,
        noise_level: float | None = None,
        calculate_errors: bool = False,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using the CGLS iterative method.

        CGLS (Conjugate Gradient for Least Squares) solves the least
        squares problem ``min ||A x - b||^2`` with a truncated-CG
        iteration, optionally regularized by a ``||L x||^2`` Tikhonov term
        and/or stopped early by the discrepancy principle.  Nonnegativity
        is enforced by clamping at each iteration.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess.  If None, a zero vector is used
            (the CGLS iteration does not depend on the initial guess).
        max_iterations : int, optional
            Maximum number of CG iterations (default: 100).
        tolerance : float, optional
            Relative tolerance on the normal-equation residual
            (default: 1e-12).
        regularization : float, optional
            Tikhonov regularization parameter for the ``||L x||^2`` term
            (default: 0.0 = no extra regularization).
        smoothness_order : int, optional
            Order of the derivative matrix used as the regularization
            operator ``L`` (0 = identity, 1 = first derivative,
            2 = second derivative).  Ignored when ``regularization`` is 0.
        grid_aware : bool, optional
            When True and ``smoothness_order`` in (1, 2), the smoothness
            operator measures derivatives with respect to ``ln E`` on the
            detector's energy grid instead of the bin index, making the
            penalty comparable across grids (default: False).
        noise_level : float, optional
            Relative noise level used for discrepancy-principle stopping.
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_cgls_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            tolerance=tolerance,
            regularization=regularization,
            smoothness_order=smoothness_order,
            grid_aware=grid_aware,
            noise_level=noise_level,
            calculate_errors=calculate_errors,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_gks(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int | None = None,
        smoothness_order: int = 2,
        regularization_method: str = "gcv",
        regularization: float = 1e-8,
        noise_level: float | None = None,
        grid_aware: bool = False,
        calculate_errors: bool = False,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using the GKS Krylov-hybrid method.

        GKS (Golub-Kahan hybrid) performs Lanczos-type bidiagonalization
        of the response matrix, building a Krylov subspace of modest
        dimension.  At each iteration the regularized problem is projected
        onto the subspace and solved, with the regularization parameter
        chosen automatically on the projected problem by GCV, the
        discrepancy principle, or the L-curve.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess (accepted for API compatibility).
        max_iterations : int, optional
            Maximum Krylov dimension.  Defaults to
            ``min(n_detectors, n_energy_bins)``.
        smoothness_order : int, optional
            Order of the derivative matrix used for regularization
            (default: 2).
        regularization_method : str, optional
            Method for selecting the regularization parameter:
            ``'gcv'``, ``'dp'``, ``'lcurve'`` or ``'manual'``
            (default: 'gcv').
        regularization : float, optional
            Fallback/manual regularization parameter (default: 1e-8).
        noise_level : float, optional
            Relative noise level used by the discrepancy principle when
            ``regularization_method='dp'``.
        grid_aware : bool, optional
            When True and ``smoothness_order`` in (1, 2), the smoothness
            operator measures derivatives with respect to ``ln E`` on the
            detector's energy grid instead of the bin index, making the
            penalty comparable across grids (default: False).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_gks_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            smoothness_order=smoothness_order,
            regularization_method=regularization_method,
            regularization=regularization,
            noise_level=noise_level,
            grid_aware=grid_aware,
            calculate_errors=calculate_errors,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_vasin(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        alpha: float = 1e-2,
        mu: float = 0.1,
        data_norm: str = "linf",
        weights: Any = "relative",
        solver: str = "default",
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum with the Vasin-Serazhitnikova method.

        Tikhonov regularization with the non-differentiable Holder-space
        stabilizer ``max_ij |x_i - x_j| / |E_i - E_j|^mu`` and a Chebyshev
        discrepancy (Vasin & Serazhitnikova, 2010), minimized exactly
        through the epigraph form of the functional.  The stabilizer is
        almost blind to the frequency of oscillation, so the method keeps
        sharp spectral structures that smooth-penalty methods smear out.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Not used (provided for API consistency); the functional has no
            a-priori term.
        alpha : float, optional
            Regularization parameter (default: 1e-2).
        mu : float, optional
            Holder exponent in ``(0, 1]`` (default: 0.1).
        data_norm : {"linf", "l2"}, optional
            Discrepancy norm (default: ``'linf'``).
        weights : None, "relative" or array-like, optional
            Per-reading scale of the discrepancy term (default: 'relative').
        solver : str, optional
            CVXPY solver name (default: ``'default'``).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.
        max_neutron_energy : float, optional
            Truncate the energy grid above this value (MeV).

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_vasin_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
            reading_uncertainties=reading_uncertainties,
            reading_covariance=reading_covariance,
            noise_model=noise_model,
            measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            alpha=alpha,
            mu=mu,
            data_norm=data_norm,
            weights=weights,
            solver=solver,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_tikhonov_tv(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        epsilon: float | None = None,
        mu: tuple[float, float, float] = (1.0, 1.0, 1.0),
        max_iterations: int = 100,
        type_: str = "TT",
        beta: float = 1.0,
        zthr: float = 2.5,
        tolerance: float = 1e-4,
        noise_level: float | None = None,
        calculate_errors: bool = False,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum with noise-constrained Tikhonov-TV.

        Solves ``min f(x)`` subject to ``||A x - b||^2 = epsilon`` with the
        ADMM scheme of Gazzola & Gholami adapted to 1D spectra.  The
        regularizer ``f`` is a blend of total variation on the first
        derivative and Tikhonov smoothing on the second derivative, with
        the balancing parameter ``beta`` either fixed or estimated
        adaptively.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess (accepted for API compatibility).
        epsilon : float, optional
            Estimate of the squared 2-norm of the noise.  If None, derived
            from ``noise_level`` (``(noise_level * ||b||)^2``) or from the
            residuals of an unregularized least-squares solve.
        mu : Tuple[float, float, float], optional
            Penalty parameters ``(mu1, mu2, mu3)`` (default: (1, 1, 1)).
        max_iterations : int, optional
            Maximum number of ADMM iterations (default: 100).
        type_ : str, optional
            Optimization problem: ``'TT'`` (TV + Tikhonov), ``'TV'`` (pure
            total variation) or ``'T'`` (pure Tikhonov) (default: 'TT').
        beta : float, optional
            Balancing parameter between TV and Tikhonov terms, or
            ``'adapt'`` for adaptive estimation (default: 1.0).
        zthr : float, optional
            Threshold for the adaptive beta estimation (default: 2.5).
        tolerance : float, optional
            Stabilization stopping criterion (default: 1e-4).
        noise_level : float, optional
            Relative noise level used to derive a default ``epsilon``.
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_tikhonov_tv_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            epsilon=epsilon,
            mu=mu,
            max_iterations=max_iterations,
            type_=type_,
            beta=beta,
            zthr=zthr,
            tolerance=tolerance,
            noise_level=noise_level,
            calculate_errors=calculate_errors,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_tikhonov_sobolev_dp(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        noise_level: float = 0.02,
        delta: float | None = None,
        penalty: str = "sobolev",
        alpha_range: tuple[float, float] = (1e-10, 1e10),
        max_iter: int = 100,
        calculate_errors: bool = False,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold using Tikhonov + generalized discrepancy (alfaFinder).

        Python port of the energy-non-invariant apparatus-function
        method of Ogorodnikov (2024), sections 3 and 5
        (``alfaFinder()``): Tikhonov regularization with the discrete
        Sobolev ``W_2^1`` penalty (first-difference operator, the
        discrete analogue of the Euler equation
        ``A*A z + alpha (z - z'') = A* u``), with the regularization
        parameter ``alpha*`` selected by the generalized discrepancy
        principle ``||A z - b||^2 = delta^2`` (root found by a
        bracketing + Brent scheme combining the bisection and
        chord/secant methods used in the article).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess (accepted for API compatibility).
        noise_level : float, optional
            Relative noise level used to derive ``delta``
            (default: 0.02, the article's 0-2 % range).
        delta : float, optional
            Explicit RMS noise level; overrides ``noise_level``.
        penalty : str, optional
            Penalty operator: ``"sobolev"`` (first difference,
            default), ``"curvature"`` (second difference) or
            ``"identity"`` (ridge).
        alpha_range : tuple, optional
            Search interval for the regularization parameter.
        max_iter : int, optional
            Maximum number of root-finder iterations (default: 100).
        calculate_errors : bool, optional
            If True, calculate Monte-Carlo uncertainty (default: False).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.
        max_neutron_energy : float, optional
            Truncate the energy grid above this value (MeV).

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary with additional keys
            ``alpha`` (selected regularization parameter),
            ``discrepancy_status`` (0 = root found, 1 = delta too
            small, 2 = delta too large), ``dp_converged`` and
            ``residual_sq``.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_tikhonov_sobolev_dp_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            noise_level=noise_level,
            delta=delta,
            penalty=penalty,
            alpha_range=alpha_range,
            max_iter=max_iter,
            calculate_errors=calculate_errors,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_sandii(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        starting_spectrum: str | None = None,
        max_iterations: int = 50,
        tolerance: float = 1e-3,
        chi_fac: int = 1,
        relative_uncertainty: float = 0.1,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using the SAND-II algorithm.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess. If None, the ``starting_spectrum``
            default (flat spectrum) is used.
        starting_spectrum : Optional[str], optional
            Named default start spectrum when ``initial_spectrum`` is None:
            ``"hybrid8"`` selects the Hybrid8-style cosmic-ray start
            spectrum used with the MSANDB code (see
            :func:`bssunfold.core.hybrid8_start`). Default None keeps
            the flat start.
        max_iterations : int, optional
            Maximum number of iterations (default: 50).
        tolerance : float, optional
            Maximum relative spectrum change used when ``chi_fac=0``
            (default: 1e-3).
        chi_fac : int, optional
            Convergence criterion: ``1`` = chi-square based, ``0`` = maximum
            relative deviation based (default: 1).
        relative_uncertainty : float, optional
            Relative measurement uncertainty for the chi-square criterion
            (default: 0.1).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_sandii_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            starting_spectrum=starting_spectrum,
            max_iterations=max_iterations,
            tolerance=tolerance,
            chi_fac=chi_fac,
            relative_uncertainty=relative_uncertainty,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_louhi(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        smoothness: float = 1.0,
        smooth_order: int = 1,
        auto_smooth: bool = False,
        chi2_target: float | None = None,
        max_iterations: int = 500,
        tolerance: float = 1e-6,
        relative_uncertainty: float = 0.1,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        variance_reduction: str = "none",
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using the LOUHI78 algorithm.

        Constrained weighted least squares with generalized smoothing
        (Routti & Sandberg 1980): the quadratic program

            min chi2(phi) = ||(b - A phi) / sigma||^2
                            + smoothness^2 * ||L (phi - phi0)||^2

        is solved under non-negativity constraints by Hildreth's
        iterative quadratic programming (the LSI step of LOUHI78).
        With ``auto_smooth=True`` the smoothing weight is adjusted by a
        nonlinear regression so that the data chi-square reaches its
        expected value (LOUHI's nonlinear mode).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Default (a-priori) spectrum. If None, a flat spectrum is
            used.
        smoothness : float, optional
            Smoothing weight ``lambda`` (default: 1.0).
        smooth_order : int, optional
            Smoothing operator order: 0 (identity), 1 (first
            differences) or 2 (second differences); default 1.
        auto_smooth : bool, optional
            Adjust the smoothing weight automatically (default: False).
        chi2_target : Optional[float], optional
            Target data chi-square for ``auto_smooth`` (default: number
            of detectors).
        max_iterations : int, optional
            Maximum number of Hildreth sweeps (default: 500).
        tolerance : float, optional
            Relative objective change per sweep for convergence
            (default: 1e-6).
        relative_uncertainty : float, optional
            Relative measurement uncertainty (default: 0.1).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        variance_reduction : str, optional
            MC variance reduction: 'none', 'antithetic', 'control',
            'both' (default: 'none').
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.
        max_neutron_energy : Optional[float], optional
            Restrict the energy grid to bins below this energy.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """
        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_louhi_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            smoothness=smoothness,
            smooth_order=smooth_order,
            auto_smooth=auto_smooth,
            chi2_target=chi2_target,
            max_iterations=max_iterations,
            tolerance=tolerance,
            relative_uncertainty=relative_uncertainty,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            variance_reduction=variance_reduction,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_crystal_ball(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        regularization: float = 0.0,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using the CRYSTAL BALL algorithm.

        CRYSTAL BALL is a direct (non-iterative) method that represents the
        spectrum as a linear combination of the detector response functions.
        This is an independent open-source reimplementation based on the
        published algorithmic description; the original code is proprietary.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Unused; accepted for interface uniformity.
        regularization : float, optional
            Tikhonov regularization strength for the Gram-matrix inversion
            (default: 0.0).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_crystal_ball_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            regularization=regularization,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_rfsp_jul(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int = 200,
        tolerance: float = 1e-4,
        weights: np.ndarray | None = None,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using the RFSP-JUL algorithm.

        RFSP-JUL is an iterative, damped least-squares method minimising a
        weighted residual functional with a Marquardt-style damping term that
        ties each iterate to the previous one. This is an independent
        open-source reimplementation based on the published description; the
        original code is proprietary.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess. If None, a flat spectrum is used.
        max_iterations : int, optional
            Maximum number of iterations (default: 200).
        tolerance : float, optional
            Convergence tolerance on maximum relative spectrum change
            (default: 1e-4).
        weights : np.ndarray, optional
            Per-detector weights for the residual term. None => equal weights.
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_rfsp_jul_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            tolerance=tolerance,
            weights=weights,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_ssr(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        fn: str | int = "auto",
        max_iterations: int = 500,
        tolerance: float = 1e-6,
        smooth_every: int = 1,
        inner_sweeps: int = 1,
        fn_ladder_cap: int = 8,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold using SSR Sign-Simplicity-Regression (sisireg port).

        Python port of the R package ``sisireg`` 1.2.1 (Metzner): MLEM
        data-fidelity steps alternate with non-equidistant SSR QSOR
        sweeps of the spectrum over the energy grid.  Each sweep
        replaces interior bins by the simplicitic neighbour
        interpolation and reverts updates that would violate the
        partial sum criterion (threshold ``fn``), which suppresses
        sign-inadequate wiggles.  With ``fn="auto"`` the threshold is
        selected by the minimum statistic ladder: it starts at
        ``int(0.66 * partial_sum_quantile(n, k_run))`` and decreases
        while the folded residuals stay sign-adequate (partial sum /
        maximum run test in the data space) and the spectrum does not
        gain extrema.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess (flat start when missing).
        fn : str or int, optional
            ``"auto"`` (default, minimum statistic ladder) or a fixed
            partial sum threshold.
        max_iterations : int, optional
            Maximum number of outer MLEM + sweep iterations
            (default: 500).
        tolerance : float, optional
            Relative L2 stopping tolerance (default: 1e-6).
        smooth_every : int, optional
            Apply the SSR sweep every ``smooth_every``-th iteration
            (default: 1).
        inner_sweeps : int, optional
            Number of QSOR passes per SSR step (default: 1).
        fn_ladder_cap : int, optional
            Maximum number of ladder candidates for ``fn="auto"``
            (default: 8).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Relative noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary with additional keys ``fn``,
            ``fn_start``, ``k_run``, ``n_extrema``, ``ps_valid_data``,
            ``run_valid_data`` and ``ssr_converged``.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_ssr_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            fn=fn,
            max_iterations=max_iterations,
            tolerance=tolerance,
            smooth_every=smooth_every,
            inner_sweeps=inner_sweeps,
            fn_ladder_cap=fn_ladder_cap,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_staysl(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        relative_uncertainty: float = 0.1,
        prior_uncertainty: float = 1.0,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using the STAY'SL Bayesian algorithm.

        STAY'SL is a single-step linear Bayesian least-squares update that
        refines a prior spectrum using the full measurement and prior
        covariance information. This is an independent open-source
        reimplementation based on the published mathematical formulation; the
        original code is proprietary.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Prior spectrum guess. If None, a flat spectrum is used as the
            prior mean.
        relative_uncertainty : float, optional
            Relative measurement uncertainty for the covariance (default: 0.1).
        prior_uncertainty : float, optional
            Relative prior uncertainty for the covariance (default: 1.0).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_staysl_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            relative_uncertainty=relative_uncertainty,
            prior_uncertainty=prior_uncertainty,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_bunki(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        smoothing: float = 0.1,
        max_iterations: int = 1000,
        tolerance: float = 1e-6,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using the BUNKI (SPUNIT) algorithm.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess. If None, a flat spectrum is used.
        smoothing : float, optional
            Three-point smoothing factor (default: 0.1).
        max_iterations : int, optional
            Maximum number of iterations (default: 1000).
        tolerance : float, optional
            Relative change tolerance for early stopping (default: 1e-6).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_bunki_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            smoothing=smoothing,
            max_iterations=max_iterations,
            tolerance=tolerance,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_bunkiut(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        smoothing: float = 0.05,
        max_iterations: int = 1000,
        tolerance: float = 1e-6,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using the BUNKI-UT (BON31G) algorithm.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess. If None, a flat spectrum is used.
        smoothing : float, optional
            Three-point smoothing factor (default: 0.05).
        max_iterations : int, optional
            Maximum number of iterations (default: 1000).
        tolerance : float, optional
            Relative change tolerance for early stopping (default: 1e-6).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_bunkiut_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            smoothing=smoothing,
            max_iterations=max_iterations,
            tolerance=tolerance,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_ferdor(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int = 100,
        tolerance: float = 1e-3,
        smoothing: float = 1e-3,
        chi_squared_target: float = 1.0,
        relative_uncertainty: float = 0.1,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using the FERDOR algorithm.

        FERDOR (ORNL; Burrus, ORNL-4154) is a constrained least-squares
        unfolding code with second-difference smoothing. The smoothing weight
        is adjusted iteratively so the reduced chi-square of the fit reaches
        ``chi_squared_target`` (discrepancy principle), and the final
        spectrum is non-negative.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess. If None, a flat spectrum is used.
        max_iterations : int, optional
            Maximum number of smoothing-weight iterations (default: 100).
        tolerance : float, optional
            Relative tolerance on the reduced chi-square (default: 1e-3).
        smoothing : float, optional
            Initial smoothing weight alpha (default: 1e-3).
        chi_squared_target : float, optional
            Target reduced chi-square per degree of freedom (default: 1.0).
        relative_uncertainty : float, optional
            Relative measurement uncertainty for the chi-square criterion
            (default: 0.1).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_ferdor_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            tolerance=tolerance,
            smoothing=smoothing,
            chi_squared_target=chi_squared_target,
            relative_uncertainty=relative_uncertainty,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_rebunki(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        smoothing: float = 0.1,
        max_iterations: int = 1000,
        tolerance: float = 0.01,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using the ReBUNKI (SPUNIT) algorithm.

        ReBUNKI (Lacerda et al., 2018) is a modern open reimplementation of
        the BUNKI code; its Python version supports the SPUNIT iterative
        algorithm. The default tolerance matches the ~1% relative-error
        convergence recommended by ReBUNKI.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess. If None, a flat spectrum is used.
        smoothing : float, optional
            Three-point smoothing factor (default: 0.1).
        max_iterations : int, optional
            Maximum number of iterations (default: 1000).
        tolerance : float, optional
            Relative change tolerance for early stopping (default: 0.01).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_rebunki_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            smoothing=smoothing,
            max_iterations=max_iterations,
            tolerance=tolerance,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_nonextensive(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        initial_params: dict[str, float] | None = None,
        search: str = "global",
        ga_popsize: int = 15,
        ga_maxiter: int = 100,
        ga_tol: float = 1e-10,
        ga_polish: bool = True,
        lm_max_nfev: int = 2000,
        relative: bool = True,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum with the non-extensive (Tsallis) method.

        Port of the parameterized a-priori spectrum of ZhangSun et al.,
        Applied Radiation and Isotopes (2026).  The spectrum is a
        superposition of three q-exponential components (thermal,
        intermediate, fast; paper eq. (8)) derived by maximizing the
        Tsallis entropy under normalization, particle-number and
        average-energy constraints.  Its fifteen parameters are fitted to
        the measured readings by minimizing the sum of squared relative
        deviations (paper eq. (9)); the paper solves this with the global
        optimizer of the 1stOpt software, here replaced by a
        differential-evolution global search followed by a bounded
        nonlinear least-squares refinement.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess (unused by the parametric method).
        initial_params : Optional[Dict[str, float]], optional
            Optional starting parameter values (keys of
            ``NONEXTENSIVE_PARAM_NAMES``).
        search : {"global", "local"}, optional
            ``"global"`` (default) runs a stochastic global search and a
            least-squares refinement; ``"local"`` runs only the
            least-squares stage from ``initial_params``.
        ga_popsize : int, optional
            Differential-evolution population multiplier (default: 15).
        ga_maxiter : int, optional
            Maximum differential-evolution generations (default: 100).
        ga_tol : float, optional
            Differential-evolution convergence tolerance (default: 1e-10).
        ga_polish : bool, optional
            Polish the global result with L-BFGS-B (default: True).
        lm_max_nfev : int, optional
            Maximum function evaluations of the least-squares refinement
            (default: 2000).
        relative : bool, optional
            Relative-deviation weighting of the objective (default: True).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.
        max_neutron_energy : float, optional
            Truncate the energy grid above this value (MeV).

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary with additional keys
            ``model_params`` (fitted parameters, objective and per-reading
            relative deviations) and ``energy_nodes_eV``.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_nonextensive_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
            reading_uncertainties=reading_uncertainties,
            reading_covariance=reading_covariance,
            noise_model=noise_model,
            measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            initial_params=initial_params,
            search=search,
            ga_popsize=ga_popsize,
            ga_maxiter=ga_maxiter,
            ga_tol=ga_tol,
            ga_polish=ga_polish,
            lm_max_nfev=lm_max_nfev,
            relative=relative,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_pfns_parametric(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        family: str = "maxwellian",
        initial_params: dict[str, float] | None = None,
        search: str = "local",
        relative: bool = True,
        max_nfev: int = 2000,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_pfns_parametric_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            family=family,
            initial_params=initial_params,
            search=search,
            relative=relative,
            max_nfev=max_nfev,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_nsduaz(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        catalogue: dict[str, np.ndarray] | None = None,
        use_catalogue: bool = True,
        reference_name: str | None = None,
        smoothing: float = 0.1,
        max_iterations: int = 1000,
        tolerance: float = 0.01,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using the NSDUAZ algorithm.

        NSDUAZ (Universidad Autonoma de Zacatecas; Ortiz-Rodriguez &
        Vega-Carrillo, 2012) uses the SPUNIT iterative algorithm with an
        initial spectrum selected from a catalogue of standard spectra by a
        statistical test on count-rate ratios relative to the reference
        (20.32 cm) sphere.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Explicit initial spectrum guess. When given, it overrides the
            catalogue selection.
        catalogue : Optional[Dict[str, np.ndarray]], optional
            User-supplied catalogue of candidate initial spectra (label ->
            spectrum on the detector energy grid). When None, the built-in
            mini-catalogue is used.
        use_catalogue : bool, optional
            If True (default), select the initial spectrum from the catalogue
            when ``initial_spectrum`` is not provided; if False, a flat
            spectrum is used.
        reference_name : str, optional
            Reference sphere name for the catalogue test (default:
            auto-detect 20.32 cm sphere).
        smoothing : float, optional
            Three-point smoothing factor (default: 0.1).
        max_iterations : int, optional
            Maximum number of iterations (default: 1000).
        tolerance : float, optional
            Relative change tolerance for early stopping (default: 0.01).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_nsduaz_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            catalogue=catalogue,
            use_catalogue=use_catalogue,
            reference_name=reference_name,
            smoothing=smoothing,
            max_iterations=max_iterations,
            tolerance=tolerance,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_nspline(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        knots: Any | None = None,
        continuity: str = "C0C1",
        relative_uncertainty: float = 0.1,
        max_iterations: int = 200,
        tol: float = 1e-3,
        step_theta: float = 0.1,
        smoothing: bool = True,
        n_segments: int | None = None,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using the N-spline method (2008).

        Implements Islamgulov & Lartsev (Atomic Energy 104(5), 295-302,
        2008): the spectrum is parameterised by a "neutron" spline
        ``N(E) = exp(a + q ln E + r E)`` with C0/C1 continuity at the
        knots, and the activation equations are solved by the directed
        divergence (MIRD) minimisation loop with an N-spline smoothing
        at every iteration.  The result includes the paper's
        acceptability statistic ``nev`` (acceptable when
        ``nev <= 1 + 2/sqrt(N)``).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess; the paper recommends a Monte-Carlo
            calculated spectrum.  A flat spectrum is used when ``None``.
        knots : Optional[Any], optional
            N-spline knots: ``None`` (automatic log-uniform grid), a
            preset name from ``bssunfold.core.NSPLINE_KNOT_PRESETS``
            ("BARS5_channel", "IGRIK_channel", "IGRIK_surface",
            "YAGUAR_channel") or an explicit increasing sequence (MeV).
        continuity : str, optional
            Spline continuity: ``"C0C1"`` (default), ``"C0"`` or
            ``"none"``.
        relative_uncertainty : float, optional
            Relative measurement uncertainty dQ/Q for the stopping
            criteria and the ``nev`` statistic (default: 0.1).
        max_iterations : int, optional
            Iteration budget (default: 200).
        tol : float, optional
            Relative H-decrease stopping tolerance (default: 1e-3).
        step_theta : float, optional
            Conservative MIRD step factor (default: 0.1).
        smoothing : bool, optional
            Per-iteration N-spline smoothing (default: True, as in the
            paper; ``False`` reduces the loop to the plain MIRD update).
        n_segments : int, optional
            Number of spline segments when ``knots=None``.
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.
        max_neutron_energy : Optional[float], optional
            Truncate the energy grid at this value (default: None).

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary enriched with ``H``,
            ``H_history``, ``H_target``, ``nev``, ``nev_limit``,
            ``acceptable``, ``stop_reason``, ``fluence``,
            ``mean_energy``, ``knots`` and ``knots_source`` keys.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_nspline_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            knots=knots,
            continuity=continuity,
            relative_uncertainty=relative_uncertainty,
            max_iterations=max_iterations,
            tol=tol,
            step_theta=step_theta,
            smoothing=smoothing,
            n_segments=n_segments,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_mcmc(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        sigma_prior: float = 0.05,
        lambda_prior: float = 0.5,
        lengthscale: float = 3.0,
        n_samples: int = 2000,
        tune: int = 1000,
        chains: int = 2,
        target_accept: float = 0.95,
        use_hierarchical: bool = False,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        progressbar: bool = False,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using Bayesian MCMC with NUTS sampler.

        Full Bayesian unfolding with the No-U-Turn Sampler (NUTS). The method
        returns the mean posterior spectrum together with 95% HPD credible
        intervals, per-bin posterior standard deviations and convergence
        diagnostics (R-hat, effective sample size) under ``result['mcmc_stats']``.

        The spectrum is modelled on the log scale with a smoothness
        (Ornstein-Uhlenbeck) prior anchored on a data-driven center (the
        non-negative least-squares solution, or a user-supplied
        ``initial_spectrum``), which keeps the underdetermined unfolding
        problem well posed for NUTS.

        Requires optional ``pymc`` and ``arviz`` (``pip install bssunfold[mcmc]``
        or ``pip install pymc arviz``).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Prior center guess for the spectrum. When None, the non-negative
            least-squares solution of ``A @ x = b`` is used as the prior center.
        sigma_prior : float, optional
            Relative likelihood noise scale (default: 0.05). With
            ``use_hierarchical=False`` the noise is fixed at
            ``sigma_prior * |b|``; with ``use_hierarchical=True`` it is the
            prior scale of the estimated relative noise.
        lambda_prior : float, optional
            Prior scale of the log-spectrum spatial amplitude (default: 0.5).
        lengthscale : float, optional
            OU smoothness correlation length in energy bins (default: 3.0).
        n_samples : int, optional
            Number of MCMC samples per chain after tuning (default: 2000).
        tune : int, optional
            Number of tuning (warmup) samples per chain (default: 1000).
        chains : int, optional
            Number of independent MCMC chains (default: 2).
        target_accept : float, optional
            Target acceptance rate for NUTS (default: 0.95).
        use_hierarchical : bool, optional
            Estimate the likelihood noise from the data (default: False).
        calculate_errors : bool, optional
            Calculate additional Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for additional Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of additional Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.
        progressbar : bool, optional
            Show sampling progress bar (default: False).

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary. Includes the standard keys
            (``energy``, ``spectrum``, ``effective_readings``, ``residual``,
            ``residual_norm``, ``method``, ``doserates``) plus MCMC-specific
            keys ``spectrum_uncertainty``, ``spectrum_lower``,
            ``spectrum_upper`` and ``mcmc_stats``.

        Raises
        ------
        ImportError
            If PyMC or ArviZ is not installed.
        RuntimeError
            If MCMC sampling fails.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_mcmc_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            sigma_prior=sigma_prior,
            lambda_prior=lambda_prior,
            lengthscale=lengthscale,
            n_samples=n_samples,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            use_hierarchical=use_hierarchical,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
            progressbar=progressbar,
        )
        return self._expand_result(result, mask, readings)

    def unfold_maeo(
        self,
        readings: dict[str, float],
        n_cycles: int = 20,
        n_gen_per_cycle: int = 10,
        pop_size: int = 100,
        algorithms: list[str] | None = None,
        lambda_smooth: float = 0.01,
        prior_spectrum: np.ndarray | None = None,
        initial_spectrum: np.ndarray | None = None,
        convergence_assist_ratio: float = 0.2,
        seed: int | None = None,
        verbose: bool = False,
        save_result: bool = False,
        max_neutron_energy: float | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using MAEO ensemble optimization.

        This method implements the Multiobjective Animorphic Ensemble Optimization
        (MAEO) framework from Erdem et al. (2026), which combines multiple
        multiobjective optimization algorithms (NSGA-III, CTAEA, AGEMOEA2, SPEA2)
        in an ensemble with adaptive migration based on hypervolume performance.

        The MAEO framework is particularly effective for neutron spectrum unfolding
        because it:
        - Handles multiple conflicting objectives (data fit vs. smoothness)
        - Automatically selects the best-performing algorithm for the problem
        - Provides robust convergence through ensemble diversity
        - Supports parallel evaluation of individuals

        Parameters
        ----------
        readings : dict
            Dictionary mapping detector names to measured count rates.
        n_cycles : int, optional
            Number of MAEO cycles (default: 20). Each cycle runs n_gen_per_cycle
            generations for each island algorithm.
        n_gen_per_cycle : int, optional
            Generations per cycle for each island (default: 10).
        pop_size : int, optional
            Population size per island (default: 100).
        algorithms : list of str, optional
            List of algorithm names to use as islands. Default uses the four
            algorithms from the MAEO paper: ["nsga3", "ctaea", "agemoea2", "spea2"].
            Available options: "nsga3", "ctaea", "agemoea2", "spea2".
        lambda_smooth : float, optional
            Smoothness regularization weight (default: 0.01). Controls the trade-off
            between data fidelity and spectrum smoothness.
        prior_spectrum : np.ndarray, optional
            Prior/guess spectrum for additional objective. If provided, adds a third
            objective to minimize deviation from this prior.
        initial_spectrum : np.ndarray, optional
            Initial spectrum for warm-start. Used to seed the population in log space.
        convergence_assist_ratio : float, optional
            Fraction of cycles to dedicate to the best-performing island at the end
            (default: 0.2). Implements the "convergence assist" mechanism from MAEO.
        seed : int, optional
            Random seed for reproducibility.
        verbose : bool, optional
            Print progress information including hypervolume history (default: False).
        save_result : bool, optional
            Save result to history (default: False).
        **kwargs
            Additional keyword arguments passed to the underlying optimizer.

        Returns
        -------
        dict
            Standardized result dictionary containing:

            - 'energy': Energy grid in MeV
            - 'spectrum': Unfolded spectrum (non-negative)
            - 'spectrum_absolute': Absolute flux values
            - 'effective_readings': Computed readings from unfolded spectrum
            - 'residual': Difference between measured and computed readings
            - 'residual_norm': L2 norm of residual
            - 'method': 'MAEO'
            - 'doserates': Dose rates calculated from spectrum
            - 'maeo_info': Dictionary with MAEO-specific information:

                - 'n_cycles': Number of cycles executed
                - 'best_algorithm': Name of best-performing algorithm
                - 'hypervolume_history': HV history for each island
                - 'population_history': Population sizes per island per cycle
                - 'algorithms_used': List of algorithms used

            - 'maeo_pareto_front': Final Pareto front objectives (if available)
            - 'maeo_objectives': Objectives for selected solution

        Notes
        -----
        The MAEO framework optimizes multiple objectives simultaneously:

        1. Minimize data fidelity error ||b - A*phi||^2 / ||b||^2
        2. Minimize spectrum roughness ||D2 * phi||^2 (second derivative)
        3. (Optional) Minimize deviation from prior spectrum

        The final solution is selected from the combined Pareto front using a
        knee-point detection method to balance accuracy and smoothness.

        The algorithm runs in two phases:

        1. Migration phase: All islands run in parallel, with individuals migrating
           toward better-performing islands based on hypervolume indicators.
        2. Convergence phase: Only the best-performing island continues, focusing
           computational resources on exploitation.

        References
        ----------
        [1] O.F. Erdem, D. Price, P. Seurin, M.I. Radaideh, "MAEO: Multiobjective
            Animorphic Ensemble Optimization for Scalable Large-scale Engineering
            Applications", arXiv:2604.26973 (2026).

        [2] D. Price, M.I. Radaideh, "Animorphic Ensemble Optimization: a large-scale
            island model", Neural Computing and Applications 35 (4) (2023) 3221-3243.

        Examples
        --------
        >>> from bssunfold import Detector
        >>> detector = Detector()
        >>> readings = {
        ...     'sphere_1': 100.5,
        ...     'sphere_2': 85.3,
        ...     'sphere_3': 72.1,
        ...     'sphere_4': 58.9,
        ...     'sphere_5': 45.2,
        ...     'sphere_6': 32.8,
        ... }
        >>> # Run MAEO with default settings
        >>> result = detector.unfold_maeo(readings, n_cycles=15)
        >>> print(f"Spectrum integral: {np.sum(result['spectrum']):.2f}")
        >>> print(f"Best algorithm: {result['maeo_info']['best_algorithm']}")
        >>>
        >>> # Run with custom algorithms and verbose output
        >>> result = detector.unfold_maeo(
        ...     readings,
        ...     algorithms=["nsga3", "spea2"],
        ...     n_cycles=10,
        ...     verbose=True,
        ... )
        """
        mask = self._max_energy_mask(max_neutron_energy)
        detector = self._subdetector(mask) if not mask.all() else self
        result = unfold_maeo_impl(
            detector=detector,
            readings=readings,
            n_cycles=n_cycles,
            n_gen_per_cycle=n_gen_per_cycle,
            pop_size=pop_size,
            algorithms=algorithms,
            lambda_smooth=lambda_smooth,
            prior_spectrum=prior_spectrum,
            initial_spectrum=initial_spectrum,
            convergence_assist_ratio=convergence_assist_ratio,
            seed=seed,
            verbose=verbose,
            **kwargs,
        )

        if not mask.all():
            result = self._expand_result(result, mask, readings)

        if save_result:
            self._save_result(result)

        return result

    def unfold_osem(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int = 50,
        n_subsets: int = 1,
        tolerance: float = 1e-6,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using the OSEM algorithm.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess. If None, a flat spectrum is used.
        max_iterations : int, optional
            Maximum number of iterations (default: 50).
        n_subsets : int, optional
            Number of ordered subsets over the detector readings
            (default: 1, i.e. standard MLEM).
        tolerance : float, optional
            Relative change tolerance for early stopping (default: 1e-6).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_osem_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            n_subsets=n_subsets,
            tolerance=tolerance,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_osem_anlm(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int = 50,
        n_subsets: int = 1,
        tolerance: float = 1e-6,
        h: float | None = None,
        search_window: int = 11,
        similarity_window: int = 3,
        alpha: float = 1.0,
        anlm_mode: str = "subset",
        log_space: bool = True,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using the OSEM-ANLM algorithm.

        Ordered-subset expectation maximisation with asymptotic non-local
        means regularization (Jamaati et al. 2026,
        https://doi.org/10.1038/s41598-026-70607-1): the two-stage ANLM
        filter is applied to the intermediate spectrum after every OSEM
        subset update (``anlm_mode='subset'``) or once to the OSEM result
        (``anlm_mode='post'``).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess. If None, a flat spectrum is used.
        max_iterations : int, optional
            Maximum number of iterations (default: 50).
        n_subsets : int, optional
            Number of ordered subsets over the detector readings
            (default: 1, i.e. standard MLEM with per-iteration ANLM).
        tolerance : float, optional
            Relative change tolerance for early stopping (default: 1e-6).
        h : float, optional
            Noise level for the ANLM filter (in log units when
            ``log_space=True``). If None (default), it is estimated
            automatically from the intermediate spectra.
        search_window : int, optional
            ANLM search window ``N`` (default: 11, article optimum).
        similarity_window : int, optional
            ANLM similarity (patch) window ``nu`` (default: 3, article
            optimum).
        alpha : float, optional
            Spread of the Gaussian kernel over the similarity window
            (default: 1.0).
        anlm_mode : str, optional
            ``'subset'`` вЂ” ANLM after every subset update (default,
            article pseudo-code); ``'post'`` вЂ” single ANLM application to
            the OSEM result.
        log_space : bool, optional
            Apply the ANLM filter to the logarithm of the spectrum
            (default: True, scale-free for spectra spanning orders of
            magnitude).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_osem_anlm_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            n_subsets=n_subsets,
            tolerance=tolerance,
            h=h,
            search_window=search_window,
            similarity_window=similarity_window,
            alpha=alpha,
            anlm_mode=anlm_mode,
            log_space=log_space,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_mapem(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        prior: str = "quadratic",
        beta: float = 1e-3,
        prior_delta: float = 1.0,
        gamma: float = 1.0,
        max_iterations: int = 50,
        tolerance: float = 1e-6,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using penalised EM (MAP-EM).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess. If None, a flat spectrum is used.
        prior : str, optional
            Prior type: ``'none'``, ``'quadratic'``, ``'logcosh'`` or
            ``'relative_difference'`` (default: ``'quadratic'``).
        beta : float, optional
            Prior weight (default: 1e-3).
        prior_delta : float, optional
            Width parameter of the quadratic/logcosh priors and additive
            floor of the relative-difference prior (default: 1.0).
        gamma : float, optional
            Edge-preservation parameter of the relative-difference prior
            (default: 1.0).
        max_iterations : int, optional
            Maximum number of iterations (default: 50).
        tolerance : float, optional
            Relative change tolerance for early stopping (default: 1e-6).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_mapem_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            prior=prior,
            beta=beta,
            prior_delta=prior_delta,
            gamma=gamma,
            max_iterations=max_iterations,
            tolerance=tolerance,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_bsrem(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        prior: str = "none",
        beta: float = 1e-3,
        prior_delta: float = 1.0,
        gamma: float = 1.0,
        max_iterations: int = 50,
        n_subsets: int = 1,
        tolerance: float = 1e-6,
        relaxation: float | Callable[[int], float] | None = None,
        addition_after_iteration: float = 1e-4,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using the BSREM algorithm.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess. If None, a flat spectrum is used.
        prior : str, optional
            Prior type: ``'none'``, ``'quadratic'``, ``'logcosh'`` or
            ``'relative_difference'`` (default: ``'none'``).
        beta : float, optional
            Prior weight (default: 1e-3).
        prior_delta : float, optional
            Width parameter of the quadratic/logcosh priors and additive
            floor of the relative-difference prior (default: 1.0).
        gamma : float, optional
            Edge-preservation parameter of the relative-difference prior
            (default: 1.0).
        max_iterations : int, optional
            Maximum number of iterations (default: 50).
        n_subsets : int, optional
            Number of ordered subsets over the detector readings (default: 1).
        tolerance : float, optional
            Relative change tolerance for early stopping (default: 1e-6).
        relaxation : float or callable, optional
            Relaxation sequence (default: None -> constant 1).
        addition_after_iteration : float, optional
            Floor value for spectrum bins (default: 1e-4).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_bsrem_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            prior=prior,
            beta=beta,
            prior_delta=prior_delta,
            gamma=gamma,
            max_iterations=max_iterations,
            n_subsets=n_subsets,
            tolerance=tolerance,
            relaxation=relaxation,
            addition_after_iteration=addition_after_iteration,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_sart(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int = 50,
        tolerance: float = 1e-6,
        relaxation: float | Callable[[int], float] | None = None,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using the SART algorithm.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess. If None, a flat spectrum is used.
        max_iterations : int, optional
            Maximum number of iterations (default: 50).
        tolerance : float, optional
            Relative change tolerance for early stopping (default: 1e-6).
        relaxation : float or callable, optional
            Relaxation sequence (default: None -> constant 0.8).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_sart_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            tolerance=tolerance,
            relaxation=relaxation,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_fista(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int = 500,
        tolerance: float = 1e-8,
        regularization: float = 0.0,
        l1_penalty: float = 0.0,
        tv_penalty: float = 0.0,
        nonnegativity: bool = True,
        x_min: float = 0.0,
        x_max: float = np.inf,
        noise_level: float | None = None,
        eta: float = 1.01,
        calculate_errors: bool = False,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using FISTA algorithm.

        The Fast Iterative Shrinkage-Thresholding Algorithm (FISTA) is an
        accelerated proximal gradient method that achieves O(1/k^2) convergence
        rate for convex optimization problems. It can handle L1 regularization
        (sparsity), TV regularization, and box constraints.

        Based on IRtools IRfista.m by Silvia Gazzola et al.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial guess for spectrum. If None, a flat spectrum is used.
        max_iterations : int, optional
            Maximum number of iterations (default: 500).
        tolerance : float, optional
            Convergence tolerance (default: 1e-8).
        regularization : float, optional
            Tikhonov regularization parameter (default: 0.0).
        l1_penalty : float, optional
            L1 regularization penalty parameter for sparsity (default: 0.0).
        tv_penalty : float, optional
            Total variation penalty parameter (default: 0.0).
        nonnegativity : bool, optional
            Apply nonnegativity constraints (default: True).
        x_min : float, optional
            Lower bound for solution (default: 0.0).
        x_max : float, optional
            Upper bound for solution (default: inf).
        noise_level : float, optional
            Relative noise level for discrepancy principle stopping.
        eta : float, optional
            Safety factor for discrepancy principle (default: 1.01).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_fista_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            tolerance=tolerance,
            regularization=regularization,
            l1_penalty=l1_penalty,
            tv_penalty=tv_penalty,
            nonnegativity=nonnegativity,
            x_min=x_min,
            x_max=x_max,
            noise_level=noise_level,
            eta=eta,
            calculate_errors=calculate_errors,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_ensemble(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        methods: list[tuple[Callable, dict[str, Any]]] | None = None,
        weights: np.ndarray | None = None,
        combination: str = "weighted_average",
        trim_fraction: float = 0.2,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using ensemble method.

        Combines results from multiple base unfolding methods for robust
        reconstruction. Different methods have different biases; the
        ensemble reduces variance and is more robust to method-specific
        failures.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess.
        methods : list of (callable, dict), optional
            Solver functions and their keyword arguments.
        weights : np.ndarray, optional
            Per-method weights for weighted average.
        combination : str, optional
            Combination strategy: 'weighted_average', 'median',
            'trimmed_mean', or 'best_residual' (default: 'weighted_average').
        trim_fraction : float, optional
            Trim fraction for trimmed mean (default: 0.2).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_ensemble_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
            initial_spectrum=initial_spectrum,
            methods=methods,
            weights=weights,
            combination=combination,
            trim_fraction=trim_fraction,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_iterative_refinement(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        first_pass_kwargs: dict[str, Any] | None = None,
        second_pass_kwargs: dict[str, Any] | None = None,
        alpha: float | None = None,
        max_alpha_search: int = 20,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using iterative refinement.

        Two-pass method: first pass (MLEM) captures gross structure,
        second pass (Landweber) corrects systematic errors via residual.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess.
        first_pass_kwargs : dict, optional
            Keyword arguments for first-pass solver.
        second_pass_kwargs : dict, optional
            Keyword arguments for second-pass solver.
        alpha : float, optional
            Blending factor (None = auto-select via line search).
        max_alpha_search : int, optional
            Number of alpha candidates for line search (default: 20).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_iterative_refinement_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
            initial_spectrum=initial_spectrum,
            first_pass_kwargs=first_pass_kwargs,
            second_pass_kwargs=second_pass_kwargs,
            alpha=alpha,
            max_alpha_search=max_alpha_search,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_hybrid_gmres(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int = 100,
        regularization_method: str = "gcv",
        regularization: float = 0.0,
        noise_level: float | None = None,
        eta: float = 1.01,
        reorthogonalization: bool = True,
        calculate_errors: bool = False,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using Hybrid GMRES method.

        The hybrid GMRES method combines the GMRES iterative solver with
        Tikhonov regularization applied to the projected problem at each
        iteration. The regularization parameter is selected automatically
        using GCV or discrepancy principle.

        Based on IRtools IRhybrid_gmres.m by Silvia Gazzola et al.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial guess for spectrum. If None, zero vector is used.
        max_iterations : int, optional
            Maximum Krylov dimension (default: 100).
        regularization_method : str, optional
            Method for selecting regularization parameter:
            'gcv', 'modgcv', 'discrep' (default: 'gcv').
        regularization : float, optional
            Fixed regularization parameter (used if not auto-selected).
        noise_level : float, optional
            Relative noise level for discrepancy principle.
        eta : float, optional
            Safety factor for discrepancy principle (default: 1.01).
        reorthogonalization : bool, optional
            Apply full reorthogonalization (default: True).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_hybrid_gmres_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            regularization_method=regularization_method,
            regularization=regularization,
            noise_level=noise_level,
            eta=eta,
            reorthogonalization=reorthogonalization,
            calculate_errors=calculate_errors,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_fruit_like(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        initial_params: dict[str, float] | None = None,
        method: str = "leastsq",
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using FRUIT-like parametric method.

        Uses a parametric model with Maxwellian thermal component,
        1/E epithermal component, and evaporation spectrum for fast neutrons.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess (unused in parametric method).
        initial_params : Optional[Dict[str, float]], optional
            Initial parameter values for the parametric model.
            Keys: A_th, T_th, A_epi, A_f, T_ev.
        method : str, optional
            lmfit solver method (default: "leastsq").
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_fruit_like_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            initial_params=initial_params,
            method=method,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_fission_ga(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        initial_params: dict[str, float] | None = None,
        fit_scale: bool = True,
        ga_popsize: int = 15,
        ga_maxiter: int = 100,
        ga_tol: float = 1e-10,
        lm_method: str = "trf",
        lm_max_nfev: int = 2000,
        eps_threshold: float = 0.05,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold using the Fission-model GA+LM algorithm (BonnerFinder).

        Python port of the multisphere unfolding algorithm of
        Ogorodnikov (2024), sections 4-5 (``BonnerFinder()``), which
        follows the FRUIT paradigm of parameterized model curves.  The
        spectrum is modelled by the three-fraction Fission model
        (thermal Maxwellian, epithermal tail with cutoff, Watt-type
        fast fission peak) with seven free parameters.  Stage 1 searches
        the parameter hypercube globally with a genetic (differential
        evolution) algorithm minimizing the L1 discrepancy of the folded
        readings; stage 2 refines the best point with a nonlinear
        least-squares routine.  The article's validation criteria
        (per-sphere relative uncertainties, sign alternation, FOM,
        spectrum norm) are attached to the result.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess (unused by the parametric method).
        initial_params : Optional[Dict[str, float]], optional
            Optional starting parameter values (``a1, a2, a3, b, beta,
            alpha, TF``, optionally ``phi_scale``); refined as an extra
            stage-2 start.
        fit_scale : bool, optional
            Fit a free overall scale factor so the model matches
            absolutely calibrated readings (default: True).  Set False
            for the exact 7-parameter normalized formulation of the
            article (adds the norm-in-[0.6, 1.2] validation check).
        ga_popsize : int, optional
            Population multiplier of the genetic algorithm (default: 15).
        ga_maxiter : int, optional
            Maximum number of GA generations (default: 100).
        ga_tol : float, optional
            GA convergence tolerance (default: 1e-10).
        lm_method : str, optional
            Stage-2 least-squares method: ``"trf"`` (bounded, default)
            or ``"lm"`` (Levenberg-Marquardt, as in the article).
        lm_max_nfev : int, optional
            Maximum function evaluations of one stage-2 run
            (default: 2000).
        eps_threshold : float, optional
            Threshold on per-sphere relative uncertainty used by the
            validation criteria (default: 0.05).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.
        max_neutron_energy : float, optional
            Truncate the energy grid above this value (MeV).

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary with additional keys
            ``model_params`` (fitted Fission-model parameters including
            ``weight_fractions``) and ``validation`` (article's
            validation criteria).
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_fission_ga_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            initial_params=initial_params,
            fit_scale=fit_scale,
            ga_popsize=ga_popsize,
            ga_maxiter=ga_maxiter,
            ga_tol=ga_tol,
            lm_method=lm_method,
            lm_max_nfev=lm_max_nfev,
            eps_threshold=eps_threshold,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_hybrid_parametric(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        refinement_method: str = "landweber",
        max_iterations: int = 100,
        tolerance: float = 1e-6,
        step_size: float = 0.01,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using hybrid parametric-nonparametric method.

        Combines parametric initial guess with iterative refinement using
        Landweber or MLEM iteration.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess.
        refinement_method : str, optional
            Refinement method: "landweber" or "mlem" (default: "landweber").
        max_iterations : int, optional
            Maximum iterations (default: 100).
        tolerance : float, optional
            Convergence tolerance (default: 1e-6).
        step_size : float, optional
            Step size for Landweber (default: 0.01).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_hybrid_parametric_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            refinement_method=refinement_method,
            max_iterations=max_iterations,
            tolerance=tolerance,
            step_size=step_size,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_bayesian_foils(
        self,
        readings: dict[str, float],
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
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Parametric Bayesian unfolding for dosimetry foils.

        Clean-room implementation of Butt et al. (2026), NIMA A 1096
        172265: Gaussian fast-neutron peaks plus a Maxwellian or
        Weisskopf evaporation continuum, uniform bounded parameter prior,
        Gaussian reaction-rate likelihood, and an affine-invariant
        ensemble sampler.  Response-matrix uncertainty is propagated by
        pooling posterior samples from independent matrix draws.

        Parameters
        ----------
        readings : dict[str, float]
            Reaction rates / detector readings.
        initial_spectrum : np.ndarray, optional
            Accepted for API consistency; the prior is parametric.
        prior_model : str or dict, optional
            Preset name (``'weisskopf'``, ``'maxwellian'``,
            ``'1g+weisskopf'``, ``'1g+maxwellian'``, ``'2g+weisskopf'``,
            ``'2g+maxwellian'``) or an explicit component specification.
        relative_uncertainty : float, optional
            Fallback relative 1-sigma on readings (default 0.05).
        response_uncertainty : float, dict or array, optional
            Relative 1-sigma of response-matrix elements: scalar, per
            detector dict, per-reading vector or full ``(m, n)`` array.
        response_covariance : np.ndarray, optional
            Full covariance of the flattened response matrix.
        n_walkers, n_steps, burn_in : int, optional
            Ensemble size, number of stretch moves and warm-up steps.
        n_response_samples : int, optional
            Number of response-matrix draws to pool (default 1).
        calculate_errors, noise_level, n_montecarlo : optional
            Standard Monte-Carlo uncertainty propagation.
        random_state : int, optional
            Seed for reproducible sampling.
        max_neutron_energy : float, optional
            Restrict the energy grid before unfolding.

        Returns
        -------
        dict
            Standard result dictionary plus ``bayesian_foils_stats`` with
            posterior parameter samples/covariance, credible bands,
            acceptance fraction, autocorrelation time, chi-squared and
            mean spectrum uncertainty ``sigma_phi_ave``.
        """
        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_bayesian_foils_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
            initial_spectrum=initial_spectrum,
            prior_model=prior_model,
            relative_uncertainty=relative_uncertainty,
            response_uncertainty=response_uncertainty,
            response_covariance=response_covariance,
            n_walkers=n_walkers,
            n_steps=n_steps,
            burn_in=burn_in,
            n_response_samples=n_response_samples,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
            noise_model=noise_model,
            measurement_time=measurement_time,
            reading_uncertainties=reading_uncertainties,
            reading_covariance=reading_covariance,
        )
        return self._expand_result(result, mask, readings)

    def bayesian_foils_sensitivity(
        self,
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

        Every combination is unfolded on a conservatively rebinned
        detector and scored with reduced chi-squared (with the paper's
        ``1/(m - p)`` penalty) and mean relative spectrum uncertainty.
        Returns ``{'runs': [...], 'best': <index or None>}``.
        """
        return _bayesian_foils_sensitivity(
            self,
            self._validate_readings(readings),
            prior_models=prior_models,
            group_structures=group_structures,
            relative_uncertainty=relative_uncertainty,
            response_uncertainty=response_uncertainty,
            n_walkers=n_walkers,
            n_steps=n_steps,
            burn_in=burn_in,
            n_response_samples=n_response_samples,
            random_state=random_state,
            max_neutron_energy=max_neutron_energy,
            reading_uncertainties=reading_uncertainties,
        )

    def unfold_bayesian_parametric(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        sigma: float = 0.02,
        n_samples: int = 1000,
        burn_in: int = 200,
        proposal_scale: float = 0.1,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using Bayesian parametric method.

        Uses Bayesian inference with MCMC sampling to estimate spectral
        parameters and quantify uncertainty.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess (unused).
        sigma : float, optional
            Measurement uncertainty (default: 0.02).
        n_samples : int, optional
            Number of MCMC samples (default: 1000).
        burn_in : int, optional
            Burn-in samples (default: 200).
        proposal_scale : float, optional
            Proposal scale (default: 0.1).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_bayesian_parametric_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            sigma=sigma,
            n_samples=n_samples,
            burn_in=burn_in,
            proposal_scale=proposal_scale,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_parametric(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        initial_params: dict[str, float] | None = None,
        method: str = "leastsq",
        optimizer: str = "lmfit",
        alpha: float = 1e-4,
        alpha_auto: bool = False,
        solver_backend: str = "auto",
        max_iter: int = 50,
        tol: float = 1e-6,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using the FRUIT-based parametric method.

        Uses the three-component parameterization from Bedogni FRUIT /
        Pyshkina B3S: thermal (Maxwellian), epithermal (1/E with
        exponential cutoffs), and fast (power-law x exponential).

        The ``optimizer`` parameter selects the backend:

        * ``"lmfit"``     -- classic lmfit least-squares (default).
        * ``"cvxpy"``     -- sequential QP via cvxpy (SQP).
        * ``"qpsolvers"`` -- sequential QP via qpsolvers (SQP).
        * ``"combined"``  -- lmfit first, then QP refinement.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess (unused in parametric method).
        initial_params : Optional[Dict[str, float]], optional
            Initial parameter values for the parametric model.
            Keys: b, beta_prime, alpha, beta, P_th, P_epi.
        method : str, optional
            lmfit solver method (default: "leastsq").
        optimizer : str, optional
            Backend optimizer (default: "lmfit").
        alpha : float, optional
            Regularization weight for QP-based optimizers (default: 1e-4).
        alpha_auto : bool, optional
            If True, select alpha automatically via GCV for the lmfit
            optimizer (default: False).
        solver_backend : str, optional
            QP solver backend: "auto", "cvxpy", "cvxpy:ECOS",
            "qpsolvers", "qpsolvers:osqp", etc. (default: "auto").
        max_iter : int, optional
            Max SQP iterations (default: 50).
        tol : float, optional
            Convergence tolerance for SQP (default: 1e-6).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_parametric_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            initial_params=initial_params,
            method=method,
            optimizer=optimizer,
            alpha=alpha,
            alpha_auto=alpha_auto,
            solver_backend=solver_backend,
            max_iter=max_iter,
            tol=tol,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_parametric2(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        optimizer: str = "grid",
        b_range: tuple[float, float, int] = (0.5, 2.0, 5),
        Tf_range: tuple[float, float, int] = (0.5, 10.0, 5),
        c_range: tuple[float, float, int] = (0.5, 3.0, 4),
        alpha: float = 1e-4,
        solver_backend: str = "auto",
        max_iter_qp: int = 50,
        tol_qp: float = 1e-6,
        noise_level: float = 0.05,
        max_iter: int = 200,
        tol_chi2: float = 1.0,
        calculate_errors: bool = False,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using the BON95 parametric method.

        Uses the four-component parameterization from Sannikov BON95:
        thermal (Maxwellian), epithermal (1/E), intermediate, and
        fast (evaporation/cascade) components. After parametric fitting,
        the result is refined by directed-divergence iterations.

        The ``optimizer`` parameter selects the parametric fit backend:

        * ``"grid"``      -- grid search + NLS (default, no extra deps).
        * ``"cvxpy"``     -- SQP via cvxpy.
        * ``"qpsolvers"`` -- SQP via qpsolvers.
        * ``"combined"``  -- grid search + SQP refinement.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess (unused in parametric method).
        optimizer : str
            Parametric fit optimizer (default: "grid").
        b_range : tuple
            Grid range for b: (min, max, n_points). Used by "grid"/"combined".
        Tf_range : tuple
            Grid range for Tf (MeV): (min, max, n_points). Used by "grid"/"combined".
        c_range : tuple
            Grid range for c: (min, max, n_points). Used by "grid"/"combined".
        alpha : float
            Tikhonov regularization for SQP (default: 1e-4).
        solver_backend : str
            QP backend for SQP (default: "auto").
        max_iter_qp : int
            Max SQP iterations (default: 50).
        tol_qp : float
            SQP convergence tolerance (default: 1e-6).
        noise_level : float
            Relative uncertainty for measurements (default: 0.05 = 5%).
        max_iter : int
            Max directed-divergence iterations (default: 200).
        tol_chi2 : float
            Chi-squared convergence threshold (default: 1.0).
        calculate_errors : bool
            Calculate Monte-Carlo errors (default: False).
        n_montecarlo : int
            Number of Monte-Carlo samples (default: 100).
        save_result : bool
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.
        max_neutron_energy : float, optional
            Upper energy cutoff in MeV. Bins above this energy are excluded
            from the unfolding and set to zero in the returned spectrum.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """
        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_parametric2_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            optimizer=optimizer,
            b_range=b_range,
            Tf_range=Tf_range,
            c_range=c_range,
            alpha=alpha,
            solver_backend=solver_backend,
            max_iter_qp=max_iter_qp,
            tol_qp=tol_qp,
            noise_level=noise_level,
            max_iter=max_iter,
            tol_chi2=tol_chi2,
            calculate_errors=calculate_errors,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_eki(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        n_ensemble: int = 50,
        n_iterations: int = 50,
        regularization: float = 1e-4,
        inflation: float = 1.02,
        noise_std: float | None = None,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using Ensemble Kalman Inversion (EKI).

        Approximates the Bayesian posterior without MCMC by propagating an
        ensemble of particles through the forward model and updating via
        the Kalman gain equation (Iglesias et al., 2013).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess (centre of the ensemble).
        n_ensemble : int, optional
            Number of ensemble members (default: 50).
        n_iterations : int, optional
            Number of EKI iterations (default: 50).
        regularization : float, optional
            Regularization for covariance stability (default: 1e-4).
        inflation : float, optional
            Covariance inflation factor (default: 1.02).
        noise_std : float, optional
            Measurement noise std (default: None = auto).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.
        max_neutron_energy : float, optional
            Maximum neutron energy cutoff.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_eki_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            n_ensemble=n_ensemble,
            n_iterations=n_iterations,
            regularization=regularization,
            inflation=inflation,
            noise_std=noise_std,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def plot_response_functions(
        self,
        save_to: str | None = None,
        show: bool = True,
        dpi: int = 300,
        bbox_inches: str = "tight",
        **savefig_kwargs,
    ) -> None:
        """Plot all detector response functions."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 1, figsize=(10, 6))

        for name in self.detector_names:
            ax.plot(self.E_MeV, self.sensitivities[name], label=name)

        ax.set_xlabel("Energy, MeV")
        ax.set_ylabel("Response, cmВІ")
        ax.set_xscale("log")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_title("Response functions of the detector")

        self._save_figure(fig, save_to, dpi, bbox_inches, **savefig_kwargs)

        if show:
            plt.show()
        plt.close(fig)

    def plot_with_uncertainty(
        self,
        result: dict[str, Any],
        reference_spectrum: dict[str, np.ndarray] | None = None,
        save_to: str | None = None,
        show: bool = True,
        **plot_kwargs,
    ) -> tuple["Any", "Any"]:
        """Plot unfolded spectrum with uncertainty range.

        Parameters
        ----------
        result : Dict[str, Any]
            Unfolding result dictionary containing 'energy', 'spectrum',
            and optionally 'spectrum_uncert_min', 'spectrum_uncert_max',
            'spectrum_uncert_std'.
        reference_spectrum : Dict[str, np.ndarray], optional
            Reference spectrum with 'E_MeV' and 'Phi' keys.
        save_to : str, optional
            Path to save figure.
        show : bool, optional
            Call plt.show() (default: True).
        **plot_kwargs : dict
            Additional keyword arguments for plotting.

        Returns
        -------
        Tuple[plt.Figure, plt.Axes]
            Figure and axes objects.
        """
        E_MeV = result.get("energy", self.E_MeV)
        spectrum = result.get("spectrum", np.zeros_like(E_MeV))
        uncert_min = result.get("spectrum_uncert_min")
        uncert_max = result.get("spectrum_uncert_max")
        uncert_std = result.get("spectrum_uncert_std")

        return plot_with_uncertainty(
            E_MeV=E_MeV,
            spectrum=spectrum,
            uncert_min=uncert_min,
            uncert_max=uncert_max,
            uncert_std=uncert_std,
            reference_spectrum=reference_spectrum,
            save_to=save_to,
            show=show,
            **plot_kwargs,
        )

    def compare_regularization_methods(
        self,
        readings: dict[str, float],
        noise_var: float | None = None,
        plot: bool = False,
        plot_path: str | None = None,
    ) -> dict[str, Any]:
        """Compare regularization selection methods for given readings.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        noise_var : float, optional
            Noise variance for discrepancy principle.
        plot : bool, optional
            If True, generate comparison plot.
        plot_path : str, optional
            Path to save the plot.

        Returns
        -------
        Dict[str, Any]
            Comparison results.
        """
        readings = self._validate_readings(readings)
        A, b, _ = self._build_system(readings)
        return compare_reg_util(
            A, b, noise_var=noise_var, plot=plot, plot_path=plot_path
        )

    def randomization_experiment(
        self,
        readings: dict[str, float],
        noise_var: float | None = None,
        n_samples: int = 10,
        rseed: int = 0,
        methods: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run randomization experiments for given readings.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        noise_var : float, optional
            Noise variance for generating perturbed measurements.
        n_samples : int, optional
            Number of random samples for each method, default 10.
        rseed : int, optional
            Random seed for reproducibility, default 0.
        methods : list of str, optional
            List of methods to run: 'lcurve', 'dp', 'gcv', 'lcurve_full'.

        Returns
        -------
        Dict[str, Any]
            Randomization experiment results.
        """
        readings = self._validate_readings(readings)
        A, b, _ = self._build_system(readings)
        return rand_exp_util(
            A,
            b,
            noise_var=noise_var,
            n_samples=n_samples,
            rseed=rseed,
            methods=methods,
        )

    def compare(
        self,
        *spectra: Any,
        metrics: str | list[str] | None = None,
        labels: list[str] | None = None,
        readings1: np.ndarray | None = None,
        readings2: np.ndarray | None = None,
        response_matrix: np.ndarray | None = None,
        plot: bool = False,
        save_to: str | None = None,
        dpi: int = 300,
        figsize: tuple[int, int] = (14, 5),
        return_fig: bool = False,
        **plot_kwargs,
    ) -> (
        dict[str, float]
        | pd.DataFrame
        | tuple[dict[str, float] | pd.DataFrame, Any, Any]
    ):
        """Compare two or more spectra using comparison metrics.

        Each spectrum can be provided as:
        - np.ndarray of length matching ``self.n_energy_bins``
        - dict with a ``'spectrum'`` key (e.g. an unfolding result)
        - result dictionary returned by any ``unfold_*`` method

        When the energy grid is available, EURADOS-style metrics (dose
        differences, peak errors, log-lethargy correlation, etc.) are
        computed automatically.

        Parameters
        ----------
        *spectra : np.ndarray or dict
            Two or more spectra to compare.
        metrics : str, list of str, or None
            Metric(s) to compute. If None, all metrics are used.
        labels : list of str, optional
            Labels for each spectrum. Required for 3+ spectra.
        readings1, readings2 : np.ndarray, optional
            Measured readings for response-matrix consistency check.
            If a spectrum is a result dict containing ``'readings'``,
            those values are used as a fallback.
        response_matrix : np.ndarray, optional
            Response matrix for the consistency check.  If a spectrum is
            a result dict containing ``'response_matrix'``, that value is
            used as a fallback.
        plot : bool, optional
            If True, generate a comparison figure with spectra overlay
            and metric bar chart.
        save_to : str, optional
            Path to save the figure (png/jpg/eps/pdf).
        dpi : int, optional
            Figure DPI (default: 300).
        figsize : tuple, optional
            Figure size (default: (14, 5)).
        return_fig : bool, optional
            If True, return (result, fig, ax) tuple.
        **plot_kwargs : dict
            Additional keyword arguments passed to matplotlib/seaborn plots.

        Returns
        -------
        dict or pd.DataFrame or tuple
            If two spectra: dict {metric: value}.
            If three or more: pd.DataFrame with metrics as rows and
            comparison pairs as columns.
            If return_fig=True: (result, fig, ax).
        """
        from ..utils.comparison import compare_spectra

        parsed = []
        extra_readings = [None, None]
        extra_rm = [None, None]
        _meta_keys = {
            "E_MeV",
            "energy",
            "readings",
            "response_matrix",
            "effective_readings",
            "doserates",
            "spectrum_uncert_min",
            "spectrum_uncert_max",
            "spectrum_uncert_std",
            "spectrum_uncert_mean",
        }
        for i, s in enumerate(spectra):
            if isinstance(s, dict):
                if "spectrum" in s:
                    parsed.append(np.asarray(s["spectrum"], dtype=float))
                else:
                    spectrum_key = None
                    if "Phi" in s:
                        spectrum_key = "Phi"
                    else:
                        for key in s:
                            if key not in _meta_keys and isinstance(
                                s[key], (np.ndarray, list, tuple)
                            ):
                                spectrum_key = key
                                break
                    if spectrum_key is not None:
                        parsed.append(np.asarray(s[spectrum_key], dtype=float))
                    else:
                        raise ValueError(
                            f"Spectrum {i} is a dict but has no recognizable "
                            f"spectrum key. Available keys: {list(s.keys())}"
                        )
                if i < 2:
                    if readings1 is None and "readings" in s and i == 0:
                        extra_readings[0] = np.asarray(s["readings"], dtype=float)
                    if readings2 is None and "readings" in s and i == 1:
                        extra_readings[1] = np.asarray(s["readings"], dtype=float)
                    if response_matrix is None and "response_matrix" in s:
                        extra_rm[i] = np.asarray(s["response_matrix"], dtype=float)
            elif isinstance(s, np.ndarray):
                if s.ndim != 1:
                    raise ValueError(f"Spectrum {i} must be 1-D, got shape {s.shape}")
                parsed.append(s)
            else:
                raise TypeError(f"Spectrum {i} must be ndarray or dict, got {type(s)}")

        if len(parsed) < 2:
            raise ValueError("At least two spectra required for comparison")

        n_bins = self.n_energy_bins
        for i, s in enumerate(parsed):
            if len(s) != n_bins:
                raise ValueError(
                    f"Spectrum {i} has {len(s)} bins, expected {n_bins} "
                    f"(matching detector energy grid)"
                )

        # Default labels
        if labels is None:
            if len(parsed) == 2:
                labels = ["Reference", "Comparison"]
            else:
                labels = [f"Spectrum {i}" for i in range(len(parsed))]
        if len(labels) != len(parsed):
            raise ValueError(f"Expected {len(parsed)} labels, got {len(labels)}")

        # Resolve readings / response_matrix for EURADOS metrics
        r1 = readings1 if readings1 is not None else extra_readings[0]
        r2 = readings2 if readings2 is not None else extra_readings[1]
        rm = (
            response_matrix
            if response_matrix is not None
            else (extra_rm[0] if extra_rm[0] is not None else extra_rm[1])
        )
        use_energy = self.E_MeV
        use_cc = self._get_interpolated_cc()

        # Single-pair comparison
        if len(parsed) == 2:
            result = compare_spectra(
                parsed[0],
                parsed[1],
                metrics=metrics,
                energy=use_energy,
                cc_icrp116=use_cc,
                readings1=r1,
                readings2=r2,
                response_matrix=rm,
            )
        else:
            pairs = {}
            ref = parsed[0]
            for i in range(1, len(parsed)):
                key = f"{labels[0]} vs {labels[i]}"
                pairs[key] = compare_spectra(
                    ref,
                    parsed[i],
                    metrics=metrics,
                    energy=use_energy,
                    cc_icrp116=use_cc,
                    readings1=r1,
                    readings2=r2,
                    response_matrix=rm,
                )
            result_df = pd.DataFrame(pairs)
            result = result_df

        # Plotting
        fig = ax_left = ax_right = None
        if plot:
            import matplotlib.pyplot as plt
            import seaborn as sns

            fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=figsize)

            # Left: spectra overlay
            colors = sns.color_palette("husl", n_colors=len(parsed))
            for i, s in enumerate(parsed):
                ax_left.semilogy(
                    self.E_MeV,
                    np.maximum(s, 1e-20),
                    label=labels[i],
                    color=colors[i],
                    **plot_kwargs,
                )
            ax_left.set_xlabel("Energy, MeV")
            ax_left.set_ylabel("Fluence per unit lethargy, F(E)E")
            ax_left.set_xscale("log")
            ax_left.legend(fontsize=8)
            ax_left.grid(True, which="both", alpha=0.3)
            ax_left.set_title("Spectra comparison")

            # Right: metric bar chart
            if isinstance(result, dict):
                plot_data = result
                title = "Comparison metrics"
            else:
                plot_data = result.iloc[:, 0].to_dict()
                title = f"Comparison metrics ({labels[0]} vs {labels[1]})"

            if plot_data:
                names = list(plot_data.keys())
                values = list(plot_data.values())
                colors_bars = sns.color_palette("viridis", n_colors=len(names))
                bars = ax_right.barh(names, values, color=colors_bars)
                ax_right.axvline(x=0, color="gray", linestyle="--", linewidth=0.5)
                ax_right.set_xlabel("Metric value")
                ax_right.set_title(title)
                ax_right.grid(True, axis="x", alpha=0.3)

                # Annotate bars
                for patch, val in zip(bars, values):
                    if val != 0:
                        lbl = f"{val:.4f}"
                        ax_right.text(
                            val,
                            patch.get_y() + patch.get_height() / 2,
                            lbl,
                            va="center",
                            ha="left" if val > 0 else "right",
                            fontsize=7,
                        )

            fig.tight_layout()

            if save_to is not None:
                self._save_figure(fig, save_to, dpi=dpi)
                plt.close(fig)

        if return_fig:
            return result, fig, ax_left, ax_right
        return result

    # ==================================================================
    # Optimization-course methods (MIPT OPTIMIZATION-METHODS-COURSE)
    # ==================================================================

    def unfold_pgd(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int = 1000,
        tolerance: float = 1e-6,
        regularization: float = 0.0,
        constraint: str = "nonnegative",
        total_fluence: float | None = None,
        x_max: float = np.inf,
        backtracking: bool = False,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        variance_reduction: str = "none",
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using projected gradient descent.

        Solves ``min 1/2||Ax-b||^2 + reg/2||x||^2`` with the iterates
        projected onto the constraint set at every step ('nonnegative',
        'box' or 'simplex'); the simplex option keeps the total fluence
        exactly fixed.  A duality-gap certificate (Lagrange duality /
        KKT diagnostics) is appended to the result as ``duality_gap``.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess.
        max_iterations : int, optional
            Maximum iterations (default: 1000).
        tolerance : float, optional
            Relative change tolerance (default: 1e-6).
        regularization : float, optional
            Tikhonov regularization strength (default: 0.0).
        constraint : str, optional
            ``'nonnegative'``, ``'box'`` or ``'simplex'`` (default:
            'nonnegative').
        total_fluence : Optional[float], optional
            Total fluence for the simplex constraint.
        x_max : float, optional
            Upper bound for the box constraint (default: inf).
        backtracking : bool, optional
            Use Armijo backtracking (default: False).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        variance_reduction : str, optional
            MC variance reduction: 'none', 'antithetic', 'control', 'both'.
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.
        max_neutron_energy : Optional[float], optional
            Restrict the energy grid to bins below this energy.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """
        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_pgd_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            tolerance=tolerance,
            regularization=regularization,
            constraint=constraint,
            total_fluence=total_fluence,
            x_max=x_max,
            backtracking=backtracking,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            variance_reduction=variance_reduction,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_speckit(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int = 1000,
        tolerance: float = 1e-6,
        learning_rate: float | None = None,
        smoothness_lambda: float = 0.01,
        chi_square_stop: bool = True,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        variance_reduction: str = "none",
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum by gradient descent with log-smoothness.

        Minimises a least-squares data term plus a log-smoothness
        regulariser ``lambda * mean(diff(log x)^2)`` by gradient descent
        with backtracking line search.  The method is the one used by
        SpecKit, made a little more robust (full gradient, monotone
        backtracking, chi-square stopping in the natural sum-of-squares
        scale).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess.
        max_iterations : int, optional
            Maximum number of gradient steps (default: 1000).
        tolerance : float, optional
            Relative-change convergence tolerance (default: 1e-6).
        learning_rate : Optional[float], optional
            Initial step size; estimated automatically if None.
        smoothness_lambda : float, optional
            Weight of the log-smoothness regulariser (default: 0.01).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        variance_reduction : str, optional
            MC variance reduction: 'none', 'antithetic', 'control', 'both'.
        save_result : bool, optional
            Save result to history (default: False).
        random_state : Optional[int], optional
            Random seed for reproducibility.
        max_neutron_energy : Optional[float], optional
            Restrict the energy grid to bins below this energy.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """
        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_speckit_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
            reading_uncertainties=reading_uncertainties,
            reading_covariance=reading_covariance,
            noise_model=noise_model,
            measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            tolerance=tolerance,
            learning_rate=learning_rate,
            smoothness_lambda=smoothness_lambda,
            chi_square_stop=chi_square_stop,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            variance_reduction=variance_reduction,
            save_result=save_result,
            random_state=random_state,
        )
        return self._expand_result(result, mask, readings)

    def unfold_mirror_descent(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int = 2000,
        tolerance: float = 1e-8,
        mirror_map: str = "entropy",
        step_size: float | None = None,
        total_fluence: float | None = None,
        regularization: float = 0.0,
        p: float = 3.0,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        variance_reduction: str = "none",
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using mirror descent.

        Bregman-geometry descent: the 'entropy' mirror map yields
        multiplicative updates generalizing MLEM/GRAVEL/SAND-II and keeps
        the total fluence constant; 'log', 'l2' and 'pnorm' maps give other
        non-negative geometries.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess (strictly positive for 'entropy'/'log').
        max_iterations : int, optional
            Maximum iterations (default: 2000).
        tolerance : float, optional
            Relative change tolerance (default: 1e-8).
        mirror_map : str, optional
            ``'entropy'``, ``'log'``, ``'l2'`` or ``'pnorm'``
            (default: 'entropy').
        step_size : Optional[float], optional
            Mirror step; golden-section line search when None.
        total_fluence : Optional[float], optional
            Simplex level for the entropy map.
        regularization : float, optional
            Tikhonov regularization strength (default: 0.0).
        p : float, optional
            Order of the p-norm mirror map (default: 3.0).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        variance_reduction : str, optional
            MC variance reduction: 'none', 'antithetic', 'control', 'both'.
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.
        max_neutron_energy : Optional[float], optional
            Restrict the energy grid to bins below this energy.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """
        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_mirror_descent_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            tolerance=tolerance,
            mirror_map=mirror_map,
            step_size=step_size,
            total_fluence=total_fluence,
            regularization=regularization,
            p=p,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            variance_reduction=variance_reduction,
            random_state=random_state,
            save_result=save_result,
        )
        return self._expand_result(result, mask, readings)

    def unfold_frank_wolfe(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        total_fluence: float | None = None,
        max_iterations: int = 1000,
        tolerance: float = 1e-8,
        away_steps: bool = True,
        line_search: str = "exact",
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        variance_reduction: str = "none",
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using the Frank-Wolfe algorithm.

        Conditional-gradient method on the fluence simplex: each iteration
        solves a linear minimization oracle (single active bin) and moves a
        fraction towards it; the total fluence is preserved exactly.
        Optional Wolfe away-steps reduce zig-zagging near the optimum.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess (projected onto the simplex).
        total_fluence : Optional[float], optional
            Simplex level F; estimated from a uniform fit when None.
        max_iterations : int, optional
            Maximum iterations (default: 1000).
        tolerance : float, optional
            Frank-Wolfe gap tolerance (default: 1e-8).
        away_steps : bool, optional
            Use Wolfe away-steps (default: True).
        line_search : str, optional
            ``'exact'`` or ``'backtracking'`` (default: 'exact').
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        variance_reduction : str, optional
            MC variance reduction: 'none', 'antithetic', 'control', 'both'.
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.
        max_neutron_energy : Optional[float], optional
            Restrict the energy grid to bins below this energy.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """
        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_frank_wolfe_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            total_fluence=total_fluence,
            max_iterations=max_iterations,
            tolerance=tolerance,
            away_steps=away_steps,
            line_search=line_search,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            variance_reduction=variance_reduction,
            random_state=random_state,
            save_result=save_result,
        )
        return self._expand_result(result, mask, readings)

    def unfold_admm(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int = 500,
        tolerance: float = 1e-6,
        l1_penalty: float = 0.0,
        tv_penalty: float = 0.0,
        rho: float | None = None,
        adaptive_rho: bool = True,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        variance_reduction: str = "none",
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using consensus ADMM.

        Splits the L1/TV-regularized NNLS problem into an exact NNLS
        x-update (non-negativity enforced at every iteration), soft-
        thresholding z-updates and dual ascent; ``rho`` is adapted
        automatically (Boyd et al., sec. 3.4.1).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess.
        max_iterations : int, optional
            Maximum outer iterations (default: 500).
        tolerance : float, optional
            Relative change tolerance (default: 1e-6).
        l1_penalty : float, optional
            L1 (sparsity) penalty weight (default: 0.0).
        tv_penalty : float, optional
            Total-variation penalty weight (default: 0.0).
        rho : Optional[float], optional
            ADMM penalty parameter (auto when None).
        adaptive_rho : bool, optional
            Adapt rho every 10 iterations (default: True).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        variance_reduction : str, optional
            MC variance reduction: 'none', 'antithetic', 'control', 'both'.
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.
        max_neutron_energy : Optional[float], optional
            Restrict the energy grid to bins below this energy.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """
        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_admm_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            tolerance=tolerance,
            l1_penalty=l1_penalty,
            tv_penalty=tv_penalty,
            rho=rho,
            adaptive_rho=adaptive_rho,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            variance_reduction=variance_reduction,
            random_state=random_state,
            save_result=save_result,
        )
        return self._expand_result(result, mask, readings)

    def unfold_lbfgsb(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int = 500,
        tolerance: float = 1e-8,
        regularization: float = 0.0,
        smoothness: float = 0.0,
        x_min: float = 0.0,
        x_max: float = np.inf,
        lbfgs_history: int = 10,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        variance_reduction: str = "none",
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using the L-BFGS-B quasi-Newton method.

        Limited-memory BFGS with box bounds minimizes the smooth Tikhonov
        objective with analytic gradients; ``smoothness`` adds a
        second-difference (curvature) penalty against oscillations.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess.
        max_iterations : int, optional
            Maximum iterations (default: 500).
        tolerance : float, optional
            Gradient-norm stopping tolerance (default: 1e-8).
        regularization : float, optional
            Tikhonov (L2) regularization strength (default: 0.0).
        smoothness : float, optional
            Second-difference penalty weight (default: 0.0).
        x_min : float, optional
            Lower bound (default: 0.0).
        x_max : float, optional
            Upper bound (default: inf).
        lbfgs_history : int, optional
            L-BFGS memory (default: 10).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        variance_reduction : str, optional
            MC variance reduction: 'none', 'antithetic', 'control', 'both'.
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.
        max_neutron_energy : Optional[float], optional
            Restrict the energy grid to bins below this energy.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """
        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_lbfgsb_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            tolerance=tolerance,
            regularization=regularization,
            smoothness=smoothness,
            x_min=x_min,
            x_max=x_max,
            lbfgs_history=lbfgs_history,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            variance_reduction=variance_reduction,
            random_state=random_state,
            save_result=save_result,
        )
        return self._expand_result(result, mask, readings)

    def unfold_coordinate_descent(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int = 2000,
        tolerance: float = 1e-8,
        l1_penalty: float = 0.0,
        l2_penalty: float = 0.0,
        selection: str = "cyclic",
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        variance_reduction: str = "none",
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using coordinate descent.

        Exact closed-form coordinate minimization of the NNLS objective
        with optional L1/L2 penalties; O(m) per coordinate via a running
        residual, cyclic or random coordinate order.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess.
        max_iterations : int, optional
            Maximum sweeps (default: 2000).
        tolerance : float, optional
            Relative change tolerance (default: 1e-8).
        l1_penalty : float, optional
            L1 penalty weight (default: 0.0).
        l2_penalty : float, optional
            Ridge penalty weight (default: 0.0).
        selection : str, optional
            ``'cyclic'`` or ``'random'`` (default: 'cyclic').
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        variance_reduction : str, optional
            MC variance reduction: 'none', 'antithetic', 'control', 'both'.
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed (also used by 'random' selection).
        max_neutron_energy : Optional[float], optional
            Restrict the energy grid to bins below this energy.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """
        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_coordinate_descent_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            tolerance=tolerance,
            l1_penalty=l1_penalty,
            l2_penalty=l2_penalty,
            selection=selection,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            variance_reduction=variance_reduction,
            random_state=random_state,
            save_result=save_result,
        )
        return self._expand_result(result, mask, readings)

    def unfold_subgradient(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int = 3000,
        tolerance: float = 1e-8,
        l1_penalty: float = 0.0,
        tv_penalty: float = 0.0,
        step_policy: str = "diminishing",
        step_size: float = 1.0,
        decay: float = 1.0,
        polyak_margin: float = 0.05,
        calculate_errors: bool = False,
        noise_level: float = 0.01,
        n_montecarlo: int = 100,
        variance_reduction: str = "none",
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using projected subgradient descent.

        Nonsmooth L1/TV penalties handled natively via subgradients with
        Polyak / diminishing / fixed step-size policies; the best iterate
        by objective value is returned.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess.
        max_iterations : int, optional
            Maximum iterations (default: 3000).
        tolerance : float, optional
            Relative change tolerance (default: 1e-8).
        l1_penalty : float, optional
            L1 penalty weight (default: 0.0).
        tv_penalty : float, optional
            TV penalty weight (default: 0.0).
        step_policy : str, optional
            ``'polyak'``, ``'diminishing'`` or ``'fixed'``
            (default: 'diminishing').
        step_size : float, optional
            Base step size (default: 1.0).
        decay : float, optional
            Diminishing-step decay rate (default: 1.0).
        polyak_margin : float, optional
            Relative margin for the Polyak optimal-value estimate
            (default: 0.05).
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        noise_level : float, optional
            Noise level for Monte-Carlo (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        variance_reduction : str, optional
            MC variance reduction: 'none', 'antithetic', 'control', 'both'.
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.
        max_neutron_energy : Optional[float], optional
            Restrict the energy grid to bins below this energy.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """
        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_subgradient_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            tolerance=tolerance,
            l1_penalty=l1_penalty,
            tv_penalty=tv_penalty,
            step_policy=step_policy,
            step_size=step_size,
            decay=decay,
            polyak_margin=polyak_margin,
            calculate_errors=calculate_errors,
            noise_level=noise_level,
            n_montecarlo=n_montecarlo,
            variance_reduction=variance_reduction,
            random_state=random_state,
            save_result=save_result,
        )
        return self._expand_result(result, mask, readings)

    def unfold_extragradient(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        max_iterations: int = 2000,
        tolerance: float = 1e-8,
        noise_level: float = 0.02,
        step_size: float | None = None,
        calculate_errors: bool = False,
        mc_noise_level: float = 0.01,
        n_montecarlo: int = 100,
        variance_reduction: str = "none",
        save_result: bool = False,
        random_state: int | None = None,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum using Korpelevich's extragradient.

        Solves the robust saddle formulation ``min_{x>=0} 1/2||Ax-b||^2 +
        delta*||Ax-b||_2`` (guarding against measurement noise of L2 norm
        up to ``delta = noise_level * ||b||_2``) via its bilinear saddle
        form with the two-step extragradient scheme.

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Initial spectrum guess.
        max_iterations : int, optional
            Maximum iterations (default: 2000).
        tolerance : float, optional
            Relative change tolerance (default: 1e-8).
        noise_level : float, optional
            Relative noise-ball radius (default: 0.02).
        step_size : Optional[float], optional
            Extragradient step; auto from the Lipschitz bound when None.
        calculate_errors : bool, optional
            Calculate Monte-Carlo errors (default: False).
        mc_noise_level : float, optional
            Noise level for Monte-Carlo uncertainty (default: 0.01).
        n_montecarlo : int, optional
            Number of Monte-Carlo samples (default: 100).
        variance_reduction : str, optional
            MC variance reduction: 'none', 'antithetic', 'control', 'both'.
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.
        max_neutron_energy : Optional[float], optional
            Restrict the energy grid to bins below this energy.

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary.
        """
        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_extragradient_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            max_iterations=max_iterations,
            tolerance=tolerance,
            noise_level=noise_level,
            step_size=step_size,
            calculate_errors=calculate_errors,
            mc_noise_level=mc_noise_level,
            n_montecarlo=n_montecarlo,
            variance_reduction=variance_reduction,
            random_state=random_state,
            save_result=save_result,
        )
        return self._expand_result(result, mask, readings)
    def unfold_cuqi(
        self,
        readings: dict[str, float],
        initial_spectrum: np.ndarray | None = None,
        sampler: str = "pcn",
        noise_level: float = 0.05,
        prior: str = "gmrf",
        gmrf_order: int = 1,
        lengthscale: float = 3.0,
        prec: float = 1.0,
        hierarchical: bool | None = None,
        delta_alpha: float = 1.0,
        delta_beta: float = 1e-4,
        n_samples: int = 2000,
        n_burnin: int = 1000,
        thin: int = 1,
        chains: int = 2,
        scale: float = 0.05,
        max_depth: int = 8,
        step_size: float | None = None,
        credible_level: float = 95.0,
        calculate_errors: bool = False,
        mc_noise_level: float = 0.01,
        n_montecarlo: int = 100,
        save_result: bool = False,
        random_state: int | None = None,
        progressbar: bool = False,
        max_neutron_energy: float | None = None,
        reading_uncertainties: dict[str, float] | np.ndarray | None = None,
        reading_covariance: np.ndarray | None = None,
        noise_model: str = "gaussian",
        measurement_time: float | None = None,
    ) -> dict[str, Any]:
        """Unfold neutron spectrum with CUQIpy Bayesian samplers.

        Full Bayesian unfolding powered by `CUQIpy
        <https://github.com/CUQI-DTU/CUQIpy>`_ (Computational Uncertainty
        Quantification for Inverse Problems, DTU).  The spectrum is modelled
        on the log scale with a smoothness prior (GMRF or Ornstein-Uhlenbeck
        Gaussian) anchored on a data-driven center, and the posterior is
        explored with one of the CUQIpy samplers:

        - ``'pcn'``   : Preconditioned Crank-Nicolson
        - ``'cwmh'``  : Component-wise Metropolis-Hastings
        - ``'ula'``   : Unadjusted Langevin algorithm
        - ``'mala'``  : Metropolis-adjusted Langevin algorithm
        - ``'nuts'``  : No-U-Turn Sampler
        - ``'gibbs'`` / ``'gibbs_nuts'`` : hierarchical Gibbs sampling where
          the GMRF smoothness precision is inferred from the data through a
          conjugate Gamma hyperprior (CUQIpy ``HybridGibbs``)

        The result contains the mean posterior spectrum, per-bin posterior
        standard deviations, 95% (configurable) HPD credible intervals and
        convergence diagnostics (ESS, R-hat, acceptance rate) under
        ``result['cuqi_stats']``.

        Requires the optional ``cuqipy`` package (``pip install bssunfold[cuqi]``
        or ``pip install cuqipy``).

        Parameters
        ----------
        readings : Dict[str, float]
            Detector readings.
        initial_spectrum : Optional[np.ndarray], optional
            Prior center guess for the spectrum. When None, the non-negative
            least-squares solution of ``A @ x = b`` is used as the prior center.
        sampler : str, optional
            CUQIpy sampler (default: ``'pcn'``).
        noise_level : float, optional
            Relative likelihood noise scale (default: 0.05).
        prior : str, optional
            Log-spectrum prior: ``'gmrf'`` (default) or ``'ou'``.
        gmrf_order : int, optional
            GMRF operator order, 1 or 2 (default: 1); higher is smoother.
        lengthscale : float, optional
            OU correlation length in energy bins (default: 3.0).
        prec : float, optional
            Fixed prior precision scale (default: 1.0); inferred from the
            data by the hierarchical Gibbs samplers.
        hierarchical : bool, optional
            Force the hierarchical Gibbs scheme (default: derived from
            ``sampler``).
        delta_alpha : float, optional
            Gamma hyperprior shape for the GMRF precision (default: 1.0).
        delta_beta : float, optional
            Gamma hyperprior rate for the GMRF precision (default: 1e-4).
        n_samples : int, optional
            Posterior samples per chain (default: 2000).
        n_burnin : int, optional
            Warmup iterations per chain (default: 1000).
        thin : int, optional
            Thinning interval (default: 1).
        chains : int, optional
            Number of independent chains (default: 2).
        scale : float, optional
            Proposal step size (default: 0.05).
        max_depth : int, optional
            NUTS maximum tree depth (default: 8).
        step_size : float, optional
            NUTS leapfrog step size (default: None, tuned by CUQIpy).
        credible_level : float, optional
            Credible mass (%) of the HPD interval (default: 95).
        calculate_errors : bool, optional
            Calculate additional Monte-Carlo errors (default: False).
        mc_noise_level : float, optional
            Noise level for the additional Monte-Carlo loop (default: 0.01).
        n_montecarlo : int, optional
            Number of additional Monte-Carlo samples (default: 100).
        save_result : bool, optional
            Save result to history (default: False).
        random_state : int, optional
            Random seed for reproducibility.
        progressbar : bool, optional
            Present for API consistency (default: False).
        max_neutron_energy : Optional[float], optional
            Truncate the response matrices above this energy (MeV).

        Returns
        -------
        Dict[str, Any]
            Unfolding results dictionary. Includes the standard keys
            (``energy``, ``spectrum``, ``effective_readings``, ``residual``,
            ``residual_norm``, ``method``, ``doserates``) plus CUQI-specific
            keys ``spectrum_uncertainty``, ``spectrum_lower``,
            ``spectrum_upper`` and ``cuqi_stats``.

        Raises
        ------
        ImportError
            If CUQIpy is not installed.
        RuntimeError
            If MCMC sampling fails.

        Examples
        --------
        >>> from bssunfold import Detector
        >>> detector = Detector()
        >>> result = detector.unfold_cuqi(
        ...     readings,
        ...     sampler='gibbs_nuts',
        ...     n_samples=1000,
        ...     chains=2,
        ... )
        >>> spectrum = result['spectrum']
        >>> acc = result['cuqi_stats']['acc_rate']

        See Also
        --------
        unfold_mcmc : PyMC/NUTS Bayesian unfolding
        unfold_bayes : Bayesian iterative unfolding (D'Agostini)
        """

        mask = self._max_energy_mask(max_neutron_energy)
        result = unfold_cuqi_impl(
            detector_names=self.detector_names,
            n_energy_bins=int(mask.sum()),
            E_MeV=self.E_MeV[mask],
            sensitivities={k: v[mask] for k, v in self.sensitivities.items()},
            cc_icrp116={k: v[mask] for k, v in self._get_interpolated_cc().items()},
            save_result_callback=self._save_result,
            ln_steps=self.ln_steps[mask],
            readings=readings,
                reading_uncertainties=reading_uncertainties,
                reading_covariance=reading_covariance,
                noise_model=noise_model,
                measurement_time=measurement_time,
            initial_spectrum=initial_spectrum,
            sampler=sampler,
            noise_level=noise_level,
            prior=prior,
            gmrf_order=gmrf_order,
            lengthscale=lengthscale,
            prec=prec,
            hierarchical=hierarchical,
            delta_alpha=delta_alpha,
            delta_beta=delta_beta,
            n_samples=n_samples,
            n_burnin=n_burnin,
            thin=thin,
            chains=chains,
            scale=scale,
            max_depth=max_depth,
            step_size=step_size,
            credible_level=credible_level,
            calculate_errors=calculate_errors,
            mc_noise_level=mc_noise_level,
            n_montecarlo=n_montecarlo,
            save_result=save_result,
            random_state=random_state,
            progressbar=progressbar,
        )
        return self._expand_result(result, mask, readings)
