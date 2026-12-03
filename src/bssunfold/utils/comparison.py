"""Spectrum comparison metrics for bssunfold.

Each function follows single-responsibility principle and operates on
1-D numpy arrays. All metrics are implemented with numpy/scipy only.
"""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "compare_spectra",
    "compare_multiple",
    "kl_divergence",
    "cross_entropy",
    "entropy",
    "entropy_difference_percent",
    "wasserstein_dist",
    "energy_dist",
    "kolmogorov_smirnov_stat",
    "pearson_r",
    "spearman_r",
    "mean_squared_error",
    "root_mean_squared_error",
    "mean_absolute_error",
    "mape",
    "r2_score",
    "max_error",
    "median_absolute_error",
    "cosine_similarity",
    "total_flux",
    "total_flux_ratio",
    "mmd_rbf",
    "chi_squared",
    "weighted_chi2",
    "reduced_chi2",
    "g_test",
    "freeman_tukey",
    "cressie_read",
    "anderson_darling",
    "standardized_mean_difference",
    "wilcoxon_test",
    "mannwhitneyu_test",
    "fluence_difference_percent",
    "energy_group_fluence_diff",
    "dose_difference_percent",
    "fluence_averaged_energy_diff",
    "dose_averaged_energy_diff",
    "fluence_averaged_energy",
    "energy_group_fluence",
    "dose_averaged_energy",
    "ambient_dose_equivalent_rate",
    "spectral_shape_similarity",
    "log_lethargy_correlation",
    "peak_location_error",
    "peak_width_error",
    "dose_weighted_error",
    "response_matrix_consistency",
    # Xu et al. (NIMA 2026, https://doi.org/10.1016/j.nima.2026.172070) metrics
    "relative_flux_error",
    "comprehensive_score",
    "benchmark_unfold_methods",
    "DEFAULT_UNFOLD_BENCHMARK_METRICS",
    "DEFAULT_UNFOLD_BENCHMARK_METHODS",
    "BenchmarkResult",
]

EPS = 1e-15


def _compute_log_steps(energy: np.ndarray) -> np.ndarray:
    """Compute logarithmic energy steps for integration.

    Parameters
    ----------
    energy : np.ndarray
        Energy grid in MeV.

    Returns
    -------
    np.ndarray
        Logarithmic steps (ln(E_{i+1}/E_{i}) approximation).
    """
    try:
        from ..core._numba_jit import NUMBA_AVAILABLE, _compute_log_steps_jit

        if NUMBA_AVAILABLE:
            return _compute_log_steps_jit(np.asarray(energy, dtype=np.float64))
    except ImportError:
        pass

    log_e = np.log10(energy + EPS)
    n = len(energy)
    log_steps = np.zeros(n)
    if n > 1:
        log_steps[0] = log_e[1] - log_e[0]
        log_steps[-1] = log_e[-1] - log_e[-2]
        if n > 2:
            log_steps[1:-1] = (log_e[2:] - log_e[:-2]) / 2.0
    return log_steps * np.log(10)


def _extract_cc_array(
    cc_icrp116: dict[str, np.ndarray] | None,
    energy: np.ndarray,
    preferred_geom: str = "AP",
) -> np.ndarray:
    """Extract a 1D conversion coefficient array from a dict or array.

    If cc_icrp116 is a dict, extracts the preferred geometry key (e.g., "AP").
    If cc_icrp116 is an ndarray, returns it directly.
    If None, returns ones_like(energy).
    """
    if cc_icrp116 is None:
        return np.ones_like(energy)
    if isinstance(cc_icrp116, dict):
        # Try preferred geometry, then any non-E_MeV key
        if preferred_geom in cc_icrp116:
            return np.asarray(cc_icrp116[preferred_geom], dtype=float)
        for key, val in cc_icrp116.items():
            if key != "E_MeV" and key != "_out_of_range_mask":
                return np.asarray(val, dtype=float)
        return np.ones_like(energy)
    return np.asarray(cc_icrp116, dtype=float)


def _get_ade_cc(
    energy: np.ndarray,
    cc_ade: dict[str, np.ndarray] | np.ndarray | None = None,
) -> np.ndarray:
    """Get ICRP-74 ADE (ambient dose equivalent H*(10)) coefficients.

    Interpolates the ICRP-74 operational ADE conversion coefficients onto
    the given energy grid. When ``cc_ade`` is provided it is used directly
    (a dict is reduced via ``_extract_cc_array`` with preferred key ``"ADE"``).
    """
    if cc_ade is None:
        from ..core.dose_calculation import get_coefficients

        cc = get_coefficients("ICRP74_operational")
        e_src = np.asarray(cc["E_MeV"], dtype=float)
        v_src = np.asarray(cc["ADE"], dtype=float)
        e = np.asarray(energy, dtype=float)
        below = e < e_src[0]
        above = e > e_src[-1]
        interp = np.interp(e, e_src, v_src)
        interp[below] = 0.0
        interp[above] = 0.0
        return interp
    if isinstance(cc_ade, dict):
        return _extract_cc_array(
            cc_ade, np.asarray(energy, dtype=float), preferred_geom="ADE"
        )
    return np.asarray(cc_ade, dtype=float)


logger = logging.getLogger(__name__)


def _normalize(p: np.ndarray) -> np.ndarray:
    """Normalize array to a probability distribution."""
    p = np.asarray(p, dtype=float)
    p = np.clip(p, EPS, None)
    return p / np.sum(p)


def _check_same_length(s1: np.ndarray, s2: np.ndarray) -> None:
    if len(s1) != len(s2):
        raise ValueError(
            f"Spectra must have same length, got {len(s1)} and {len(s2)}"
        )


# ─── Flux utility ─────────────────────────────────────────────────


def total_flux(s: np.ndarray) -> float:
    """Total flux (integral under spectrum curve).

    For discrete spectra equally spaced in lethargy, this is simply
    the sum of the bin values.
    """
    return float(np.sum(np.asarray(s, dtype=float)))


# ─── Entropy-based ────────────────────────────────────────────────
#
# NOTE: KL divergence, cross-entropy, Wasserstein distance, etc. treat the
# normalized spectra as *probability distributions over energy bins*. For
# deterministic unfolded vectors they are descriptive dissimilarity
# measures; their information-theoretic/probabilistic interpretation
# (likelihoods, optimal-transport cost between random variables) applies
# only when the inputs represent genuine distributions or samples.


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Kullback–Leibler divergence D_KL(p || q).

    Both inputs are normalized to probability distributions internally.
    """
    pn = _normalize(p)
    qn = _normalize(q)
    return float(np.sum(pn * np.log(pn / qn)))


def cross_entropy(p: np.ndarray, q: np.ndarray) -> float:
    """Cross-entropy H(p, q) = -sum(p * log(q))."""
    pn = _normalize(p)
    qn = _normalize(q)
    return float(-np.sum(pn * np.log(qn)))


def entropy(p: np.ndarray) -> float:
    """Shannon entropy H(p) = -sum(p * log(p))."""
    pn = _normalize(p)
    return float(-np.sum(pn * np.log(pn)))


def entropy_difference_percent(p: np.ndarray, q: np.ndarray) -> float:
    """Relative difference between cross-entropy and entropy in percent.

    100 * (H(p,q) - H(p)) / H(p)
    """
    pn = _normalize(p)
    qn = _normalize(q)
    h_p = -np.sum(pn * np.log(pn))
    h_pq = -np.sum(pn * np.log(qn))
    if h_p == 0:
        return 0.0
    return float(100.0 * (h_pq - h_p) / h_p)


# ─── Distribution distances ──────────────────────────────────────


def wasserstein_dist(p: np.ndarray, q: np.ndarray) -> float:
    """Wasserstein (earth mover's) distance between two distributions.

    Uses scipy.stats.wasserstein_distance.
    """
    from scipy.stats import wasserstein_distance as _wd

    return float(_wd(p, q))


def energy_dist(p: np.ndarray, q: np.ndarray) -> float:
    """Energy distance between two distributions.

    Uses scipy.stats.energy_distance.
    """
    from scipy.stats import energy_distance as _ed

    return float(_ed(p, q))


def kolmogorov_smirnov_stat(p: np.ndarray, q: np.ndarray) -> float:
    """Kolmogorov-Smirnov test statistic (D statistic)."""
    from scipy.stats import ks_2samp

    return float(ks_2samp(p, q)[0])


# ─── Correlation ─────────────────────────────────────────────────


def pearson_r(p: np.ndarray, q: np.ndarray) -> float:
    """Pearson correlation coefficient.

    Returns 0.0 if either input is constant (variance = 0).
    """
    from scipy.stats import pearsonr

    p_arr = np.asarray(p, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    if np.std(p_arr) == 0 or np.std(q_arr) == 0:
        return 0.0
    return float(pearsonr(p_arr, q_arr)[0])


def spearman_r(p: np.ndarray, q: np.ndarray) -> float:
    """Spearman rank correlation coefficient.

    Returns 0.0 if either input is constant (variance = 0).
    """
    from scipy.stats import spearmanr

    p_arr = np.asarray(p, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    if np.std(p_arr) == 0 or np.std(q_arr) == 0:
        return 0.0
    return float(spearmanr(p_arr, q_arr)[0])


# ─── Error metrics ────────────────────────────────────────────────


def mean_squared_error(p: np.ndarray, q: np.ndarray) -> float:
    """Mean squared error."""
    _check_same_length(p, q)
    return float(np.mean((np.asarray(p) - np.asarray(q)) ** 2))


def root_mean_squared_error(p: np.ndarray, q: np.ndarray) -> float:
    """Root mean squared error."""
    return float(np.sqrt(mean_squared_error(p, q)))


def mean_absolute_error(p: np.ndarray, q: np.ndarray) -> float:
    """Mean absolute error."""
    _check_same_length(p, q)
    return float(np.mean(np.abs(np.asarray(p) - np.asarray(q))))


def mape(p: np.ndarray, q: np.ndarray) -> float:
    """Mean absolute percentage error.

    Returns percentage (0–100). Skips elements where p is near zero.
    """
    _check_same_length(p, q)
    p_arr = np.asarray(p, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    mask = np.abs(p_arr) > EPS
    if not np.any(mask):
        return 0.0
    return float(
        np.mean(np.abs((p_arr[mask] - q_arr[mask]) / p_arr[mask])) * 100.0
    )


def r2_score(p: np.ndarray, q: np.ndarray) -> float:
    """R-squared (coefficient of determination)."""
    _check_same_length(p, q)
    p_arr = np.asarray(p, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    ss_res = np.sum((p_arr - q_arr) ** 2)
    ss_tot = np.sum((p_arr - np.mean(p_arr)) ** 2)
    if ss_tot == 0:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def max_error(p: np.ndarray, q: np.ndarray) -> float:
    """Maximum residual error."""
    _check_same_length(p, q)
    return float(np.max(np.abs(np.asarray(p) - np.asarray(q))))


def median_absolute_error(p: np.ndarray, q: np.ndarray) -> float:
    """Median absolute error."""
    _check_same_length(p, q)
    return float(np.median(np.abs(np.asarray(p) - np.asarray(q))))


# ─── Flux comparison ──────────────────────────────────────────────


def total_flux_ratio(p: np.ndarray, q: np.ndarray) -> float:
    """Ratio of total fluxes: sum(p) / sum(q).

    1.0 = perfect conservation of total flux.
    > 1.0 = p overestimates total flux relative to q.
    < 1.0 = p underestimates total flux relative to q.
    Returns 0.0 if q (reference) flux is zero.
    """
    _check_same_length(p, q)
    p_sum = np.sum(np.asarray(p, dtype=float))
    q_sum = np.sum(np.asarray(q, dtype=float))
    if q_sum == 0:
        return 0.0
    return float(p_sum / q_sum)


# ─── Kernel / similarity ──────────────────────────────────────────


def cosine_similarity(p: np.ndarray, q: np.ndarray) -> float:
    """Cosine similarity between two vectors.

    Returns 0 if either vector is zero-norm.
    """
    _check_same_length(p, q)
    p_arr = np.asarray(p, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    norm_p = np.linalg.norm(p_arr)
    norm_q = np.linalg.norm(q_arr)
    if norm_p == 0 or norm_q == 0:
        return 0.0
    return float(np.dot(p_arr, q_arr) / (norm_p * norm_q))


def mmd_rbf(
    p: np.ndarray, q: np.ndarray, gamma: float | None = None
) -> float:
    """Maximum Mean Discrepancy with RBF kernel.

    Parameters
    ----------
    p, q : np.ndarray
        1-D arrays.
    gamma : float, optional
        RBF kernel width. If None, uses 1 / (2 * median_distance**2).
    """
    _check_same_length(p, q)
    from scipy.spatial.distance import cdist

    X = np.asarray(p, dtype=float).reshape(-1, 1)
    Y = np.asarray(q, dtype=float).reshape(-1, 1)
    if gamma is None:
        all_pts = np.vstack([X, Y])
        med = np.median(cdist(all_pts, all_pts))
        gamma = 1.0 / (2.0 * max(med, EPS) ** 2)
    XX = np.exp(-gamma * cdist(X, X, metric="sqeuclidean"))
    YY = np.exp(-gamma * cdist(Y, Y, metric="sqeuclidean"))
    XY = np.exp(-gamma * cdist(X, Y, metric="sqeuclidean"))
    return float(np.mean(XX) + np.mean(YY) - 2.0 * np.mean(XY))


# ─── Xu et al. (NIMA 2026) BNCT unfolding metrics ──────────────────
#
# Reference: H.-l. Xu, S.-W. Jing, Z. Li et al., "Application of
# Non-negative K-SVD in Epithermal Neutron Spectrum Unfolding for BNCT",
# Nuclear Instruments and Methods in Physics Research A (2026),
# https://doi.org/10.1016/j.nima.2026.172070
#
# These two metrics are used in Section 2.2.3 of the article to
# evaluate spectrum-unfolding performance from the perspectives of
# amplitude accuracy and spectral-shape consistency.  Eq. 2.8
# (Pearson correlation) is not duplicated — use ``pearson_r`` directly.


def relative_flux_error(phi_true: np.ndarray, phi_hat: np.ndarray) -> float:
    """Relative flux error (Eq. 2.7 of Xu et al. 2026).

    Quantifies the overall amplitude deviation between the true
    energy-spectrum ``phi_true`` and the reconstructed spectrum
    ``phi_hat``::

        flux_err = || phi_true - phi_hat ||_2 / || phi_true ||_2

    A lower value corresponds to higher reconstruction accuracy.  A value
    of 0 indicates a perfect match; a value near 1 indicates that the
    residual is of the same magnitude as the reference spectrum (i.e.
    reconstruction failure).

    Parameters
    ----------
    phi_true : np.ndarray
        Reference / true energy spectrum.
    phi_hat : np.ndarray
        Reconstructed energy spectrum.

    Returns
    -------
    float
        Relative flux error (dimensionless, ``>= 0``).
    """
    _check_same_length(phi_true, phi_hat)
    p_true = np.asarray(phi_true, dtype=float)
    p_hat = np.asarray(phi_hat, dtype=float)
    denom = float(np.linalg.norm(p_true))
    if denom == 0.0:
        # If the reference is identically zero, the relative error is
        # 0 only when the reconstruction is also zero; otherwise 1.
        return 0.0 if np.linalg.norm(p_hat) == 0.0 else 1.0
    return float(np.linalg.norm(p_true - p_hat) / denom)


def comprehensive_score(phi_true: np.ndarray, phi_hat: np.ndarray) -> float:
    """Comprehensive-score index (Eq. 2.9 of Xu et al. 2026).

    Integrates the flux-amplitude error and the spectral-shape
    correlation to balance reconstruction accuracy and spectral-shape
    consistency::

        score = flux_err - 0.5 * flux_corr

    where ``flux_err = relative_flux_error(phi_true, phi_hat)`` and
    ``flux_corr = pearson_r(phi_true, phi_hat)`` (Eq. 2.8 was the
    Pearson correlation and is not duplicated in this package).

    A **lower** score indicates better overall unfolding performance
    (low amplitude error combined with high shape correlation, which
    drives the score toward ``-0.5``).

    The optimal value reported by Xu et al. (2026) for their NNLS+TopK
    method is ``score = -0.3612`` (relative flux error 12.5%,
    correlation coefficient 0.973).

    Parameters
    ----------
    phi_true : np.ndarray
        Reference / true energy spectrum.
    phi_hat : np.ndarray
        Reconstructed energy spectrum.

    Returns
    -------
    float
        Comprehensive score (lower is better).
    """
    _check_same_length(phi_true, phi_hat)
    flux_err = relative_flux_error(phi_true, phi_hat)
    flux_corr = pearson_r(phi_true, phi_hat)
    return float(flux_err - 0.5 * flux_corr)



# ─── Chi-squared family (power divergence) ────────────────────────


def chi_squared(p: np.ndarray, q: np.ndarray) -> float:
    """Pearson's chi-squared test statistic.

    Internally normalizes both inputs as probability distributions.
    """
    from scipy.stats import power_divergence

    pn = _normalize(p)
    qn = _normalize(q)
    return float(power_divergence(pn, qn, lambda_="pearson")[0])


def g_test(p: np.ndarray, q: np.ndarray) -> float:
    """G-test (log-likelihood ratio) statistic."""
    from scipy.stats import power_divergence

    pn = _normalize(p)
    qn = _normalize(q)
    return float(power_divergence(pn, qn, lambda_="log-likelihood")[0])


def freeman_tukey(p: np.ndarray, q: np.ndarray) -> float:
    """Freeman-Tukey statistic."""
    from scipy.stats import power_divergence

    pn = _normalize(p)
    qn = _normalize(q)
    return float(power_divergence(pn, qn, lambda_="freeman-tukey")[0])


def cressie_read(p: np.ndarray, q: np.ndarray) -> float:
    """Cressie-Read statistic."""
    from scipy.stats import power_divergence

    pn = _normalize(p)
    qn = _normalize(q)
    return float(power_divergence(pn, qn, lambda_="cressie-read")[0])


# ─── Uncertainty-weighted metrics ─────────────────────────────────


def _combined_sigma(
    spectrum: np.ndarray, uncertainties
) -> np.ndarray:
    """Resolve per-bin 1-sigma uncertainties for one spectrum.

    ``uncertainties`` may be an array of per-bin sigma values or a
    2-tuple ``(sigma_spectrum, sigma_reference)`` of arrays, in which case
    the independent contributions are combined in quadrature.
    """
    if isinstance(uncertainties, (tuple, list)) and len(uncertainties) == 2:
        s1 = np.asarray(uncertainties[0], dtype=float)
        s2 = np.asarray(uncertainties[1], dtype=float)
        return np.sqrt(s1**2 + s2**2)
    return np.asarray(uncertainties, dtype=float)


def weighted_chi2(
    spectrum1: np.ndarray,
    spectrum2: np.ndarray,
    uncertainties,
) -> float:
    """Uncertainty-weighted chi-square between two spectra.

    chi2_w = sum_i ((x1_i - x2_i) / sigma_i)^2

    where ``sigma_i`` are the per-bin 1-sigma uncertainties. This is the
    statistically meaningful goodness-of-fit measure when per-bin
    uncertainties are available (e.g. from the Monte-Carlo propagation of
    ``unfold_*`` results, ``spectrum_uncert_std``), unlike the plain
    ``chi_squared`` statistic which implicitly assumes unit weights.

    Parameters
    ----------
    spectrum1, spectrum2 : np.ndarray
        1-D arrays of the same length.
    uncertainties : np.ndarray or tuple of np.ndarray
        Per-bin absolute 1-sigma uncertainties, or a 2-tuple
        ``(sigma1, sigma2)`` of per-spectrum arrays combined in quadrature.

    Returns
    -------
    float
        Weighted chi-square value.
    """
    _check_same_length(spectrum1, spectrum2)
    sigma = _combined_sigma(spectrum1, uncertainties)
    if sigma.shape != (len(np.asarray(spectrum1)),):
        raise ValueError(
            f"uncertainties must match the spectrum length "
            f"({len(np.asarray(spectrum1))}), got shape {sigma.shape}"
        )
    if np.any(sigma <= 0) or not np.all(np.isfinite(sigma)):
        raise ValueError(
            "uncertainties must be finite and strictly positive; "
            "bins with zero uncertainty cannot be weighted"
        )
    diff = np.asarray(spectrum1, dtype=float) - np.asarray(spectrum2, dtype=float)
    return float(np.sum((diff / sigma) ** 2))


def reduced_chi2(
    spectrum1: np.ndarray,
    spectrum2: np.ndarray,
    uncertainties,
    ddof: int = 1,
) -> float:
    """Reduced uncertainty-weighted chi-square: ``weighted_chi2 / dof``.

    With ``ddof=1`` (default) the degrees of freedom are
    ``n_bins - 1``. A value near 1 indicates that the differences between
    the spectra are consistent with the stated per-bin uncertainties;
    values >> 1 indicate statistically significant disagreement.

    Parameters
    ----------
    spectrum1, spectrum2 : np.ndarray
        1-D arrays of the same length.
    uncertainties : np.ndarray or tuple of np.ndarray
        Per-bin absolute 1-sigma uncertainties (see :func:`weighted_chi2`).
    ddof : int, optional
        Degrees of freedom subtracted from the number of bins
        (default: 1).

    Returns
    -------
    float
        Reduced weighted chi-square value.
    """
    chi2 = weighted_chi2(spectrum1, spectrum2, uncertainties)
    n = len(np.asarray(spectrum1))
    dof = n - int(ddof)
    if dof <= 0:
        raise ValueError(
            f"degrees of freedom must be positive: n={n}, ddof={ddof}"
        )
    return chi2 / dof


# ─── Statistical tests ────────────────────────────────────────────
#
# NOTE ON INTERPRETATION
# ----------------------
# The functions in this section return classical test statistics
# (Anderson-Darling, Wilcoxon, Mann-Whitney U, ...). Their *p-value*
# semantics (null distributions, significance) are derived under the
# assumption that the inputs are independent random samples. Unfolded
# spectra are deterministic vectors of correlated bin estimates, so the
# statistics are useful here only as descriptive dissimilarity measures
# between the bin-value distributions; the associated p-values must NOT
# be interpreted as hypothesis tests unless the inputs are genuine
# random samples (e.g. Monte-Carlo replicates of the unfolded spectrum).


def anderson_darling(p: np.ndarray, q: np.ndarray) -> float:
    """Anderson-Darling test statistic for k-samples.

    Returns the statistic only; no p-value is computed, because unfolded
    spectra are deterministic vectors of correlated estimates and the
    Anderson-Darling null distribution would not apply (see the
    interpretation note above).

    Returns 0.0 if either input is constant (all identical values).
    """
    from scipy.stats import PermutationMethod, anderson_ksamp

    p_arr = np.asarray(p, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    if len(np.unique(p_arr)) < 2 or len(np.unique(q_arr)) < 2:
        return 0.0
    return float(
        anderson_ksamp(
            [p_arr, q_arr],
            method=PermutationMethod(n_resamples=999),
            variant="right",
        )[0]
    )


def wilcoxon_test(p: np.ndarray, q: np.ndarray) -> float:
    """Wilcoxon signed-rank test statistic.

    Returns the statistic only; no p-value is computed (deterministic
    vectors of correlated estimates do not satisfy the test's
    assumptions; see the interpretation note above).

    Returns 0.0 if both inputs are identical (all differences zero).
    """
    from scipy.stats import wilcoxon

    _check_same_length(p, q)
    p_arr = np.asarray(p, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    if np.allclose(p_arr, q_arr):
        return 0.0
    return float(wilcoxon(p_arr, q_arr, alternative="two-sided")[0])


def mannwhitneyu_test(p: np.ndarray, q: np.ndarray) -> float:
    """Mann-Whitney U test statistic.

    Returns the statistic only; no p-value is computed (see the
    interpretation note above).
    """
    from scipy.stats import mannwhitneyu

    return float(mannwhitneyu(p, q, alternative="two-sided")[0])


def standardized_mean_difference(p: np.ndarray, q: np.ndarray) -> float:
    """Standardized mean difference (Cohen's d).

    SMD = (mean(p) - mean(q)) / sqrt((var(p) + var(q)) / 2)
    """
    p_arr = np.asarray(p, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    diff = np.mean(p_arr) - np.mean(q_arr)
    denom = np.sqrt((np.var(p_arr, ddof=1) + np.var(q_arr, ddof=1)) / 2.0)
    if denom == 0:
        return 0.0
    return float(diff / denom)


# ─── EURADOS-style integral quantity metrics ──────────────────────


def fluence_difference_percent(
    spectrum1: np.ndarray,
    spectrum2: np.ndarray,
    energy_bins: np.ndarray | None = None,
) -> float:
    """Relative difference in total fluence between two spectra (%).

    As used in EURADOS comparison:
    Δ(%) = 100 * (Q_participant - Q_reference) / Q_reference

    Parameters
    ----------
    spectrum1, spectrum2 : np.ndarray
        Spectra to compare (fluence per energy bin).
    energy_bins : np.ndarray, optional
        Energy bin widths. If None, assumes uniform weighting.
    """
    _check_same_length(spectrum1, spectrum2)
    s1 = np.asarray(spectrum1, dtype=float)
    s2 = np.asarray(spectrum2, dtype=float)
    if energy_bins is not None:
        bins = np.asarray(energy_bins, dtype=float)
        total1 = np.sum(s1 * bins)
        total2 = np.sum(s2 * bins)
    else:
        total1 = np.sum(s1)
        total2 = np.sum(s2)
    if abs(total1) < EPS:
        return 0.0
    return float(100.0 * (total2 - total1) / total1)


def energy_group_fluence_diff(
    spectrum1: np.ndarray,
    spectrum2: np.ndarray,
    energy: np.ndarray,
    thermal_max: float = 0.4e-6,
    epithermal_max: float = 0.1,
) -> dict[str, float]:
    """Relative difference in fluence for three energy groups (%).

    Groups: thermal (E < 0.4 eV), epithermal (0.4 eV <= E < 0.1 MeV),
    fast (E >= 0.1 MeV).

    Parameters
    ----------
    spectrum1, spectrum2 : np.ndarray
        Spectra to compare.
    energy : np.ndarray
        Energy grid in MeV.
    thermal_max : float
        Upper bound of thermal group in MeV (default: 0.4e-6 = 0.4 eV).
    epithermal_max : float
        Upper bound of epithermal group in MeV (default: 0.1).
    """
    _check_same_length(spectrum1, spectrum2)
    if len(energy) != len(spectrum1):
        raise ValueError("Energy array must match spectrum length")
    s1 = np.asarray(spectrum1, dtype=float)
    s2 = np.asarray(spectrum2, dtype=float)
    e = np.asarray(energy, dtype=float)

    thermal_mask = e < thermal_max
    epithermal_mask = (e >= thermal_max) & (e < epithermal_max)
    fast_mask = e >= epithermal_max

    result: dict[str, float] = {}
    for name, mask in [
        ("thermal", thermal_mask),
        ("epithermal", epithermal_mask),
        ("fast", fast_mask),
    ]:
        if not np.any(mask):
            result[name] = 0.0
            continue
        t1 = np.sum(s1[mask])
        t2 = np.sum(s2[mask])
        if abs(t1) < EPS:
            result[name] = 0.0
        else:
            result[name] = float(100.0 * (t2 - t1) / t1)
    return result


def dose_difference_percent(
    spectrum1: np.ndarray,
    spectrum2: np.ndarray,
    energy: np.ndarray,
    cc_icrp116: dict[str, np.ndarray] | None = None,
) -> float:
    """Relative difference in ambient dose equivalent H*(10) (%).

    Parameters
    ----------
    spectrum1, spectrum2 : np.ndarray
        Spectra to compare.
    energy : np.ndarray
        Energy grid in MeV.
    cc_icrp116 : np.ndarray, optional
        ICRP-116 conversion coefficients. If None, uses a simple approximation.
    """
    _check_same_length(spectrum1, spectrum2)
    if len(energy) != len(spectrum1):
        raise ValueError("Energy array must match spectrum length")
    s1 = np.asarray(spectrum1, dtype=float)
    s2 = np.asarray(spectrum2, dtype=float)
    e = np.asarray(energy, dtype=float)

    cc = _extract_cc_array(cc_icrp116, e, preferred_geom="AP")
    ln_steps = _compute_log_steps(e)

    dose1 = np.sum(s1 * cc * ln_steps)
    dose2 = np.sum(s2 * cc * ln_steps)

    if abs(dose1) < EPS:
        return 0.0
    return float(100.0 * (dose2 - dose1) / dose1)


def fluence_averaged_energy_diff(
    spectrum1: np.ndarray,
    spectrum2: np.ndarray,
    energy: np.ndarray,
) -> float:
    """Relative difference in fluence-averaged energy (%).

    <E> = sum(E_i * Phi_i) / sum(Phi_i)
    """
    _check_same_length(spectrum1, spectrum2)
    if len(energy) != len(spectrum1):
        raise ValueError("Energy array must match spectrum length")
    s1 = np.asarray(spectrum1, dtype=float)
    s2 = np.asarray(spectrum2, dtype=float)
    e = np.asarray(energy, dtype=float)

    e1_avg = np.sum(e * s1) / np.sum(s1) if np.sum(s1) > 0 else 0.0
    e2_avg = np.sum(e * s2) / np.sum(s2) if np.sum(s2) > 0 else 0.0

    if abs(e1_avg) < EPS:
        return 0.0
    return float(100.0 * (e2_avg - e1_avg) / e1_avg)


def dose_averaged_energy_diff(
    spectrum1: np.ndarray,
    spectrum2: np.ndarray,
    energy: np.ndarray,
    cc_icrp116: dict[str, np.ndarray] | None = None,
) -> float:
    """Relative difference in H*(10)-averaged energy (%).

    <E>_H = sum(E_i * H_i * Phi_i) / sum(H_i * Phi_i)
    """
    _check_same_length(spectrum1, spectrum2)
    if len(energy) != len(spectrum1):
        raise ValueError("Energy array must match spectrum length")
    s1 = np.asarray(spectrum1, dtype=float)
    s2 = np.asarray(spectrum2, dtype=float)
    e = np.asarray(energy, dtype=float)

    cc = _extract_cc_array(cc_icrp116, e, preferred_geom="AP")
    ln_steps = _compute_log_steps(e)

    weight1 = np.sum(s1 * cc * ln_steps)
    weight2 = np.sum(s2 * cc * ln_steps)

    h1 = np.sum(e * s1 * cc * ln_steps) / weight1 if weight1 > 0 else 0.0
    h2 = np.sum(e * s2 * cc * ln_steps) / weight2 if weight2 > 0 else 0.0

    if abs(h1) < EPS:
        return 0.0
    return float(100.0 * (h2 - h1) / h1)


# ─── Integral quantity metrics (EURADOS, Gomez-Ros et al. 2022) ────


def fluence_averaged_energy(
    spectrum: np.ndarray,
    energy: np.ndarray,
) -> float:
    """Fluence-averaged energy <E> of a single spectrum (MeV).

    <E> = sum(E_i * Phi_i) / sum(Phi_i)

    Returns 0.0 for a zero-total-flux spectrum.
    """
    if len(energy) != len(spectrum):
        raise ValueError("Energy array must match spectrum length")
    s = np.asarray(spectrum, dtype=float)
    e = np.asarray(energy, dtype=float)
    total = np.sum(s)
    if total <= 0:
        return 0.0
    return float(np.sum(e * s) / total)


def energy_group_fluence(
    spectrum: np.ndarray,
    energy: np.ndarray,
    thermal_max: float = 0.4e-6,
    epithermal_max: float = 0.1,
) -> dict[str, float]:
    """Fluence rate per energy group for a single spectrum.

    Groups (EURADOS): thermal (E < 0.4 eV), epithermal
    (0.4 eV <= E < 0.1 MeV), fast (E >= 0.1 MeV). Returns absolute
    fluence sums (simple bin sums, matching ``energy_group_fluence_diff``).

    Parameters
    ----------
    spectrum : np.ndarray
        Fluence per energy bin.
    energy : np.ndarray
        Energy grid in MeV.
    thermal_max : float
        Upper bound of thermal group in MeV (default: 0.4e-6 = 0.4 eV).
    epithermal_max : float
        Upper bound of epithermal group in MeV (default: 0.1).
    """
    if len(energy) != len(spectrum):
        raise ValueError("Energy array must match spectrum length")
    s = np.asarray(spectrum, dtype=float)
    e = np.asarray(energy, dtype=float)

    thermal_mask = e < thermal_max
    epithermal_mask = (e >= thermal_max) & (e < epithermal_max)
    fast_mask = e >= epithermal_max

    result: dict[str, float] = {}
    for name, mask in [
        ("thermal", thermal_mask),
        ("epithermal", epithermal_mask),
        ("fast", fast_mask),
    ]:
        if not np.any(mask):
            result[name] = 0.0
            continue
        result[name] = float(np.sum(s[mask]))
    return result


def dose_averaged_energy(
    spectrum: np.ndarray,
    energy: np.ndarray,
    cc_ade: dict[str, np.ndarray] | np.ndarray | None = None,
) -> float:
    """Ambient dose equivalent-averaged energy <E>_H (MeV).

    <E>_H = sum(E_i * H*(10)_i * Phi_i) / sum(H*(10)_i * Phi_i)

    Uses ICRP-74 ADE conversion coefficients (ISO 2001) interpolated onto
    the energy grid, unless ``cc_ade`` is provided. Returns 0.0 for a
    zero-dose-weight spectrum.
    """
    if len(energy) != len(spectrum):
        raise ValueError("Energy array must match spectrum length")
    s = np.asarray(spectrum, dtype=float)
    e = np.asarray(energy, dtype=float)

    cc = _get_ade_cc(e, cc_ade)
    ln_steps = _compute_log_steps(e)

    weight = np.sum(s * cc * ln_steps)
    if weight <= 0:
        return 0.0
    return float(np.sum(e * s * cc * ln_steps) / weight)


def ambient_dose_equivalent_rate(
    spectrum: np.ndarray,
    energy: np.ndarray,
    cc_ade: dict[str, np.ndarray] | np.ndarray | None = None,
) -> float:
    """Ambient dose equivalent rate H*(10) of a single spectrum.

    H*(10) = sum(h*(10)_i * Phi_i * dlnE_i)

    Uses ICRP-74 ADE conversion coefficients (ISO 2001) interpolated onto
    the energy grid, unless ``cc_ade`` is provided. Returns 0.0 for a
    zero-total-flux spectrum.
    """
    if len(energy) != len(spectrum):
        raise ValueError("Energy array must match spectrum length")
    s = np.asarray(spectrum, dtype=float)
    e = np.asarray(energy, dtype=float)

    cc = _get_ade_cc(e, cc_ade)
    ln_steps = _compute_log_steps(e)
    return float(np.sum(s * cc * ln_steps))


# ─── Spectral shape metrics ──────────────────────────────────────


def spectral_shape_similarity(
    spectrum1: np.ndarray,
    spectrum2: np.ndarray,
) -> float:
    """Similarity of normalized spectral shapes (0-1).

    Computes cosine similarity of unit-normalized spectra.
    """
    _check_same_length(spectrum1, spectrum2)
    s1 = np.asarray(spectrum1, dtype=float)
    s2 = np.asarray(spectrum2, dtype=float)
    sum1 = np.sum(s1)
    sum2 = np.sum(s2)
    if sum1 < EPS or sum2 < EPS:
        return 0.0
    n1 = s1 / sum1
    n2 = s2 / sum2
    norm1 = np.linalg.norm(n1)
    norm2 = np.linalg.norm(n2)
    if norm1 < EPS or norm2 < EPS:
        return 0.0
    return float(np.dot(n1, n2) / (norm1 * norm2))


def log_lethargy_correlation(
    spectrum1: np.ndarray,
    spectrum2: np.ndarray,
    energy: np.ndarray,
) -> float:
    """Pearson correlation in log(E)*Phi(E) coordinates.

    As used in EURADOS figures showing spectra in lethargy representation.
    """
    _check_same_length(spectrum1, spectrum2)
    if len(energy) != len(spectrum1):
        raise ValueError("Energy array must match spectrum length")
    s1 = np.asarray(spectrum1, dtype=float)
    s2 = np.asarray(spectrum2, dtype=float)
    e = np.asarray(energy, dtype=float)

    log_e = np.log10(e + 1e-15)
    leth1 = log_e * s1
    leth2 = log_e * s2

    if np.std(leth1) == 0 or np.std(leth2) == 0:
        return 0.0
    from scipy.stats import pearsonr

    return float(pearsonr(leth1, leth2)[0])


def peak_location_error(
    spectrum1: np.ndarray,
    spectrum2: np.ndarray,
    energy: np.ndarray,
) -> float:
    """Relative error in peak location (%).

    Finds the energy of maximum flux in each spectrum and computes
    relative difference.
    """
    _check_same_length(spectrum1, spectrum2)
    if len(energy) != len(spectrum1):
        raise ValueError("Energy array must match spectrum length")
    s1 = np.asarray(spectrum1, dtype=float)
    s2 = np.asarray(spectrum2, dtype=float)
    e = np.asarray(energy, dtype=float)

    idx1 = np.argmax(s1)
    idx2 = np.argmax(s2)
    e_peak1 = e[idx1]
    e_peak2 = e[idx2]

    if abs(e_peak1) < EPS:
        return 0.0
    return float(100.0 * (e_peak2 - e_peak1) / e_peak1)


def peak_width_error(
    spectrum1: np.ndarray,
    spectrum2: np.ndarray,
    energy: np.ndarray,
) -> float:
    """Relative error in peak width at half maximum (%).

    Computes FWHM for each spectrum and returns relative difference.
    """
    _check_same_length(spectrum1, spectrum2)
    if len(energy) != len(spectrum1):
        raise ValueError("Energy array must match spectrum length")
    s1 = np.asarray(spectrum1, dtype=float)
    s2 = np.asarray(spectrum2, dtype=float)
    e = np.asarray(energy, dtype=float)

    def _fwhm(spec, e_arr):
        max_val = np.max(spec)
        if max_val < EPS:
            return 0.0
        half_max = max_val / 2.0
        above = spec >= half_max
        if not np.any(above):
            return 0.0
        indices = np.where(above)[0]
        return float(e_arr[indices[-1]] - e_arr[indices[0]])

    fwhm1 = _fwhm(s1, e)
    fwhm2 = _fwhm(s2, e)

    if abs(fwhm1) < EPS:
        return 0.0
    return float(100.0 * (fwhm2 - fwhm1) / fwhm1)


def dose_weighted_error(
    spectrum1: np.ndarray,
    spectrum2: np.ndarray,
    energy: np.ndarray,
    cc_icrp116: dict[str, np.ndarray] | None = None,
) -> float:
    """Dose-weighted mean squared error.

    MSE weighted by dose contribution: sum(H_i * (s1_i - s2_i)^2) / sum(H_i)
    """
    _check_same_length(spectrum1, spectrum2)
    if len(energy) != len(spectrum1):
        raise ValueError("Energy array must match spectrum length")
    s1 = np.asarray(spectrum1, dtype=float)
    s2 = np.asarray(spectrum2, dtype=float)
    e = np.asarray(energy, dtype=float)

    cc = _extract_cc_array(cc_icrp116, e, preferred_geom="AP")
    ln_steps = _compute_log_steps(e)

    try:
        from ..core._numba_jit import NUMBA_AVAILABLE, _dose_weighted_mse_jit

        if NUMBA_AVAILABLE:
            return float(_dose_weighted_mse_jit(s1, s2, cc, ln_steps))
    except ImportError:
        pass

    weights = cc * ln_steps
    total_weight = np.sum(weights)
    if total_weight < EPS:
        return 0.0
    weighted_mse = np.sum(weights * (s1 - s2) ** 2) / total_weight
    return float(np.sqrt(weighted_mse))


def response_matrix_consistency(
    spectrum: np.ndarray,
    readings: np.ndarray,
    response_matrix: np.ndarray,
) -> float:
    """Consistency between unfolded spectrum and measured readings.

    Computes chi-squared: sum((R_measured - R_computed)^2 / R_measured)
    where R_computed = response_matrix @ spectrum.
    """
    _check_same_length(readings, np.zeros(response_matrix.shape[0]))
    s = np.asarray(spectrum, dtype=float)
    r = np.asarray(readings, dtype=float)
    A = np.asarray(response_matrix, dtype=float)

    r_computed = A @ s
    mask = r > EPS
    if not np.any(mask):
        return 0.0
    chi2 = np.sum((r[mask] - r_computed[mask]) ** 2 / r[mask])
    return float(chi2)


# ─── High-level comparison functions ──────────────────────────────

_ALL_METRICS: dict[str, str] = {
    "kl_divergence": "KL divergence",
    "cross_entropy": "Cross entropy",
    "entropy_difference_percent": "Entropy difference (%)",
    "wasserstein_dist": "Wasserstein distance",
    "energy_dist": "Energy distance",
    "kolmogorov_smirnov_stat": "Kolmogorov-Smirnov statistic",
    "pearson_r": "Pearson correlation",
    "spearman_r": "Spearman correlation",
    "mean_squared_error": "Mean squared error",
    "root_mean_squared_error": "Root mean squared error",
    "mean_absolute_error": "Mean absolute error",
    "mape": "MAPE (%)",
    "r2_score": "R² score",
    "max_error": "Max error",
    "median_absolute_error": "Median absolute error",
    "cosine_similarity": "Cosine similarity",
    "total_flux_ratio": "Total flux ratio",
    "mmd_rbf": "MMD (RBF)",
    "chi_squared": "Chi-squared (Pearson)",
    "g_test": "G-test (log-likelihood)",
    "freeman_tukey": "Freeman-Tukey",
    "cressie_read": "Cressie-Read",
    "anderson_darling": "Anderson-Darling",
    "standardized_mean_difference": "Standardized mean difference",
    "wilcoxon_test": "Wilcoxon test",
    "mannwhitneyu_test": "Mann-Whitney U test",
    "fluence_difference_percent": "Fluence difference (%)",
    "dose_difference_percent": "Dose difference (%)",
    "fluence_averaged_energy_diff": "Fluence-averaged energy diff (%)",
    "dose_averaged_energy_diff": "Dose-averaged energy diff (%)",
    "energy_group_fluence_diff": "Fluence rate difference per energy group (%)",
    "fluence_averaged_energy": "Fluence-averaged energy (MeV)",
    "energy_group_fluence": "Fluence rate per energy group",
    "dose_averaged_energy": "H*(10)-averaged energy (MeV)",
    "ambient_dose_equivalent_rate": "Ambient dose equivalent rate H*(10)",
    "spectral_shape_similarity": "Spectral shape similarity",
    "log_lethargy_correlation": "Log lethargy correlation",
    "peak_location_error": "Peak location error (%)",
    "peak_width_error": "Peak width error (%)",
    "dose_weighted_error": "Dose-weighted error",
    "response_matrix_consistency": "Response matrix consistency (χ²)",
    "weighted_chi2": "Uncertainty-weighted chi-square",
    "reduced_chi2": "Reduced uncertainty-weighted chi-square (chi2/dof)",
    "relative_flux_error": "Relative flux error (Xu 2026)",
    "comprehensive_score": "Comprehensive score (Xu 2026)",
}

_METRIC_FUNCTIONS: dict[str, callable] = {
    "kl_divergence": kl_divergence,
    "cross_entropy": cross_entropy,
    "entropy_difference_percent": entropy_difference_percent,
    "wasserstein_dist": wasserstein_dist,
    "energy_dist": energy_dist,
    "kolmogorov_smirnov_stat": kolmogorov_smirnov_stat,
    "pearson_r": pearson_r,
    "spearman_r": spearman_r,
    "mean_squared_error": mean_squared_error,
    "root_mean_squared_error": root_mean_squared_error,
    "mean_absolute_error": mean_absolute_error,
    "mape": mape,
    "r2_score": r2_score,
    "max_error": max_error,
    "median_absolute_error": median_absolute_error,
    "cosine_similarity": cosine_similarity,
    "total_flux_ratio": total_flux_ratio,
    "mmd_rbf": mmd_rbf,
    "chi_squared": chi_squared,
    "g_test": g_test,
    "freeman_tukey": freeman_tukey,
    "cressie_read": cressie_read,
    "anderson_darling": anderson_darling,
    "standardized_mean_difference": standardized_mean_difference,
    "wilcoxon_test": wilcoxon_test,
    "mannwhitneyu_test": mannwhitneyu_test,
    "spectral_shape_similarity": spectral_shape_similarity,
    # Xu et al. (NIMA 2026) — simple spectra-only metrics
    "relative_flux_error": relative_flux_error,
    "comprehensive_score": comprehensive_score,
}

# Metrics requiring additional parameters (energy, response matrix, etc.)
_METRIC_FUNCTIONS_WITH_PARAMS: dict[str, callable] = {
    "fluence_difference_percent": fluence_difference_percent,
    "energy_group_fluence_diff": energy_group_fluence_diff,
    "dose_difference_percent": dose_difference_percent,
    "fluence_averaged_energy_diff": fluence_averaged_energy_diff,
    "dose_averaged_energy_diff": dose_averaged_energy_diff,
    "log_lethargy_correlation": log_lethargy_correlation,
    "peak_location_error": peak_location_error,
    "peak_width_error": peak_width_error,
    "dose_weighted_error": dose_weighted_error,
    "response_matrix_consistency": response_matrix_consistency,
}

# Uncertainty-weighted metrics: require the ``uncertainties`` argument of
# compare_spectra (per-bin 1-sigma, e.g. ``spectrum_uncert_std`` from the
# Monte-Carlo propagation).
_UNCERTAINTY_METRICS: dict[str, callable] = {
    "weighted_chi2": weighted_chi2,
    "reduced_chi2": reduced_chi2,
}

# Single-spectrum integral quantities (EURADOS, Gomez-Ros et al. 2022).
# Computed for each spectrum in a comparison and reported with _ref/_test
# suffixes. These require the energy grid.
_SINGLE_SPECTRUM_METRICS: dict[str, callable] = {
    "fluence_averaged_energy": fluence_averaged_energy,
    "energy_group_fluence": energy_group_fluence,
    "dose_averaged_energy": dose_averaged_energy,
    "ambient_dose_equivalent_rate": ambient_dose_equivalent_rate,
}


def compare_spectra(
    spectrum1: np.ndarray,
    spectrum2: np.ndarray,
    metrics: str | list[str] | None = None,
    bins: np.ndarray | None = None,
    energy: np.ndarray | None = None,
    cc_icrp116: dict[str, np.ndarray] | None = None,
    readings1: np.ndarray | None = None,
    readings2: np.ndarray | None = None,
    response_matrix: np.ndarray | None = None,
    uncertainties: np.ndarray | tuple | None = None,
) -> dict[str, float]:
    """Compare two spectra using selected metrics.

    Parameters
    ----------
    spectrum1, spectrum2 : np.ndarray
        1-D arrays of the same length.
    metrics : str, list of str, or None
        Metric name(s). If None, all available metrics are computed
        (simple metrics only; pass ``energy`` to include EURADOS metrics).
    bins : np.ndarray, optional
        Energy bins (unused, reserved for future use).
    energy : np.ndarray, optional
        Energy grid in MeV. When provided, EURADOS-style metrics
        (dose differences, peak errors, etc.) are included automatically.
    cc_icrp116 : np.ndarray, optional
        ICRP-116 conversion coefficients for dose calculations.
    readings1, readings2 : np.ndarray, optional
        Measured readings for response-matrix consistency check.
    response_matrix : np.ndarray, optional
        Response matrix for consistency check.
    uncertainties : np.ndarray or tuple, optional
        Per-bin absolute 1-sigma uncertainties of the compared spectra
        (e.g. ``spectrum_uncert_std`` from the Monte-Carlo propagation),
        or a 2-tuple ``(sigma1, sigma2)`` of per-spectrum arrays combined
        in quadrature. When provided, the uncertainty-weighted metrics
        ``weighted_chi2`` and ``reduced_chi2`` are computed automatically
        (additive keys in the result). Requesting them without
        ``uncertainties`` yields NaN and a warning.

    Returns
    -------
    Dict[str, float]
        Mapping from metric name (short key) to computed value.
    """
    _check_same_length(spectrum1, spectrum2)

    all_simple = list(_METRIC_FUNCTIONS.keys())
    all_eurados = list(_METRIC_FUNCTIONS_WITH_PARAMS.keys())
    all_single = list(_SINGLE_SPECTRUM_METRICS.keys())
    all_unc = list(_UNCERTAINTY_METRICS.keys())

    if metrics is None:
        simple_keys = list(all_simple)
        eurados_keys = list(all_eurados) if energy is not None else []
        single_keys = list(all_single) if energy is not None else []
        unc_keys = list(all_unc) if uncertainties is not None else []
    elif isinstance(metrics, str):
        if metrics in _METRIC_FUNCTIONS:
            simple_keys = [metrics]
            eurados_keys = []
            single_keys = []
            unc_keys = []
        elif metrics in _METRIC_FUNCTIONS_WITH_PARAMS:
            simple_keys = []
            eurados_keys = [metrics]
            single_keys = []
            unc_keys = []
        elif metrics in _SINGLE_SPECTRUM_METRICS:
            simple_keys = []
            eurados_keys = []
            single_keys = [metrics]
            unc_keys = []
        elif metrics in _UNCERTAINTY_METRICS:
            simple_keys = []
            eurados_keys = []
            single_keys = []
            unc_keys = [metrics]
        else:
            avail = all_simple + all_eurados + all_single + all_unc
            raise ValueError(f"Unknown metric '{metrics}'. Available: {avail}")
    else:
        simple_keys = [k for k in metrics if k in _METRIC_FUNCTIONS]
        eurados_keys = [
            k for k in metrics if k in _METRIC_FUNCTIONS_WITH_PARAMS
        ]
        single_keys = [k for k in metrics if k in _SINGLE_SPECTRUM_METRICS]
        unc_keys = [k for k in metrics if k in _UNCERTAINTY_METRICS]
        unknown = [
            k
            for k in metrics
            if k not in _METRIC_FUNCTIONS
            and k not in _METRIC_FUNCTIONS_WITH_PARAMS
            and k not in _SINGLE_SPECTRUM_METRICS
            and k not in _UNCERTAINTY_METRICS
        ]
        if unknown:
            avail = all_simple + all_eurados + all_single + all_unc
            raise ValueError(f"Unknown metric(s) {unknown}. Available: {avail}")

    results: dict[str, float] = {}
    for key in simple_keys:
        try:
            results[key] = _METRIC_FUNCTIONS[key](spectrum1, spectrum2)
        except Exception as exc:
            logger.debug("Metric %s failed: %s", key, exc)
            results[key] = float("nan")

    for key in unc_keys:
        if uncertainties is None:
            logger.warning(
                "Metric '%s' requires the `uncertainties` argument of "
                "compare_spectra (per-bin 1-sigma); returning NaN.",
                key,
            )
            results[key] = float("nan")
            continue
        try:
            if key == "reduced_chi2":
                results[key] = reduced_chi2(
                    spectrum1, spectrum2, uncertainties
                )
            else:
                results[key] = weighted_chi2(
                    spectrum1, spectrum2, uncertainties
                )
        except Exception as exc:
            logger.debug("Uncertainty-weighted metric %s failed: %s", key, exc)
            results[key] = float("nan")

    for key in eurados_keys:
        if energy is None:
            results[key] = float("nan")
            continue
        try:
            func = _METRIC_FUNCTIONS_WITH_PARAMS[key]
            if key == "fluence_difference_percent":
                results[key] = func(spectrum1, spectrum2)
            elif key == "energy_group_fluence_diff":
                groups = func(spectrum1, spectrum2, energy)
                for group_name, group_val in groups.items():
                    results[f"energy_group_fluence_diff_{group_name}"] = (
                        group_val
                    )
            elif key == "fluence_averaged_energy_diff":
                results[key] = func(spectrum1, spectrum2, energy)
            elif key in (
                "log_lethargy_correlation",
                "peak_location_error",
                "peak_width_error",
            ):
                results[key] = func(spectrum1, spectrum2, energy)
            elif key == "response_matrix_consistency":
                if readings1 is not None and response_matrix is not None:
                    results["response_matrix_consistency_ref"] = func(
                        spectrum1, readings1, response_matrix
                    )
                    results["response_matrix_consistency_test"] = func(
                        spectrum2,
                        readings2 if readings2 is not None else readings1,
                        response_matrix,
                    )
            else:
                results[key] = func(spectrum1, spectrum2, energy, cc_icrp116)
        except Exception as exc:
            logger.debug("EURADOS metric %s failed: %s", key, exc)
            results[key] = float("nan")

    for key in single_keys:
        if energy is None:
            if key == "energy_group_fluence":
                for group_name in ("thermal", "epithermal", "fast"):
                    results[f"energy_group_fluence_{group_name}_ref"] = float(
                        "nan"
                    )
                    results[f"energy_group_fluence_{group_name}_test"] = float(
                        "nan"
                    )
            else:
                results[f"{key}_ref"] = float("nan")
                results[f"{key}_test"] = float("nan")
            continue
        try:
            func = _SINGLE_SPECTRUM_METRICS[key]
            if key == "energy_group_fluence":
                groups_ref = func(spectrum1, energy)
                groups_test = func(spectrum2, energy)
                for group_name, group_val in groups_ref.items():
                    results[f"energy_group_fluence_{group_name}_ref"] = (
                        group_val
                    )
                for group_name, group_val in groups_test.items():
                    results[f"energy_group_fluence_{group_name}_test"] = (
                        group_val
                    )
            else:
                results[f"{key}_ref"] = func(spectrum1, energy)
                results[f"{key}_test"] = func(spectrum2, energy)
        except Exception as exc:
            logger.debug("Integral quantity metric %s failed: %s", key, exc)
            results[f"{key}_ref"] = float("nan")
            results[f"{key}_test"] = float("nan")

    return results


def compare_multiple(
    spectra: list[np.ndarray],
    metrics: str | list[str] | None = None,
    labels: list[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Compare multiple spectra pairwise against the first one.

    Parameters
    ----------
    spectra : list of np.ndarray
        List of spectra. First entry is treated as reference.
    metrics : str, list of str, or None
        Metric name(s). If None, all available metrics are computed.
    labels : list of str, optional
        Labels for each spectrum.

    Returns
    -------
    Dict[str, Dict[str, float]]
        {label: {metric: value}} for each non-reference spectrum.
    """
    n = len(spectra)
    if n < 2:
        raise ValueError("At least two spectra required for comparison")
    if labels is None:
        labels = [f"Spectrum {i}" for i in range(n)]
    if len(labels) != n:
        raise ValueError("Number of labels must match number of spectra")

    ref = spectra[0]
    results: dict[str, dict[str, float]] = {}
    for i in range(1, n):
        key = f"{labels[0]} vs {labels[i]}"
        results[key] = compare_spectra(ref, spectra[i], metrics=metrics)
    return results


# ---------------------------------------------------------------------------
# Unfolding-method benchmark harness
#
# Ported/adapted from the ``сравнение-методов-unfold`` comparison notebooks.
# The original notebooks targeted an older API (``iterations`` / ``n_components``
# / ``alpha`` and the obsolete ``solve_*`` module functions); this harness uses
# the current public ``Detector.unfold_*`` API so it runs on current code.
# ---------------------------------------------------------------------------

#: Default metric keys used to rank unfolding methods. All are supported by
#: :meth:`bssunfold.Detector.compare`.
DEFAULT_UNFOLD_BENCHMARK_METRICS: list[str] = [
    "r2_score",
    "pearson_r",
    "root_mean_squared_error",
    "mape",
    "wasserstein_dist",
    "kl_divergence",
    "cosine_similarity",
    "relative_flux_error",
    "comprehensive_score",
]

#: Default method registry: ``name -> {"method": <Detector method or callable>,
#: "params": [param dict, ...]}``. Parameter names follow the current API
#: (``max_iterations``, ``k``, ``epsilon``, ``sigma_factor``, ``solver``).
DEFAULT_UNFOLD_BENCHMARK_METHODS: dict[str, dict[str, object]] = {
    "mlem": {
        "method": "unfold_mlem",
        "params": [
            {"max_iterations": 10},
            {"max_iterations": 50},
            {"max_iterations": 100},
        ],
    },
    "maxed": {
        "method": "unfold_maxed",
        "params": [
            {"sigma_factor": 0.01},
            {"sigma_factor": 0.05},
            {"sigma_factor": 0.1},
        ],
    },
    "tsvd": {
        "method": "unfold_tsvd",
        "params": [{"k": 3}, {"k": 5}, {"k": 7}],
    },
    "bayes": {
        "method": "unfold_bayes",
        "params": [{"max_iterations": 100}, {"max_iterations": 500}],
    },
    "cvxpy": {
        "method": "unfold_cvxpy",
        "params": [{"solver": "ECOS"}, {"solver": "SCS"}],
    },
    "landweber": {
        "method": "unfold_landweber",
        "params": [{"max_iterations": 10}, {"max_iterations": 50}],
    },
    "sart": {
        "method": "unfold_sart",
        "params": [{"max_iterations": 10}, {"max_iterations": 50}],
    },
    "kaczmarz": {
        "method": "unfold_kaczmarz",
        "params": [{"max_iterations": 10}, {"max_iterations": 50}],
    },
    "cgls": {
        "method": "unfold_cgls",
        "params": [{"max_iterations": 10}, {"max_iterations": 50}],
    },
    "lanczos": {
        "method": "unfold_lanczos",
        "params": [{"max_iterations": 10}, {"max_iterations": 50}],
    },
    "tikhonov_tv": {
        "method": "unfold_tikhonov_tv",
        "params": [{"epsilon": 0.001}, {"epsilon": 0.01}],
    },
    "gravel": {
        "method": "unfold_gravel",
        "params": [{"max_iterations": 10}, {"max_iterations": 50}],
    },
    "doroshenko": {
        "method": "unfold_doroshenko",
        "params": [{"max_iterations": 10}, {"max_iterations": 50}],
    },
    "bunki": {
        "method": "unfold_bunki",
        "params": [{"max_iterations": 10}, {"max_iterations": 50}],
    },
    "sandii": {
        "method": "unfold_sandii",
        "params": [{"max_iterations": 10}, {"max_iterations": 50}],
    },
    "osem": {
        "method": "unfold_osem",
        "params": [{"max_iterations": 10}, {"max_iterations": 50}],
    },
    "fista": {
        "method": "unfold_fista",
        "params": [{"max_iterations": 10}, {"max_iterations": 50}],
    },
    # Non-negative K-SVD unfolding (Xu et al. NIMA 2026,
    # https://doi.org/10.1016/j.nima.2026.172070).  Three sparse-coding
    # strategies: NNLS+TopK (proposed), OMP, NN-OMP.  Default
    # hyperparameters from the article: lambda_tik=0.01, prior_wt=0.5,
    # max_iter=80, n_atoms=15, sparsity=2, seed=42.
    "nnksvd_nnls_topk": {
        "method": "unfold_nnksvd",
        "params": [
            {"sparse_coder": "nnls_topk", "n_atoms": 15, "sparsity": 2},
        ],
    },
    "nnksvd_omp": {
        "method": "unfold_nnksvd",
        "params": [
            {"sparse_coder": "omp", "n_atoms": 15, "sparsity": 2},
        ],
    },
    "nnksvd_nn_omp": {
        "method": "unfold_nnksvd",
        "params": [
            {"sparse_coder": "nn_omp", "n_atoms": 15, "sparsity": 2},
        ],
    },
}


@dataclass
class BenchmarkResult:
    """Container returned by :func:`benchmark_unfold_methods`.

    Attributes
    ----------
    results : pandas.DataFrame
        One row per ``(spectrum, method, param-set)`` run with columns
        ``method``, ``params``, ``spectrum``, ``success``, ``time_sec``,
        ``error`` and one column per requested metric.
    summary : pandas.DataFrame
        Per-method mean and std of each metric (columns suffixed
        ``_mean`` / ``_std``).
    ranking : pandas.DataFrame
        Per-method mean metrics sorted by ``rank_by`` descending (ascending
        for error-style metrics).
    report : str
        Human-readable text report (top methods, success rate, timing).
    """

    results: pd.DataFrame
    summary: pd.DataFrame
    ranking: pd.DataFrame
    report: str


def _resolve_method(detector: object, method: str | Callable) -> Callable:
    """Return a callable ``func(readings, **params)`` for a method spec."""
    if isinstance(method, str):
        if not hasattr(detector, method):
            raise AttributeError(
                f"Detector has no method '{method}'. Available unfold_* "
                f"methods: "
                + ", ".join(
                    m for m in dir(detector) if m.startswith("unfold_")
                )
            )
        return getattr(detector, method)
    if callable(method):
        return method
    raise TypeError(
        f"method must be a Detector method name or callable, got {type(method)}"
    )


def _as_reference_dict(reference_spectra, spectrum_names):
    """Normalize reference spectra into ``{name: {"E_MeV":.., "Phi":..}}``."""
    if isinstance(reference_spectra, pd.DataFrame):
        df = reference_spectra
        if "E_MeV" not in df.columns:
            raise ValueError("Reference DataFrame must have an 'E_MeV' column")
        cols = [c for c in df.columns if c != "E_MeV"]
        if spectrum_names is not None:
            cols = [c for c in cols if c in spectrum_names]
        return {
            name: {"E_MeV": df["E_MeV"].values, "Phi": df[name].values}
            for name in cols
        }
    if isinstance(reference_spectra, dict):
        names = spectrum_names if spectrum_names is not None else list(
            reference_spectra.keys()
        )
        out = {}
        for name in names:
            spec = reference_spectra[name]
            if not isinstance(spec, dict) or "Phi" not in spec or "E_MeV" not in spec:
                raise ValueError(
                    f"Reference spectrum '{name}' must be a dict with "
                    f"'E_MeV' and 'Phi' keys"
                )
            out[name] = spec
        return out
    raise TypeError(
        "reference_spectra must be a DataFrame or dict, got "
        f"{type(reference_spectra)}"
    )


def benchmark_unfold_methods(
    detector: object,
    reference_spectra: pd.DataFrame | dict,
    methods: dict[str, dict[str, object]] | None = None,
    metrics: list[str] | None = None,
    spectrum_names: list[str] | None = None,
    rank_by: str = "r2_score",
    progress: bool = False,
) -> BenchmarkResult:
    """Benchmark unfolding methods against reference spectra.

    For every reference spectrum the effective detector readings are computed,
    each configured ``unfold_*`` method is run over its parameter grid, and the
    recovered spectrum is scored against the reference with
    :meth:`bssunfold.Detector.compare`. The aggregated results form a metrics
    table that can be used to rank methods (e.g. "which method is best?").

    Parameters
    ----------
    detector : Detector
        A configured :class:`bssunfold.Detector` instance.
    reference_spectra : pandas.DataFrame or dict
        Reference spectra on (or resamplable to) the detector energy grid.
        As a DataFrame: an ``E_MeV`` column plus one column per spectrum.
        As a dict: ``{name: {"E_MeV": ndarray, "Phi": ndarray}}``.
    methods : dict, optional
        Method registry ``{name: {"method": <Detector method or callable>,
        "params": [param_dict, ...]}}``. If ``None``,
        :data:`DEFAULT_UNFOLD_BENCHMARK_METHODS` is used.
    metrics : list of str, optional
        Metric keys passed to ``detector.compare``. Defaults to
        :data:`DEFAULT_UNFOLD_BENCHMARK_METRICS`.
    spectrum_names : list of str, optional
        Subset of reference spectra to use. Defaults to all.
    rank_by : str, optional
        Metric used to rank methods (default ``"r2_score"``). Error-style
        metrics (those containing ``error``/``rmse``/``mape``/``kl``/
        ``wasserstein``) are ranked ascending (lower is better).
    progress : bool, optional
        If True, print a line per spectrum/method.

    Returns
    -------
    BenchmarkResult
        ``results``, ``summary``, ``ranking`` (pandas DataFrames) and a
        ``report`` string.
    """
    if methods is None:
        methods = DEFAULT_UNFOLD_BENCHMARK_METHODS
    if metrics is None:
        metrics = DEFAULT_UNFOLD_BENCHMARK_METRICS
    if rank_by not in metrics:
        raise ValueError(
            f"rank_by='{rank_by}' is not in the requested metrics {metrics}"
        )

    refs = _as_reference_dict(reference_spectra, spectrum_names)
    if not refs:
        raise ValueError("No reference spectra selected")
    if not methods:
        raise ValueError("No methods configured")

    asc_metrics = ("error", "rmse", "mape", "kl_", "wasserstein", "max_error")
    ascending = any(token in rank_by for token in asc_metrics)

    rows: list[dict[str, object]] = []
    for spec_name, ref in refs.items():
        readings = detector.get_effective_readings_for_spectra(ref)
        for mname, minfo in methods.items():
            func = _resolve_method(detector, minfo["method"])
            for params in minfo["params"]:
                row: dict[str, object] = {
                    "method": mname,
                    "params": str(params),
                    "spectrum": spec_name,
                    "success": False,
                    "time_sec": float("nan"),
                    "error": "",
                }
                t0 = time.time()
                try:
                    res = func(readings, **params)
                    elapsed = time.time() - t0
                    row["time_sec"] = elapsed
                    metric_vals = detector.compare(ref, res, metrics=metrics)
                    row.update(metric_vals)
                    row["success"] = True
                except Exception as exc:  # noqa: BLE001 - record any failure
                    row["time_sec"] = time.time() - t0
                    row["error"] = str(exc)
                rows.append(row)
                if progress:
                    status = "ok" if row["success"] else "FAIL"
                    print(f"  {spec_name}/{mname}: {status} ({row['time_sec']:.2f}s)")

    results_df = pd.DataFrame(rows)

    metric_cols = list(metrics)
    summary = _summarize(results_df, metric_cols)
    ranking = _rank(summary, metric_cols, rank_by, ascending)
    report = _build_report(results_df, summary, ranking, rank_by, ascending)

    return BenchmarkResult(
        results=results_df, summary=summary, ranking=ranking, report=report
    )


def _summarize(results_df: pd.DataFrame, metric_cols: list[str]) -> pd.DataFrame:
    """Build per-method mean/std summary table."""
    if results_df.empty:
        return pd.DataFrame(
            columns=["method"]
            + [f"{c}_mean" for c in metric_cols]
            + [f"{c}_std" for c in metric_cols]
        )
    cols = [c for c in metric_cols if c in results_df.columns]
    if not cols:
        methods = results_df[["method"]].drop_duplicates().reset_index(drop=True)
        for c in metric_cols:
            methods[f"{c}_mean"] = np.nan
            methods[f"{c}_std"] = np.nan
        return methods
    mean = results_df.groupby("method")[cols].mean()
    std = results_df.groupby("method")[cols].std()
    mean.columns = [f"{c}_mean" for c in cols]
    std.columns = [f"{c}_std" for c in cols]
    summary = mean.join(std).reset_index()
    for c in metric_cols:
        if c not in cols:
            summary[f"{c}_mean"] = np.nan
            summary[f"{c}_std"] = np.nan
    return summary


def _rank(
    summary: pd.DataFrame,
    metric_cols: list[str],
    rank_by: str,
    ascending: bool,
) -> pd.DataFrame:
    """Sort the summary table by ``rank_by`` (mean column)."""
    rank_col = f"{rank_by}_mean"
    if rank_col not in summary.columns:
        return summary
    return summary.sort_values(rank_col, ascending=ascending).reset_index(drop=True)


def _build_report(
    results_df: pd.DataFrame,
    summary: pd.DataFrame,
    ranking: pd.DataFrame,
    rank_by: str,
    ascending: bool,
) -> str:
    """Assemble a human-readable benchmark report."""
    lines = []
    lines.append("=" * 70)
    lines.append("UNFOLD METHOD COMPARISON REPORT")
    lines.append("=" * 70)
    n_runs = len(results_df)
    n_methods = results_df["method"].nunique() if n_runs else 0
    n_spec = results_df["spectrum"].nunique() if n_runs else 0
    lines.append(f"Spectra: {n_spec} | Methods: {n_methods} | Runs: {n_runs}")

    if ranking.empty:
        lines.append("No successful runs to report.")
        return "\n".join(lines)

    lines.append(f"\nTOP methods by {rank_by} ({'asc' if ascending else 'desc'}):")
    for i, (_, row) in enumerate(ranking.head(5).iterrows(), 1):
        lines.append(f"{i}. {row['method']:20s} {rank_by}={row[f'{rank_by}_mean']:.4f}")

    success = results_df.groupby("method")["success"].mean().sort_values(
        ascending=False
    )
    lines.append("\nSuccess rate (%):")
    for m, rate in success.items():
        lines.append(f"{m:20s}: {rate * 100:5.1f}%")

    if "time_sec" in results_df.columns:
        time_avg = results_df.groupby("method")["time_sec"].mean().sort_values()
        lines.append("\nTime (sec):")
        for m, t in time_avg.items():
            lines.append(f"{m:20s}: {t:8.3f}")

    lines.append("=" * 70)
    if not ranking.empty:
        lines.append(f"Best by {rank_by}: {ranking.iloc[0]['method']}")
        if "time_sec" in results_df.columns and not time_avg.empty:
            lines.append(f"Fastest: {time_avg.index[0]}")
        lines.append(f"Most stable: {success.idxmax()}")
    lines.append("=" * 70)
    return "\n".join(lines)
