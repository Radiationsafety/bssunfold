"""Reference-spectrum library and automatic initial-spectrum selection.

The selection heuristic follows the GUESS stage of BUMS (Sweezy, Hertel &
Veinot 2002): fold every candidate spectrum with the detector response, fit
one scale factor by weighted least squares, and rank candidates by the
resulting chi-squared.  This is a clean-room reimplementation from the
published description; no BUMS source code is used.

Library entries live in ``src/bssunfold/data/spectra`` and are described in
``manifest.csv``.  Literature spectra originate from the IAEA Compendium and
are already used elsewhere in this repository; analytic spectra are generated
from published formulas.  See ``PROVENANCE.md`` next to the data files.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .dose_calculation import energy_bin_edges
from .maxiet import (
    MaxietFit,
    fit_maxiet_system,
    maxiet_basis,
    maxiet_spectrum,
)

__all__ = [
    "MaxietFit",
    "PriorSuggestion",
    "fit_maxiet_spectrum",
    "list_reference_spectra",
    "load_reference_spectrum",
    "maxiet_basis",
    "maxiet_spectrum",
    "rank_initial_spectra",
    "suggest_initial_spectrum",
]

_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "spectra"
_MANIFEST = _DATA_DIR / "manifest.csv"
_BASELINES = ("flat", "one_over_e")


@dataclass(frozen=True)
class ReferenceSpectrum:
    """Metadata for one entry of the reference-spectrum library."""

    name: str
    description: str
    source: str
    file: str


@dataclass(frozen=True)
class PriorSuggestion:
    """A ranked initial-spectrum candidate.

    Attributes
    ----------
    name
        Library name of the candidate.
    spectrum
        Differential fluence per unit lethargy on the requested energy grid.
    chi_squared
        Weighted chi-squared of the best-fit (scaled) folded spectrum.
    scale
        Weighted-least-squares scale factor applied to the candidate.
    scores
        Mapping ``name -> chi_squared`` for every scored candidate.
    source
        Provenance string for the candidate.
    """

    name: str
    spectrum: np.ndarray
    chi_squared: float
    scale: float
    scores: dict[str, float]
    source: str


def _read_manifest() -> dict[str, ReferenceSpectrum]:
    with _MANIFEST.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {
        row["name"]: ReferenceSpectrum(
            name=row["name"],
            description=row["description"],
            source=row["source"],
            file=row["file"],
        )
        for row in rows
    }


def list_reference_spectra() -> tuple[str, ...]:
    """Return the sorted names of all available reference spectra."""
    return tuple(sorted(_read_manifest()))


def _rebin_log(
    src_lo: np.ndarray,
    src_hi: np.ndarray,
    src_fluence: np.ndarray,
    tgt_lo: np.ndarray,
    tgt_hi: np.ndarray,
) -> np.ndarray:
    """Redistribute bin-integrated fluence between log-energy grids.

    For each overlapping pair of bins the source fluence is split in
    proportion to the overlap measured in ``ln(E)``.  The integral over the
    common energy range is therefore conserved; bins outside the source
    range receive zero (no extrapolation).
    """
    s_lo, s_hi = np.log(src_lo), np.log(src_hi)
    t_lo, t_hi = np.log(tgt_lo), np.log(tgt_hi)
    if np.any(t_hi - t_lo <= 0):
        raise ValueError("Target energy bins must have positive log width")

    out = np.zeros(tgt_lo.shape, dtype=float)
    for lo, hi, value in zip(s_lo, s_hi, src_fluence):
        width = hi - lo
        if value == 0.0 or width <= 0:
            continue
        mask = (t_hi > lo) & (t_lo < hi)
        if not np.any(mask):
            continue
        overlap = np.minimum(hi, t_hi[mask]) - np.maximum(lo, t_lo[mask])
        # A source bin carries `value` integrated over its own log width, so
        # the fraction landing in a target bin is overlap / source width.
        out[mask] += value * overlap / width
    return out


def load_reference_spectrum(
    name: str,
    E_MeV: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load a reference spectrum, optionally rebinned onto ``E_MeV``.

    Parameters
    ----------
    name
        One of :func:`list_reference_spectra`.
    E_MeV
        Target bin centres.  If ``None``, the native grid of the library
        entry is returned.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(E, phi)`` where ``phi`` is the differential fluence per unit
        lethargy, i.e. the convention used throughout ``bssunfold``.
    """
    manifest = _read_manifest()
    if name not in manifest:
        raise ValueError(
            f"Unknown reference spectrum {name!r}; "
            f"available: {', '.join(sorted(manifest))}"
        )

    path = _DATA_DIR / manifest[name].file
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    data = np.asarray(rows[1:], dtype=float)
    if data.ndim != 2 or data.shape[1] != 3:
        raise ValueError(f"Malformed spectrum file: {path}")
    lo, hi, fluence = data.T
    if np.any(lo <= 0) or np.any(hi <= lo) or np.any(fluence < 0):
        raise ValueError(f"Invalid energy bins or fluence in {path}")

    width = np.log(hi / lo)
    if E_MeV is None:
        return np.sqrt(lo * hi), fluence / width

    E = np.asarray(E_MeV, dtype=float)
    if E.ndim != 1 or E.size < 2 or np.any(E <= 0):
        raise ValueError("E_MeV must be a 1D array of at least two positive energies")
    edges = energy_bin_edges(E)
    rebinned = _rebin_log(lo, hi, fluence, edges[:-1], edges[1:])
    return E, rebinned / np.log(edges[1:] / edges[:-1])


def _prepare_scoring(
    readings: dict[str, float],
    E_MeV: np.ndarray,
    sensitivities: dict[str, np.ndarray],
    *,
    detector_names: Sequence[str] | None = None,
    reading_uncertainties: dict[str, float] | np.ndarray | None = None,
    relative_uncertainty: float = 0.05,
    max_neutron_energy: float | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Validate inputs and build ``(E, mask, detectors, A, b, sigma)``."""
    if not np.isfinite(relative_uncertainty) or relative_uncertainty <= 0:
        raise ValueError("relative_uncertainty must be a positive finite number")
    E = np.asarray(E_MeV, dtype=float)
    mask = np.ones(E.size, dtype=bool)
    if max_neutron_energy is not None:
        mask &= E <= max_neutron_energy
    if mask.sum() < 2:
        raise ValueError("max_neutron_energy leaves fewer than two energy bins")
    E_use = E[mask]

    if detector_names is None:
        detector_names = [name for name in sensitivities if name in readings]
    else:
        detector_names = list(detector_names)
    if not detector_names:
        raise ValueError("No detectors with readings were found")
    missing = [name for name in detector_names if name not in readings]
    if missing:
        raise ValueError(f"Readings missing for detectors: {', '.join(missing)}")
    missing_sens = [name for name in detector_names if name not in sensitivities]
    if missing_sens:
        raise ValueError(
            f"Sensitivities missing for detectors: {', '.join(missing_sens)}"
        )

    b = np.asarray([readings[name] for name in detector_names], dtype=float)
    A = np.asarray(
        [np.asarray(sensitivities[name], dtype=float)[mask] for name in detector_names]
    )
    if A.shape != (b.size, E_use.size):
        raise ValueError(
            "Sensitivities must have one value per energy bin per detector"
        )

    if reading_uncertainties is None:
        floor = 1e-12 * max(1.0, float(np.max(np.abs(b))) if b.size else 1.0)
        sigma = np.maximum(relative_uncertainty * np.abs(b), floor)
    elif isinstance(reading_uncertainties, dict):
        errors = [reading_uncertainties.get(name, None) for name in detector_names]
        if any(err is None for err in errors):
            raise ValueError("reading_uncertainties is missing a detector")
        sigma = np.asarray(errors, dtype=float)
    else:
        sigma = np.asarray(reading_uncertainties, dtype=float)
    if sigma.shape != b.shape or np.any(~np.isfinite(sigma)) or np.any(sigma <= 0):
        raise ValueError("reading_uncertainties must be positive and match readings")

    return E_use, mask, detector_names, A, b, sigma


def fit_maxiet_spectrum(
    readings: dict[str, float],
    E_MeV: np.ndarray,
    sensitivities: dict[str, np.ndarray],
    *,
    detector_names: Sequence[str] | None = None,
    reading_uncertainties: dict[str, float] | np.ndarray | None = None,
    relative_uncertainty: float = 0.05,
    max_neutron_energy: float | None = None,
    temperatures: Sequence[float] | None = None,
    slopes: Sequence[float] | None = None,
    thermal_ratios: Sequence[float] | None = None,
    shape: float = 0.0,
) -> MaxietFit:
    """Fit a MAXIET-style spectrum directly to detector readings."""
    E_use, _, _, A, b, sigma = _prepare_scoring(
        readings,
        E_MeV,
        sensitivities,
        detector_names=detector_names,
        reading_uncertainties=reading_uncertainties,
        relative_uncertainty=relative_uncertainty,
        max_neutron_energy=max_neutron_energy,
    )
    return fit_maxiet_system(
        E_use,
        A,
        b,
        sigma,
        temperatures=temperatures,
        slopes=slopes,
        thermal_ratios=thermal_ratios,
        shape=shape,
    )


def rank_initial_spectra(
    readings: dict[str, float],
    E_MeV: np.ndarray,
    sensitivities: dict[str, np.ndarray],
    *,
    detector_names: Sequence[str] | None = None,
    reading_uncertainties: dict[str, float] | np.ndarray | None = None,
    relative_uncertainty: float = 0.05,
    max_neutron_energy: float | None = None,
    candidates: Sequence[str] | None = None,
    top_k: int | None = None,
    include_baselines: bool = True,
    include_maxiet: bool = True,
) -> list[PriorSuggestion]:
    """Rank reference spectra by how well they explain ``readings``.

    Library spectra are rebinned onto ``E_MeV``, folded with the detector
    response and scaled by one weighted-least-squares factor.  A MAXIET-style
    parametric spectrum is fitted and added to the ranking by default.  No
    unfolding is performed here.
    """
    E_use, _, _, A, b, sigma = _prepare_scoring(
        readings,
        E_MeV,
        sensitivities,
        detector_names=detector_names,
        reading_uncertainties=reading_uncertainties,
        relative_uncertainty=relative_uncertainty,
        max_neutron_energy=max_neutron_energy,
    )

    manifest = _read_manifest()
    names = list(candidates) if candidates is not None else list(manifest)
    if include_baselines:
        for baseline in _BASELINES:
            if baseline not in names:
                names.append(baseline)
    if not names and not include_maxiet:
        raise ValueError("No candidate reference spectra were selected")
    unknown = [name for name in names if name not in manifest]
    if unknown:
        raise ValueError(
            f"Unknown reference spectra: {', '.join(unknown)}; "
            f"available: {', '.join(sorted(manifest))}"
        )

    results: list[PriorSuggestion] = []
    for name in names:
        _, phi = load_reference_spectrum(name, E_use)
        folded = A @ phi
        denominator = float(np.sum((folded / sigma) ** 2))
        if denominator <= 0 or not np.isfinite(denominator):
            continue
        scale = float(np.sum(b * folded / sigma**2) / denominator)
        chi_squared = float(np.sum(((b - scale * folded) / sigma) ** 2))
        if not np.isfinite(chi_squared):
            continue
        results.append(
            PriorSuggestion(
                name=name,
                spectrum=phi,
                chi_squared=chi_squared,
                scale=scale,
                scores={},
                source=manifest[name].source,
            )
        )

    if include_maxiet:
        fit = fit_maxiet_system(E_use, A, b, sigma)
        results.append(
            PriorSuggestion(
                name="maxiet",
                spectrum=fit.spectrum,
                chi_squared=fit.chi_squared,
                scale=float(sum(fit.coefficients)),
                scores={},
                source=fit.source,
            )
        )
    if not results:
        raise ValueError("No candidate reference spectrum could be scored")

    results.sort(key=lambda item: item.chi_squared)
    scores = {item.name: item.chi_squared for item in results}
    results = [replace(item, scores=dict(scores)) for item in results]
    if top_k is not None:
        if top_k < 1:
            raise ValueError("top_k must be a positive integer")
        results = results[:top_k]
    return results


def suggest_initial_spectrum(
    readings: dict[str, float],
    E_MeV: np.ndarray,
    sensitivities: dict[str, np.ndarray],
    **kwargs,
) -> PriorSuggestion:
    """Return the single best initial spectrum for ``readings``."""
    return rank_initial_spectra(readings, E_MeV, sensitivities, top_k=1, **kwargs)[0]
