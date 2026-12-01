"""MAXIET-style parametric starting spectrum.

MAXIET (BUMS, Sweezy et al. 2002) builds an initial spectrum from a thermal
Maxwellian plus a power-law (``1/E``-like) component and tunes its parameters
against the measured detector counts.  This module is a clean-room
reimplementation of that idea: the spectrum is a non-negative linear
combination of two basis shapes, fitted by weighted NNLS for every point of a
small temperature / slope / thermal-ratio grid.

No source code from BUMS is used.  Spectra are returned in the ``bssunfold``
convention: differential fluence per unit lethargy on the energy bins.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

__all__ = [
    "MaxietFit",
    "maxiet_basis",
    "maxiet_spectrum",
    "fit_maxiet_system",
]

# Temperatures in MeV: 1e-8 MeV ~ kT at room temperature, upper end covers
# a fast/ fission-like spectrum.
DEFAULT_TEMPERATURES = np.logspace(-8, 0.7, 12)
DEFAULT_SLOPES = np.linspace(-2.5, -0.2, 10)
DEFAULT_THERMAL_RATIOS = np.array([0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0])


@dataclass(frozen=True)
class MaxietFit:
    """Result of fitting a MAXIET-style spectrum to detector readings."""

    spectrum: np.ndarray
    temperature: float
    slope: float
    thermal_ratio: float
    coefficients: tuple[float, float]
    chi_squared: float
    source: str


def maxiet_basis(
    E_MeV: np.ndarray,
    temperature: float,
    slope: float,
    thermal_ratio: float = 1.0,
    shape: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(power_law, maxwellian)`` basis spectra per unit lethargy.

    The Maxwellian uses ``E**1.5 * exp(-E/T)`` (per MeV) with an optional
    BUMS-style high-energy flattening controlled by ``shape``.  The power-law
    basis is ``E**slope`` (per MeV).  Both are multiplied by ``E`` to obtain
    the per-unit-lethargy convention.  The first bin is tied to the second by
    ``thermal_ratio`` in both basis vectors, keeping the model linear.
    """
    E = np.asarray(E_MeV, dtype=float)
    if E.ndim != 1 or E.size < 2 or np.any(E <= 0):
        raise ValueError("E_MeV must be a 1D array of at least two positive energies")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    if not np.isfinite(shape) or not 0.0 <= shape <= 1.0:
        raise ValueError("shape must lie in [0, 1]")

    maxwell = E**1.5 * np.exp(-E / temperature)
    peak = 0.0
    for index, value in enumerate(maxwell):
        if value > peak:
            peak = float(value)
        else:
            value = peak**shape * value ** (1.0 - shape)
            if index > 0:
                value = max(value, shape * maxwell[index - 1])
            maxwell[index] = value

    power_law = E * E**slope
    maxwellian = E * maxwell
    if thermal_ratio != 1.0:
        power_law[0] = thermal_ratio * power_law[1]
        maxwellian[0] = thermal_ratio * maxwellian[1]
    return power_law, maxwellian


def maxiet_spectrum(
    E_MeV: np.ndarray,
    temperature: float,
    slope: float,
    *,
    thermal_ratio: float = 1.0,
    shape: float = 0.0,
    power_coefficient: float = 1.0,
    maxwell_coefficient: float = 1.0,
) -> np.ndarray:
    """Build a MAXIET-style spectrum on ``E_MeV`` (per unit lethargy)."""
    power_law, maxwellian = maxiet_basis(
        E_MeV, temperature, slope, thermal_ratio=thermal_ratio, shape=shape
    )
    return power_coefficient * power_law + maxwell_coefficient * maxwellian


def fit_maxiet_system(
    E_MeV: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    sigma: np.ndarray,
    *,
    temperatures: Sequence[float] | None = None,
    slopes: Sequence[float] | None = None,
    thermal_ratios: Sequence[float] | None = None,
    shape: float = 0.0,
) -> MaxietFit:
    """Fit a MAXIET-style spectrum to a prepared linear system.

    Parameters
    ----------
    E_MeV
        Energy bin centres (already masked to the requested energy range).
    A, b, sigma
        Response matrix, readings and their uncertainties.
    temperatures, slopes, thermal_ratios
        Grid values to scan.  Defaults are chosen for Bonner-sphere grids.
    shape
        Maxwellian tail-flattening exponent in ``[0, 1]``.
    """
    E = np.asarray(E_MeV, dtype=float)
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    if A.shape != (b.size, E.size) or sigma.shape != b.shape:
        raise ValueError("Inconsistent response matrix, readings and uncertainties")

    temperatures = DEFAULT_TEMPERATURES if temperatures is None else temperatures
    slopes = DEFAULT_SLOPES if slopes is None else slopes
    thermal_ratios = (
        DEFAULT_THERMAL_RATIOS if thermal_ratios is None else thermal_ratios
    )
    if len(temperatures) == 0 or len(slopes) == 0 or len(thermal_ratios) == 0:
        raise ValueError("MAXIET parameter grids must not be empty")

    best: MaxietFit | None = None
    for temperature in temperatures:
        for slope in slopes:
            for thermal_ratio in thermal_ratios:
                power_law, maxwellian = maxiet_basis(
                    E, temperature, slope, thermal_ratio=thermal_ratio, shape=shape
                )
                columns = np.column_stack((A @ power_law, A @ maxwellian))
                if not np.all(np.isfinite(columns)):
                    continue
                if not np.any(np.abs(columns) > 0):
                    continue
                coefficients, _ = nnls(columns / sigma[:, None], b / sigma)
                residual = (b - columns @ coefficients) / sigma
                chi_squared = float(np.sum(residual**2))
                if not np.isfinite(chi_squared):
                    continue
                if best is None or chi_squared < best.chi_squared:
                    spectrum = (
                        coefficients[0] * power_law
                        + coefficients[1] * maxwellian
                    )
                    best = MaxietFit(
                        spectrum=spectrum,
                        temperature=float(temperature),
                        slope=float(slope),
                        thermal_ratio=float(thermal_ratio),
                        coefficients=tuple(float(c) for c in coefficients),
                        chi_squared=chi_squared,
                        source="MAXIET-style parametric fit (Maxwellian + power law)",
                    )

    if best is None:
        raise ValueError("No MAXIET candidate could be fitted to the readings")
    return best
