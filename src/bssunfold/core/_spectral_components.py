"""Parametric spectral components used by the POU unfolding method.

Clean-room reimplementation of the four-component default-spectrum model
described in

    A. Quero-Ballesteros et al., "POU: A novel parametric-iterative unfolding
    algorithm for neutron spectrometers based on the Bonner Sphere principle",
    Nucl. Instrum. Methods Phys. Res. A 1096 (2027) 172302.

The neutron spectrum is written as a superposition of up to four regions
(Eq. 4 of the paper)::

    phi(E) = a_t phi_t(E; T_t) + a_e phi_e(E; b, beta)
             + a_f phi_f(E; lambda_f) + a_h phi_h(E; lambda_h)

with

* thermal (E < 3.5e-7 MeV), Maxwellian ``E / T^2 * exp(-E/T)`` (Eq. 5);
* epithermal (3.5e-7 MeV < E < 0.1 MeV), the FRUIT form
  ``[1 - exp(-(E/Ed)^2)] * E^(b-1) * exp(-E/beta)`` (Eq. 6);
* fast (0.1 MeV < E < 20 MeV) and high-energy (E > 20 MeV) components,
  each one of three alternative shapes (Eqs. 7a-7c): a Reginatto general
  peak ``E^(bg-1) exp(-bg E/cg)``, a Maxwellian ``E / Tm^2 exp(-E/Tm)``
  or a Watt fission spectrum ``exp(-E/bw) sinh(sqrt(cw E))``.

Parameters are addressed with flat dotted names (``"thermal.temperature"``,
``"epithermal.b"``, ``"fast.b_g"``, ``"high.c_g"``, ...) so that a parameter
space is a plain ``dict[str, tuple[float, float]]`` that can be sampled
uniformly and serialized easily.

The shapes returned here are unnormalized basis functions; amplitudes are
determined by the caller (in POU, by non-negative least squares followed by
EM refinement).
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "DEFAULT_POU_PARAMETER_SPACE",
    "ED_MEV",
    "EPITHERMAL_MAX_MEV",
    "FAST_MAX_MEV",
    "POU_REGION_BOUNDARIES",
    "THERMAL_MAX_MEV",
    "THERMAL_TEMPERATURE_MEV",
    "component_shapes",
    "epithermal_component",
    "general_peak_component",
    "maxwellian_component",
    "maxwellian_peak_component",
    "pou_spectrum",
    "sample_pou_parameters",
    "watt_component",
]

# Region boundaries of the four-component model (MeV), Section 3.1.
THERMAL_MAX_MEV = 3.5e-7
EPITHERMAL_MAX_MEV = 0.1
FAST_MAX_MEV = 20.0

# Fixed constants of the thermal and epithermal models.
THERMAL_TEMPERATURE_MEV = 2.53e-8
ED_MEV = 7.07e-8

#: Region boundaries as a mapping (convenience for diagnostics/reporting).
POU_REGION_BOUNDARIES = {
    "thermal_max": THERMAL_MAX_MEV,
    "epithermal_max": EPITHERMAL_MAX_MEV,
    "fast_max": FAST_MAX_MEV,
}

#: Default parameter space used by :func:`sample_pou_parameters`.
#:
#: The ranges follow the recommended values of Section 3.1 / Table A.1 of
#: the POU paper for a broad neutron field (PARMA cosmic-ray case): the
#: thermal Maxwellian temperature is varied by +-15 % around 2.53e-8 MeV,
#: the epithermal slope around 1/E (``b ~ 0``), and the fast/high-energy
#: general peaks cover evaporation-like and spallation-like maxima.
DEFAULT_POU_PARAMETER_SPACE: dict[str, tuple[float, float]] = {
    "thermal.temperature": (2.125e-8, 2.875e-8),
    "epithermal.b": (-0.05, 0.05),
    "epithermal.beta": (0.1, 1.0),
    "fast.b_g": (0.5, 1.5),
    "fast.c_g": (1.0, 3.0),
    "high.b_g": (0.5, 1.5),
    "high.c_g": (100.0, 200.0),
}

_FAST_HIGH_MODELS = ("general_peak", "maxwellian", "watt")


def _as_energy(E_MeV: np.ndarray) -> np.ndarray:
    """Validate and return the energy grid as a positive 1-D float array.

    Empty arrays are accepted: region-masked component evaluations may
    legitimately receive an empty slice when a region has no bins.
    """
    E = np.asarray(E_MeV, dtype=float)
    if E.ndim != 1:
        raise ValueError("E_MeV must be a 1D array")
    if np.any(~np.isfinite(E)) or np.any(E <= 0):
        raise ValueError("E_MeV must contain finite, strictly positive energies")
    return E


def _require_positive(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return value


def maxwellian_component(E_MeV: np.ndarray, temperature: float) -> np.ndarray:
    """Maxwellian spectrum ``E / T^2 * exp(-E/T)`` (Eq. 5).

    Parameters
    ----------
    E_MeV : np.ndarray
        Energy grid in MeV.
    temperature : float
        Maxwellian temperature in MeV (``2.53e-8`` for thermal neutrons at
        room temperature).

    Returns
    -------
    np.ndarray
        Unnormalized Maxwellian shape on ``E_MeV``.
    """
    E = _as_energy(E_MeV)
    T = _require_positive(temperature, "temperature")
    return E / (T * T) * np.exp(-E / T)


def epithermal_component(
    E_MeV: np.ndarray,
    b: float,
    beta: float,
    E_d: float = ED_MEV,
) -> np.ndarray:
    """FRUIT epithermal shape ``[1 - exp(-(E/Ed)^2)] E^(b-1) exp(-E/beta)``.

    Parameters
    ----------
    E_MeV : np.ndarray
        Energy grid in MeV.
    b : float
        Slope exponent; ``b = 0`` gives the ideal ``1/E`` slowing-down law.
    beta : float
        Characteristic energy (MeV) of the falling side.
    E_d : float, optional
        Low-energy cut-off parameter in MeV (default: ``7.07e-8``).

    Returns
    -------
    np.ndarray
        Unnormalized epithermal shape on ``E_MeV``.
    """
    E = _as_energy(E_MeV)
    beta = _require_positive(beta, "beta")
    E_d = _require_positive(E_d, "E_d")
    cutoff = 1.0 - np.exp(-((E / E_d) ** 2))
    return cutoff * E ** (float(b) - 1.0) * np.exp(-E / beta)


def general_peak_component(
    E_MeV: np.ndarray,
    b_g: float,
    c_g: float,
) -> np.ndarray:
    """Reginatto general peak ``E^(bg-1) exp(-bg E/cg)`` (Eq. 7a).

    ``b_g`` controls the peak width and ``c_g`` the position of the maximum
    in lethargy space (the maximum is at ``E* = c_g (b_g - 1) / b_g`` for
    ``b_g > 1``).

    Parameters
    ----------
    E_MeV : np.ndarray
        Energy grid in MeV.
    b_g : float
        Peak-width exponent (must be positive).
    c_g : float
        Peak-position scale in MeV (must be positive).

    Returns
    -------
    np.ndarray
        Unnormalized peak shape on ``E_MeV``.
    """
    E = _as_energy(E_MeV)
    b_g = _require_positive(b_g, "b_g")
    c_g = _require_positive(c_g, "c_g")
    return E ** (b_g - 1.0) * np.exp(-b_g * E / c_g)


def maxwellian_peak_component(E_MeV: np.ndarray, T_m: float) -> np.ndarray:
    """Maxwellian peak ``E / Tm^2 exp(-E/Tm)`` (Eq. 7b)."""
    return maxwellian_component(E_MeV, T_m)


def watt_component(E_MeV: np.ndarray, b_w: float, c_w: float) -> np.ndarray:
    """Watt fission spectrum ``exp(-E/bw) sinh(sqrt(cw E))`` (Eq. 7c).

    Parameters
    ----------
    E_MeV : np.ndarray
        Energy grid in MeV.
    b_w : float
        Exponential decay parameter in MeV (must be positive).
    c_w : float
        Curvature parameter in 1/MeV (must be positive).

    Returns
    -------
    np.ndarray
        Unnormalized Watt shape on ``E_MeV``.
    """
    E = _as_energy(E_MeV)
    b_w = _require_positive(b_w, "b_w")
    c_w = _require_positive(c_w, "c_w")
    return np.exp(-E / b_w) * np.sinh(np.sqrt(c_w * E))


def _peak_shape(
    E: np.ndarray,
    prefix: str,
    parameters: dict[str, float],
    model: str,
) -> np.ndarray:
    """Evaluate a fast/high-energy peak shape for the selected model."""
    model = str(model).lower()
    if model == "general_peak":
        return general_peak_component(
            E, parameters[f"{prefix}.b_g"], parameters[f"{prefix}.c_g"]
        )
    if model == "maxwellian":
        return maxwellian_peak_component(E, parameters[f"{prefix}.T_m"])
    if model == "watt":
        return watt_component(
            E, parameters[f"{prefix}.b_w"], parameters[f"{prefix}.c_w"]
        )
    raise ValueError(
        f"Unknown {prefix}-energy model {model!r}; "
        f"choose from {_FAST_HIGH_MODELS}"
    )


def component_shapes(
    E_MeV: np.ndarray,
    parameters: dict[str, float],
    fast_model: str = "general_peak",
    high_model: str = "general_peak",
    include_high: bool = True,
) -> dict[str, np.ndarray]:
    """Return the four region-masked component shapes.

    Each shape is evaluated on the full grid and then restricted to its
    energy region (thermal, epithermal, fast, high-energy), so the sum of the
    shapes is a piecewise description of the spectrum.

    Parameters
    ----------
    E_MeV : np.ndarray
        Energy grid in MeV.
    parameters : dict
        Flat parameter mapping with dotted keys, e.g.
        ``{"thermal.temperature": 2.53e-8, "epithermal.b": 0.0, ...}``.
    fast_model : str, optional
        Shape of the fast component: ``'general_peak'`` (default),
        ``'maxwellian'`` or ``'watt'``.
    high_model : str, optional
        Shape of the high-energy component, same options.
    include_high : bool, optional
        Include the high-energy component (default: True).

    Returns
    -------
    dict[str, np.ndarray]
        Mapping with keys ``'thermal'``, ``'epithermal'``, ``'fast'`` and,
        when requested, ``'high'``.
    """
    E = _as_energy(E_MeV)
    params = dict(parameters)

    thermal_mask = E < THERMAL_MAX_MEV
    epithermal_mask = (E >= THERMAL_MAX_MEV) & (E < EPITHERMAL_MAX_MEV)
    fast_mask = (E >= EPITHERMAL_MAX_MEV) & (E < FAST_MAX_MEV)
    high_mask = E >= FAST_MAX_MEV

    thermal = np.zeros_like(E)
    thermal[thermal_mask] = maxwellian_component(
        E[thermal_mask], params["thermal.temperature"]
    )

    epithermal = np.zeros_like(E)
    epithermal[epithermal_mask] = epithermal_component(
        E[epithermal_mask], params["epithermal.b"], params["epithermal.beta"]
    )

    fast = np.zeros_like(E)
    fast[fast_mask] = _peak_shape(E[fast_mask], "fast", params, fast_model)

    shapes = {"thermal": thermal, "epithermal": epithermal, "fast": fast}
    if include_high:
        high = np.zeros_like(E)
        high[high_mask] = _peak_shape(E[high_mask], "high", params, high_model)
        shapes["high"] = high
    return shapes


def pou_spectrum(
    E_MeV: np.ndarray,
    parameters: dict[str, float],
    amplitudes: dict[str, float] | None = None,
    fast_model: str = "general_peak",
    high_model: str = "general_peak",
    include_high: bool = True,
) -> np.ndarray:
    """Build the four-component POU default spectrum.

    Parameters
    ----------
    E_MeV : np.ndarray
        Energy grid in MeV.
    parameters : dict
        Flat parameter mapping with dotted keys.
    amplitudes : dict, optional
        Per-component amplitudes with keys ``'thermal'``, ``'epithermal'``,
        ``'fast'`` and ``'high'``. Missing components default to ``1.0``.
    fast_model, high_model : str, optional
        Peak models, see :func:`component_shapes`.
    include_high : bool, optional
        Include the high-energy component (default: True).

    Returns
    -------
    np.ndarray
        Non-negative default spectrum on ``E_MeV``.
    """
    shapes = component_shapes(
        E_MeV,
        parameters,
        fast_model=fast_model,
        high_model=high_model,
        include_high=include_high,
    )
    amps = dict(amplitudes or {})
    spectrum = np.zeros_like(np.asarray(E_MeV, dtype=float))
    for name, shape in shapes.items():
        spectrum = spectrum + float(amps.get(name, 1.0)) * shape
    return np.maximum(spectrum, 0.0)


def sample_pou_parameters(
    parameter_space: dict[str, tuple[float, float]] | None = None,
    n_samples: int = 100,
    random_state: int | np.random.Generator | None = None,
) -> list[dict[str, float]]:
    """Sample the POU parameter space uniformly in linear scale.

    Parameters
    ----------
    parameter_space : dict, optional
        Mapping ``name -> (low, high)``. Defaults to
        :data:`DEFAULT_POU_PARAMETER_SPACE`.
    n_samples : int, optional
        Number of parameter sets to draw (default: 100).
    random_state : int or np.random.Generator, optional
        Seed or generator for reproducibility.

    Returns
    -------
    list[dict[str, float]]
        ``n_samples`` flat parameter dictionaries.
    """
    space = DEFAULT_POU_PARAMETER_SPACE if parameter_space is None else parameter_space
    if not isinstance(space, dict) or len(space) == 0:
        raise ValueError("parameter_space must be a non-empty dict")
    if not isinstance(n_samples, (int, np.integer)) or n_samples <= 0:
        raise ValueError(f"n_samples must be a positive integer, got {n_samples!r}")

    normalized: dict[str, tuple[float, float]] = {}
    for name, bounds in space.items():
        try:
            low, high = bounds
        except (TypeError, ValueError):
            raise ValueError(
                f"Bounds for {name!r} must be a (low, high) pair, got {bounds!r}"
            ) from None
        low, high = float(low), float(high)
        if not np.isfinite(low) or not np.isfinite(high):
            raise ValueError(f"Bounds for {name!r} must be finite, got {bounds!r}")
        if low > high:
            raise ValueError(
                f"Lower bound for {name!r} ({low}) exceeds upper bound ({high})"
            )
        normalized[name] = (low, high)

    rng = (
        random_state
        if isinstance(random_state, np.random.Generator)
        else np.random.default_rng(random_state)
    )
    names = list(normalized)
    low = np.array([normalized[name][0] for name in names])
    high = np.array([normalized[name][1] for name in names])
    draws = rng.uniform(low, high, size=(int(n_samples), len(names)))
    return [
        {name: float(value) for name, value in zip(names, row, strict=True)}
        for row in draws
    ]
