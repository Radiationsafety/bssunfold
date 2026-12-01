# Reference-spectrum provenance

This library is an independent reimplementation of the "GUESS" starting-spectrum idea described for the BUMS package (Sweezy, Hertel & Veinot, *Nucl. Instrum. Methods Phys. Res. A* 476 (2002) 263-269). No source code from the BUMS/BUMS2 repositories is included.

Each CSV stores three columns: `E_lo_MeV`, `E_hi_MeV`, `fluence_per_bin`. The stored value is the integrated fluence over the bin; `load_reference_spectrum` converts it to differential fluence per unit lethargy (`dphi/dlnE`), the convention used throughout `bssunfold`.

## Literature spectra

The four ISO entries are taken from the IAEA Compendium of Neutron Spectra and Detector Responses for Radiation Protection Purposes. The numeric columns are already present in this repository at `tests/MonteCarlo_Calculated_spectra_from_IAEA_Comp_for_comparison.csv`, where they are used as reference spectra in the IAEA unfolding notebooks. They were converted from centre-grid values to bin edges plus integrated fluence; no external source was copied.

- `iso_cf252` — column `ISO_ref_Cf252`, ISO 8529 Cf-252 spectrum.
- `iso_cf252_2` — column `ISO_ref_Cf252_2`, alternate Cf-252 normalisation.
- `iso_ambe` — column `ISO_ref_AmBe`, ISO 8529 Am-Be(alpha,n) spectrum.
- `iso_amb` — column `ISO_ref_AmB`, ISO 8529 Am-B(alpha,n) spectrum.

## Analytic spectra

These are generated from published functional forms on the same 61-point energy grid; parameters are documented in `manifest.csv`.

- `flat` — constant fluence per unit lethargy.
- `one_over_e` — `phi_ln(E) proportional to 1/E`.
- `maxwellian_thermal` — `E^1.5 exp(-E/kT)` with `kT = 2.53e-8 MeV` (293.6 K).
- `moderated_mix` — 0.3 Maxwellian + 0.5 `1/E` + 0.2 ISO Cf-252.

## Extending the library

Add a CSV with the same three columns, append a row to `manifest.csv` with a `description` and `source`, and add a unit test verifying non-negative fluence and the energy range. Prefer entries whose source is a published standard; record the DOI or report number in `source`.
