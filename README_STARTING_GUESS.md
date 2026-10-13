# Pure-Python Starting Parameter Guess Framework for SasView

A high-performance, zero-compilation, GUI-less framework for automatically finding optimal starting parameters for arbitrary `sasmodels` models and mixture combinations.

---

## 1. Overview & Motivation

Nonlinear optimization algorithms (Nelder-Mead/Amoeba, Levenberg-Marquardt, DREAM MCMC) for Small-Angle Scattering (SAS) data frequently fail or converge to unphysical local minima if initial parameters are far from the true solution.

Prior tools like **pySASA** solved this using Separable Nonlinear Least Squares (SNLS) and precomputed basis libraries, but required:
* Compiling C and Fortran code (`Find_nl0.so`, `BVLS.f90`, `dqag_dqagi.f95`).
* A desktop GUI (`pySASA_GUI.py`) and rigid ASCII input cards.
* Hard-coded custom analytical models, preventing usage with general SasView plugins or custom mixtures.

This framework re-engineers those core principles into **pure Python**:
1. **Zero Compilation**: Uses SciPy's Fortran-free bounded linear least squares (`scipy.optimize.lsq_linear`) and spatial indexing (`scipy.spatial.KDTree`).
2. **Headless & Scriptable**: No GUI; callable directly from automated batch-fitting scripts (e.g., `Sasview_Fit+report_EllipsoidRasberry.py`).
3. **Arbitrary Model Support**: Automatically inspects any `sasmodels` kernel, decomposing parameters into **linear** (scales, backgrounds) and **nonlinear** (radii, aspect ratios, polydispersity).
4. **Physical Fingerprinting**: Scale-invariant feature vectors that match overall curve shapes across orders of magnitude in intensity.

---

## 2. Benchmark Results on Experimental Data

Tested against experimental furnace SANS data (`Furnace_Data2026`) using the composite `Ellipsoid_Rasberry` (`ellipsoid + raspberry + power_law`) model:

| Metric | Hard-coded Initial Values | Library Seed (This Framework) | Improvement |
| :--- | :--- | :--- | :--- |
| **Initial Estimated $\chi^2_{\text{red}}$** | $460.2$ | $164.6$ | **2.8x reduction** |
| **Final Converged $\chi^2_{\text{red}}$ (Amoeba)** | $91.03$ | **$12.52$** | **> 7.2x better fit quality!** |
| **Starting Guess Query Time** | N/A | **$0.55\text{ s}$** | Near instantaneous |

> **Result:** The hard-coded starting values were trapped in a severe local minimum ($\chi^2_{\text{red}} \approx 91$). The library-seeded starting values allowed Amoeba to escape the local trap and find a minimum with $\chi^2_{\text{red}} \approx 12.5$.

---

## 3. Architecture & Key Algorithms

```
[ Experimental Curve (q, I) ]
               │
               ▼
   [ Extract Fingerprint ]
   • Low-q log10(Rg)
   • High-q Porod slope
   • First intensity moment M1
   • Normalized relative shape profile
               │
               ▼
    [ Query KDTree Index ] ──────────► [ Offline Response Library ]
         (Top K candidates)                (HDF5: Canonical basis & features)
               │
               ▼
    [ BVLS Linear Solver ]
   • min || W (I - B c) ||^2
   • Non-negativity bounds (c >= 0)
   • Solves component scales & bkg
               │
               ▼
    [ Candidate Re-ranking ]
   • Select candidate with lowest chi2
               │
               ▼
[ Optimal Starting Seed (Linear + Nonlinear) ] ──► [ BUMPS Optimization ]
```

### Separable Nonlinear Least Squares (SNLS)
Any scattering intensity function can be expressed as:
$$I(q) = \sum_{k} c_k \cdot b_k(q; \boldsymbol{n}) + c_{\text{bkg}}$$
Where:
* $\boldsymbol{n}$: Nonlinear parameters (radii, thicknesses, polydispersities).
* $\boldsymbol{c}$: Linear parameters ($A\_scale, B\_scale, C\_scale, \text{background}$).

When $\boldsymbol{n}$ is fixed to a candidate configuration, the linear weights $\boldsymbol{c} \ge 0$ can be solved **instantaneously and optimally** using `scipy.optimize.lsq_linear(bounds=(0, np.inf))`.

---

## 4. API Reference

### `extract_fingerprint(q, intensity, n_shape_bins=10)`
Extracts a scale- and background-invariant physical fingerprint vector from 1D data.
* **Returns:** 1D `numpy.ndarray` containing $\log_{10}(R_g)$, Porod slope, moment $M_1$, and relative shape bins.

### `inspect_model_parameters(kernel)`
Introspects a `sasmodels` kernel and categorizes parameters into:
* `linear_params`: List of parameters solved via BVLS (`scale`, component `*_scale`, `background`).
* `nonlinear_params`: List of parameters searched or refined.

### `generate_library(kernel_name, output_path, nonlinear_sampling_grid, fixed_params=None, ...)`
Builds an offline HDF5 response database on a canonical $q$-grid and saves precomputed features and parameter vectors.

### `BasisLibrary(h5_path)`
Loads an HDF5 library and builds an in-memory `scipy.spatial.KDTree` index for $O(\log N)$ nearest-neighbor queries.

### `get_starting_guess(q, intensity, uncertainty, kernel, library=None, ...)`
The primary public API. Queries the nearest library candidates, runs BVLS on each to determine optimal component scales, and returns the best starting parameter dictionary with fallback safety.

---

## 5. Usage Example

### A. Generating a Library for Any Model
```python
import numpy as np
from sas_starting_guess import generate_library

# 1. Define parameter grids for key nonlinear dimensions
sampling_grid = {
    "A_radius_polar": np.logspace(np.log10(300), np.log10(2500), 5),
    "A_radius_equatorial": np.logspace(np.log10(200), np.log10(1500), 5),
    "B_radius_lg": np.logspace(np.log10(300), np.log10(1500), 4),
    "B_radius_sm": np.logspace(np.log10(100), np.log10(600), 4),
}

# 2. Fixed physical constants
fixed_params = {
    "A_sld": 0.7,
    "A_sld_solvent": 0.0,
    "B_sld_lg": 0.0,
    "B_sld_sm": 3.8,
    "B_sld_solvent": 0.0,
    "C_power": 4.0,
}

# 3. Generate and save library
lib = generate_library(
    kernel_name="Ellipsoid_Rasberry",
    output_path="library_Ellipsoid_Rasberry.h5",
    nonlinear_sampling_grid=sampling_grid,
    fixed_params=fixed_params,
    q_points=50,
)
```

### B. Calling Within a Fitting Script
```python
from sasmodels.core import load_model
from sas_starting_guess import BasisLibrary, get_starting_guess

kernel = load_model("Ellipsoid_Rasberry")
library = BasisLibrary("library_Ellipsoid_Rasberry.h5")

# Inside fit_one_file:
seed_params, red_chisq, success = get_starting_guess(
    q=q,
    intensity=intensity,
    uncertainty=uncertainty,
    kernel=kernel,
    library=library,
    fixed_params=fixed_params,
    fallback_values=INITIAL_VALUES,
    top_k=50,
)

# Apply seed_params to BUMPS model:
for param_name, value in seed_params.items():
    model.setParam(param_name, value)

# Proceed with standard BUMPS fit...
```
