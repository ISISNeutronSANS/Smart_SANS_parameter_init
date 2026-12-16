# Technical Debt & Defect Register

## Overview

This register documents evidence-based architectural, scientific, and software engineering technical debt identified during the Phase 1 read-only audit. Each entry is classified by:
- **Status Type:** `FACT` (directly proven by code/command), `INFERENCE` (deduced logically from code behavior), `HYPOTHESIS` (plausible risk requiring experimental confirmation), or `UNKNOWN` (unresolved).
- **Severity:** `CRITICAL` (prevents execution/reproducibility), `HIGH` (leads to incorrect science or major architectural failure), `MEDIUM` (maintainability/reliability risk), or `LOW` (minor cleanup).
- **Confidence:** `HIGH`, `MEDIUM`, or `LOW`.

---

## 1. Summary of Technical Debt Items

| ID | Title / Risk | Category | Severity | Status Type | Confidence |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **TD-01** | Undeclared Site-Packages Model Dependency | Reproducibility | **CRITICAL** | FACT | HIGH |
| **TD-02** | Hardcoded Missing Input Data Directory | Reliability | **CRITICAL** | FACT | HIGH |
| **TD-03** | Fixed vs Free Parameter Disconnect in BVLS | Scientific | **HIGH** | FACT | HIGH |
| **TD-04** | Monodisperse Library for Polydisperse Fitting | Scientific | **HIGH** | FACT | HIGH |
| **TD-05** | Hardcoded `C_scale` in Generic Basis Matrix | Architecture | **HIGH** | FACT | HIGH |
| **TD-06** | Unstandardized Euclidean Metric in KDTree | Algorithmic | **HIGH** | FACT | HIGH |
| **TD-07** | Inadequate Test Coverage & Missing Validation | Quality / Test | **HIGH** | FACT | HIGH |
| **TD-08** | Monolithic 1645-Line Fitting Script | Maintainability| **MEDIUM** | FACT | HIGH |
| **TD-09** | Dimensionally Invalid Fallback Uncertainty | Scientific | **MEDIUM** | FACT | HIGH |
| **TD-10** | Monkey Patching BUMPS DREAM MCMC Internals | Compatibility | **MEDIUM** | FACT | HIGH |
| **TD-11** | Rigid Cartesian Grid vs Adaptive Sampling | Performance | **MEDIUM** | FACT | HIGH |
| **TD-12** | Missing Packaging, Metadata, and `.gitignore` | DevOps | **MEDIUM** | FACT | HIGH |
| **TD-13** | Silent Exception Swallowing in Basis Evaluation | Robustness | **LOW** | FACT | HIGH |
| **TD-14** | Orphaned Model Definition Module | Maintainability| **LOW** | FACT | HIGH |

---

## 2. Detailed Technical Debt Reports

### TD-01: Undeclared Site-Packages Model Dependency (`Ellipsoid_Rasberry`)
- **Status Type:** `FACT`
- **Severity:** `CRITICAL` | **Confidence:** `HIGH`
- **Affected Files:**
  - `sas_starting_guess.py`, line 427
  - `Sasview_Fit+report_EllipsoidRasberry.py`, line 78
  - `test_sas_starting_guess.py`, line 44, 79, 110
- **Description & Evidence:**
  The framework and tests call `load_model("Ellipsoid_Rasberry")`. There is no `Ellipsoid_Rasberry.py` in the repository or upstream `sasmodels`. Audit inspection revealed the model exists solely as an unversioned file inside `C:\Users\bvr87662\AppData\Roaming\Python\Python314\site-packages\sasmodels\models\Ellipsoid_Rasberry.py`. Any fresh checkout or CI environment fails immediately with `ImportError`.
- **Root Cause:** A temporary composite model plugin was manually copied into Python's global site-packages directory instead of using `sasmodels`' native composite model syntax (`load_model("ellipsoid+raspberry+power_law")`).
- **Recommended Action:**
  1. Replace `"Ellipsoid_Rasberry"` with `"ellipsoid+raspberry+power_law"` across all scripts and tests.
  2. Verify that `sasmodels.core.load_model` successfully instantiates the mixture model without site-package modifications.
- **Required Verification:** Execute `python -c "from sasmodels.core import load_model; load_model('ellipsoid+raspberry+power_law')"` on a clean Python environment.

---

### TD-02: Hardcoded Missing Input Data Directory Halts Execution
- **Status Type:** `FACT`
- **Severity:** `CRITICAL` | **Confidence:** `HIGH`
- **Affected Files:**
  - `Sasview_Fit+report_EllipsoidRasberry.py`, lines 64, 1426–1430
- **Description & Evidence:**
  ```python
  DATA_DIR = Path("./Furnace_Data2026")
  def main() -> int:
      if not DATA_DIR.exists():
          print(f"ERROR: Data directory does not exist: {DATA_DIR}")
          return 1
  ```
  The directory `./Furnace_Data2026` is hardcoded and absent from the repository. Attempting to execute the primary entry point halts with exit code 1.
- **Root Cause:** Hardcoded absolute/relative local paths without CLI argument parsing or environment variable overrides.
- **Recommended Action:**
  1. Implement CLI argument parsing (`argparse` or `click`) allowing `--data-dir` configuration.
  2. Provide a synthetic or anonymized benchmark dataset under `tests/fixtures/data/`.
- **Required Verification:** Run the batch script with `--data-dir tests/fixtures/data` and verify successful execution through to report generation.

---

### TD-03: Fixed vs Free Parameter Disconnect in BVLS
- **Status Type:** `FACT`
- **Severity:** `HIGH` | **Confidence:** `HIGH`
- **Affected Files:**
  - `sas_starting_guess.py`, lines 165–203, 543–548
  - `Sasview_Fit+report_EllipsoidRasberry.py`, lines 648–661
- **Description & Evidence:**
  `sas_starting_guess.py` classifies `A_scale` and `B_scale` as free linear parameters and solves for them via BVLS. However, `Sasview_Fit+report_EllipsoidRasberry.py` fixes `A_scale = 1.0` and `B_scale = 1.0` during BUMPS fitting. When the BVLS solution $(c_A^*, c_B^*)$ deviates from 1.0, overwriting them downstream produces an unphysical starting state with high $\chi^2_{\text{red}}$.
- **Root Cause:** Incomplete specification of fixed versus free linear parameters in the BVLS basis builder.
- **Recommended Action:** Pass explicit constraints or fixed parameter definitions to `construct_basis_matrix` and `solve_bvls` so that fixed linear scales are evaluated as fixed offsets or absorbed into the residual vector: $\mathbf{y}_{\text{effective}} = \mathbf{y} - \sum_{k \in \text{fixed}} c_k b_k(q)$.
- **Required Verification:** Verify that the starting $\chi^2_{\text{red}}$ computed by BVLS equals the initial $\chi^2_{\text{red}}$ evaluated by BUMPS `problem.chisq()`.

---

### TD-04: Monodisperse Response Library for Polydisperse Fitting
- **Status Type:** `FACT`
- **Severity:** `HIGH` | **Confidence:** `HIGH`
- **Affected Files:**
  - `library_Ellipsoid_Rasberry.h5`
  - `Sasview_Fit+report_EllipsoidRasberry.py`, lines 1470–1490
- **Description & Evidence:**
  The precomputed HDF5 library was generated with monodisperse parameters (`_pd = 0.0`). The batch fitting script explicitly fits lognormal polydispersities with initial widths of 0.2. Monodisperse curves feature sharp form factor oscillations that do not match the smeared experimental scattering curves.
- **Root Cause:** The offline library generator omitted polydispersity widths from `fixed_lib` during response calculation.
- **Recommended Action:**
  1. Add default polydispersity settings (`0.2` or representative width) to the fixed parameter dictionary in library generation.
  2. Document library polydispersity assumptions in HDF5 metadata attributes.
- **Required Verification:** Compare synthetic library fingerprints against fingerprints extracted from polydisperse experimental curves.

---

### TD-05: Hardcoded `C_scale` in Generic Basis Matrix Construction
- **Status Type:** `FACT`
- **Severity:** `HIGH` | **Confidence:** `HIGH`
- **Affected Files:**
  - `sas_starting_guess.py`, lines 316–324
- **Description & Evidence:**
  ```python
  if comp_scale == "C_scale" and power_param is not None and power_param in base_params:
      power_val = base_params.get(power_param, 4.0)
      col = q ** (-float(power_val))
  ```
  The basis construction logic hardcodes `comp_scale == "C_scale"`. For any composite model where the power law is component A or B, or named differently, this analytical optimization is bypassed.
- **Root Cause:** Quick ad-hoc workaround for the specific composite model `Ellipsoid_Rasberry` embedded in what is advertised as a generic framework.
- **Recommended Action:** Generalize component introspection to detect power-law kernels by their underlying model name (`kernel_info.id == "power_law"`) regardless of alphabetical prefix.
- **Required Verification:** Test `construct_basis_matrix` on permutations `power_law+sphere` and `cylinder+power_law`.

---

### TD-06: Unstandardized Euclidean Metric in KDTree Feature Index
- **Status Type:** `FACT`
- **Severity:** `HIGH` | **Confidence:** `HIGH`
- **Affected Files:**
  - `sas_starting_guess.py`, lines 119–124, 384
- **Description & Evidence:**
  The fingerprint vector concatenates $\log_{10}(R_g)$ (1 feature), Porod slope (1 feature), $M_1$ (1 feature), and 10 relative shape bins. The 10 shape bins dominate Euclidean distance in `scipy.spatial.KDTree(self.features)`. Furthermore, variances differ significantly between features.
- **Root Cause:** Omission of feature standardization (z-score scaling) prior to building the spatial index.
- **Recommended Action:**
  1. Compute mean $\boldsymbol{\mu}$ and standard deviation $\boldsymbol{\sigma}$ across all library feature vectors.
  2. Normalize all features: $\mathbf{z} = (\mathbf{f} - \boldsymbol{\mu}) / \boldsymbol{\sigma}$.
  3. Store $\boldsymbol{\mu}$ and $\boldsymbol{\sigma}$ in HDF5 metadata and normalize incoming query vectors before querying the KDTree.
- **Required Verification:** Assert equal variance across feature dimensions and test nearest-neighbor retrieval accuracy across varied size scales.

---

### TD-07: Inadequate Test Coverage & Missing Validation Baselines
- **Status Type:** `FACT`
- **Severity:** `HIGH` | **Confidence:** `HIGH`
- **Affected Files:**
  - `test_sas_starting_guess.py`, lines 1–180
- **Description & Evidence:**
  Existing tests consist of only 5 basic assertions:
  - `test_fingerprint_extraction` tests only `len(fp) == 13` and `np.all(np.isfinite(fp))` on one clean synthetic curve.
  - Zero tests exist for edge cases: noisy data, flat data, negative intensities, divergent points, empty data.
  - Zero tests exist for `Sasview_Fit+report_EllipsoidRasberry.py`.
  - Zero characterisation tests capture existing end-to-end fit outputs.
  - Zero independent scientific validation tests exist against analytical solutions or published benchmarks.
- **Root Cause:** Rapid prototyping without establishing continuous testing or verification standards.
- **Recommended Action:** Establish a three-tier test suite (Characterisation, Acceptance, Scientific Validation) following `tests/AGENTS.md`.
- **Required Verification:** Achieve $>90\%$ code coverage across all core modules with automated regression assertions.

---

### TD-08: Monolithic 1645-Line Fitting Script
- **Status Type:** `FACT`
- **Severity:** `MEDIUM` | **Confidence:** `HIGH`
- **Affected Files:**
  - `Sasview_Fit+report_EllipsoidRasberry.py` (1645 lines)
- **Description & Evidence:**
  A single script mixes data loading, BUMPS problem formulation, optimization, MCMC sampling, Matplotlib plotting, CSV export, and monkey-patching. High cyclomatic complexity makes unit testing impossible.
- **Root Cause:** Evolution from a one-off laboratory script to production batch fitting without refactoring.
- **Recommended Action:** Refactor into modular components under `smart_sans/`:
  - `fitting/bumps_interface.py`
  - `fitting/amoeba.py`
  - `fitting/dream.py`
  - `reporting/plots.py`
  - `reporting/summary.py`
- **Required Verification:** Run modularized batch fit on test fixtures and verify exact matching of fit results.

---

### TD-09: Dimensionally Invalid Fallback Uncertainty
- **Status Type:** `FACT`
- **Severity:** `MEDIUM` | **Confidence:** `HIGH`
- **Affected Files:**
  - `Sasview_Fit+report_EllipsoidRasberry.py`, line 736
- **Description & Evidence:**
  ```python
  uncertainty = np.sqrt(np.maximum(np.abs(intensity), 1.0))
  ```
  Applies Poisson error $\sqrt{I}$ directly to calibrated macroscopic cross sections $[\text{cm}^{-1}]$. Calibrated intensities are typically $10^{-3}$ to $10^2$, where $\sqrt{I}$ has completely wrong magnitude and dimensions.
- **Root Cause:** Confusing normalized scattering cross sections with raw photon/neutron detector counts.
- **Recommended Action:** Require experimental uncertainties from input data files; if missing, synthesize justifiable relative error (e.g. $\sigma(q) = \max(0.05 \cdot I(q), \sigma_{\min})$).
- **Required Verification:** Unit test ensuring simulated error matches physical scale and unit requirements.

---

### TD-10: Monkey Patching BUMPS DREAM MCMC Internals
- **Status Type:** `FACT`
- **Severity:** `MEDIUM` | **Confidence:** `HIGH`
- **Affected Files:**
  - `Sasview_Fit+report_EllipsoidRasberry.py`, lines 43–52
- **Description & Evidence:**
  Directly mutates `bumps.dream.state.MCMCDraw.mark_outliers` at runtime to prevent index crashes under NumPy 2.x.
- **Root Cause:** Upstream BUMPS incompatibility with NumPy 2.x array indexing.
- **Recommended Action:** Encapsulate compatibility workaround in `smart_sans.compat` with unit tests checking behavior across NumPy versions.
- **Required Verification:** Run DREAM MCMC test under NumPy 1.x and NumPy 2.x to verify chain stability.

---

### TD-11: Rigid Cartesian Grid vs Adaptive Sampling
- **Status Type:** `FACT`
- **Severity:** `MEDIUM` | **Confidence:** `HIGH`
- **Affected Files:**
  - `sas_starting_guess.py`, lines 434–444
- **Description & Evidence:**
  Uses `np.meshgrid` Cartesian product to sample parameter space. For $D$ nonlinear parameters and $K$ points per parameter, complexity is $O(K^D)$. This limits library generation to tiny models and misses narrow sensitivity regions.
- **Root Cause:** Incomplete implementation of sensitivity-aware sampling requirements from `starting_value_generator.md`.
- **Recommended Action:** Implement Latin Hypercube Sampling (LHS) or Sobol sequences with finite-difference gradient weighting.
- **Required Verification:** Benchmark library generation time and coverage density versus Cartesian grid.

---

### TD-12: Missing Packaging, Metadata, and `.gitignore`
- **Status Type:** `FACT`
- **Severity:** `MEDIUM` | **Confidence:** `HIGH`
- **Affected Files:**
  - Repository root
- **Description & Evidence:**
  There is no `pyproject.toml`, `setup.py`, `requirements.txt`, or `.gitignore`. Working tree contains unstaged line-ending modifications, and output files risk accidental commit.
- **Root Cause:** Project conceived as a collection of loose scripts.
- **Recommended Action:**
  1. Add standard scientific `.gitignore` ignoring reports, temporary HDF5 files, and virtual environments.
  2. Add `pyproject.toml` declaring package metadata, dependencies, and entrypoints.
- **Required Verification:** Successfully install package via `pip install -e .` in a fresh environment.

---

### TD-13: Silent Exception Swallowing in Basis Evaluation
- **Status Type:** `FACT`
- **Severity:** `LOW` | **Confidence:** `HIGH`
- **Affected Files:**
  - `sas_starting_guess.py`, line 324, 467, 549
- **Description & Evidence:**
  Bare `except Exception:` blocks silently replace invalid basis columns with `zeros_like(q)` or skip candidate evaluation without logging warnings.
- **Root Cause:** Defensive programming preventing crashes during library generation.
- **Recommended Action:** Replace bare exceptions with specific error handling (`ValueError`, `RuntimeError`) and structured logging.
- **Required Verification:** Trigger invalid parameter evaluations and verify appropriate warning logs.

---

### TD-14: Orphaned Model Definition Module (`EllipsoidEllipsoidPowerLaw.py`)
- **Status Type:** `FACT`
- **Severity:** `LOW` | **Confidence:** `HIGH`
- **Affected Files:**
  - `EllipsoidEllipsoidPowerLaw.py`, lines 1–8
- **Description & Evidence:**
  Defines an `ellipsoid+ellipsoid+power_law` model that is never imported or used.
- **Root Cause:** Leftover experiment from prior model exploration.
- **Recommended Action:** Document purpose in model catalog or remove if obsolete.
- **Required Verification:** Verify repository passes all checks without referencing this module.
