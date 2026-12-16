# Dependency Map: Smart SANS Parameter Initialization Framework

## 1. Overview & Dependency Architecture

The repository exhibits a multi-layered dependency profile consisting of:
1. **Core scientific stack:** NumPy, SciPy, h5py.
2. **SAS domain libraries:** `sasmodels`, `bumps`, `sasdata`.
3. **Internal inter-module dependencies:** Tight coupling between scripts and the library file.
4. **Critical hidden / environmental dependencies:** Undeclared model plugins in Python site-packages and missing input data folders.

```
┌────────────────────────────────────────────────────────────────────────┐
│                   Batch Fitting & Reporting Application                │
│                 Sasview_Fit+report_EllipsoidRasberry.py                │
└────────────┬─────────────┬─────────────┬─────────────┬─────────────────┘
             │             │             │             │
             ▼             ▼             ▼             ▼
      ┌──────────────┐ ┌─────────┐ ┌───────────┐ ┌──────────────────────┐
      │ sasdata      │ │ bumps   │ │ sasmodels │ │ sas_starting_guess.py│
      └──────────────┘ └─────────┘ └─────┬─────┘ └──────────┬───────────┘
                                         │                  │
                                         ▼                  ▼
                              ┌────────────────────┐ ┌──────────────────┐
                              │ Hidden site-package│ │ library_*.h5     │
                              │ Ellipsoid_Rasberry │ │ (HDF5 DB)        │
                              └────────────────────┘ └──────┬───────────┘
                                                            │
                                                            ▼
                                              ┌─────────────────────────┐
                                              │ SciPy & NumPy           │
                                              │ (lsq_linear, KDTree)    │
                                              └─────────────────────────┘
```

---

## 2. Internal Repository Dependencies

| Source File | Imports / References | Target Component | Purpose & Nature |
| :--- | :--- | :--- | :--- |
| `Sasview_Fit+report_...py` | `from sas_starting_guess import BasisLibrary, generate_library, get_starting_guess` | `sas_starting_guess.py` | Imports core SNLS/ANN guess framework |
| `Sasview_Fit+report_...py` | `STARTING_GUESS_LIBRARY_PATH = Path("library_Ellipsoid_Rasberry.h5")` | `library_Ellipsoid_Rasberry.h5` | Hardcoded path to precomputed response database |
| `Sasview_Fit+report_...py` | `DATA_DIR = Path("./Furnace_Data2026")` | `Furnace_Data2026/` | Hardcoded input data folder (MISSING from repo) |
| `test_sas_starting_guess.py` | `from sas_starting_guess import ...` | `sas_starting_guess.py` | Unit tests for library generation and BVLS |
| `EllipsoidEllipsoidPowerLaw.py` | *(None)* | *(None)* | Orphaned standalone model; no internal callers |

---

## 3. External Runtime Dependencies

| Package | Minimum Required | Verified Environment | Used Modules / Symbols | Criticality |
| :--- | :--- | :--- | :--- | :--- |
| **Python** | `>= 3.9` | `3.14.6` | Standard library: `pathlib`, `typing`, `csv`, `tempfile`, `unittest` | Runtime platform |
| **NumPy** | `>= 1.22` | `2.4.6` | `ndarray`, `polyfit`, `interp`, `trapezoid` / `trapz`, `meshgrid`, `column_stack` | Fundamental data structure |
| **SciPy** | `>= 1.8` | `1.18.0` | `scipy.optimize.lsq_linear(method="bvls")`, `scipy.spatial.KDTree` | Linear solver and spatial index |
| **h5py** | `>= 3.6` | `3.16.0` | `h5py.File` (read/write gzip-compressed datasets, attributes) | Response library persistence |
| **sasmodels** | `>= 1.0.6` | Installed | `load_model`, `load_model_info`, `empty_data1D`, `DirectModel`, `Model`, `Experiment` | Model evaluation & simulation |
| **bumps** | `>= 0.9` | Installed | `FitProblem`, `fit`, `bumps.dream.state.MCMCDraw` | Optimization & MCMC sampling |
| **sasdata** | `>= 0.1` | Installed | `sasdata.dataloader.loader.Loader` | 1D SAS data parsing & ingestion |
| **matplotlib** | `>= 3.5` | Installed | `pyplot`, `matplotlib.use("Agg")` | Diagnostic figure rendering |

---

## 4. Hidden & Environmental Dependencies (Critical Audit Findings)

### 4.1 Hidden Site-Packages Plugin Model: `sasmodels.models.Ellipsoid_Rasberry`
- **Location:** `C:\Users\bvr87662\AppData\Roaming\Python\Python314\site-packages\sasmodels\models\Ellipsoid_Rasberry.py`
- **Nature:** Uncommitted, undeclared file living outside the Git repository.
- **Evidence:**
  In `sas_starting_guess.py` and `Sasview_Fit+report_...py`, code invokes:
  ```python
  kernel = load_model("Ellipsoid_Rasberry")
  ```
  `Ellipsoid_Rasberry` is not part of upstream `sasmodels`. Running this code in any fresh virtual environment fails immediately with:
  ```
  ImportError: No module named 'sasmodels.models.Ellipsoid_Rasberry'
  ```
- **Remediation:** Replace `"Ellipsoid_Rasberry"` with the standard built-in sasmodels composite expression:
  ```python
  kernel = load_model("ellipsoid+raspberry+power_law")
  ```
  This is 100% portable and natively parsed by `sasmodels.core.load_model_info`.

### 4.2 Missing Experimental Input Directory: `Furnace_Data2026/`
- **Location:** Hardcoded in `Sasview_Fit+report_EllipsoidRasberry.py:64`:
  ```python
  DATA_DIR = Path("./Furnace_Data2026")
  ```
- **Nature:** The directory `Furnace_Data2026` does not exist in the repository.
- **Impact:** Running `python "Sasview_Fit+report_EllipsoidRasberry.py"` immediately halts with exit code 1:
  ```
  ERROR: Data directory does not exist: Furnace_Data2026
  ```
- **Remediation:**
  1. Add configurable CLI argument (`--data-dir`) with sensible fallback.
  2. Provide a synthetic or anonymized benchmark dataset under `tests/fixtures/` for automated verification.

### 4.3 Runtime Monkey Patch on BUMPS DREAM MCMC
- **Location:** `Sasview_Fit+report_EllipsoidRasberry.py:43–52`:
  ```python
  _original_mark_outliers = dream_state.MCMCDraw.mark_outliers
  def _safe_mark_outliers(self, *args, **kwargs):
      _original_mark_outliers(self, *args, **kwargs)
      if isinstance(self._good_chains, np.ndarray):
          if len(self._good_chains) == 0:
              self._good_chains = slice(None, None)
          elif self._good_chains.dtype != int:
              self._good_chains = self._good_chains.astype(int)
  dream_state.MCMCDraw.mark_outliers = _safe_mark_outliers
  ```
- **Nature:** Monkey patch injected at import time into `bumps.dream.state`.
- **Reason:** Upstream BUMPS historically generated boolean / float chain index arrays that trigger deprecation or typing errors in NumPy 2.x.
- **Risk:** Fragile dependency on private internals of `bumps.dream.state.MCMCDraw`.
- **Remediation:** Isolate into a dedicated compatibility adapter module (`smart_sans.compat.bumps_patch`) with version-conditioned execution.

### 4.4 NumPy 2.0+ Compatibility Shims
- **Evidence:** `sas_starting_guess.py:100`:
  ```python
  trapz_func = getattr(np, "trapezoid", getattr(np, "trapz", None))
  ```
- **Nature:** `np.trapz` was removed in NumPy 2.0 in favor of `np.trapezoid`. The fallback shim is correct, but indicates transitional NumPy 1.x / 2.x dependencies.

---

## 5. Development & Packaging Tooling Gaps

| Capability | Current State | Risk / Impact | Recommended Tooling |
| :--- | :--- | :--- | :--- |
| **Packaging Metadata** | **Missing** (no `pyproject.toml`, `setup.py`) | Cannot be packaged, versioned, or installed as a dependency | `pyproject.toml` with `flit_core` or `hatchling` |
| **Dependency Specification** | **Missing** (no `requirements.txt`, `environment.yml`) | Environment non-reproducibility across machines | Pinned `requirements.txt` and `pyproject.toml` optional deps |
| **Test Runner & Coverage** | Only `unittest test_sas_starting_guess.py` | No test discovery, test isolation, or coverage metrics | `pytest` + `pytest-cov` |
| **Code Formatting & Linting** | **Missing** (inconsistent style across files) | High code smell, silent syntax regressions | `ruff` (formatting and linting) |
| **Static Type Checking** | **Missing** (type annotations partial/unchecked) | Runtime TypeError / AttributeError | `mypy` |
| **Continuous Integration (CI)** | **Missing** (no `.github/workflows`) | Regressions uncaught on commits | GitHub Actions workflow matrix (Linux, Windows, macOS) |
| **Source Control Configuration** | **Missing `.gitignore`** | Temporary files, caches, and large `.h5` files at risk of commit | Standard scientific Python `.gitignore` |
