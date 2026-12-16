# System Architecture: Smart SANS Parameter Initialization Framework

## 1. System Overview & Purpose

The **Smart SANS Parameter Initialization Framework** is a pure-Python, zero-compilation software package designed to automatically produce optimal initial parameter estimates for nonlinear optimization and Markov Chain Monte Carlo (MCMC) fits of Small-Angle Scattering (SAS) data using SasView / `sasmodels` and BUMPS.

Nonlinear least-squares fitting (Nelder-Mead / Amoeba, Levenberg-Marquardt) and Bayesian inference (DREAM MCMC) in SAS are notoriously sensitive to starting parameters. In complex composite or multi-component models (e.g. core-shell structures, mixtures of shapes, power-law aggregation tails), poor initial guesses lead directly to convergence in unphysical local minima, high $\chi^2_{\text{red}}$, or excessive convergence times.

The framework addresses this problem using **Separable Nonlinear Least Squares (SNLS)** and **Approximate Nearest Neighbor (ANN)** retrieval:
1. It separates scattering parameters into **linear** (scales, volume fractions, background) and **nonlinear** (radii, aspect ratios, polydispersity).
2. For candidate nonlinear configurations precomputed in an offline response library, the linear weights are solved instantaneously using Bounded Variable Least Squares (BVLS).
3. Runtime retrieval matches a scale-invariant physical fingerprint of the experimental data against the precomputed library using a spatial $k$-d tree, tests top candidate configurations via BVLS, and passes the optimal starting vector directly into SasView / BUMPS.

---

## 2. Repository Layout & Existing Structural Boundaries

The current repository layout is flat, with scripts, tests, data libraries, and documentation residing in the root folder alongside skeleton component directories containing only guidelines:

```
C:\ISIS_SAS_project\Smart_SANS_parameter_init\
├── AGENTS.md                                # Root development instructions
├── REHABILITATION.md                        # Audit and rehabilitation specification
├── ReleaseNotesGuides.md                    # Release notes guidance
├── README.md                                # User overview and quickstart
├── sasmodels_generalized_starting_values.md # Architectural design specification
├── starting_value_generator.md              # Requirements and roadmap notes
│
├── sas_starting_guess.py                    # Core framework (SNLS, fingerprint, BVLS, KDTree)
├── test_sas_starting_guess.py               # Unit test suite for sas_starting_guess.py
├── Sasview_Fit+report_EllipsoidRasberry.py  # Monolithic batch fitting script (~1645 lines)
├── EllipsoidEllipsoidPowerLaw.py            # Standalone composite model definition
├── library_Ellipsoid_Rasberry.h5            # Precomputed HDF5 basis response library
│
├── docs/
│   └── AGENTS.md                            # Documentation agent instructions (no docs yet)
├── gui/
│   └── AGENTS.md                            # GUI agent instructions (no GUI yet)
├── reduction/
│   └── AGENTS.md                            # Data reduction agent instructions
├── scientific/
│   └── AGENTS.md                            # Scientific algorithm agent instructions
└── tests/
    └── AGENTS.md                            # Test suite agent instructions (no tests in dir)
```

### Key Observation on Directory Usage
- **Subdirectories are empty placeholders**: `docs/`, `gui/`, `reduction/`, `scientific/`, and `tests/` contain only their respective `AGENTS.md` files.
- **Production code is unbundled**: There is no `pyproject.toml`, `setup.py`, `setup.cfg`, or `requirements.txt`. Code cannot currently be installed via `pip install -e .`.
- **Tests are unorganized**: The only test file (`test_sas_starting_guess.py`) resides in the root directory rather than `tests/`.

---

## 3. Component Breakdown & Responsibilities

The system consists of four primary functional layers:

```
┌────────────────────────────────────────────────────────────────────────┐
│                        User / Workflow Layer                           │
│        (CLI Scripts, SasView Batch Fitting, Automated Pipelines)       │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                   Runtime Guess Engine (Public API)                    │
│      sas_starting_guess.get_starting_guess()                           │
└───────────┬───────────────────────┬────────────────────────┬───────────┘
            │                       │                        │
            ▼                       ▼                        ▼
┌───────────────────────┐ ┌───────────────────┐ ┌────────────────────────┐
│ Fingerprint Extractor │ │ Offline Library   │ │ Linear Subspace Solver │
│ extract_fingerprint() │ │ BasisLibrary      │ │ solve_bvls()           │
│                       │ │ (HDF5 + KDTree)   │ │ (scipy.lsq_linear)     │
└───────────────────────┘ └───────────────────┘ └───────────┬────────────┘
                                                            │
                                                            ▼
┌────────────────────────────────────────────────────────────────────────┐
│                  sasmodels Kernel Introspection Layer                  │
│   construct_basis_matrix(), inspect_model_parameters(), resolve_name() │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                      Underlying SAS Engines                            │
│           sasmodels (DirectModel)  |  BUMPS (FitProblem)               │
└────────────────────────────────────────────────────────────────────────┘
```

### 3.1 Feature Extraction / Physical Fingerprint (`extract_fingerprint`)
- **Location:** `sas_starting_guess.py` (lines 37–124)
- **Responsibility:** Condenses an arbitrary scattering curve $(q, I)$ into a fixed-length scale-invariant feature vector $\mathbf{f} \in \mathbb{R}^{3 + n_{\text{bins}}}$.
- **Extracted Attributes:**
  1. Low-$q$ Guinier radius estimate: $\log_{10}(R_g)$ computed from linear fit of $\ln(I) \text{ vs } q^2$.
  2. High-$q$ Porod decay slope: $\alpha = \frac{d\ln I}{d\ln q}$ from tail points.
  3. Normalized first intensity moment: $M_1 = \log_{10}\left( \int q I(q) dq / \int I(q) dq \right)$.
  4. Resampled relative shape profile: $n_{\text{shape\_bins}}$ log-spaced points of $\log_{10}(I(q)) - \max(\log_{10}(I(q)))$.
- **Output:** 1D `numpy.ndarray` (default length: 13).

### 3.2 Model Introspection & Parameter Classification
- **Location:** `sas_starting_guess.py` (lines 129–203)
- **Functions:** `resolve_parameter_name()`, `get_all_kernel_parameter_names()`, `inspect_model_parameters()`
- **Responsibility:** Interrogates `kernel.info.parameters` from `sasmodels` to categorize parameters into:
  - **Linear parameters:** Multipliers solved via linear least squares (`*_scale`, `scale`, `background`).
  - **Nonlinear parameters:** Shape, size, orientation, and SLD variables (`radius*`, `*pd*`, `sld*`, etc.).
  - **Synonym / Alias resolution:** Normalizes parameter names (e.g., mapping `asolventsld` $\to$ `asldsolvent`).

### 3.3 Linear Subspace Solver (`solve_bvls`)
- **Location:** `sas_starting_guess.py` (lines 208–252)
- **Responsibility:** Given a design basis matrix $\mathbf{B}(q) \in \mathbb{R}^{N \times P}$, measured intensities $\mathbf{y} \in \mathbb{R}^N$, and uncertainties $\boldsymbol{\sigma} \in \mathbb{R}^N$, solves the constrained weighted least-squares problem:
  $$\min_{\mathbf{c}} \|\mathbf{W}(\mathbf{y} - \mathbf{B}\mathbf{c})\|_2^2 \quad \text{subject to } \mathbf{l} \le \mathbf{c} \le \mathbf{u}$$
  where $\mathbf{W} = \text{diag}(1/\sigma_i)$, $\mathbf{l} \ge 0$, and $\mathbf{u} = \infty$.
- **Technology:** `scipy.optimize.lsq_linear(method="bvls")` in pure Python.

### 3.4 Multi-Component Basis Matrix Construction (`construct_basis_matrix`)
- **Location:** `sas_starting_guess.py` (lines 257–353)
- **Responsibility:** Evaluates independent component profiles for a candidate nonlinear parameter set $\boldsymbol{n}$.
- **Matrix Structure:**
  $$\mathbf{B}(q) = \begin{bmatrix} b_1(q) & b_2(q) & \dots & b_K(q) & 1.0 \end{bmatrix}$$
  where each column $b_k(q)$ represents one model component evaluated with its scale set to 1.0 and all other scales set to 0.0. The final column is a constant vector of $1.0$ representing a flat background.

### 3.5 Offline Response Library (`BasisLibrary` & `generate_library`)
- **Location:** `sas_starting_guess.py` (lines 358–494)
- **Data Persistence:** HDF5 file (`.h5`) containing:
  - `q_grid`: Canonical log-spaced $q$ vector (length $M$).
  - `param_names`: Array of string parameter names (length $D$).
  - `param_values`: Array of sampled configurations (shape $S \times D$).
  - `features`: Precomputed fingerprint vectors (shape $S \times F$).
- **Spatial Index:** In-memory `scipy.spatial.KDTree` instantiated over `features` for $O(\log S)$ query time.

### 3.6 Runtime Guess Generator (`get_starting_guess`)
- **Location:** `sas_starting_guess.py` (lines 499–569)
- **Workflow:**
  1. Computes $\mathbf{f}_{\text{meas}} = \text{extract\_fingerprint}(q, I)$.
  2. Queries `library.query(\mathbf{f}_{\text{meas}}, \text{top\_k}=K)$` to retrieve candidate indices.
  3. Constructs $\mathbf{B}(q)$ on experimental $q$ for each candidate and solves $\mathbf{c}_{\text{opt}}$ via BVLS.
  4. Ranks candidates by reduced chi-squared:
     $$\chi^2_{\text{red}} = \frac{1}{N - P} \sum_{i=1}^N \left(\frac{y_i - (\mathbf{B}\mathbf{c}_{\text{opt}})_i}{\sigma_i}\right)^2$$
  5. Selects candidate with minimal $\chi^2_{\text{red}}$ and returns dictionary of merged parameters.
  6. Safely falls back to `fallback_values` if library lookup fails or $\chi^2_{\text{red}} > \text{max\_fallback\_chisq}$.

### 3.7 Monolithic Fitting & Reporting Application (`Sasview_Fit+report_EllipsoidRasberry.py`)
- **Location:** Root directory (~1645 lines)
- **Responsibility:**
  - Loads 1D experimental SAS data from `Furnace_Data2026/` using `sasdata.dataloader.loader.Loader`.
  - Sets up BUMPS `FitProblem` and runs Stage 1 local optimization (Amoeba or Levenberg-Marquardt).
  - Implements a two-pass Amoeba strategy: Pass 1 fixes polydispersities to 0.2; Pass 2 refines all parameters.
  - Runs Stage 2 Bayesian MCMC parameter uncertainty estimation using BUMPS DREAM.
  - Generates publication-ready plots (data, theory, residuals), curve CSV files, and multi-file summary tables.

---

## 4. Data Flow Architecture

### Pipeline 1: Offline Response Library Generation
```
[ User Parameter Grids: {θ_j: [val_1, ...]} ]
                      │
                      ▼
            [ Cartesian Meshgrid ] ──────────► (S parameter combinations)
                      │
                      ▼
   [ sasmodels DirectModel(canonical_q) ]
   • Evaluate Component A (scale=1, others=0)
   • Evaluate Component B (scale=1, others=0)
   • Evaluate PowerLaw Component
                      │
                      ▼
       [ Normalized Component Sum ] ─────────► (Synthetic canonical I(q))
                      │
                      ▼
          [ extract_fingerprint() ] ──────────► (Feature vector f ∈ R^F)
                      │
                      ▼
       [ Persist to HDF5 Database ] ─────────► (q_grid, param_values, features)
```

### Pipeline 2: Runtime Seeding & Optimization
```
[ Experimental File (q, I, σ) ]
              │
              ▼
    [ Data Filter & Clean ] (Finite check, q_min/q_max clip, sort)
              │
              ▼
    [ extract_fingerprint ] ──────────► (Query vector f_exp)
              │
              ▼
   [ KDTree Index Query ] ───────────► (Top K nearest library indices)
              │
              ▼  (Loop over top K candidates)
   [ construct_basis_matrix(q_exp) ] ─► Basis Matrix B(q_exp)
              │
              ▼
   [ solve_bvls(B, I, σ) ] ──────────► c_opt, red_chisq
              │
              ▼
   [ Argmin(red_chisq) ] ────────────► Optimal Seed Vector (θ_nl*, c_lin*)
              │
              ▼
   [ Apply Seed to BUMPS Model ]
              │
              ▼
   [ Stage 1: Amoeba 2-Pass Fit ] ────► Refined Maximum Likelihood Estimate
              │
              ▼
   [ Stage 2: DREAM MCMC Fit ] ──────► Posterior Probability Distributions & Marginals
              │
              ▼
   [ Write CSV, Curves, Plots, Summary ]
```

---

## 5. Architectural Coupling & Structural Deficiencies

### 5.1 Hardcoded Component Assumptions in the Core Framework
In `sas_starting_guess.py` (lines 316–324):
```python
# Special case for power law component if analytical
comp_prefix = comp_scale.replace("scale", "")
power_param = resolve_parameter_name(f"{comp_prefix}power", available)
if comp_scale == "C_scale" and power_param is not None and power_param in base_params:
    power_val = base_params.get(power_param, 4.0)
    col = q ** (-float(power_val))
```
- **Architectural Violation:** The core framework claims to support *arbitrary* `sasmodels` combinations, but hardcodes `C_scale` as the sole power-law component. If a user constructs a model `power_law + sphere`, component A or B is ignored by this branch.
- **Silent Failure:** Exceptions raised by `direct(**eval_params)` are caught by a blanket `except Exception:` and silenced, returning `np.zeros_like(q)`.

### 5.2 Disconnect Between BVLS Linear Parameters and Downstream Fitting
- `inspect_model_parameters` automatically classifies all `*_scale` parameters as linear variables.
- `solve_bvls` solves optimal linear weights $c_A, c_B, c_C \ge 0$.
- However, `Sasview_Fit+report_EllipsoidRasberry.py` explicitly **fixes** `A_scale = 1.0` and `B_scale = 1.0` (lines 648–661).
- **Architectural Conflict:** BVLS finds the best fit under free variation of $c_A$ and $c_B$. When these parameters are subsequently overridden and clamped to 1.0, the computed starting parameter set no longer corresponds to the low $\chi^2_{\text{red}}$ found by BVLS.

### 5.3 Monolithic Script Structure
`Sasview_Fit+report_EllipsoidRasberry.py` contains 1645 lines of code combining:
- File system discovery and regex file parsing
- Experimental data ingestion (`sasdata`)
- Custom BUMPS model wrapper and parameter introspection
- Polydispersity configuration and lognormal distribution patching
- Optimization engine execution (Amoeba and DREAM MCMC)
- Matplotlib plot styling and multi-panel rendering
- CSV data serialization
- Monkey patching `bumps.dream.state.MCMCDraw.mark_outliers` for NumPy 2.x

This creates high cyclomatic complexity, tight coupling, and zero unit testability of individual stages.

### 5.4 Hidden External Dependency on Site-Packages Model
In `Sasview_Fit+report_EllipsoidRasberry.py` and `sas_starting_guess.py`, the model is loaded as:
```python
kernel = load_model("Ellipsoid_Rasberry")
```
- The model `Ellipsoid_Rasberry` is **not** a standard built-in model in `sasmodels`.
- In the development environment, it relies on a file manually placed into `Python314\site-packages\sasmodels\models\Ellipsoid_Rasberry.py`.
- In contrast, `sasmodels` natively supports dynamic composition expressions:
  ```python
  kernel = load_model("ellipsoid+raspberry+power_law")
  ```
- **Architectural Remediation:** The framework must accept standard `sasmodels` composition expressions directly, eliminating reliance on unversioned files dropped into Python site-packages.

---

## 6. Target Modular Architecture

To transform the repository into maintainable, production-ready scientific software, the architecture should be reorganized into a standard Python package layout:

```
smart_sans/
├── __init__.py
├── pyproject.toml                           # Modern build metadata & dependencies
│
├── core/                                    # Foundational abstractions & types
│   ├── __init__.py
│   ├── typing.py                            # Type definitions (ArrayLike, ModelSeed, Bounds)
│   └── exceptions.py                        # Domain-specific error hierarchy
│
├── scientific/                              # Scientific kernels & algorithms
│   ├── __init__.py
│   ├── fingerprint.py                       # Physical feature extraction (Guinier, Porod, M1)
│   ├── bvls.py                              # Bounded variable least-squares linear solver
│   └── basis.py                             # Multi-component basis matrix construction
│
├── library/                                 # Response library & indexing
│   ├── __init__.py
│   ├── storage.py                           # HDF5 I/O and schema management
│   ├── index.py                             # KDTree / ANN spatial indexing
│   └── generator.py                         # Offline sampling & library generation
│
├── engine/                                  # Seeding engine & model introspection
│   ├── __init__.py
│   ├── introspection.py                     # sasmodels parameter introspection & alias mapper
│   └── guess.py                             # get_starting_guess() orchestration
│
├── fitting/                                 # Fitting workflows & BUMPS wrappers
│   ├── __init__.py
│   ├── bumps_interface.py                   # Model configuration & bounds handling
│   ├── amoeba.py                            # Multi-pass Nelder-Mead optimization
│   └── dream.py                             # DREAM MCMC wrapper & outlier patch
│
├── reporting/                               # Outputs, curves, and visualization
│   ├── __init__.py
│   ├── curves.py                            # Fit curve serialization
│   ├── plots.py                             # Matplotlib diagnostics & figure generation
│   └── summary.py                           # Batch CSV summary collation
│
└── cli/                                     # Command-line entry points
    ├── __init__.py
    ├── fit.py                               # CLI for batch fitting
    └── build_library.py                     # CLI for offline library generation
```
