# Prioritised Rehabilitation Roadmap

## 1. Overview & Strategy

This roadmap defines an incremental, evidence-based plan to transform the Smart SANS Parameter Initialization repository into a reliable, scientifically validated, reproducible software package.

Tasks are strictly sequenced according to the priorities established in `REHABILITATION.md`:
1. **Scientific correctness and data integrity**
2. **Functional correctness**
3. **Reproducibility**
4. **Missing verification**
5. **Architectural risks**
6. **Maintainability**

Each task is designed to be **independently implementable and verifiable** on a dedicated Git branch following the repository's `AGENTS.md` instructions.

```
┌────────────────────────────────────────────────────────────────────────┐
│            Phase 0: Environment, Packaging & Reproducibility           │
│   (Packaging, .gitignore, Decouple Site-Packages, Test Fixtures)       │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                 Phase 1: Comprehensive Verification Baseline           │
│   (Characterisation Tests, Edge-Case Tests, Scientific Validations)    │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│               Phase 2: Scientific & Algorithmic Corrections            │
│   (BVLS Parameter Alignment, Feature Standardization, Guinier/Porod)   │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│            Phase 3: Architectural Modularization & Refactoring         │
│   (Package Layout src/, Modular Fitting & Reporting, Generalized Basis)│
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│              Phase 4: Performance & Advanced Capabilities              │
│   (Parallel Evaluation, Sensitivity-Aware Sampling, Caching)           │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                 Phase 5: Sustainable Engineering & CI                  │
│   (CI Pipeline, Static Checks, Documentation & Release Notes)          │
└────────────────────────────────────────────────────────────────────────┘
```

---

## Phase 0: Environment, Packaging & Reproducibility Foundations

### Task 0.1: Project Packaging & Build Infrastructure
- **Objective:** Establish standard Python packaging metadata (`pyproject.toml`) and scientific `.gitignore` to enable editable installation (`pip install -e .`) and prevent uncommitted artifacts.
- **Affected Components:** Repository root (`pyproject.toml`, `.gitignore`).
- **Dependencies & Prerequisites:** None.
- **Acceptance Criteria:**
  - `pyproject.toml` defines build system (e.g. `flit_core` or `hatchling`), package metadata, entry points, and dependencies with version bounds.
  - `.gitignore` ignores `reports/`, temporary `.h5` files, virtual environments, `__pycache__`, and OS metadata.
  - Clean `git status` without untracked runtime artifacts.
- **Verification Strategy:** Run `pip install -e . --dry-run` and verify successful package resolution in a fresh environment.
- **Estimated Complexity:** Low | **Risk Reduction:** High (enables reproducible environments).

### Task 0.2: Decouple Site-Packages Model Dependency
- **Objective:** Eliminate the critical hidden dependency on `C:\Users\...\site-packages\sasmodels\models\Ellipsoid_Rasberry.py` by switching to native `sasmodels` composite syntax.
- **Affected Components:** `sas_starting_guess.py`, `Sasview_Fit+report_EllipsoidRasberry.py`, `test_sas_starting_guess.py`.
- **Dependencies & Prerequisites:** Task 0.1.
- **Acceptance Criteria:**
  - Replace `load_model("Ellipsoid_Rasberry")` with native `load_model("ellipsoid+raspberry+power_law")`.
  - Framework, fitting scripts, and tests run cleanly without requiring any custom `.py` file placed inside Python site-packages.
- **Verification Strategy:** Execute test suite in an isolated environment where `site-packages/sasmodels/models/Ellipsoid_Rasberry.py` does not exist.
- **Estimated Complexity:** Low | **Risk Reduction:** Critical (eliminates immediate crash on external machines).

### Task 0.3: Benchmark Data Fixtures & Configurable CLI
- **Objective:** Provide small, version-controlled synthetic SAS datasets under `tests/fixtures/data/` and add CLI `--data-dir` argument parsing to `Sasview_Fit+report_EllipsoidRasberry.py`.
- **Affected Components:** `Sasview_Fit+report_EllipsoidRasberry.py`, `tests/fixtures/`.
- **Dependencies & Prerequisites:** Task 0.2.
- **Acceptance Criteria:**
  - 1–2 small benchmark datasets in standard format (`.dat`, `.csv`) committed to `tests/fixtures/data/`.
  - `Sasview_Fit+report_EllipsoidRasberry.py` accepts `--data-dir`, `--output-dir`, and `--model` flags with sensible defaults.
  - Script completes successfully on fixture data without halting on missing `Furnace_Data2026/`.
- **Verification Strategy:** Run `python Sasview_Fit+report_EllipsoidRasberry.py --data-dir tests/fixtures/data` and verify successful generation of plots and CSV reports.
- **Estimated Complexity:** Medium | **Risk Reduction:** Critical (restores executable status of batch pipeline).

---

## Phase 1: Comprehensive Verification Baseline

### Task 1.1: Characterisation Test Baseline
- **Objective:** Capture exact existing numerical outputs for core algorithms to detect unintended regressions during refactoring.
- **Affected Components:** `tests/test_characterisation.py`.
- **Dependencies & Prerequisites:** Phase 0.
- **Acceptance Criteria:**
  - Characterisation tests record reference numerical snapshots for:
    - `extract_fingerprint` across canonical shapes (sphere, cylinder, ellipsoid).
    - `solve_bvls` solutions on standard benchmark matrices.
    - `construct_basis_matrix` columns for known parameter sets.
  - Document justified tolerances ($10^{-5}$ relative).
- **Verification Strategy:** Execute `pytest tests/test_characterisation.py` across platforms.
- **Estimated Complexity:** Medium | **Risk Reduction:** High (safety net for refactoring).

### Task 1.2: Boundary, Pathological & Robustness Tests
- **Objective:** Cover failure paths and pathological input data in fingerprint extraction and BVLS linear solver.
- **Affected Components:** `tests/test_robustness.py`.
- **Dependencies & Prerequisites:** Task 1.1.
- **Acceptance Criteria:**
  - Tests verify graceful handling and explicit error messages for:
    - Empty datasets, single-point datasets, and all-NaN/Inf inputs.
    - Strictly flat / zero-intensity data.
    - All-negative or high-noise experimental tails.
    - Rank-deficient or collinear basis matrices.
    - Missing or corrupted HDF5 library files.
- **Verification Strategy:** Run robustness suite and verify zero unhandled crashes or NaN leaks.
- **Estimated Complexity:** Medium | **Risk Reduction:** High (prevents silent data corruption).

### Task 1.3: Scientific Validation Test Suite
- **Objective:** Implement independent scientific tests verifying calculations against analytical solutions and physical invariants.
- **Affected Components:** `tests/test_scientific_validation.py`.
- **Dependencies & Prerequisites:** Task 1.1.
- **Acceptance Criteria:**
  - Guinier $R_g$ extraction matches analytical radius of gyration ($R_g = R\sqrt{3/5}$ for sphere, $R_g = \sqrt{(2 R_{\text{eq}}^2 + R_{\text{polar}}^2)/5}$ for ellipsoid) within $5\%$.
  - Porod slope extraction matches analytical $-4.0$ for sharp-interface spheres and $-m$ for synthetic power laws.
  - Total integrated intensity moments obey physical scaling laws.
- **Verification Strategy:** Automated test run comparing numerical estimates against analytical ground truths.
- **Estimated Complexity:** Medium | **Risk Reduction:** High (scientifically validates algorithms).

---

## Phase 2: Scientific & Algorithmic Corrections

### Task 2.1: Align BVLS Fixed vs Free Linear Parameters
- **Objective:** Fix the critical disconnect where BVLS solves $A_{\text{scale}}$ and $B_{\text{scale}}$ freely, only for downstream fitting to clamp them to 1.0.
- **Affected Components:** `sas_starting_guess.py` (`construct_basis_matrix`, `solve_bvls`, `get_starting_guess`).
- **Dependencies & Prerequisites:** Phase 1.
- **Acceptance Criteria:**
  - `construct_basis_matrix` accepts parameter constraints identifying which linear parameters are fixed to constant values.
  - Fixed components are evaluated and subtracted from measured intensity as an effective background offset: $\mathbf{y}_{\text{eff}} = \mathbf{y} - \sum_{k \in \text{fixed}} c_k b_k(q)$.
  - BVLS solves only for truly free linear degrees of freedom.
  - Initial $\chi^2_{\text{red}}$ reported by BVLS matches the initial $\chi^2_{\text{red}}$ evaluated in BUMPS.
- **Verification Strategy:** Integration test verifying $\chi^2_{\text{red}}(\text{BVLS}) \equiv \chi^2_{\text{red}}(\text{BUMPS})$ at initial seed.
- **Estimated Complexity:** Medium | **Risk Reduction:** Critical (fixes primary scientific flaw).

### Task 2.2: Standardize Feature Vectors for $k$-d Tree Spatial Indexing
- **Objective:** Eliminate the feature dominance defect where 10 unscaled shape bins dominate Euclidean distance over $R_g$ and Porod slope.
- **Affected Components:** `sas_starting_guess.py` (`BasisLibrary`, `generate_library`, `extract_fingerprint`).
- **Dependencies & Prerequisites:** Task 2.1.
- **Acceptance Criteria:**
  - Offline library generation computes mean $\boldsymbol{\mu} \in \mathbb{R}^F$ and standard deviation $\boldsymbol{\sigma} \in \mathbb{R}^F$ across all states and stores them in HDF5 metadata.
  - KDTree is built on standardized feature vectors $\mathbf{z} = (\mathbf{f} - \boldsymbol{\mu}) / \boldsymbol{\sigma}$.
  - Runtime query standardizes experimental fingerprint with library $(\boldsymbol{\mu}, \boldsymbol{\sigma})$ before querying.
  - Equal weighting is achieved across distinct physical dimensions.
- **Verification Strategy:** Nearest-neighbor benchmark demonstrating improved retrieval accuracy of true geometric size $R_g$.
- **Estimated Complexity:** Medium | **Risk Reduction:** High (improves initial guess quality).

### Task 2.3: Correct Guinier & Porod Slope Extraction
- **Objective:** Replace arbitrary 25% data slicing and tail clamping with robust physical algorithms.
- **Affected Components:** `sas_starting_guess.py` (`extract_fingerprint`).
- **Dependencies & Prerequisites:** Task 2.2.
- **Acceptance Criteria:**
  - Guinier analysis dynamically identifies the valid range $q_{\min} \le q \le q_{\max}$ satisfying $q_{\max} R_g \le 1.3$.
  - Porod slope estimation uses simultaneous linear regression $I(q) \approx A q^{-\alpha} + B$ in the high-$q$ tail instead of percentile subtraction and floor clamping.
  - If Guinier or Porod conditions are physically invalid, fallback to robust global moments without corrupting the feature vector.
- **Verification Strategy:** Test on curves with varying noise levels, low-$q$ upturns, and high-$q$ background dominance.
- **Estimated Complexity:** Medium | **Risk Reduction:** High (robust physical features).

### Task 2.4: Polydispersity Integration in Offline Library
- **Objective:** Ensure response libraries reflect the polydisperse nature of experimental data rather than sharp monodisperse oscillations.
- **Affected Components:** `sas_starting_guess.py` (`generate_library`), `library_Ellipsoid_Rasberry.h5`.
- **Dependencies & Prerequisites:** Task 2.3.
- **Acceptance Criteria:**
  - Library generation accepts polydispersity settings (`_pd`, `_pd_type`) in `fixed_params`.
  - Regenerated `library_Ellipsoid_Rasberry.h5` includes lognormal polydispersity ($\sigma/\mu = 0.2$).
  - Library metadata records all physical constants and model assumptions.
- **Verification Strategy:** Compare experimental curve feature distances against monodisperse vs polydisperse library entries.
- **Estimated Complexity:** Medium | **Risk Reduction:** High (eliminates form-factor minimum mismatch).

### Task 2.5: Replace Dimensionally Invalid Fallback Uncertainty
- **Objective:** Replace $\sqrt{\max(|I|, 1)}$ on calibrated cross sections with statistically sound relative uncertainty.
- **Affected Components:** `Sasview_Fit+report_EllipsoidRasberry.py` (`load_sasdata`).
- **Dependencies & Prerequisites:** Task 1.1.
- **Acceptance Criteria:**
  - If input data lacks $\sigma(q)$, synthesize fractional relative uncertainty $\sigma(q) = \max(\delta_{\text{rel}} I(q), \sigma_{\min})$ (e.g. 5% relative error).
  - Issue warning when uncertainty is synthesized.
- **Verification Strategy:** Unit test checking uncertainty values and weights across dynamic range.
- **Estimated Complexity:** Low | **Risk Reduction:** Medium (restores proper weighting in $\chi^2$).

---

## Phase 3: Architectural Modularization & Refactoring

### Task 3.1: Package Restructuring into `smart_sans/` Architecture
- **Objective:** Transform flat script repository into a structured, modular Python package.
- **Affected Components:** Entire repository.
- **Dependencies & Prerequisites:** Phase 2.
- **Acceptance Criteria:**
  - Create package layout:
    - `smart_sans/core/` (types, exceptions, config)
    - `smart_sans/scientific/` (fingerprint, bvls, basis)
    - `smart_sans/library/` (HDF5 storage, KDTree index, generator)
    - `smart_sans/engine/` (introspection, guess orchestration)
    - `smart_sans/fitting/` (BUMPS model interface, Amoeba, DREAM)
    - `smart_sans/reporting/` (curves, plots, summary tables)
    - `smart_sans/cli/` (batch fit CLI, library generator CLI)
  - All existing functionality accessible via clean public imports:
    `from smart_sans import get_starting_guess, BasisLibrary`
  - Zero backwards-incompatible API breaks for existing callers.
- **Verification Strategy:** All test suites pass against the new package layout.
- **Estimated Complexity:** High | **Risk Reduction:** Critical (eliminates structural technical debt).

### Task 3.2: Generalize Model Introspection & Power-Law Handling
- **Objective:** Eliminate hardcoded `C_scale` check and generalize basis matrix construction to arbitrary `sasmodels` combinations.
- **Affected Components:** `smart_sans/scientific/basis.py`, `smart_sans/engine/introspection.py`.
- **Dependencies & Prerequisites:** Task 3.1.
- **Acceptance Criteria:**
  - Introspection detects power-law components by `kernel.info.id == "power_law"` regardless of name or position.
  - Multi-component models with 1, 2, 3, or more populations decompose automatically.
  - Remove silent exception swallowing; log descriptive warnings on failed evaluations.
- **Verification Strategy:** Unit tests for diverse mixture models (`sphere + power_law`, `core_shell_sphere + cylinder`, `raspberry + power_law`).
- **Estimated Complexity:** Medium | **Risk Reduction:** High (enables true arbitrary model support).

### Task 3.3: Decompose Monolithic Batch Fitting Script
- **Objective:** Break down the 1645-line `Sasview_Fit+report_...py` into focused, testable modules.
- **Affected Components:** `smart_sans/fitting/`, `smart_sans/reporting/`, `smart_sans/cli/`.
- **Dependencies & Prerequisites:** Task 3.1.
- **Acceptance Criteria:**
  - Separate optimization logic (`amoeba.py`, `dream.py`) from reporting and plotting.
  - Provide a clean CLI entry point: `smart-sans-fit --config fit_config.yaml`.
  - Maintain identical CSV summary outputs and plot formats.
- **Verification Strategy:** Run batch fit CLI on benchmark fixtures and compare output CSVs against baseline.
- **Estimated Complexity:** High | **Risk Reduction:** High (enables long-term maintenance and testing).

### Task 3.4: Encapsulate BUMPS DREAM Compatibility Shim
- **Objective:** Move NumPy 2.x monkey-patch out of script body into a dedicated compatibility layer.
- **Affected Components:** `smart_sans/compat/bumps_shim.py`.
- **Dependencies & Prerequisites:** Task 3.1.
- **Acceptance Criteria:**
  - Monkey patch executes only when NumPy version is $\ge 2.0$ and BUMPS version exhibits the bug.
  - Document root cause and link to upstream BUMPS issue.
- **Verification Strategy:** Test running DREAM MCMC under NumPy 1.26 and NumPy 2.x.
- **Estimated Complexity:** Low | **Risk Reduction:** Medium (preserves stability across environments).

---

## Phase 4: Performance & Advanced Capabilities

### Task 4.1: Parallel BVLS Candidate Evaluation
- **Objective:** Accelerate candidate evaluation during runtime seeding using `multiprocessing` or `concurrent.futures`.
- **Affected Components:** `smart_sans/engine/guess.py`.
- **Dependencies & Prerequisites:** Phase 3.
- **Acceptance Criteria:**
  - Evaluating top-K candidates (default 50) is parallelized across available CPU cores.
  - Linear speedup observed up to core count; fall back cleanly to serial execution if disabled.
- **Verification Strategy:** Benchmark seeding latency for $K = 50$ on multi-core machine.
- **Estimated Complexity:** Medium | **Risk Reduction:** Medium (reduces seeding latency).

### Task 4.2: Quasi-Random & Sensitivity-Aware Parameter Sampling
- **Objective:** Implement Latin Hypercube Sampling (LHS) or Sobol sequence sampling with gradient weighting for offline library generation.
- **Affected Components:** `smart_sans/library/generator.py`.
- **Dependencies & Prerequisites:** Phase 3.
- **Acceptance Criteria:**
  - Generator supports Sobol / LHS sampling, avoiding exponential Cartesian grid explosion.
  - Evaluates numerical sensitivity $\partial I / \partial \theta$ to allocate denser sampling in sensitive parameter domains.
  - Reduces library size while increasing parameter space coverage.
- **Verification Strategy:** Compare interpolation error between Cartesian and Sobol libraries of equal size.
- **Estimated Complexity:** High | **Risk Reduction:** Medium (scales library generation to large parameter spaces).

### Task 4.3: Candidate Evaluation Memoization & Caching
- **Objective:** Cache basis matrices and BVLS candidate scores to eliminate redundant simulations across multiple similar datasets.
- **Affected Components:** `smart_sans/engine/cache.py`.
- **Dependencies & Prerequisites:** Task 4.1.
- **Acceptance Criteria:**
  - In-memory or disk-backed LRU cache for candidate basis evaluations on shared experimental $q$-grids.
  - Hit rate $>50\%$ when batch fitting datasets collected on the same beamline instrument configuration.
- **Verification Strategy:** Measure batch fitting wall-clock time across a 10-file sequence with and without caching.
- **Estimated Complexity:** Medium | **Risk Reduction:** Low (pure performance optimization).

---

## Phase 5: Sustainable Engineering & CI Pipeline

### Task 5.1: Continuous Integration Pipeline
- **Objective:** Establish automated GitHub Actions CI workflow to run test matrix and static checks on every pull request.
- **Affected Components:** `.github/workflows/ci.yml`.
- **Dependencies & Prerequisites:** Phase 3.
- **Acceptance Criteria:**
  - Matrix testing across Python versions (3.9, 3.10, 3.11, 3.12, 3.13, 3.14) on Linux, Windows, and macOS.
  - Automated execution of characterisation, unit, and scientific validation tests.
  - Automated build check: `pip install .` and package wheel creation.
- **Verification Strategy:** Trigger CI run on task branch and verify green status.
- **Estimated Complexity:** Medium | **Risk Reduction:** High (prevents future regressions).

### Task 5.2: Static Safeguards, Type Checking & Linting
- **Objective:** Introduce `ruff` formatting/linting and `mypy` strict type checking into development workflow.
- **Affected Components:** `pyproject.toml`, repository code.
- **Dependencies & Prerequisites:** Task 5.1.
- **Acceptance Criteria:**
  - Zero `ruff` lint or formatting errors across codebase.
  - Core scientific modules pass `mypy --strict`.
- **Verification Strategy:** Run `ruff check .` and `mypy smart_sans` in CI pipeline.
- **Estimated Complexity:** Medium | **Risk Reduction:** Medium (code health and defect prevention).

### Task 5.3: User Documentation & Release Notes
- **Objective:** Complete scientific user documentation under `docs/` and add formal release notes per `ReleaseNotesGuides.md`.
- **Affected Components:** `docs/`, `docs/source/release/`.
- **Dependencies & Prerequisites:** Phase 3.
- **Acceptance Criteria:**
  - Document API, physical models, units, parameter bounds, and CLI usage.
  - Provide executable Jupyter notebook / Python tutorial.
  - Add release note in `docs/source/release/` documenting the rehabilitation.
- **Verification Strategy:** Build Sphinx / MkDocs documentation and verify clean link checks.
- **Estimated Complexity:** Low | **Risk Reduction:** Medium (knowledge transfer and usability).

---

## 3. Summary Roadmap Matrix

| Phase | Task ID | Description | Target Branch | Complexity | Risk Reduction |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **0** | **0.1** | Project Packaging (`pyproject.toml`, `.gitignore`) | `refactor/packaging-infrastructure` | Low | High |
| **0** | **0.2** | Decouple Site-Packages Model Dependency | `fix/decouple-sitepackages-model` | Low | Critical |
| **0** | **0.3** | Benchmark Test Fixtures & Configurable CLI | `feat/benchmark-fixtures-cli` | Medium | Critical |
| **1** | **1.1** | Characterisation Test Baseline | `test/characterisation-baseline` | Medium | High |
| **1** | **1.2** | Boundary, Pathological & Robustness Tests | `test/robustness-edge-cases` | Medium | High |
| **1** | **1.3** | Scientific Validation Test Suite | `test/scientific-validation` | Medium | High |
| **2** | **2.1** | Align BVLS Fixed vs Free Linear Parameters | `fix/bvls-fixed-parameter-alignment`| Medium | Critical |
| **2** | **2.2** | Standardize Feature Vectors for KDTree | `fix/feature-standardization-kdtree` | Medium | High |
| **2** | **2.3** | Correct Guinier & Porod Algorithms | `fix/guinier-porod-algorithms` | Medium | High |
| **2** | **2.4** | Polydisperse Response Library Generation | `feat/polydisperse-library` | Medium | High |
| **2** | **2.5** | Correct Fallback Uncertainty Formulation | `fix/fallback-uncertainty-model` | Low | Medium |
| **3** | **3.1** | Modular Package Structure (`src/smart_sans/`) | `refactor/modular-package-layout` | High | Critical |
| **3** | **3.2** | Generalize Model Introspection & Power Law | `refactor/generalized-introspection` | Medium | High |
| **3** | **3.3** | Decompose Monolithic Batch Fitting Script | `refactor/decompose-fitting-script` | High | High |
| **3** | **3.4** | Encapsulate BUMPS DREAM Compatibility Shim | `refactor/bumps-compat-shim` | Low | Medium |
| **4** | **4.1** | Parallel Candidate Evaluation | `feat/parallel-bvls-evaluation` | Medium | Medium |
| **4** | **4.2** | Quasi-Random & Sensitivity-Aware Sampling | `feat/sensitivity-aware-sampling` | High | Medium |
| **4** | **4.3** | Candidate Memoization & Caching | `feat/candidate-evaluation-cache` | Medium | Low |
| **5** | **5.1** | Continuous Integration Pipeline | `ci/github-actions-matrix` | Medium | High |
| **5** | **5.2** | Static Safeguards (`ruff`, `mypy`) | `ci/static-analysis-safeguards` | Medium | Medium |
| **5** | **5.3** | User Documentation & Release Notes | `docs/rehabilitation-release-notes` | Low | Medium |
