# Functional & Scientific Specification: Smart SANS Parameter Initialization

## 1. Scope & Objective

The **Smart SANS Parameter Initialization Framework** provides an automated, zero-compilation, pure-Python starting parameter generator for nonlinear optimization and Bayesian inference of Small-Angle Scattering (SAS) data using `sasmodels` and BUMPS.

This specification recovers the intended functional and scientific requirements independently of the historical code, incorporating domain expert decisions:
1. **Default Model:** `sphere` is the standard default model for all testing, fixtures, and examples. The framework must generally support **any available `sasmodels` kernel or mixture expression** (e.g., `cylinder`, `core_shell_sphere`, `ellipsoid+raspberry+power_law`).
2. **Flexible Parameter Constraints:** Users can explicitly designate which parameters (both linear and nonlinear) are **free** to be fitted versus **fixed** to specific values.
3. **Variable Polydispersity:** Polydispersity parameters (distribution widths and types) can be configured with variable values specified by the user or sampled across designated ranges.
4. **Reproducible Fixtures:** Verification uses a synthetic, noise-added 1D scattering curve of a sphere with known analytical ground truth.

---

## 2. Core Mathematical Architecture

### 2.1 Model Decomposition
Any `sasmodels` intensity model $I(q; \boldsymbol{\theta})$ can be decomposed into:
$$I(q; \boldsymbol{\theta}) = \sum_{k=1}^K c_k \cdot b_k(q; \boldsymbol{n}_k) + c_{\text{bkg}}$$
where:
- $\boldsymbol{n}$: Non-linear parameters (e.g. radius, length, aspect ratio, polydispersity width).
- $\mathbf{c}$: Linear parameters (e.g. scales, volume fractions, background).

### 2.2 Free vs. Fixed Linear Parameters
Let the linear parameters be partitioned into free linear parameters $\mathbf{c}_{\text{free}} \in \mathbb{R}^P$ and fixed linear parameters $\mathbf{c}_{\text{fixed}} \in \mathbb{R}^M$:
$$I(q) = \mathbf{B}_{\text{free}}(q; \boldsymbol{n}) \mathbf{c}_{\text{free}} + \mathbf{B}_{\text{fixed}}(q; \boldsymbol{n}) \mathbf{c}_{\text{fixed}}$$

The effective target intensity vector for BVLS is:
$$\mathbf{y}_{\text{eff}}(q) = \mathbf{y}_{\text{meas}}(q) - \mathbf{B}_{\text{fixed}}(q; \boldsymbol{n}) \mathbf{c}_{\text{fixed}}$$

The constrained linear least-squares problem solved via BVLS is:
$$\mathbf{c}_{\text{free}}^* = \arg\min_{\mathbf{c}_{\text{free}} \ge \mathbf{0}} \|\mathbf{W} (\mathbf{y}_{\text{eff}} - \mathbf{B}_{\text{free}}(q; \boldsymbol{n}) \mathbf{c}_{\text{free}})\|_2^2$$
where $\mathbf{W} = \text{diag}(1/\sigma_1, \dots, 1/\sigma_N)$.

This guarantees that:
$$\chi^2_{\text{red}}(\text{BVLS}) \equiv \chi^2_{\text{red}}(\text{BUMPS Initial})$$
eliminating parameter-clamping divergence between the seed generator and the downstream optimizer.

---

## 3. Component Functional Specifications

### 3.1 Feature Extraction / Physical Fingerprint (`extract_fingerprint`)
- **Inputs:**
  - `q`: 1D array of momentum transfer values $[\text{\AA}^{-1}]$. Must be strictly positive and finite.
  - `intensity`: 1D array of measured scattering intensities $[\text{cm}^{-1}]$ or arbitrary units.
  - `n_shape_bins`: Number of resampled shape bins (default: 10).
- **Outputs:**
  - `feature_vector`: 1D array of length $3 + n_{\text{shape\_bins}}$.
- **Extracted Quantities:**
  1. **Low-$q$ Guinier Radius ($\log_{10} R_g$):** Evaluated over dynamic window $q R_g \le 1.3$. If minimum $q$ exceeds $1.3/R_g$ or slope is non-negative, fall back to global radius estimate.
  2. **High-$q$ Porod Exponent ($\alpha$):** Slope $\frac{d\ln I}{d\ln q}$ fitted simultaneously with background in the high-$q$ tail ($I(q) \approx A q^{-\alpha} + B$).
  3. **First Moment ($M_1$):** $\log_{10} \left( \frac{\int q I dq}{\int I dq} \right)$.
  4. **Relative Shape Profile:** Normalized logarithm $\log_{10}(I(q_j)) - \max \log_{10}(I)$ across $n_{\text{shape\_bins}}$ canonical coordinates.
- **Error Handling:** If fewer than 5 valid points exist or input is non-positive, return zero vector with finite flag.

### 3.2 Model Introspection (`inspect_model_parameters`)
- **Inputs:** `kernel`: loaded `sasmodels` kernel object.
- **Outputs:**
  - `linear_parameters`: List of parameter names acting as linear multipliers (`scale`, `*_scale`, `background`, `bkg`).
  - `nonlinear_parameters`: List of structural, geometric, and distribution parameters (`radius`, `length`, `sld`, `*_pd`, etc.).
- **Requirement:** Must support single models (`sphere`), binary mixtures (`sphere + power_law`), and arbitrary $N$-component compositions.

### 3.3 Offline Response Library (`BasisLibrary` & `generate_library`)
- **Inputs:**
  - `kernel_name`: Name or expression of the model (default: `"sphere"`).
  - `output_path`: Target HDF5 path.
  - `nonlinear_sampling_grid`: Mapping from parameter names to sampled arrays, including variable polydispersity values (`radius_pd`).
  - `fixed_params`: Mapping of fixed parameters (e.g. SLDs, solvent SLDs, fixed scales).
  - `canonical_q`: Array of canonical $q$-values (log-spaced between $q_{\min}$ and $q_{\max}$).
- **Output:** Stored HDF5 library with spatial KDTree index over **standardized** feature vectors:
  $$\mathbf{z} = \frac{\mathbf{f} - \boldsymbol{\mu}}{\boldsymbol{\sigma}}$$
  where $\boldsymbol{\mu}, \boldsymbol{\sigma}$ are stored in HDF5 root attributes.

### 3.4 Runtime Guess Engine (`get_starting_guess`)
- **Inputs:**
  - `q`: Experimental $q$-vector.
  - `intensity`: Experimental intensity vector.
  - `uncertainty`: Measurement uncertainties ($\sigma > 0$).
  - `kernel`: `sasmodels` kernel object.
  - `library`: Loaded `BasisLibrary` instance.
  - `fixed_params`: Dictionary of fixed parameters (linear and nonlinear).
  - `fallback_values`: Default parameter dictionary if lookup fails.
  - `top_k`: Number of candidate seeds to evaluate via BVLS (default: 50).
- **Outputs:**
  - `best_params`: Merged dictionary containing optimal nonlinear parameters and solved linear parameters.
  - `best_reduced_chisq`: Reduced $\chi^2$ achieved by the seed.
  - `success`: Boolean indicating whether library candidate met fallback criteria.

---

## 4. Verification & Acceptance Criteria

1. **Analytical Sphere Benchmark:**
   For a synthetic sphere with known radius $R = 100\text{ \AA}$, $\text{scale} = 1.0$, $\text{background} = 0.001$:
   - Fingerprint Guinier radius must estimate $R_g \approx 100 \sqrt{3/5} \approx 77.46\text{ \AA}$ within $5\%$.
   - Starting guess lookup must retrieve $R \in [95, 105]\text{ \AA}$ and linear scale $\in [0.95, 1.05]$.
   - Achieved $\chi^2_{\text{red}} < 1.5$.
2. **User-Defined Free/Fixed Constraints:**
   When user specifies a parameter as fixed, BVLS and parameter mapping must preserve the exact fixed value without modification.
3. **Variable Polydispersity:**
   When polydispersity is included in the sampling grid or input parameters, the library and model evaluation must accurately compute smeared scattering intensity.
4. **Arbitrary Model Compatibility:**
   `inspect_model_parameters` and `construct_basis_matrix` must execute successfully without error on `sphere`, `cylinder`, `core_shell_sphere`, and composite models.
