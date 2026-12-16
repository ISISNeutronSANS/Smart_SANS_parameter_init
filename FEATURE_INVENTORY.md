# Feature Inventory: Smart SANS Parameter Initialization Framework

## Overview & Classification Schema

Each identified capability in the repository is evaluated against repository evidence and classified according to the criteria defined in `REHABILITATION.md`:

- **IMPLEMENTED:** Implementation evidence exists in the repository.
- **PARTIAL:** Functionality is incomplete, truncated, or lacks required pipeline stages.
- **UNVERIFIED:** Functional code exists, but tests or independent verification do not establish correctness.
- **DEFECTIVE:** Specific bug, design defect, or failure mode is supported by repository evidence.
- **UNCLEAR:** Intended behavior or specification cannot be definitively established from existing code or documentation.

*Note: Classifications frequently overlap (e.g., an IMPLEMENTED feature may simultaneously be UNVERIFIED and DEFECTIVE).*

---

## 1. Feature Inventory Summary Table

| ID | Feature / Capability | Primary Location | Status Classifications | Verification Evidence |
| :--- | :--- | :--- | :--- | :--- |
| **FEAT-01** | Physical Fingerprint Extraction | `sas_starting_guess.py:37–124` | IMPLEMENTED, DEFECTIVE, UNVERIFIED | Synthetic test in `test_sas_starting_guess.py:33` (len=13 only) |
| **FEAT-02** | Background Estimation from High-$q$ Tail | `sas_starting_guess.py:65–72` | IMPLEMENTED, DEFECTIVE | No unit tests for noisy/negative tails |
| **FEAT-03** | Low-$q$ Guinier Radius Estimation | `sas_starting_guess.py:75–86` | IMPLEMENTED, DEFECTIVE, UNVERIFIED | No validation on upturns or high-$q$ limits |
| **FEAT-04** | High-$q$ Porod Exponent Estimation | `sas_starting_guess.py:88–98` | IMPLEMENTED, DEFECTIVE | Clamped polyfit, sensitive to background clipping |
| **FEAT-05** | First Moment ($M_1$) Calculation | `sas_starting_guess.py:100–108` | IMPLEMENTED, UNVERIFIED | Untested in isolation |
| **FEAT-06** | Normalized Relative Shape Profile | `sas_starting_guess.py:110–118` | IMPLEMENTED, DEFECTIVE | Unstandardized scale vs other features in KDTree |
| **FEAT-07** | Parameter Introspection (Linear vs Nonlinear) | `sas_starting_guess.py:165–203` | IMPLEMENTED, DEFECTIVE, UNVERIFIED | Only tested on single composite model |
| **FEAT-08** | Parameter Alias & Synonym Resolution | `sas_starting_guess.py:129–155` | IMPLEMENTED, PARTIAL | Incomplete alias dictionary |
| **FEAT-09** | Bounded Variable Linear Solver (BVLS) | `sas_starting_guess.py:208–252` | IMPLEMENTED, UNVERIFIED | Synthetic 3-column test; unverified edge cases |
| **FEAT-10** | Multi-Component Basis Matrix Construction | `sas_starting_guess.py:257–353` | IMPLEMENTED, DEFECTIVE, PARTIAL | Hardcoded `C_scale`; silent exception swallowing |
| **FEAT-11** | Analytical Power Law Evaluation | `sas_starting_guess.py:316–324` | IMPLEMENTED, DEFECTIVE | Rigidly tied to `C_scale` |
| **FEAT-12** | Offline Response Library Generation | `sas_starting_guess.py:410–494` | IMPLEMENTED, DEFECTIVE, PARTIAL | Cartesian grid only; unweighted component sum |
| **FEAT-13** | HDF5 Basis Library Persistence | `sas_starting_guess.py:358–408` | IMPLEMENTED, UNVERIFIED | Verified write/load in test, no schema validation |
| **FEAT-14** | $k$-d Tree Spatial Feature Indexing | `sas_starting_guess.py:381–402` | IMPLEMENTED, DEFECTIVE | Euclidean metric on unstandardized dimensions |
| **FEAT-15** | Runtime Parameter Seeding (`get_starting_guess`) | `sas_starting_guess.py:499–569` | IMPLEMENTED, DEFECTIVE, UNVERIFIED | BVLS scale solve overridden downstream in fit |
| **FEAT-16** | Experimental Data Ingestion (`sasdata`) | `Sasview_Fit+report_...py:695–771` | IMPLEMENTED, UNVERIFIED | Untested in automated test suite |
| **FEAT-17** | Fallback Uncertainty Synthesis | `Sasview_Fit+report_...py:734–737` | IMPLEMENTED, DEFECTIVE | $\sqrt{\max(\|I\|, 1)}$ violates counting statistics |
| **FEAT-18** | Sample Type Classification | `Sasview_Fit+report_...py:776–787` | IMPLEMENTED, PARTIAL | Rigid filename substring matching |
| **FEAT-19** | Two-Pass Amoeba Optimization Pipeline | `Sasview_Fit+report_...py:990–1085` | IMPLEMENTED, UNVERIFIED | Never executed in CI or unit tests |
| **FEAT-20** | DREAM Bayesian MCMC Uncertainty Estimation | `Sasview_Fit+report_...py:1087–1150`| IMPLEMENTED, UNVERIFIED | Monkey-patch applied for NumPy 2.x; untested |
| **FEAT-21** | DREAM Outlier Marking Monkey Patch | `Sasview_Fit+report_...py:43–52` | IMPLEMENTED, UNVERIFIED | Runtime monkey-patch on external library |
| **FEAT-22** | Lognormal Polydispersity Configuration | `Sasview_Fit+report_...py:604–641` | IMPLEMENTED, UNVERIFIED | Heuristic attribute setting |
| **FEAT-23** | Publication-Ready Plotting & Reporting | `Sasview_Fit+report_...py:1204–1423`| IMPLEMENTED, UNVERIFIED | 1645-line monolithic script; no tests |
| **FEAT-24** | Sensitivity-Aware Adaptive Sampling | `starting_value_generator.md:20` | PARTIAL, UNCLEAR | Documented requirement, completely missing in code |
| **FEAT-25** | Parallel Candidate BVLS Evaluation | `starting_value_generator.md:30` | PARTIAL | Documented recommendation; evaluation is sequential |
| **FEAT-26** | Dataset Result Caching / Memoization | `starting_value_generator.md:33` | PARTIAL | Documented recommendation; not implemented |
| **FEAT-27** | Standalone Composite Model Module | `EllipsoidEllipsoidPowerLaw.py:1–8` | IMPLEMENTED, UNCLEAR | Model differs from `Ellipsoid_Rasberry`; orphaned |

---

## 2. Detailed Technical Audit of Implemented & Defective Features

### FEAT-01 & FEAT-06: Fingerprint Extraction & Unscaled Feature Vector
- **Evidence:** `sas_starting_guess.py`, lines 37–124:
  ```python
  features = [log_rg, porod_slope, m1] + shape_profile.tolist()
  ```
- **Finding (DEFECTIVE, HIGH CONFIDENCE):** The feature vector is assembled from quantities with disparate units and dynamic ranges:
  - $\log_{10}(R_g) \in [1.0, 3.5]$ (1 scalar dimension)
  - Porod slope $\alpha \in [-6.0, 0.0]$ (1 scalar dimension)
  - First moment $M_1 \in [-2.5, -0.5]$ (1 scalar dimension)
  - Relative shape profile $\log_{10}(I/I_{\max}) \in [-6.0, 0.0]$ (10 scalar dimensions)
- **Defect Impact:** When fed into `scipy.spatial.KDTree` (line 384), nearest neighbors are computed using unweighted Euclidean distance in $\mathbb{R}^{13}$. The 10 shape profile bins contribute $10/13 \approx 77\%$ of the metric variance, while $R_g$ (which determines size and position of form-factor minima) contributes only $\sim 7.7\%$.
- **Remediation:** Standardize features using z-score normalization ($\mathbf{z} = (\mathbf{x} - \boldsymbol{\mu})/\boldsymbol{\sigma}$) or Mahalanobis distance.

### FEAT-02 & FEAT-04: High-$q$ Porod Slope & Flat Background Clipping
- **Evidence:** `sas_starting_guess.py`, lines 65–72 and 88–98:
  ```python
  bkg_est = float(np.percentile(pos_tail, 10)) if len(pos_tail) > 0 else 0.0
  I_clean = np.maximum(I_v - bkg_est, 1e-6 * max_I if max_I > 0 else 1e-12)
  p_porod = np.polyfit(np.log(q_high), np.log(I_high), 1)
  ```
- **Finding (DEFECTIVE, HIGH CONFIDENCE):** If experimental data in the high-$q$ tail is dominated by a flat background, $I_v - \text{bkg\_est}$ drops to $\le 0$. `np.maximum` then clamps $I_{\text{clean}}$ to the constant floor $10^{-6} I_{\max}$. Consequently, $\ln(I_{\text{high}})$ is perfectly flat, and `np.polyfit` computes a slope of $0.0$.
- **Defect Impact:** The Porod slope is reported as $0.0$ instead of the true underlying power-law decay of the particles (e.g. $-4$ for smooth surfaces), causing nearest-neighbor retrieval to query incorrect models.
- **Remediation:** Fit background and power-law decay simultaneously via nonlinear or linear regression: $I(q) = A q^{-\alpha} + B$.

### FEAT-03: Low-$q$ Guinier Radius Estimation
- **Evidence:** `sas_starting_guess.py`, lines 75–86:
  ```python
  n_low = max(4, int(len(q_v) * 0.25))
  q_low = q_v[:n_low]
  I_low = I_clean[:n_low]
  p_guinier = np.polyfit(q_low**2, np.log(I_low), 1)
  slope = float(p_guinier[0])  # ~ -Rg^2 / 3
  rg_est = np.sqrt(max(-3.0 * slope, 1.0))
  ```
- **Finding (DEFECTIVE, HIGH CONFIDENCE):** Taking a fixed percentage ($25\%$) of data points regardless of the experimental $q$-range violates the fundamental Guinier condition $q R_g \le 1.3$.
- **Defect Impact:** If the dataset has low minimum $q$ but large particles ($R_g = 1000\text{ \AA}$), $q R_g$ reaches $0.03 \times 1000 = 30 \gg 1.3$. The curve in this region includes form factor oscillations and Porod decay. Fitting $\ln(I) \text{ vs } q^2$ over this region is mathematically invalid. Furthermore, if power-law aggregation is present at low $q$, the slope is steep and unphysical $R_g$ values are produced.
- **Remediation:** Implement iterative Guinier analysis (Autorg algorithm) that dynamically identifies the valid range $q_{\min} \le q \le q_{\max}$ such that $q_{\max} R_g \le 1.3$.

### FEAT-10 & FEAT-11: Hardcoded Component Assumptions in Basis Construction
- **Evidence:** `sas_starting_guess.py`, lines 316–324:
  ```python
  comp_prefix = comp_scale.replace("scale", "")
  power_param = resolve_parameter_name(f"{comp_prefix}power", available)
  if comp_scale == "C_scale" and power_param is not None and power_param in base_params:
      power_val = base_params.get(power_param, 4.0)
      col = q ** (-float(power_val))
  else:
      try:
          col = direct(**eval_params)
      except Exception:
          col = np.zeros_like(q)
  ```
- **Finding (DEFECTIVE, HIGH CONFIDENCE):**
  1. The condition `comp_scale == "C_scale"` explicitly couples the generic framework to models where the third component is a power law.
  2. For any other model combination (e.g. `power_law + sphere`), the power law component is evaluated via `direct(**eval_params)`.
  3. The blanket `except Exception:` catches kernel computation errors and replaces the column with zeros, silently corrupting the basis matrix.
- **Remediation:** Use generalized kernel introspection to detect whether a component is an analytical power law, or evaluate all components uniformly through `sasmodels.direct_model.DirectModel`.

### FEAT-12: Cartesian Grid Generation vs Adaptive Sensitivity Sampling
- **Evidence:** `sas_starting_guess.py`, lines 434–444:
  ```python
  mesh = np.meshgrid(*grid_arrays, indexing="ij")
  all_combinations = np.column_stack([m.ravel() for m in mesh])
  ```
- **Finding (PARTIAL, HIGH CONFIDENCE):** The specification (`starting_value_generator.md`, lines 20–25) explicitly demands "sensitivity-aware: for each parameter $\theta$ compute finite difference $\|I(\theta+\delta) - I(\theta)\|$ and allocate more points where response is sensitive". The implementation uses an unweighted Cartesian meshgrid, which scales as $O(K^D)$, limiting the library to tiny grids ($D \le 4$).
- **Remediation:** Implement quasi-random sampling (Sobol sequence or Latin Hypercube Sampling) with gradient-weighted density.

### FEAT-15 & FEAT-19: Parameter Disconnect Between BVLS and BUMPS Fit
- **Evidence:**
  - `sas_starting_guess.py`, lines 543–548:
    ```python
    c_opt, _, red_chi2 = solve_bvls(B, intensity, uncertainty)
    for col_name, c_val in zip(col_names, c_opt):
        best_params[col_name] = float(c_val)
    ```
  - `Sasview_Fit+report_EllipsoidRasberry.py`, lines 648–661:
    ```python
    set_parameter(model, parameter_map.get("A_scale"), A_SCALE)  # A_SCALE = 1
    set_parameter(model, parameter_map.get("B_scale"), B_SCALE)  # B_SCALE = 1
    ```
- **Finding (DEFECTIVE, HIGH CONFIDENCE):** BVLS optimizes $c_A$ and $c_B$ freely alongside $c_C$ and background to achieve minimal $\chi^2_{\text{red}}$. However, the downstream fitting script hardcodes $c_A \equiv 1.0$ and $c_B \equiv 1.0$ and never fits them.
- **Defect Impact:** If BVLS achieves a low $\chi^2_{\text{red}}$ with $c_A = 0.2$ and $c_B = 5.0$, when those nonlinear parameters are loaded into BUMPS with $c_A = 1.0, c_B = 1.0$, the actual initial $\chi^2_{\text{red}}$ in BUMPS can be orders of magnitude worse than what BVLS reported.
- **Remediation:** Provide explicit parameter constraints (fixed values vs free linear variables) to `construct_basis_matrix` and `solve_bvls`.

### FEAT-17: Fallback Uncertainty Formulation
- **Evidence:** `Sasview_Fit+report_EllipsoidRasberry.py`, lines 734–737:
  ```python
  # Fallback uncertainty for data files without error values.
  uncertainty = np.sqrt(np.maximum(np.abs(intensity), 1.0))
  ```
- **Finding (DEFECTIVE, HIGH CONFIDENCE):** In SAS, intensity is typically normalized to absolute macroscopic cross section ($I(q)$ in $\text{cm}^{-1}$), not raw detector photon/neutron counts. Computing Poisson uncertainty as $\sqrt{I}$ on normalized cross sections is dimensionally and statistically invalid.
- **Remediation:** Require raw count propagation or use a defensible relative fractional uncertainty (e.g., $\sigma(q) = \max(\delta_{\text{rel}} I(q), \sigma_{\min})$).

### FEAT-21: Monkey Patching External Library
- **Evidence:** `Sasview_Fit+report_EllipsoidRasberry.py`, lines 43–52:
  ```python
  _original_mark_outliers = dream_state.MCMCDraw.mark_outliers
  def _safe_mark_outliers(self, *args, **kwargs):
      ...
  dream_state.MCMCDraw.mark_outliers = _safe_mark_outliers
  ```
- **Finding (IMPLEMENTED, UNVERIFIED):** Runtime monkey-patching of BUMPS internals is used to prevent crashes with NumPy 2.x.
- **Risk:** Breaks encapsulation, relies on undocumented private attributes (`_good_chains`), and is unverified across BUMPS versions.
- **Remediation:** Encapsulate BUMPS compatibility shims into a dedicated compatibility layer with regression tests.

### FEAT-27: Orphaned Model Definition Module
- **Evidence:** `EllipsoidEllipsoidPowerLaw.py`, lines 1–8:
  ```python
  model_info = load_model_info('ellipsoid+ellipsoid+power_law')
  model_info.name = 'EllipsoidEllipsoidPowerLaw'
  model_info.description = 'Ellipsoid Ellipsoid plus power law model'
  Model = make_model_from_info(model_info)
  ```
- **Finding (IMPLEMENTED, UNCLEAR):** This file defines an `ellipsoid+ellipsoid+power_law` composite model. It is never imported, referenced, or tested anywhere else in the repository. The batch fitting script uses `Ellipsoid_Rasberry` (`ellipsoid+raspberry+power_law`).
- **Remediation:** Clarify intent with domain scientists: either document as an alternative supported model or deprecate.
