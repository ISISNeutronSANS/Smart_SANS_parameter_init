# Scientific Models & Mathematical Specification

## 1. Physical & Mathematical Foundations

### 1.1 Small-Angle Scattering Intensity
Small-Angle Neutron and X-ray Scattering (SANS/SAXS) measures the elastic differential scattering cross section per unit sample volume as a function of momentum transfer $q = \frac{4\pi}{\lambda}\sin(\theta/2)$:
$$I(q) = \frac{d\Sigma}{d\Omega}(q) \quad [\text{cm}^{-1}]$$

For a multi-component colloidal or particulate dispersion consisting of $K$ distinct particulate populations plus a power-law network and an incoherent background, the total coherent and incoherent scattering is:
$$I(q) = \sum_{k=1}^K c_k \cdot b_k(q; \boldsymbol{n}_k) + c_{\text{pow}} q^{-m} + c_{\text{bkg}}$$
where:
- $\boldsymbol{n}_k$: Vector of **nonlinear geometric and distribution parameters** for component $k$ (e.g. radii, lengths, aspect ratios, core/shell ratios, polydispersity distribution widths).
- $b_k(q; \boldsymbol{n}_k)$: Intrinsic single-particle form factor multiplied by inter-particle structure factor $P_k(q) S_k(q)$ evaluated at unit scale ($\text{scale} = 1$).
- $c_k$: **Linear amplitude weights** directly proportional to particle number density $N_k$ and contrast squared $(\Delta\rho_k)^2 V_k^2$, or volume fraction $\phi_k$.
- $c_{\text{bkg}}$: Angle-independent flat incoherent background (predominantly $^1\text{H}$ incoherent scattering in SANS).

---

## 2. Separable Nonlinear Least Squares (SNLS) Theory

Nonlinear optimization algorithms (Nelder-Mead simplex, Levenberg-Marquardt, differential evolution) converge slowly and frequently fail when simultaneous optimization of $D$ geometric parameters and $P$ linear scaling factors is attempted, because linear and nonlinear parameters have widely differing gradient scales.

Under SNLS, the parameters are partitioned:
$$\boldsymbol{\theta} = (\boldsymbol{n}, \boldsymbol{c})$$
For any candidate nonlinear configuration $\boldsymbol{n}$, the model is strictly linear in $\boldsymbol{c}$:
$$\mathbf{y}_{\text{model}}(q) = \mathbf{B}(q; \boldsymbol{n}) \mathbf{c}$$
where $\mathbf{B}(q; \boldsymbol{n}) \in \mathbb{R}^{N \times P}$ is the design matrix:
$$\mathbf{B}(q; \boldsymbol{n}) = \begin{bmatrix} b_1(q; \boldsymbol{n}_1) & b_2(q; \boldsymbol{n}_2) & \dots & q^{-m} & 1.0 \end{bmatrix}$$

The optimal linear weights $\mathbf{c}^*$ minimize the weighted sum of squared residuals:
$$\mathbf{c}^*(\boldsymbol{n}) = \arg\min_{\mathbf{c} \ge \mathbf{0}} \|\mathbf{W} (\mathbf{y}_{\text{meas}} - \mathbf{B}(q; \boldsymbol{n}) \mathbf{c})\|_2^2$$
where $\mathbf{W} = \text{diag}(1/\sigma_1, \dots, 1/\sigma_N)$ represents experimental measurement weighting. Because physical intensities, volume fractions, and incoherent backgrounds cannot be negative, non-negativity bounds ($\mathbf{c} \ge \mathbf{0}$) are strictly enforced via Bounded Variable Least Squares (BVLS).

---

## 3. Physical Feature Extraction & Fingerprinting

To retrieve candidate states from an offline response library without evaluating computationally expensive numerical scattering kernels across millions of states, the curve is compressed into a scale-invariant physical fingerprint vector $\mathbf{f} \in \mathbb{R}^{3 + n_{\text{bins}}}$.

```
               [ Experimental Curve I(q) ]
                            │
        ┌───────────────────┼───────────────────┐
        ▼                   ▼                   ▼
 [ Low-q Regime ]    [ High-q Tail ]     [ Global Curve ]
 Guinier Approx.      Porod Power-Law      Moment M1 & Shape
  ln(I) vs q^2        ln(I) vs ln(q)       Resampled log(I/I_max)
        │                   │                   │
        ▼                   ▼                   ▼
     log10(Rg)          Porod Slope         M1, shape[1..10]
        └───────────────────┬───────────────────┘
                            │
                            ▼
           [ Fingerprint Vector f ∈ R^13 ]
```

### 3.1 Low-$q$ Guinier Approximation
In the dilute particulate limit $q \to 0$, interference is dominated by the overall radius of gyration $R_g$:
$$I(q) \approx I(0) \exp\left(-\frac{q^2 R_g^2}{3}\right) \quad \implies \quad \ln I(q) \approx \ln I(0) - \frac{R_g^2}{3} q^2$$
- **Scientific Validity Criterion:** The Guinier law is mathematically valid only for $q R_g \le 1.3$ (spherical systems) or $q R_g \le 1.0$ (elongated particles).
- **Audit Finding (DEFECTIVE):** `sas_starting_guess.py:75` takes the first $25\%$ of data points without evaluating $q R_g$. If the minimum measured $q$ corresponds to $q R_g \gg 1.3$ (e.g. large particles or high minimum $q$), the regression fits the form-factor oscillation regime rather than the Guinier plateau.

### 3.2 High-$q$ Porod Law & Power-Law Scattering
At high momentum transfer ($q R_g \gg 1$), scattering probes internal interfaces and local geometry:
$$I(q) \approx 2\pi (\Delta\rho)^2 S_{\text{spec}} q^{-\alpha} + c_{\text{bkg}}$$
- For three-dimensional particles with smooth, sharp interfaces: $\alpha = 4$ (Porod's law).
- For rough/fractal surfaces: $3 < \alpha < 4$ (surface fractal dimension $D_s = 6 - \alpha$).
- For mass fractals / polymer networks: $1 < \alpha < 3$ (mass fractal dimension $D_m = \alpha$).
- For rigid cylinders: $\alpha \to 1$.
- For thin flat discs / lamellae: $\alpha \to 2$.
- **Audit Finding (DEFECTIVE):** `sas_starting_guess.py:88` estimates flat background by taking the 10th percentile of the high-$q$ tail, subtracts it, and clamps negative values to $10^{-6} I_{\max}$. In experimental data dominated by flat background noise, this clamping creates an artificial plateau, forcing $\ln(I) \text{ vs } \ln(q)$ to yield an unphysical Porod slope of $0.0$.

### 3.3 First Intensity Moment ($M_1$)
The normalized first moment characterizes the centroid of the scattering distribution in reciprocal space:
$$M_1 = \log_{10}\left( \frac{\int_{q_{\min}}^{q_{\max}} q I_{\text{clean}}(q) dq}{\int_{q_{\min}}^{q_{\max}} I_{\text{clean}}(q) dq} \right)$$
- **Physical Meaning:** Inversely related to mean particle size. For small particles, scattering extends to higher $q$, shifting $M_1$ to higher values.

### 3.4 Scale-Invariant Shape Profile
Resamples $\log_{10}(I_{\text{clean}})$ at $n_{\text{bins}} = 10$ canonical log-spaced relative coordinates between $q_{\min}$ and $q_{\max}$ and subtracts the peak value:
$$s_j = \log_{10}(I(q_j)) - \max_k \log_{10}(I(q_k)) \le 0$$
- **Physical Meaning:** Captures relative form-factor curvature, oscillation frequencies, and slopes independent of absolute concentration or detector exposure time.

---

## 4. Scientific Audit of Model Implementations

### 4.1 The Composite `Ellipsoid_Rasberry` System
The target system in `Sasview_Fit+report_EllipsoidRasberry.py` represents a multi-scale nanocomposite colloid modeled as:
$$\text{Model} = \text{Ellipsoid (Component A)} + \text{Raspberry (Component B)} + \text{Power Law (Component C)} + \text{Background}$$

#### Component A: Triaxial/Biaxial Ellipsoid
- **Governing Equation:** Form factor of an ellipsoid with semi-axes $R_{\text{polar}}$ and $R_{\text{eq}}$:
  $$P_{\text{ell}}(q) = \int_0^1 \Phi^2\left(q \sqrt{R_{\text{eq}}^2 (1 - x^2) + R_{\text{polar}}^2 x^2}\right) dx$$
  where $\Phi(u) = 3 \frac{\sin u - u\cos u}{u^3}$.
- **Parameters:** $R_{\text{polar}}$, $R_{\text{eq}}$, $\text{SLD}_A$, $\text{SLD}_{\text{solvent}}$.

#### Component B: Raspberry Model
- **Governing Equation:** A large spherical core of radius $R_{\text{lg}}$ decorated by smaller spherical satellite particles of radius $R_{\text{sm}}$ attached to its surface with penetration factor $p \in [-1, 1]$.
- **Parameters:** $R_{\text{lg}}$, $R_{\text{sm}}$, $\phi_{\text{lg}}$, $\phi_{\text{sm}}$, $\text{surface\_fraction}$, $\text{penetration}$, $\text{SLD}_{\text{lg}}$, $\text{SLD}_{\text{sm}}$, $\text{SLD}_{\text{solvent}}$.

#### Component C: Power Law
- **Governing Equation:** $I(q) = C_{\text{scale}} \cdot q^{-m}$, with $m = 4.0$. Represents large-scale aggregate clustering or Porod surface scattering from macroscopic clumps.

---

## 5. Critical Scientific Discrepancies Identified

### 5.1 Fixed vs Free Scale Conflict
- **Observed Behavior:**
  1. `sas_starting_guess.py` sets up BVLS with columns for `A_scale`, `B_scale`, `C_scale`, and `background`.
  2. BVLS calculates optimal non-negative scales $c_A^*, c_B^*, c_C^*, c_{\text{bkg}}^*$.
  3. However, `Sasview_Fit+report_EllipsoidRasberry.py:648` explicitly hardcodes:
     ```python
     set_parameter(model, parameter_map.get("A_scale"), 1.0)
     set_parameter(model, parameter_map.get("B_scale"), 1.0)
     ```
- **Scientific Impact:** The linear solution obtained by BVLS assumes $c_A$ and $c_B$ are free degrees of freedom. Overriding them with $1.0$ downstream destroys the validity of the starting guess: the initial $\chi^2_{\text{red}}$ evaluated in BUMPS does not match the BVLS $\chi^2_{\text{red}}$, and may be several orders of magnitude worse.

### 5.2 Monodisperse Library vs Polydisperse Fitting
- **Observed Behavior:**
  `library_Ellipsoid_Rasberry.h5` was generated without polydispersity parameters (`_pd` defaults to 0).
  In contrast, the fitting pipeline explicitly configures lognormal polydispersity with width 0.2:
  ```python
  A_radius_polar_pd = 0.2, B_radius_lg_pd = 0.2
  ```
- **Scientific Impact:** Monodisperse scattering curves exhibit deep form-factor minima (oscillations). Polydispersity smears these minima into smooth shoulders. Generating the reference library monodisperse means the $k$-d tree matches features against oscillatory curves that do not match the smeared experimental data.

### 5.3 Artificial 1:1:1 Equal-Peak Synthetic Curve Weighting
- **Observed Behavior:**
  In `sas_starting_guess.py:458`:
  ```python
  cols = []
  for j in range(B.shape[1] - 1):
      col = B[:, j]
      m = float(np.max(col))
      cols.append(col / m if m > 0 else col)
  I_synthetic = np.sum(cols, axis=0)
  ```
- **Scientific Impact:** Before computing the library fingerprint, every component's maximum is normalized to 1.0. This artificially forces component A (ellipsoid), component B (raspberry), and component C (power law) to contribute equal peak intensities ($1.0$ each). In real experimental physical systems, power law or secondary components are often several orders of magnitude weaker than the primary form factor. This distorted synthetic curve distorts the resulting Guinier radius, Porod slope, and shape profile.

### 5.4 Fallback Uncertainty Assumption
- **Observed Behavior:**
  In `Sasview_Fit+report_EllipsoidRasberry.py:736`:
  ```python
  uncertainty = np.sqrt(np.maximum(np.abs(intensity), 1.0))
  ```
- **Scientific Impact:** SAS experimental intensity is reduced and normalized to macroscopic cross section in $\text{cm}^{-1}$ (typically spanning $10^{-4}$ to $10^3\text{ cm}^{-1}$). Poisson counting error $\sigma = \sqrt{N}$ applies only to raw detector count totals, not calibrated cross sections. Taking $\sqrt{I}$ on calibrated data is dimensionally invalid and severely misweights data points across orders of magnitude in $q$.

---

## 6. Scientific Units & Parameter Conventions

| Quantity | Symbol | Standard SAS Unit | Internal Model Range | Handling / Bounds |
| :--- | :--- | :--- | :--- | :--- |
| Scattering vector | $q$ | $\text{\AA}^{-1}$ | $0.003 - 0.35$ | Log-spaced canonical grid |
| Measured intensity | $I(q)$ | $\text{cm}^{-1}$ | $10^{-4} - 10^4$ | Must be non-negative |
| Measurement uncertainty | $\sigma(q)$ | $\text{cm}^{-1}$ | $> 0$ | $W_i = 1/\sigma_i$ |
| Particle radius / length | $R, L$ | $\text{\AA}$ | $0.1 - 5000.0$ | Strictly positive ($>0$) |
| Polydispersity width | $\sigma_R / \mu_R$ | Dimensionless | $0.001 - 0.5$ | Lognormal distribution |
| Scattering Length Density | $\rho$ | $10^{-6}\text{ \AA}^{-2}$ | $0.0 - 100.0$ | Contrast: $(\Delta\rho)^2$ |
| Volume fraction | $\phi$ | Dimensionless | $0.0 - 1.0$ | Physical limit $\le 0.74$ (hard spheres) |
| Porod power exponent | $m$ | Dimensionless | $1.0 - 6.0$ | Typically $4.0$ (smooth 3D) |
| Background | $c_{\text{bkg}}$ | $\text{cm}^{-1}$ | $0.0 - 1.0$ | Incoherent flat baseline |
