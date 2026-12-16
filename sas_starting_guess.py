"""
sas_starting_guess.py

A pure-Python, zero-compilation framework for generating high-quality starting
parameters for SasView / sasmodels fits based on Separable Nonlinear Least
Squares (SNLS) and Approximate Nearest Neighbor (ANN) feature indexing.

Features:
1. Automated parameter introspection (Linear vs Nonlinear parameter classification).
2. Physical feature extraction (Fingerprint) including normalized moments, Guinier, and Porod slopes.
3. Precomputed response library generation with HDF5 persistence and KDTree indexing.
4. Fast bounded linear least squares (BVLS) using scipy.optimize.lsq_linear.
5. Simple API: `get_starting_guess(q, intensity, uncertainty, kernel, ...)`
   that drops directly into any SasView / BUMPS batch fitting script.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import h5py
import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial import KDTree

from sasmodels.core import load_model
from sasmodels.data import empty_data1D
from sasmodels.direct_model import DirectModel


# ============================================================================
# 1. Feature Extraction / Fingerprinting
# ============================================================================

def extract_fingerprint(
    q: np.ndarray,
    intensity: np.ndarray,
    n_shape_bins: int = 10,
) -> np.ndarray:
    """
    Extract a compact, scale-invariant physical fingerprint vector from (q, I).

    The fingerprint captures:
      - Estimated size scale: log10(Rg) from low-q Guinier approximation
      - High-q Porod slope approximation
      - Normalized intensity moment M1
      - Background-subtracted normalized shape profile across canonical log-spaced relative points

    Parameters:
        q: 1D array of scattering vectors (1/Angstrom)
        intensity: 1D array of measured scattering intensities
        n_shape_bins: Number of points for the normalized shape profile

    Returns:
        1D numpy array representing the fingerprint vector.
    """
    q = np.asarray(q, dtype=float)
    intensity = np.asarray(intensity, dtype=float)

    # Filter out non-finite points
    valid = np.isfinite(q) & np.isfinite(intensity) & (q > 0)
    if np.sum(valid) < 5:
        return np.zeros(3 + n_shape_bins, dtype=float)

    q_v = q[valid]
    I_v = intensity[valid]

    # Ensure sorted order
    order = np.argsort(q_v)
    q_v = q_v[order]
    I_v = I_v[order]

    # Check high-q tail behavior for flat background vs power-law decay
    n_tail = max(4, int(len(I_v) * 0.15))
    q_tail = q_v[-n_tail:]
    I_tail = I_v[-n_tail:]
    pos_tail = I_tail > 0
    bkg_est = 0.0
    if np.sum(pos_tail) >= 3:
        try:
            p_tail = np.polyfit(np.log(q_tail[pos_tail]), np.log(I_tail[pos_tail]), 1)
            # If tail slope is nearly flat (e.g. > -1.0), a flat background is dominating
            if p_tail[0] > -1.0:
                bkg_est = float(np.percentile(I_tail[pos_tail], 15))
        except Exception:
            pass

    max_I = float(np.max(I_v))
    I_clean = np.maximum(I_v - bkg_est, 1e-6 * max_I if max_I > 0 else 1e-12)

    # 1. Low-q Guinier Radius of Gyration: Rg estimate
    # Adaptive window: fit ln(I) vs q^2 on points satisfying q * Rg <= 1.3
    pos_low = (q_v > 0) & (I_v > 0)
    q_p, I_p = q_v[pos_low], I_v[pos_low]
    try:
        n_init = max(4, min(10, len(q_p) // 4))
        p_init = np.polyfit(q_p[:n_init]**2, np.log(I_p[:n_init]), 1)
        rg_est = np.sqrt(max(-3.0 * p_init[0], 1.0))
        # Refine with dynamic q * Rg <= 1.3 condition
        mask_guinier = (q_p * rg_est <= 1.3)
        if np.sum(mask_guinier) >= 4:
            p_guinier = np.polyfit(q_p[mask_guinier]**2, np.log(I_p[mask_guinier]), 1)
            if p_guinier[0] < 0:
                rg_est = np.sqrt(-3.0 * p_guinier[0])
        log_rg = float(np.log10(rg_est))
    except Exception:
        log_rg = 2.5

    # 2. High-q Porod Slope: ln(I) vs ln(q)
    try:
        n_high = max(4, int(len(q_v) * 0.25))
        q_high = q_v[-n_high:]
        I_high = I_clean[-n_high:]
        pos_high = I_high > 0
        p_porod = np.polyfit(np.log(q_high[pos_high]), np.log(I_high[pos_high]), 1)
        porod_slope = float(np.clip(p_porod[0], -6.0, 0.0))
    except Exception:
        porod_slope = -4.0

    # 3. Normalized First Moment M1
    trapz_func = getattr(np, "trapezoid", getattr(np, "trapz", None))
    area = trapz_func(I_clean, q_v)
    if area > 0:
        m1 = float(np.log10(max(trapz_func(q_v * (I_clean / area), q_v), 1e-12)))
    else:
        m1 = -2.0

    # 4. Resampled relative log-I shape profile (scale-invariant)
    q_canonical = np.logspace(np.log10(q_v[0]), np.log10(q_v[-1]), n_shape_bins)
    log_I_interp = np.interp(np.log10(q_canonical), np.log10(q_v), np.log10(I_clean))
    shape_profile = log_I_interp - np.max(log_I_interp)

    features = [log_rg, porod_slope, m1] + shape_profile.tolist()
    feat_arr = np.asarray(features, dtype=float)
    return np.nan_to_num(feat_arr, nan=0.0, posinf=0.0, neginf=0.0)


# ============================================================================
# 2. Model Parameter Introspection & Alias Resolution
# ============================================================================

def resolve_parameter_name(name: str, available_names: List[str]) -> Optional[str]:
    """
    Resolve parameter name or common alias to actual kernel parameter name.
    """
    if name in available_names:
        return name
    norm = "".join(c for c in name.lower() if c.isalnum())
    # Exact normalized match
    for avail in available_names:
        if norm == "".join(c for c in avail.lower() if c.isalnum()):
            return avail
    # Common domain synonyms (e.g. solvent_sld vs sld_solvent)
    synonyms = {
        "asolventsld": "asldsolvent",
        "bsolventsld": "bsldsolvent",
        "csolventsld": "csldsolvent",
        "solventsld": "sldsolvent",
        "bkg": "background",
        "powerc": "cpower",
        "scalec": "cscale",
    }
    mapped = synonyms.get(norm, norm)
    for avail in available_names:
        if mapped == "".join(c for c in avail.lower() if c.isalnum()):
            return avail
    return None


def get_all_kernel_parameter_names(kernel) -> List[str]:
    """Return all valid parameter names for a sasmodels kernel."""
    names = [p.name for p in kernel.info.parameters.kernel_parameters]
    if hasattr(kernel.info.parameters, "common_parameters"):
        names.extend([p.name for p in kernel.info.parameters.common_parameters])
    return sorted(list(set(names)))


def inspect_model_parameters(kernel) -> Tuple[List[str], List[str]]:
    """
    Separate a sasmodels kernel's parameters into linear and nonlinear parameters.

    Returns:
        linear_params: list of parameter names solved via BVLS (e.g. scales, backgrounds)
        nonlinear_params: list of parameter names searched or refined (e.g. radii, pd widths)
    """
    all_param_names = get_all_kernel_parameter_names(kernel)
    comp_scales = [p for p in all_param_names if "_" in p and p.endswith("_scale")]

    linear_params = []
    nonlinear_params = []

    for name in all_param_names:
        norm = name.lower()
        if comp_scales:
            # Multi-component model: individual component scales and background are linear
            if name in comp_scales or norm in ("background", "bkg"):
                linear_params.append(name)
            elif norm == "scale":
                # Global scale is redundant when component scales exist
                pass
            elif "sld" in norm:
                nonlinear_params.append(name)
            else:
                nonlinear_params.append(name)
        else:
            # Single-component model: global scale and background are linear
            if norm in ("scale", "background", "bkg"):
                linear_params.append(name)
            elif "sld" in norm:
                nonlinear_params.append(name)
            else:
                nonlinear_params.append(name)

    return sorted(list(set(linear_params))), sorted(list(set(nonlinear_params)))


# ============================================================================
# 3. BVLS Linear Parameter Solver
# ============================================================================

def solve_bvls(
    basis_matrix: np.ndarray,
    measured: np.ndarray,
    uncertainty: np.ndarray,
    lower_bounds: Optional[np.ndarray] = None,
    upper_bounds: Optional[np.ndarray] = None,
    fixed_intensity: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Solve bounded linear least squares for the linear parameter vector c:
        min || W * (measured - fixed_intensity - basis_matrix @ c) ||_2^2
        subject to lower_bounds <= c <= upper_bounds.

    Parameters:
        basis_matrix: shape (N, P), design matrix where each column is a free model component basis
        measured: shape (N,), experimental intensity
        uncertainty: shape (N,), standard error of intensity
        lower_bounds: shape (P,), lower bounds for linear parameters (default: 0)
        upper_bounds: shape (P,), upper bounds for linear parameters (default: +inf)
        fixed_intensity: shape (N,), fixed intensity offset from fixed model components

    Returns:
        c_opt: optimal linear parameters, shape (P,)
        fitted_intensity: basis_matrix @ c_opt + fixed_intensity, shape (N,)
        reduced_chisq: reduced chi-squared of the fit
    """
    N = len(measured)
    P = basis_matrix.shape[1] if basis_matrix.ndim == 2 else 0
    w = 1.0 / np.maximum(uncertainty, 1e-12)

    if fixed_intensity is not None:
        y_target = measured - fixed_intensity
    else:
        y_target = measured

    if P > 0:
        w_B = w[:, None] * basis_matrix
        w_y = w * y_target

        if lower_bounds is None:
            lower_bounds = np.zeros(P, dtype=float)
        if upper_bounds is None:
            upper_bounds = np.full(P, np.inf, dtype=float)

        res = lsq_linear(w_B, w_y, bounds=(lower_bounds, upper_bounds), method="bvls")
        c_opt = res.x
        fitted_intensity = (basis_matrix @ c_opt) + (fixed_intensity if fixed_intensity is not None else 0.0)
    else:
        c_opt = np.array([], dtype=float)
        fitted_intensity = fixed_intensity if fixed_intensity is not None else np.zeros_like(measured)

    residuals = (measured - fitted_intensity) * w
    dof = max(N - P, 1)
    reduced_chisq = float(np.sum(residuals**2) / dof)

    return c_opt, fitted_intensity, reduced_chisq


# ============================================================================
# 4. Multi-Component Basis Matrix Construction
# ============================================================================

def construct_basis_matrix(
    q: np.ndarray,
    kernel,
    nonlinear_values: Dict[str, float],
    fixed_values: Optional[Dict[str, float]] = None,
    return_fixed: bool = False,
) -> Union[Tuple[np.ndarray, List[str]], Tuple[np.ndarray, List[str], np.ndarray]]:
    """
    Construct the design matrix B(q) for any sasmodels kernel given nonlinear values.

    Parameters:
        q: 1D array of scattering vectors
        kernel: sasmodels Model or Kernel object
        nonlinear_values: Dict of nonlinear parameter values (radii, distribution widths, etc.)
        fixed_values: Dict of fixed parameters (SLDs, fixed scales, fixed backgrounds)
        return_fixed: If True, also returns the fixed intensity contribution vector I_fixed

    Returns:
        If return_fixed is False:
            (B, col_names)
        If return_fixed is True:
            (B, col_names, I_fixed)
    """
    data = empty_data1D(q)
    direct = DirectModel(data, kernel)

    # Collect all available kernel parameters and map incoming keys
    available = get_all_kernel_parameter_names(kernel)
    raw_params = {}
    if fixed_values:
        raw_params.update(fixed_values)
    raw_params.update(nonlinear_values)

    base_params = {}
    for k, v in raw_params.items():
        resolved = resolve_parameter_name(k, available)
        if resolved is not None:
            base_params[resolved] = float(v)

    # Ensure polydispersity integration is activated if any _pd parameter > 0
    for k in list(base_params.keys()):
        if k.endswith("_pd") and base_params[k] > 0:
            pd_base = k[:-3]
            pd_n_param = resolve_parameter_name(f"{pd_base}_pd_n", available)
            if pd_n_param is not None and pd_n_param not in base_params:
                base_params[pd_n_param] = 35.0

    # Detect multi-component structure (e.g., A_scale, B_scale, C_scale)
    comp_scales = [p for p in available if "_" in p and p.endswith("_scale")]
    component_scales = sorted(comp_scales) if comp_scales else (["scale"] if "scale" in available else [])

    free_cols = []
    free_names = []
    I_fixed = np.zeros_like(q)

    # Check background parameter
    bkg_name = resolve_parameter_name("background", available)
    bkg_is_fixed = (
        bkg_name is not None
        and bkg_name in base_params
        and fixed_values is not None
        and any(resolve_parameter_name(k, available) == bkg_name for k in fixed_values)
    )

    if comp_scales:
        # Multi-component model: evaluate each component individually
        for comp_scale in component_scales:
            is_fixed = (
                fixed_values is not None
                and any(resolve_parameter_name(k, available) == comp_scale for k in fixed_values)
            )

            eval_params = dict(base_params)
            for s in component_scales:
                eval_params[s] = 0.0
            if bkg_name and bkg_name in available:
                eval_params[bkg_name] = 0.0

            eval_params[comp_scale] = 1.0

            # Analytical power law check for arbitrary component prefixes
            comp_prefix = comp_scale.replace("scale", "")
            power_param = resolve_parameter_name(f"{comp_prefix}power", available)
            if power_param is not None and power_param in base_params:
                power_val = base_params.get(power_param, 4.0)
                col = q ** (-float(power_val))
            else:
                try:
                    col = direct(**eval_params)
                except Exception:
                    col = np.zeros_like(q)

            if is_fixed:
                fixed_val = float(base_params.get(comp_scale, 1.0))
                I_fixed += fixed_val * col
            else:
                free_cols.append(col)
                free_names.append(comp_scale)

    else:
        # Single component model
        scale_name = resolve_parameter_name("scale", available)
        scale_is_fixed = (
            scale_name is not None
            and fixed_values is not None
            and any(resolve_parameter_name(k, available) == scale_name for k in fixed_values)
        )

        eval_params = dict(base_params)
        if scale_name and scale_name in available:
            eval_params[scale_name] = 1.0
        if bkg_name and bkg_name in available:
            eval_params[bkg_name] = 0.0

        try:
            col = direct(**eval_params)
        except Exception:
            col = np.zeros_like(q)

        if scale_is_fixed:
            fixed_val = float(base_params.get(scale_name, 1.0))
            I_fixed += fixed_val * col
        else:
            free_cols.append(col)
            free_names.append("scale")

    # Add background
    if bkg_name and bkg_name in available:
        if bkg_is_fixed:
            bkg_val = float(base_params.get(bkg_name, 0.0))
            I_fixed += bkg_val * np.ones_like(q)
        else:
            free_cols.append(np.ones_like(q))
            free_names.append("background")

    if free_cols:
        B = np.column_stack(free_cols)
    else:
        B = np.empty((len(q), 0), dtype=float)

    if return_fixed:
        return B, free_names, I_fixed
    return B, free_names


# ============================================================================
# 5. Offline Library Generation & KDTree Index
# ============================================================================

class BasisLibrary:
    """
    Manages an offline response library stored in HDF5 with a standardized KDTree feature index.
    """

    def __init__(self, h5_path: Union[str, Path]):
        self.h5_path = Path(h5_path)
        self.q_grid: Optional[np.ndarray] = None
        self.param_names: List[str] = []
        self.param_values: Optional[np.ndarray] = None
        self.features: Optional[np.ndarray] = None
        self.feature_means: Optional[np.ndarray] = None
        self.feature_stds: Optional[np.ndarray] = None
        self.standardized_features: Optional[np.ndarray] = None
        self.tree: Optional[KDTree] = None
        self.metadata: Dict[str, Any] = {}

        if self.h5_path.exists():
            self.load()

    def load(self) -> None:
        """Load library data and initialize the standardized KDTree index."""
        with h5py.File(self.h5_path, "r") as h5:
            self.q_grid = np.asarray(h5["q_grid"], dtype=float)
            self.param_names = [name.decode("utf-8") if isinstance(name, bytes) else str(name)
                                for name in h5["param_names"][:]]
            self.param_values = np.asarray(h5["param_values"], dtype=float)
            self.features = np.asarray(h5["features"], dtype=float)

            # Metadata attributes
            for k in h5.attrs:
                self.metadata[k] = h5.attrs[k]

            # Standardized feature scalers
            if "feature_means" in h5 and "feature_stds" in h5:
                self.feature_means = np.asarray(h5["feature_means"], dtype=float)
                self.feature_stds = np.maximum(np.asarray(h5["feature_stds"], dtype=float), 0.1)
            else:
                self.feature_means = np.mean(self.features, axis=0)
                self.feature_stds = np.maximum(np.std(self.features, axis=0), 0.1)

        # Build KDTree index on standardized features for scale-invariant query
        self.standardized_features = (self.features - self.feature_means) / self.feature_stds
        self.tree = KDTree(self.standardized_features)

    def query(self, query_fingerprint: np.ndarray, top_k: int = 50) -> Tuple[np.ndarray, np.ndarray]:
        """
        Query the nearest library candidates for a given fingerprint using standardized distance.

        Returns:
            distances: array of standardized Euclidean distances in feature space
            indices: array of indices into param_values
        """
        if self.tree is None:
            raise RuntimeError("Library is not loaded or indexed.")
        k = min(top_k, len(self.param_values))
        std_query = (query_fingerprint - self.feature_means) / self.feature_stds
        distances, indices = self.tree.query(std_query, k=k)
        if np.ndim(indices) == 0:
            indices = np.array([indices])
            distances = np.array([distances])
        return distances, indices

    def get_candidate_params(self, index: int) -> Dict[str, float]:
        """Retrieve candidate nonlinear parameter dictionary by index."""
        vals = self.param_values[index]
        return {name: float(vals[i]) for i, name in enumerate(self.param_names)}


def generate_library(
    kernel_name: str,
    output_path: Union[str, Path],
    nonlinear_sampling_grid: Dict[str, np.ndarray],
    fixed_params: Optional[Dict[str, float]] = None,
    q_min: float = 0.003,
    q_max: float = 0.35,
    q_points: int = 100,
    max_divergence_clip: float = 1e12,
) -> BasisLibrary:
    """
    Generate an offline response library and save to HDF5.

    Parameters:
        kernel_name: Name of sasmodels model (e.g. 'Ellipsoid_Rasberry' or 'sphere')
        output_path: Path to target .h5 file
        nonlinear_sampling_grid: Dict mapping param_name -> 1D array of values to sample
        fixed_params: Dict of fixed parameters (SLDs, power law exponent, fixed scales, etc.)
        q_min: Minimum q for canonical grid
        q_max: Maximum q for canonical grid
        q_points: Number of points in canonical log-spaced q grid
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    kernel = load_model(kernel_name)
    canonical_q = np.logspace(np.log10(q_min), np.log10(q_max), q_points)

    param_names = list(nonlinear_sampling_grid.keys())
    grid_arrays = [nonlinear_sampling_grid[name] for name in param_names]

    # Generate Cartesian product of sampled parameters
    mesh = np.meshgrid(*grid_arrays, indexing="ij")
    all_combinations = np.column_stack([m.ravel() for m in mesh])
    n_states = len(all_combinations)

    print(f"Generating library for '{kernel_name}': {n_states} parameter combinations...")

    valid_param_values = []
    features_list = []

    for i in range(n_states):
        p_dict = {name: float(all_combinations[i, j]) for j, name in enumerate(param_names)}
        try:
            B, col_names = construct_basis_matrix(canonical_q, kernel, p_dict, fixed_params)
            # Normalize each physical component by its maximum to balance contribution to fingerprint
            cols = []
            for j in range(B.shape[1] - 1):  # exclude constant background column
                col = B[:, j]
                m = float(np.max(col))
                cols.append(col / m if m > 0 else col)
            I_synthetic = np.sum(cols, axis=0) if cols else np.ones_like(canonical_q)

            # Skip divergent or non-positive responses
            if not np.all(np.isfinite(I_synthetic)) or np.any(I_synthetic > max_divergence_clip) or np.max(I_synthetic) <= 0:
                continue

            fp = extract_fingerprint(canonical_q, I_synthetic)
            if np.all(np.isfinite(fp)):
                valid_param_values.append(all_combinations[i])
                features_list.append(fp)
        except Exception:
            continue

    if not valid_param_values:
        raise RuntimeError(f"Library generation failed: no valid responses computed for {kernel_name}.")

    param_values_arr = np.asarray(valid_param_values, dtype=float)
    features_arr = np.asarray(features_list, dtype=float)

    feature_means = np.mean(features_arr, axis=0)
    feature_stds = np.maximum(np.std(features_arr, axis=0), 0.1)

    print(f"Computed {len(param_values_arr)} valid basis responses. Writing HDF5...")

    with h5py.File(output_path, "w") as h5:
        h5.attrs["model_name"] = kernel_name
        h5.attrs["n_points"] = len(canonical_q)
        h5.attrs["n_samples"] = len(param_values_arr)
        h5.create_dataset("q_grid", data=canonical_q)
        h5.create_dataset("param_names", data=[name.encode("utf-8") for name in param_names])
        h5.create_dataset("param_values", data=param_values_arr, compression="gzip")
        h5.create_dataset("features", data=features_arr, compression="gzip")
        h5.create_dataset("feature_means", data=feature_means)
        h5.create_dataset("feature_stds", data=feature_stds)

    print(f"Library saved to: {output_path}")
    return BasisLibrary(output_path)


# ============================================================================
# 6. Runtime Guess Generator (Public API)
# ============================================================================

def get_starting_guess(
    q: np.ndarray,
    intensity: np.ndarray,
    uncertainty: np.ndarray,
    kernel,
    library: Optional[BasisLibrary] = None,
    library_path: Optional[Union[str, Path]] = None,
    fixed_params: Optional[Dict[str, float]] = None,
    fallback_values: Optional[Dict[str, float]] = None,
    top_k: int = 50,
    max_fallback_chisq: float = 1e6,
) -> Tuple[Dict[str, float], float, bool]:
    """
    Automatically determine optimal starting parameters for a measured curve.

    Algorithm:
      1. Extract physical fingerprint from measured data (q, I).
      2. Query library KDTree for top_k nearest candidates in standardized feature space.
      3. For each candidate, evaluate design matrix B(q) on measured q points.
      4. Solve free linear parameters (scales, background) instantaneously via BVLS
         accounting for fixed model components.
      5. Rank candidates by reduced chi-squared.
      6. Return best parameters (both nonlinear and linear).

    Returns:
        best_params: dictionary of parameter values ready to be set in BUMPS
        best_reduced_chisq: reduced chi-squared achieved by the starting guess
        success: True if library seed was chosen, False if fallback was used
    """
    if library is None:
        if library_path is not None and Path(library_path).exists():
            library = BasisLibrary(library_path)
        else:
            # Fallback if no library provided or exists
            if fallback_values is not None:
                return dict(fallback_values), float("inf"), False
            raise ValueError("A loaded BasisLibrary or valid library_path must be provided.")

    # 1. Fingerprint
    fp = extract_fingerprint(q, intensity)

    # 2. ANN Query
    distances, indices = library.query(fp, top_k=top_k)

    best_chisq = float("inf")
    best_params: Dict[str, float] = {}

    # 3. Evaluate candidates via BVLS on experimental q
    for idx in indices:
        candidate_nl = library.get_candidate_params(idx)
        try:
            B, col_names, I_fixed = construct_basis_matrix(
                q, kernel, candidate_nl, fixed_params, return_fixed=True
            )
            c_opt, _, red_chi2 = solve_bvls(
                B, intensity, uncertainty, fixed_intensity=I_fixed
            )

            if red_chi2 < best_chisq:
                best_chisq = red_chi2
                best_params = dict(candidate_nl)
                if fixed_params:
                    best_params.update(fixed_params)
                for col_name, c_val in zip(col_names, c_opt):
                    best_params[col_name] = float(c_val)
        except Exception:
            continue

    # 4. Check quality against fallback threshold
    if best_chisq < max_fallback_chisq and best_params:
        return best_params, best_chisq, True

    # Fallback to defaults if unconfident
    if fallback_values is not None:
        return dict(fallback_values), best_chisq, False

    return best_params, best_chisq, True
