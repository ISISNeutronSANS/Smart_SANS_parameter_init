#!/usr/bin/env python3
"""
Batch fit 1D SAS data with SasView/sasmodels and BUMPS using Ellipsoid_Rasberry model.

Recommended environment:
    conda activate sasview_env

Run:
    python "Sasview_Fit+report_EllipsoidRasberry.py"
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sasdata.dataloader.loader import Loader
from sasmodels.core import load_model
from sasmodels.bumps_model import Model, Experiment

from bumps.names import FitProblem
from bumps.fitters import fit
import bumps.dream.state as dream_state

# Import pure-Python starting parameter framework
from sas_starting_guess import (
    BasisLibrary,
    generate_library,
    get_starting_guess,
)

# Robust patch for DREAM MCMC state outlier handling with NumPy 2.0+
_original_mark_outliers = dream_state.MCMCDraw.mark_outliers

def _safe_mark_outliers(self, *args, **kwargs):
    _original_mark_outliers(self, *args, **kwargs)
    if isinstance(self._good_chains, np.ndarray):
        if len(self._good_chains) == 0:
            self._good_chains = slice(None, None)
        elif self._good_chains.dtype != int:
            self._good_chains = self._good_chains.astype(int)

dream_state.MCMCDraw.mark_outliers = _safe_mark_outliers


# ============================================================================
# Configuration
# ============================================================================

DATA_DIR = Path("./Furnace_Data2026")
OUTPUT_DIR = Path("./reports/Sasview")
DREAM_OUTPUT_DIR = Path("./reports/Sasview_Dream")

# DREAM MCMC options
# 100,000 (1e5) samples needed to estimate 68% interval to two digits of precision
DREAM_SAMPLES = 50000
DREAM_BURN = 1000
DREAM_POP = 10

MODEL_NAME = "Ellipsoid_Rasberry"

# Automatic Starting Parameter Guess Framework configuration
USE_STARTING_GUESS = True
STARTING_GUESS_LIBRARY_PATH = Path("library_Ellipsoid_Rasberry.h5")

# Fixed parameters
A_SOLVENT_SLD = 0
B_SOLVENT_SLD = 0
A_SCALE = 1
B_SCALE = 1
C_POWER = 4

# Fitting method for Stage 1: 'amoeba' (Nelder-Mead) or 'lm' (Levenberg-Marquardt)
FIT_METHOD = "amoeba"

Q_MIN = 0.0045
Q_MAX = 0.295

SUPPORTED_EXTENSIONS = {
    ".dat",
    ".txt",
    ".csv",
    ".abs",
    ".xml",
    ".h5",
    ".hdf5",
}

# Initial values and bounds.
# Parameter names are logical names and are mapped to the actual custom-model
# parameter names below.
INITIAL_VALUES = {
    "A_radius_polar": 1000,
    "A_radius_equatorial": 500,
    "A_sld": 0.7,
    "A_radius_polar_pd": 0.2,
    "A_radius_equatorial_pd": 0.2,
    "C_scale": 1.0e-9,
    "background": 0.1,
    "B_sld_lg": 0.0,
    "B_sld_sm": 3.8,
    "B_volfraction_lg": 0.7,
    "B_volfraction_sm": 0.05,
    "B_surface_fraction": 1.0,
    "B_radius_lg": 700,
    "B_radius_sm": 300,
    "B_radius_lg_pd": 0.2,
    "B_radius_sm_pd": 0.2,
    "B_penetration": -0.6,
}

PARAMETER_BOUNDS = {
    "A_sld": (0.0, 1.0e2),
    "A_radius_polar": (0.1, 5000.0),
    "A_radius_equatorial": (0.1, 5000.0),
    "A_radius_polar_pd": (0.001, 0.5),
    "A_radius_equatorial_pd": (0.001, 0.5),
    "C_scale": (0.0, 1.0),
    "background": (0.0, 1.0),
    "B_sld_lg": (0.0, 1.0e2),
    "B_sld_sm": (0.0, 1.0e2),
    "B_volfraction_lg": (0.0, 1.0),
    "B_volfraction_sm": (0.0, 1.0),
    "B_surface_fraction": (0.0, 1.0),
    "B_radius_lg": (0.1, 5000.0),
    "B_radius_sm": (0.1, 5000.0),
    "B_radius_lg_pd": (0.001, 0.5),
    "B_radius_sm_pd": (0.001, 0.5),
    "B_radius_pd": (0.001, 0.5),
    "B_penetration": (-1, 1),
}

POLYDISPERSITY_PARAMETERS = {
    "A_radius_polar_pd",
    "A_radius_equatorial_pd",
    "B_radius_lg_pd",
    "B_radius_sm_pd",
}

PD_CONFIG = [
    ("A_radius_polar_pd", "A_radius_polar_pd_type"),
    ("A_radius_equatorial_pd", "A_radius_equatorial_pd_type"),
    ("B_radius_lg_pd", "B_radius_lg_pd_type"),
    ("B_radius_sm_pd", "B_radius_sm_pd_type"),
]


# ============================================================================
# Parameter-name handling
# ============================================================================

def normalize_name(name: str) -> str:
    """Normalize a parameter name for matching."""
    return "".join(character for character in name.lower() if character.isalnum())


def get_parameter_names(model) -> list[str]:
    """Return parameter names exposed by a sasmodels BUMPS model."""
    names = []
    if hasattr(model, "parameters") and model.parameters:
        if callable(model.parameters):
            names.extend(list(model.parameters().keys()))
        else:
            names.extend(list(model.parameters.keys()))

    if hasattr(model, "_pd_type_names") and model._pd_type_names:
        names.extend(model._pd_type_names)

    if hasattr(model, "params") and model.params:
        names.extend(list(model.params.keys()))

    if hasattr(model, "getParamList"):
        names.extend(list(model.getParamList()))

    if not names:
        raise RuntimeError("Could not determine the model parameter names.")

    return sorted(list(set(names)))


def find_parameter(
    parameter_names: list[str],
    aliases: list[str],
    required: bool = True,
) -> str | None:
    """
    Find an actual model parameter using a list of possible aliases.
    """
    normalized_parameters = {
        normalize_name(name): name
        for name in parameter_names
    }

    # First try exact normalized matches.
    for alias in aliases:
        normalized_alias = normalize_name(alias)

        if normalized_alias in normalized_parameters:
            return normalized_parameters[normalized_alias]

    # Then try controlled partial matching.
    for alias in aliases:
        normalized_alias = normalize_name(alias)

        matches = [
            actual_name
            for normalized_actual, actual_name in normalized_parameters.items()
            if normalized_alias in normalized_actual
        ]

        if len(matches) == 1:
            return matches[0]

    if required:
        raise KeyError(
            "Could not find a required model parameter.\n"
            f"Aliases tried: {aliases}\n"
            f"Available parameters: {parameter_names}"
        )

    return None


def make_parameter_map(model) -> dict[str, str | None]:
    """Map logical parameter names to custom-model parameter names."""
    names = get_parameter_names(model)

    mapping = {
        "A_scale": find_parameter(
            names,
            [
                "A_scale",
                "scale_a",
            ],
            required=False,
        ),
        "A_radius_polar": find_parameter(
            names,
            [
                "A_radius_polar",
                "radius_polar_a",
            ],
            required=True,
        ),
        "A_radius_polar_pd": find_parameter(
            names,
            [
                "A_radius_polar_pd",
                "A_radius_polar.width",
                "A_radius_polar_width",
            ],
            required=True,
        ),
        "A_radius_polar_pd_type": find_parameter(
            names,
            [
                "A_radius_polar_pd_type",
                "A_radius_polar.pd_type",
            ],
            required=False,
        ),
        "A_radius_equatorial": find_parameter(
            names,
            [
                "A_radius_equatorial",
                "radius_equatorial_a",
            ],
            required=True,
        ),
        "A_radius_equatorial_pd": find_parameter(
            names,
            [
                "A_radius_equatorial_pd",
                "A_radius_equatorial.width",
                "A_radius_equatorial_width",
            ],
            required=True,
        ),
        "A_radius_equatorial_pd_type": find_parameter(
            names,
            [
                "A_radius_equatorial_pd_type",
                "A_radius_equatorial.pd_type",
            ],
            required=False,
        ),
        "A_sld": find_parameter(
            names,
            [
                "A_sld",
                "sld_a",
            ],
            required=True,
        ),
        "A_solvent_sld": find_parameter(
            names,
            [
                "A_sld_solvent",
                "A_solvent_sld",
                "sld_solvent_a",
                "solvent_sld_a",
            ],
            required=False,
        ),
        "B_scale": find_parameter(
            names,
            [
                "B_scale",
                "scale_b",
            ],
            required=False,
        ),
        "B_sld_lg": find_parameter(
            names,
            [
                "B_sld_lg",
                "sld_lg_b",
                "sld_lg",
            ],
            required=True,
        ),
        "B_sld_sm": find_parameter(
            names,
            [
                "B_sld_sm",
                "sld_sm_b",
                "sld_sm",
            ],
            required=True,
        ),
        "B_solvent_sld": find_parameter(
            names,
            [
                "B_sld_solvent",
                "B_solvent_sld",
                "sld_solvent_b",
                "solvent_sld_b",
            ],
            required=False,
        ),
        "B_volfraction_lg": find_parameter(
            names,
            [
                "B_volfraction_lg",
                "volfraction_lg_b",
                "volfraction_lg",
            ],
            required=True,
        ),
        "B_volfraction_sm": find_parameter(
            names,
            [
                "B_volfraction_sm",
                "volfraction_sm_b",
                "volfraction_sm",
            ],
            required=True,
        ),
        "B_surface_fraction": find_parameter(
            names,
            [
                "B_surface_fraction",
                "surface_fraction_b",
                "surface_fraction",
            ],
            required=True,
        ),
        "B_radius_lg": find_parameter(
            names,
            [
                "B_radius_lg",
                "radius_lg_b",
                "radius_lg",
            ],
            required=True,
        ),
        "B_radius_lg_pd": find_parameter(
            names,
            [
                "B_radius_lg_pd",
                "B_radius_lg.width",
                "B_radius_lg_width",
                "radius_lg_b_pd",
            ],
            required=True,
        ),
        "B_radius_lg_pd_type": find_parameter(
            names,
            [
                "B_radius_lg_pd_type",
                "B_radius_lg.pd_type",
            ],
            required=False,
        ),
        "B_radius_sm": find_parameter(
            names,
            [
                "B_radius_sm",
                "radius_sm_b",
                "radius_sm",
            ],
            required=True,
        ),
        "B_radius_sm_pd": find_parameter(
            names,
            [
                "B_radius_sm_pd",
                "B_radius_sm.width",
                "B_radius_sm_width",
                "radius_sm_b_pd",
            ],
            required=True,
        ),
        "B_radius_sm_pd_type": find_parameter(
            names,
            [
                "B_radius_sm_pd_type",
                "B_radius_sm.pd_type",
            ],
            required=False,
        ),
        "B_penetration": find_parameter(
            names,
            [
                "B_penetration",
                "penetration_b",
                "penetration",
            ],
            required=True,
        ),
        "C_scale": find_parameter(
            names,
            [
                "C_scale",
                "scale_c",
            ],
            required=True,
        ),
        "C_power": find_parameter(
            names,
            [
                "C_power",
                "power_c",
                "power",
            ],
            required=False,
        ),
        "scale": find_parameter(
            names,
            [
                "scale",
            ],
            required=False,
        ),
        "background": find_parameter(
            names,
            [
                "background",
                "bkg",
            ],
            required=True,
        ),
    }

    for key in INITIAL_VALUES:
        if key not in mapping:
            mapping[key] = find_parameter(names, [key], required=False)

    return mapping


def set_parameter(model, parameter_name: str | None, value: float) -> None:
    """Set a parameter if it exists."""
    if parameter_name is not None:
        if hasattr(model, "parameters"):
            params = model.parameters() if callable(model.parameters) else model.parameters
            if parameter_name in params:
                param_obj = params[parameter_name]
                if hasattr(param_obj, "value"):
                    param_obj.value = float(value)
                else:
                    setattr(model, parameter_name, float(value))
                return
        if hasattr(model, "setParam"):
            model.setParam(parameter_name, float(value))
            return
        if hasattr(model, "params") and model.params is not None:
            if parameter_name in model.params:
                param_obj = model.params[parameter_name]
                if hasattr(param_obj, "value"):
                    param_obj.value = float(value)
                else:
                    model.params[parameter_name] = float(value)
                return
        if hasattr(model, parameter_name):
            attr = getattr(model, parameter_name)
            if hasattr(attr, "value"):
                attr.value = float(value)
            else:
                setattr(model, parameter_name, float(value))


def set_parameter_range(
    model,
    parameter_name: str | None,
    lower: float,
    upper: float,
) -> None:
    """Set a BUMPS fitting range."""
    if parameter_name is None:
        return

    if hasattr(model, "parameters"):
        params = model.parameters() if callable(model.parameters) else model.parameters
        if parameter_name in params:
            params[parameter_name].range(lower, upper)
            return

    if hasattr(model, "params") and model.params is not None:
        if parameter_name in model.params:
            model.params[parameter_name].range(lower, upper)
            return

    raise KeyError(
        f"Parameter {parameter_name!r} is not available in model."
    )


def set_parameter_value(model, parameter_name: str | None, value: any) -> None:
    """Set any parameter value (either numeric Parameter or string attribute)."""
    if parameter_name is None:
        return

    # If it is a distribution type attribute (e.g. A_radius_pd_type)
    if hasattr(model, "_pd_type_names") and parameter_name in model._pd_type_names:
        setattr(model, parameter_name, str(value))
        return

    # If it is a Parameter in parameters()
    if hasattr(model, "parameters"):
        params = model.parameters() if callable(model.parameters) else model.parameters
        if parameter_name in params:
            param_obj = params[parameter_name]
            if hasattr(param_obj, "value"):
                param_obj.value = float(value)
            else:
                setattr(model, parameter_name, value)
            return

    # Support dotted attribute path, e.g. "A_radius.distribution"
    if "." in parameter_name:
        parts = parameter_name.split(".")
        obj = model
        for part in parts[:-1]:
            if hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                obj = None
                break
        if obj is not None and hasattr(obj, parts[-1]):
            target = getattr(obj, parts[-1])
            if hasattr(target, "value"):
                target.value = float(value)
            else:
                try:
                    setattr(obj, parts[-1], value)
                except Exception:
                    pass
            return

    if hasattr(model, "setParam"):
        try:
            model.setParam(parameter_name, value)
            return
        except Exception:
            pass

    if hasattr(model, "params") and model.params is not None:
        if parameter_name in model.params:
            param_obj = model.params[parameter_name]
            if hasattr(param_obj, "value"):
                param_obj.value = float(value)
                return
            model.params[parameter_name] = value
            return

    # If it is an attribute on the model directly
    if hasattr(model, parameter_name):
        current = getattr(model, parameter_name)
        if hasattr(current, "value"):
            current.value = float(value)
        else:
            setattr(model, parameter_name, value)


def configure_lognormal_dispersion(
    model,
    width_parameter_name: str | None,
    type_parameter_name: str | None,
    initial_width: float = 0.3,
) -> None:
    """
    Configure one Sasmodels radius or thickness distribution as lognormal.

    The model must expose a dispersion width parameter and, ideally, a
    distribution-type parameter.
    """
    if width_parameter_name is None:
        raise RuntimeError(
            "The model does not expose the required dispersion width parameter."
        )

    set_parameter_value(
        model,
        width_parameter_name,
        float(initial_width),
    )

    if type_parameter_name is not None:
        set_parameter_value(
            model,
            type_parameter_name,
            "lognormal",
        )
    else:
        # Fallback: try setting pd_type attribute directly on the model if available
        base = width_parameter_name.replace(".width", "").replace("_pd", "")
        for attr in [f"{base}_pd_type", f"{base}.pd_type", f"{base}_distribution"]:
            try:
                set_parameter_value(model, attr, "lognormal")
                break
            except Exception:
                pass


def configure_fixed_parameters(model, parameter_map: dict[str, str | None]) -> None:
    """Set fixed solvent SLDs, scales, and power law exponent."""
    set_parameter(
        model,
        parameter_map.get("A_solvent_sld"),
        A_SOLVENT_SLD,
    )

    set_parameter(
        model,
        parameter_map.get("B_solvent_sld"),
        B_SOLVENT_SLD,
    )

    set_parameter(
        model,
        parameter_map.get("A_scale"),
        A_SCALE,
    )

    set_parameter(
        model,
        parameter_map.get("B_scale"),
        B_SCALE,
    )

    set_parameter(
        model,
        parameter_map.get("C_power"),
        C_POWER,
    )

    if parameter_map.get("scale") is not None:
        set_parameter(
            model,
            parameter_map["scale"],
            1.0,
        )

    if parameter_map.get("background") is not None:
        set_parameter(
            model,
            parameter_map["background"],
            INITIAL_VALUES["background"],
        )


# ============================================================================
# Data loading
# ============================================================================

def load_sasdata(filename: Path):
    """
    Load one dataset using sasdata.

    Returns:
        data: sasdata Data1D object
        q: q values
        intensity: measured intensity
        uncertainty: measurement uncertainty
    """
    loader = Loader()
    loaded = loader.load(str(filename))

    if loaded is None:
        raise RuntimeError(f"No data returned for {filename}")

    if isinstance(loaded, (list, tuple)):
        if not loaded:
            raise RuntimeError(f"No data returned for {filename}")
        data = loaded[0]
    else:
        data = loaded

    if getattr(data, "x", None) is None:
        raise RuntimeError(f"{filename} does not contain q values.")

    if getattr(data, "y", None) is None:
        raise RuntimeError(f"{filename} does not contain intensity values.")

    q = np.asarray(data.x, dtype=float)
    intensity = np.asarray(data.y, dtype=float)

    if getattr(data, "dy", None) is not None:
        uncertainty = np.asarray(data.dy, dtype=float)
    else:
        # Fallback uncertainty for data files without error values: 5% relative uncertainty
        uncertainty = np.maximum(0.05 * np.abs(intensity), 1e-4)

    valid = (
        np.isfinite(q)
        & np.isfinite(intensity)
        & np.isfinite(uncertainty)
        & (q >= Q_MIN)
        & (q <= Q_MAX)
        & (uncertainty > 0.0)
    )

    if not np.any(valid):
        raise RuntimeError(f"No valid data points found in {filename}")

    q = q[valid]
    intensity = intensity[valid]
    uncertainty = uncertainty[valid]

    order = np.argsort(q)

    q = q[order]
    intensity = intensity[order]
    uncertainty = uncertainty[order]

    # Configure the sasdata object as in the SasView tutorials.
    data.x = q
    data.y = intensity
    data.dy = uncertainty
    if getattr(data, "dx", None) is not None:
        data.dx = np.asarray(data.dx, dtype=float)[valid][order]
    if getattr(data, "dxl", None) is not None:
        data.dxl = np.asarray(data.dxl, dtype=float)[valid][order]
    if getattr(data, "dxw", None) is not None:
        data.dxw = np.asarray(data.dxw, dtype=float)[valid][order]
    data.qmin = Q_MIN
    data.qmax = Q_MAX
    data.mask = np.zeros_like(q, dtype=bool)

    return data, q, intensity, uncertainty


# ============================================================================
# Sample classification
# ============================================================================

def get_sample_type(filename: Path) -> str:
    """Classify sample based on filename."""
    name = filename.name.upper()
    if "FCREMOUNT" in name or "FC REMOUNT" in name:
        return "FCremount"
    elif "FC" in name:
        return "FC"
    elif "WQ" in name:
        return "WQ"
    return "Sample"


# ============================================================================
# Fitting
# ============================================================================

def fitted_value(model, parameter_map: dict[str, str | None], logical_name: str) -> float:
    """Return the fitted float value of a logical parameter from the bumps model."""
    actual_name = parameter_map.get(logical_name)

    if actual_name is None:
        return np.nan

    if hasattr(model, "parameters"):
        params = model.parameters() if callable(model.parameters) else model.parameters
        if actual_name in params:
            param_obj = params[actual_name]
            if hasattr(param_obj, "value"):
                return float(param_obj.value)
            return float(param_obj)

    if hasattr(model, "getParam"):
        return float(model.getParam(actual_name))

    if hasattr(model, "params") and model.params is not None:
        if actual_name in model.params:
            param_obj = model.params[actual_name]
            if hasattr(param_obj, "value"):
                return float(param_obj.value)
            return float(param_obj)

    if hasattr(model, actual_name):
        attr = getattr(model, actual_name)
        if hasattr(attr, "value"):
            return float(attr.value)
        try:
            return float(attr)
        except (TypeError, ValueError):
            pass

    return np.nan


def _fit_single_pass(
    data,
    q: np.ndarray,
    measured: np.ndarray,
    uncertainty: np.ndarray,
    kernel,
    method: str,
    parameter_map: dict[str, str | None],
    initial_values: dict[str, float] | None = None,
    fit_pd: bool = True,
    fixed_pd_value: float = 0.2,
    **fitter_options,
):
    """
    Run a single optimization or sampling pass on the dataset.

    If fit_pd is False, polydispersity parameters are kept fixed to fixed_pd_value.
    If fit_pd is True, polydispersity parameters are refined along with all other parameters.
    """
    model = Model(kernel)
    configure_fixed_parameters(model, parameter_map)

    # Configure lognormal distributions for the polydisperse radii
    for width_key, type_key in PD_CONFIG:
        actual_width = parameter_map.get(width_key)
        actual_type = parameter_map.get(type_key)
        if actual_width is not None:
            if not fit_pd:
                init_pd = float(fixed_pd_value)
            elif (
                initial_values is not None
                and width_key in initial_values
                and initial_values[width_key] is not None
                and np.isfinite(initial_values[width_key])
            ):
                init_pd = float(initial_values[width_key])
            elif (
                initial_values is not None
                and width_key in ("B_radius_lg_pd", "B_radius_sm_pd")
                and "B_radius_pd" in initial_values
                and initial_values["B_radius_pd"] is not None
                and np.isfinite(initial_values["B_radius_pd"])
            ):
                init_pd = float(initial_values["B_radius_pd"])
            else:
                init_pd = float(INITIAL_VALUES.get(width_key, 0.2))

            configure_lognormal_dispersion(
                model=model,
                width_parameter_name=actual_width,
                type_parameter_name=actual_type,
                initial_width=init_pd,
            )

    fit_logical_names = [
        logical_name
        for logical_name in INITIAL_VALUES.keys()
        if parameter_map.get(logical_name) is not None
    ]

    active_fit_count = 0
    for logical_name in fit_logical_names:
        actual_name = parameter_map[logical_name]
        if actual_name is None:
            continue

        lower, upper = PARAMETER_BOUNDS[logical_name]
        is_pd = (logical_name in POLYDISPERSITY_PARAMETERS or logical_name.endswith("_pd"))

        if not fit_pd and is_pd:
            # Polydispersity parameter is kept fixed to fixed_pd_value
            set_parameter(model, actual_name, fixed_pd_value)
            if hasattr(model, "parameters"):
                params = model.parameters() if callable(model.parameters) else model.parameters
                if actual_name in params:
                    params[actual_name].fixed = True
        else:
            if (
                initial_values is not None
                and logical_name in initial_values
                and initial_values[logical_name] is not None
                and np.isfinite(initial_values[logical_name])
            ):
                initial_value = float(initial_values[logical_name])
            elif (
                initial_values is not None
                and logical_name in ("B_radius_lg_pd", "B_radius_sm_pd")
                and "B_radius_pd" in initial_values
                and initial_values["B_radius_pd"] is not None
                and np.isfinite(initial_values["B_radius_pd"])
            ):
                initial_value = float(initial_values["B_radius_pd"])
            else:
                initial_value = float(INITIAL_VALUES[logical_name])

            initial_value = float(np.clip(initial_value, lower, upper))
            set_parameter(model, actual_name, initial_value)
            set_parameter_range(model, actual_name, lower, upper)
            active_fit_count += 1

    experiment = Experiment(
        data=data,
        model=model,
    )
    problem = FitProblem(experiment)
    initial_chisq = float(problem.chisq())

    fitter_method = method.lower()
    if fitter_method == "dream":
        fitter_kwargs = {
            "samples": DREAM_SAMPLES,
            "burn": DREAM_BURN,
            "pop": DREAM_POP,
        }
        fitter_kwargs.update(fitter_options)
    else:
        fitter_kwargs = dict(fitter_options)

    fit_result = fit(
        problem,
        method=fitter_method,
        **fitter_kwargs,
    )

    final_chisq = float(problem.chisq())

    fitted_intensity = np.asarray(
        experiment.theory(),
        dtype=float,
    )

    if fitted_intensity.shape != measured.shape:
        raise RuntimeError(
            "Model output shape does not match data shape: "
            f"{fitted_intensity.shape} versus {measured.shape}"
        )

    residual = (measured - fitted_intensity) / uncertainty
    degrees_of_freedom = max(len(q) - active_fit_count, 1)
    chi_squared = float(np.sum(residual**2))
    reduced_chi_squared = chi_squared / degrees_of_freedom

    fitted_vals = {
        logical_name: fitted_value(model, parameter_map, logical_name)
        for logical_name in INITIAL_VALUES
    }

    return (
        model,
        experiment,
        problem,
        fit_result,
        fitted_vals,
        initial_chisq,
        final_chisq,
        reduced_chi_squared,
        fitted_intensity,
        residual,
    )


def fit_one_file(
    filename: Path,
    kernel,
    method: str = FIT_METHOD,
    initial_values: dict[str, float] | None = None,
    two_pass_amoeba: bool = True,
    library: BasisLibrary | None = None,
    use_starting_guess: bool = USE_STARTING_GUESS,
    **fitter_options,
) -> dict:
    """
    Fit one dataset and return the result dictionary.

    For the Amoeba fit (method='amoeba'), runs each fit twice:
    - Pass 1: Polydispersity parameters are kept fixed to 0.2.
    - Pass 2: Takes Pass 1 results as starting parameters and refines all parameters
              including the polydispersity parameters.
    For DREAM MCMC, refines all parameters starting from the provided initial_values.
    """
    data, q, measured, uncertainty = load_sasdata(filename)

    # Determine starting parameters
    current_initial_values = dict(INITIAL_VALUES)
    if initial_values is not None:
        current_initial_values.update(initial_values)
    elif use_starting_guess:
        print(f"  [Starting Guess] Estimating initial parameters via ANN library + BVLS...")
        try:
            fixed_params = {
                "A_sld": INITIAL_VALUES.get("A_sld", 0.7),
                "A_sld_solvent": A_SOLVENT_SLD,
                "B_sld_lg": INITIAL_VALUES.get("B_sld_lg", 0.0),
                "B_sld_sm": INITIAL_VALUES.get("B_sld_sm", 3.8),
                "B_sld_solvent": B_SOLVENT_SLD,
                "B_volfraction_lg": INITIAL_VALUES.get("B_volfraction_lg", 0.7),
                "B_volfraction_sm": INITIAL_VALUES.get("B_volfraction_sm", 0.05),
                "B_surface_fraction": INITIAL_VALUES.get("B_surface_fraction", 1.0),
                "B_penetration": INITIAL_VALUES.get("B_penetration", -0.6),
                "C_power": C_POWER,
            }
            seed_vals, seed_chisq, is_seed = get_starting_guess(
                q=q,
                intensity=measured,
                uncertainty=uncertainty,
                kernel=kernel,
                library=library,
                library_path=STARTING_GUESS_LIBRARY_PATH,
                fixed_params=fixed_params,
                fallback_values=INITIAL_VALUES,
                top_k=50,
            )
            current_initial_values.update(seed_vals)
            status_str = "Selected from library" if is_seed else "Fallback to defaults"
            print(f"  [Starting Guess] {status_str} (Estimated reduced chi2 = {seed_chisq:.4g})")
        except Exception as e:
            print(f"  [Starting Guess] Notice: Could not compute starting guess ({e}). Using default INITIAL_VALUES.")

    # Inspect parameter mapping and classifications
    model_probe = Model(kernel)
    parameter_map = make_parameter_map(model_probe)
    parameter_names = get_parameter_names(model_probe)
    sample_type = get_sample_type(filename)

    fitter_method = method.lower()

    if fitter_method == "amoeba" and two_pass_amoeba:
        print(f"  [Pass 1/2: Amoeba] Polydispersity parameters fixed to 0.2...")
        (
            m1,
            exp1,
            prob1,
            res1,
            p1_vals,
            init_chisq,
            final_chisq1,
            red_chi1,
            fit_int1,
            res_int1,
        ) = _fit_single_pass(
            data=data,
            q=q,
            measured=measured,
            uncertainty=uncertainty,
            kernel=kernel,
            method="amoeba",
            parameter_map=parameter_map,
            initial_values=current_initial_values,
            fit_pd=False,
            fixed_pd_value=0.2,
            **fitter_options,
        )
        print(f"  [Pass 1/2: Amoeba] Completed. Reduced chi2 = {red_chi1:.6g}")

        print(f"  [Pass 2/2: Amoeba] Refining all parameters including polydispersity...")
        (
            m2,
            exp2,
            prob2,
            res2,
            p2_vals,
            init_chisq2,
            final_chisq2,
            red_chi2,
            fit_int2,
            res_int2,
        ) = _fit_single_pass(
            data=data,
            q=q,
            measured=measured,
            uncertainty=uncertainty,
            kernel=kernel,
            method="amoeba",
            parameter_map=parameter_map,
            initial_values=p1_vals,
            fit_pd=True,
            **fitter_options,
        )
        print(f"  [Pass 2/2: Amoeba] Completed. Reduced chi2 = {red_chi2:.6g}")

        final_model = m2
        final_experiment = exp2
        final_fit_result = res2
        final_fitted_vals = p2_vals
        initial_chi_sq = init_chisq
        final_chi_squared = final_chisq2
        reduced_chi_squared = red_chi2
        fitted_intensity = fit_int2
        residual = res_int2
        extra_info = {
            "pass1_chi_squared": final_chisq1,
            "pass1_reduced_chi_squared": red_chi1,
        }

    else:
        (
            final_model,
            final_experiment,
            final_prob,
            final_fit_result,
            final_fitted_vals,
            initial_chi_sq,
            final_chi_squared,
            reduced_chi_squared,
            fitted_intensity,
            residual,
        ) = _fit_single_pass(
            data=data,
            q=q,
            measured=measured,
            uncertainty=uncertainty,
            kernel=kernel,
            method=method,
            parameter_map=parameter_map,
            initial_values=current_initial_values,
            fit_pd=True,
            **fitter_options,
        )
        extra_info = {}

    p68_intervals = {}
    if fitter_method == "dream" and hasattr(final_fit_result, "state") and final_fit_result.state is not None:
        try:
            from bumps.dream.stats import var_stats
            draw = final_fit_result.state.draw()
            v_stats = var_stats(draw)
            for s in v_stats:
                p68_intervals[s.label] = {
                    "p68_low": float(s.p68[0]),
                    "p68_high": float(s.p68[1]),
                    "median": float(s.median),
                    "mean": float(s.mean),
                    "std": float(s.std),
                }
        except Exception:
            pass

    result = {
        "filename": str(filename),
        "sample": filename.stem,
        "status": "SUCCESS",
        "sample_type": sample_type,
        "n_points": len(q),
        "q_min": float(np.min(q)),
        "q_max": float(np.max(q)),
        "initial_chi_squared": initial_chi_sq,
        "final_chi_squared": final_chi_squared,
        "chi_squared": final_chi_squared,
        "reduced_chi_squared": reduced_chi_squared,
        # Fixed parameters
        "A_scale": A_SCALE,
        "A_solvent_sld": A_SOLVENT_SLD,
        "B_scale": B_SCALE,
        "B_solvent_sld": B_SOLVENT_SLD,
        "C_power": C_POWER,
        # Fitted parameters
        **final_fitted_vals,
        **extra_info,
        "fit_message": str(getattr(final_fit_result, "message", "")),
        "p68_intervals": p68_intervals,
        "q": q,
        "measured": measured,
        "uncertainty": uncertainty,
        "fitted": fitted_intensity,
        "residual": residual,
        "model_parameters": parameter_names,
    }

    return result


# ============================================================================
# Reporting
# ============================================================================

def write_fit_curve(result: dict, output_dir: Path | None = None) -> Path:
    """Write measured data, fit, and normalized residuals."""
    if output_dir is None:
        output_dir = OUTPUT_DIR

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{result['sample']}_fit_curve.dat"

    with output_path.open("w", encoding="utf-8") as output:
        output.write("# SasView/sasmodels/BUMPS fit result\n")
        output.write(f"# Dataset: {result['sample']}\n")
        output.write(f"# Sample type: {result['sample_type']}\n")
        output.write(
            "# Columns: q measured_intensity uncertainty "
            "fitted_intensity normalized_residual\n"
        )

        for values in zip(
            result["q"],
            result["measured"],
            result["uncertainty"],
            result["fitted"],
            result["residual"],
        ):
            output.write(
                "{:.8g}\t{:.8g}\t{:.8g}\t{:.8g}\t{:.8g}\n".format(
                    *values
                )
            )

    return output_path


def write_plot(result: dict, output_dir: Path | None = None) -> Path:
    """Write a measured-versus-fitted curve and residual plot."""
    if output_dir is None:
        output_dir = OUTPUT_DIR

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{result['sample']}_fit.png"

    q = result["q"]
    measured = result["measured"]
    uncertainty = result["uncertainty"]
    fitted = result["fitted"]
    residual = result["residual"]

    positive = (
        (q > 0)
        & (measured > 0)
        & (fitted > 0)
        & (uncertainty > 0)
    )

    figure, axes = plt.subplots(
        2,
        1,
        figsize=(8, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )

    axes[0].errorbar(
        q[positive],
        measured[positive],
        yerr=uncertainty[positive],
        fmt="o",
        markersize=3,
        alpha=0.7,
        label="Measured",
    )

    axes[0].plot(
        q[positive],
        fitted[positive],
        color="tab:red",
        linewidth=2,
        label="Sasmodels fit",
    )

    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Intensity")
    axes[0].set_title(
        f"{result['sample']} ({result['sample_type']})\n"
        f"Reduced chi-squared = {result['reduced_chi_squared']:.5g}"
    )
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend()

    axes[1].axhline(0.0, color="black", linewidth=1)
    axes[1].plot(q, residual, "o", markersize=3)
    axes[1].set_xscale("log")
    axes[1].set_xlabel(r"q ($\mathrm{\AA}^{-1}$)")
    axes[1].set_ylabel("Residual")
    axes[1].grid(True, which="both", alpha=0.3)

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)

    return output_path


def write_summary(results: list[dict], output_dir: Path | None = None) -> Path:
    """Write one CSV summary for all datasets."""
    if output_dir is None:
        output_dir = OUTPUT_DIR

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "sasmodels_fit_summary.csv"

    columns = [
        "sample",
        "filename",
        "status",
        "sample_type",
        "n_points",
        "q_min",
        "q_max",
        "initial_chi_squared",
        "pass1_reduced_chi_squared",
        "final_chi_squared",
        "chi_squared",
        "reduced_chi_squared",
        # Fixed parameters
        "A_scale",
        "A_solvent_sld",
        "B_scale",
        "B_solvent_sld",
        "C_power",
        # Fitted parameters
        "A_radius_polar",
        "A_radius_polar_pd",
        "A_radius_equatorial",
        "A_radius_equatorial_pd",
        "A_sld",
        "B_sld_lg",
        "B_sld_sm",
        "B_volfraction_lg",
        "B_volfraction_sm",
        "B_surface_fraction",
        "B_radius_lg",
        "B_radius_lg_pd",
        "B_radius_sm",
        "B_radius_sm_pd",
        "B_penetration",
        "C_scale",
        "background",
        "error",
    ]

    fitted_params = list(INITIAL_VALUES.keys())

    has_ci = any("p68_intervals" in r and r["p68_intervals"] for r in results)
    if has_ci:
        for param in fitted_params:
            columns.extend([
                f"{param}_p68_low",
                f"{param}_p68_high",
                f"{param}_std",
            ])

    try:
        output_file = output_path.open(
            "w",
            newline="",
            encoding="utf-8",
        )
    except PermissionError:
        output_path = output_dir / "sasmodels_fit_summary_fallback.csv"
        print(
            f"\nWARNING: {output_dir / 'sasmodels_fit_summary.csv'} is locked by another program."
            f"\nSaving summary to {output_path} instead."
        )
        output_file = output_path.open(
            "w",
            newline="",
            encoding="utf-8",
        )

    with output_file as output:
        writer = csv.DictWriter(
            output,
            fieldnames=columns,
            extrasaction="ignore",
        )

        writer.writeheader()

        for result in results:
            row = dict(result)
            if "p68_intervals" in result and result["p68_intervals"]:
                ci_dict = result["p68_intervals"]
                for param in fitted_params:
                    stat = None
                    norm_param = normalize_name(param)
                    # Exact normalized match first
                    for k, v in ci_dict.items():
                        if norm_param == normalize_name(k):
                            stat = v
                            break
                    # Partial match only if exact match not found
                    if stat is None:
                        for k, v in ci_dict.items():
                            norm_k = normalize_name(k)
                            if norm_param in norm_k or norm_k in norm_param:
                                stat = v
                                break
                    if stat is not None:
                        row[f"{param}_p68_low"] = stat["p68_low"]
                        row[f"{param}_p68_high"] = stat["p68_high"]
                        row[f"{param}_std"] = stat["std"]
            writer.writerow(row)

    return output_path


# ============================================================================
# Main program
# ============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(description="Batch fit 1D SAS data with SasView/sasmodels and BUMPS")
    default_data = DATA_DIR if DATA_DIR.exists() else Path("./tests/fixtures/data")
    parser.add_argument("--data-dir", type=Path, default=default_data, help="Path to directory containing input SAS data files")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Path to directory for Stage 1 reports")
    parser.add_argument("--dream-output-dir", type=Path, default=DREAM_OUTPUT_DIR, help="Path to directory for DREAM reports")
    parser.add_argument("--model", type=str, default=MODEL_NAME, help="Model name or composite expression")
    parser.add_argument("--fit-method", type=str, default=FIT_METHOD, choices=["amoeba", "lm"], help="Stage 1 optimizer")
    parser.add_argument("--steps", type=int, default=None, help="Maximum optimizer steps/iterations")
    parser.add_argument("--skip-dream", action="store_true", help="Skip Stage 2 DREAM MCMC sampling")
    args = parser.parse_args()

    data_dir = args.data_dir
    output_dir = args.output_dir
    dream_output_dir = args.dream_output_dir
    model_name = args.model
    fit_method = args.fit_method
    skip_dream = args.skip_dream
    opt_kwargs = {}
    if args.steps is not None:
        opt_kwargs["steps"] = args.steps

    if not data_dir.exists():
        print(f"ERROR: Data directory does not exist: {data_dir}")
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    if not skip_dream:
        dream_output_dir.mkdir(parents=True, exist_ok=True)

    data_files = sorted(
        path
        for path in data_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not data_files:
        print(f"ERROR: No supported data files found in {data_dir}")
        return 1

    print(f"Found {len(data_files)} data files.")
    print(f"Loading model: {model_name}")

    try:
        kernel = load_model(model_name)
    except Exception as error:
        if model_name == "Ellipsoid_Rasberry":
            print("Notice: 'Ellipsoid_Rasberry' plugin not found; loading standard composite 'ellipsoid+raspberry+power_law'...")
            kernel = load_model("ellipsoid+raspberry+power_law")
        else:
            print(f"ERROR: Could not load sasmodels kernel: {model_name}")
            print(f"Details: {error}")
            return 1

    # Print model parameters before processing data.
    try:
        inspection_model = Model(kernel)
        print("\nModel parameters:")
        for name in get_parameter_names(inspection_model):
            print(f"  {name}")
    except Exception as error:
        print(f"WARNING: Could not inspect model parameters: {error}")

    # ========================================================================
    # Starting Guess Response Library
    # ========================================================================
    library = None
    if USE_STARTING_GUESS:
        if not STARTING_GUESS_LIBRARY_PATH.exists():
            print("\nGenerating starting guess basis library...")
            sampling_grid = {
                "A_radius_polar": np.logspace(np.log10(300), np.log10(2500), 5),
                "A_radius_equatorial": np.logspace(np.log10(200), np.log10(1500), 5),
                "B_radius_lg": np.logspace(np.log10(300), np.log10(1500), 4),
                "B_radius_sm": np.logspace(np.log10(100), np.log10(600), 4),
            }
            fixed_lib = {
                "A_sld": INITIAL_VALUES.get("A_sld", 0.7),
                "A_sld_solvent": A_SOLVENT_SLD,
                "B_sld_lg": INITIAL_VALUES.get("B_sld_lg", 0.0),
                "B_sld_sm": INITIAL_VALUES.get("B_sld_sm", 3.8),
                "B_sld_solvent": B_SOLVENT_SLD,
                "B_volfraction_lg": INITIAL_VALUES.get("B_volfraction_lg", 0.7),
                "B_volfraction_sm": INITIAL_VALUES.get("B_volfraction_sm", 0.05),
                "B_surface_fraction": INITIAL_VALUES.get("B_surface_fraction", 1.0),
                "B_penetration": INITIAL_VALUES.get("B_penetration", -0.6),
                "C_power": C_POWER,
            }
            library = generate_library(
                kernel_name=MODEL_NAME,
                output_path=STARTING_GUESS_LIBRARY_PATH,
                nonlinear_sampling_grid=sampling_grid,
                fixed_params=fixed_lib,
                q_points=50,
            )
        else:
            print(f"\nLoading starting guess basis library from {STARTING_GUESS_LIBRARY_PATH}...")
            library = BasisLibrary(STARTING_GUESS_LIBRARY_PATH)

    # ========================================================================
    # STAGE 1: Minimization Fitting
    # ========================================================================
    print()
    print("=" * 70)
    print(f"STAGE 1: {fit_method.upper()} BATCH FITTING ({output_dir})")
    if fit_method.lower() == "amoeba":
        print("Strategy: 2-stage fit (Pass 1: pd fixed to 0.2 -> Pass 2: refine all)")
    print("=" * 70)

    stage1_opt_results = {}
    stage1_results = []
    successful_stage1 = 0

    for index, filename in enumerate(data_files, start=1):
        print()
        print(f"[{index}/{len(data_files)}] [{fit_method.upper()}] {filename.name}")

        try:
            result = fit_one_file(filename, kernel, method=fit_method, library=library, **opt_kwargs)

            curve_path = write_fit_curve(result, output_dir=output_dir)
            plot_path = write_plot(result, output_dir=output_dir)

            stage1_results.append(result)
            stage1_opt_results[filename.name] = result
            successful_stage1 += 1

            print(f"  Sample type:             {result['sample_type']}")
            print(f"  Points:                  {result['n_points']}")
            if "pass1_reduced_chi_squared" in result:
                print(f"  Pass 1 reduced chi2:     {result['pass1_reduced_chi_squared']:.6g}")
            print(f"  Final reduced chi2:      {result['reduced_chi_squared']:.6g}")
            for p_name in INITIAL_VALUES:
                val = result.get(p_name, np.nan)
                print(f"  {p_name:24s}: {val:.6g}")
            print(f"  Curve:                   {curve_path}")
            print(f"  Plot:                    {plot_path}")

        except Exception as error:
            print(f"  FAILED: {error}")
            stage1_results.append({
                "sample": filename.stem,
                "filename": str(filename),
                "status": "FAILED",
                "error": str(error),
            })

    summary_path_stage1 = write_summary(stage1_results, output_dir=output_dir)

    print()
    print("=" * 70)
    print(f"STAGE 1 ({fit_method.upper()}) COMPLETE")
    print("=" * 70)
    print(f"Total files:       {len(data_files)}")
    print(f"Successful fits:   {successful_stage1}")
    print(f"Failed fits:       {len(data_files) - successful_stage1}")
    print(f"Output directory:  {output_dir}")
    print(f"Summary CSV:       {summary_path_stage1}")
    print("=" * 70)

    # ========================================================================
    # STAGE 2: DREAM MCMC Sampling (reports/Sasview_Dream)
    # Uses Stage 1 fit results as starting parameters
    # ========================================================================
    if skip_dream:
        print()
        print("=" * 70)
        print("STAGE 2: DREAM BATCH MCMC SAMPLING SKIPPED (--skip-dream)")
        print("=" * 70)
        return 0

    print()
    print("=" * 70)
    print("STAGE 2: DREAM BATCH MCMC SAMPLING (reports/Sasview_Dream)")
    print("Using Stage 1 Amoeba results as starting parameters")
    print("=" * 70)

    stage2_results = []
    successful_stage2 = 0

    for index, filename in enumerate(data_files, start=1):
        print()
        print(f"[{index}/{len(data_files)}] [DREAM] {filename.name}")

        if filename.name not in stage1_opt_results:
            print(f"  SKIPPED: Stage 1 fit failed or unavailable.")
            stage2_results.append({
                "sample": filename.stem,
                "filename": str(filename),
                "status": "FAILED",
                "error": "Stage 1 fit unavailable",
            })
            continue

        try:
            initial_params = stage1_opt_results[filename.name]
            result = fit_one_file(
                filename,
                kernel,
                method="dream",
                initial_values=initial_params,
            )

            curve_path = write_fit_curve(result, output_dir=DREAM_OUTPUT_DIR)
            plot_path = write_plot(result, output_dir=DREAM_OUTPUT_DIR)

            stage2_results.append(result)
            successful_stage2 += 1

            print(f"  Sample type:             {result['sample_type']}")
            print(f"  Points:                  {result['n_points']}")
            print(f"  Reduced chi2:            {result['reduced_chi_squared']:.6g}")
            for p_name in INITIAL_VALUES:
                val = result.get(p_name, np.nan)
                print(f"  {p_name:24s}: {val:.6g}")
            print(f"  Curve:                   {curve_path}")
            print(f"  Plot:                    {plot_path}")

        except Exception as error:
            print(f"  FAILED: {error}")
            stage2_results.append({
                "sample": filename.stem,
                "filename": str(filename),
                "status": "FAILED",
                "error": str(error),
            })

    summary_path_stage2 = write_summary(stage2_results, output_dir=DREAM_OUTPUT_DIR)

    print()
    print("=" * 70)
    print("STAGE 2 (DREAM) COMPLETE")
    print("=" * 70)
    print(f"Total files:       {len(data_files)}")
    print(f"Successful fits:   {successful_stage2}")
    print(f"Failed fits:       {len(data_files) - successful_stage2}")
    print(f"Output directory:  {DREAM_OUTPUT_DIR}")
    print(f"Summary CSV:       {summary_path_stage2}")
    print("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())
