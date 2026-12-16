"""
Generate synthetic benchmark fixtures for testing and validation.

Generates a noise-added 1D scattering curve of a monodisperse sphere
with known analytical parameters.
"""

from pathlib import Path
import numpy as np
from sasmodels.core import load_model
from sasmodels.data import empty_data1D
from sasmodels.direct_model import DirectModel

FIXTURE_DIR = Path(__file__).parent / "data"

# Known analytical truth parameters
SPHERE_TRUE_PARAMS = {
    "radius": 100.0,          # Angstrom
    "sld": 1.0,               # 1e-6 Angstrom^-2
    "sld_solvent": 6.3,       # 1e-6 Angstrom^-2 (D2O)
    "scale": 0.01,            # Volume fraction
    "background": 0.001,      # cm^-1
}

def generate_synthetic_sphere_data(
    output_path: Path | None = None,
    seed: int = 42,
    n_points: int = 100,
    q_min: float = 0.005,
    q_max: float = 0.35,
    relative_noise: float = 0.03,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate and optionally save synthetic noise-added sphere scattering data."""
    rng = np.random.default_rng(seed)
    q = np.logspace(np.log10(q_min), np.log10(q_max), n_points)

    kernel = load_model("sphere")
    model = DirectModel(empty_data1D(q), kernel)

    I_clean = model(**SPHERE_TRUE_PARAMS)
    dI = np.maximum(relative_noise * I_clean, 1e-5)
    noise = rng.normal(0, dI)
    I_noisy = np.maximum(I_clean + noise, 1e-6)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        header = (
            "# Synthetic SANS data: sphere model\n"
            "# Ground truth:\n"
            f"#   radius = {SPHERE_TRUE_PARAMS['radius']} A\n"
            f"#   sld = {SPHERE_TRUE_PARAMS['sld']} 1e-6 A^-2\n"
            f"#   sld_solvent = {SPHERE_TRUE_PARAMS['sld_solvent']} 1e-6 A^-2\n"
            f"#   scale = {SPHERE_TRUE_PARAMS['scale']}\n"
            f"#   background = {SPHERE_TRUE_PARAMS['background']}\n"
            "# Columns: Q (1/A)   I (1/cm)   dI (1/cm)\n"
        )
        data_block = np.column_stack([q, I_noisy, dI])
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(header)
            np.savetxt(f, data_block, fmt="%14.6e", delimiter="  ")

    return q, I_noisy, dI


if __name__ == "__main__":
    target = FIXTURE_DIR / "synthetic_sphere.dat"
    generate_synthetic_sphere_data(output_path=target)
    print(f"Generated synthetic sphere benchmark data at: {target}")
