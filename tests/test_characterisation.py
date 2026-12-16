"""
Characterisation Tests: Capture existing baseline behavior of core algorithms.

These tests serve as an empirical regression harness during refactoring.
They record current numerical outputs across supported execution paths.
"""

from pathlib import Path
import tempfile
import unittest
import numpy as np
from sasmodels.core import load_model

from sas_starting_guess import (
    extract_fingerprint,
    inspect_model_parameters,
    solve_bvls,
    construct_basis_matrix,
    generate_library,
    BasisLibrary,
    get_starting_guess,
)
from tests.fixtures.generate_fixtures import (
    generate_synthetic_sphere_data,
    SPHERE_TRUE_PARAMS,
)


class TestCharacterisationBaseline(unittest.TestCase):
    """Characterisation tests recording baseline outputs across execution paths."""

    @classmethod
    def setUpClass(cls):
        cls.q_sphere, cls.I_sphere, cls.dI_sphere = generate_synthetic_sphere_data(seed=123)
        cls.sphere_kernel = load_model("sphere")

    def test_fingerprint_characterisation_sphere(self):
        """Record numerical output of extract_fingerprint on canonical synthetic sphere data."""
        fp = extract_fingerprint(self.q_sphere, self.I_sphere, n_shape_bins=10)

        # Baseline checks
        self.assertEqual(len(fp), 13)
        self.assertTrue(np.all(np.isfinite(fp)))

        log_rg = fp[0]
        porod_slope = fp[1]
        m1 = fp[2]
        shape_profile = fp[3:]

        # For a 100 A sphere, log10(Rg) ~ log10(77.5) ~ 1.889
        self.assertGreater(log_rg, 1.0)
        self.assertLess(log_rg, 3.0)

        # Porod slope should be negative
        self.assertLess(porod_slope, 0.0)

        # Shape profile should peak at 0.0 and decrease
        self.assertAlmostEqual(np.max(shape_profile), 0.0, places=5)
        self.assertLess(shape_profile[-1], -2.0)

    def test_solve_bvls_characterisation(self):
        """Record numerical baseline of solve_bvls on a known 3-component matrix."""
        rng = np.random.default_rng(999)
        q = np.linspace(0.01, 0.3, 40)
        col1 = np.exp(-q * 5.0)
        col2 = 1.0 / (1.0 + (q * 50.0)**2)
        col_bkg = np.ones_like(q)
        B = np.column_stack([col1, col2, col_bkg])

        true_weights = np.array([2.5, 0.8, 0.05])
        I_clean = B @ true_weights
        sigma = 0.02 * I_clean
        I_meas = I_clean + rng.normal(0, sigma)

        c_opt, fitted_I, red_chisq = solve_bvls(B, I_meas, sigma)

        self.assertEqual(len(c_opt), 3)
        self.assertTrue(np.all(c_opt >= 0.0))
        np.testing.assert_allclose(c_opt, true_weights, rtol=0.15, atol=0.02)
        self.assertLess(red_chisq, 2.5)

    def test_inspect_model_parameters_sphere(self):
        """Characterise inspect_model_parameters on single-component sphere model."""
        linear, nonlinear = inspect_model_parameters(self.sphere_kernel)

        self.assertIn("scale", linear)
        self.assertIn("background", linear)
        self.assertIn("radius", nonlinear)
        self.assertIn("sld", nonlinear)

    def test_construct_basis_matrix_sphere(self):
        """Characterise construct_basis_matrix for sphere model."""
        q = np.logspace(-2, -0.5, 25)
        nl_values = {"radius": 100.0, "sld": 1.0}
        fixed = {"sld_solvent": 6.3}

        B, col_names = construct_basis_matrix(q, self.sphere_kernel, nl_values, fixed)

        # Sphere has 1 model column + 1 background column = 2 columns
        self.assertEqual(B.shape, (len(q), 2))
        self.assertEqual(col_names, ["scale", "background"])
        self.assertTrue(np.all(np.isfinite(B)))
        # Background column is strictly ones
        np.testing.assert_allclose(B[:, 1], np.ones(len(q)))

    def test_sphere_library_generation_and_seeding(self):
        """Test full pipeline on sphere model: library generation -> KDTree query -> BVLS."""
        with tempfile.TemporaryDirectory(prefix="test_sphere_lib_") as tmp_dir:
            lib_path = Path(tmp_dir) / "sphere_test_lib.h5"

            sampling_grid = {
                "radius": np.linspace(50.0, 150.0, 5),  # [50, 75, 100, 125, 150]
            }
            fixed = {
                "sld": 1.0,
                "sld_solvent": 6.3,
            }

            lib = generate_library(
                kernel_name="sphere",
                output_path=lib_path,
                nonlinear_sampling_grid=sampling_grid,
                fixed_params=fixed,
                q_min=0.005,
                q_max=0.35,
                q_points=40,
            )

            self.assertTrue(lib_path.exists())
            self.assertEqual(len(lib.param_values), 5)

            # Query with synthetic sphere data (radius=100.0 A)
            best_params, red_chisq, success = get_starting_guess(
                q=self.q_sphere,
                intensity=self.I_sphere,
                uncertainty=self.dI_sphere,
                kernel=self.sphere_kernel,
                library=lib,
                fixed_params=fixed,
                top_k=3,
            )

            self.assertTrue(success)
            self.assertLess(red_chisq, 2.0)
            self.assertAlmostEqual(best_params["radius"], 100.0, delta=1.0)
            self.assertAlmostEqual(best_params["scale"], SPHERE_TRUE_PARAMS["scale"], delta=0.005)


if __name__ == "__main__":
    unittest.main()
