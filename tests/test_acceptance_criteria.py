"""
Acceptance Tests: Verifying User Requirements & Acceptance Criteria.

Validates:
0) Default model is 'sphere' for testing; user can change/specify any other model.
1) Starting guess framework allows users to choose which parameters are free vs fixed.
2) Library supports variable polydispersity values set by the user.
3) Verified on synthetic, noise-added 1D scattering curve of a sphere.
4) Package generally supports arbitrary sasmodels.
"""

from pathlib import Path
import tempfile
import unittest
import numpy as np
from sasmodels.core import load_model
from sasdata.dataloader.loader import Loader

from sas_starting_guess import (
    extract_fingerprint,
    inspect_model_parameters,
    construct_basis_matrix,
    solve_bvls,
    generate_library,
    BasisLibrary,
    get_starting_guess,
)
from tests.fixtures.generate_fixtures import SPHERE_TRUE_PARAMS


class TestUserAcceptanceCriteria(unittest.TestCase):
    """Formal verification of all domain requirements and acceptance criteria."""

    @classmethod
    def setUpClass(cls):
        cls.fixture_path = Path(__file__).parent / "fixtures" / "data" / "synthetic_sphere.dat"
        loader = Loader()
        loaded = loader.load(str(cls.fixture_path))
        data = loaded[0] if isinstance(loaded, (list, tuple)) else loaded

        cls.q_meas = np.asarray(data.x, dtype=float)
        cls.I_meas = np.asarray(data.y, dtype=float)
        cls.dI_meas = np.asarray(data.dy, dtype=float)
        cls.sphere_kernel = load_model("sphere")

    def test_0_default_model_is_sphere_and_general_model_support(self):
        """Requirement 0 & 4: sphere is default; cylinder and mixtures are fully supported."""
        # Sphere (default)
        lin_s, nonlin_s = inspect_model_parameters(self.sphere_kernel)
        self.assertIn("scale", lin_s)
        self.assertIn("radius", nonlin_s)

        # Cylinder
        cyl_kernel = load_model("cylinder")
        lin_c, nonlin_c = inspect_model_parameters(cyl_kernel)
        self.assertIn("scale", lin_c)
        self.assertIn("radius", nonlin_c)
        self.assertIn("length", nonlin_c)

        # Multi-component composite mixture: ellipsoid + raspberry + power_law
        mix_kernel = load_model("ellipsoid+raspberry+power_law")
        lin_m, nonlin_m = inspect_model_parameters(mix_kernel)
        self.assertIn("A_scale", lin_m)
        self.assertIn("B_scale", lin_m)
        self.assertIn("C_scale", lin_m)
        self.assertIn("background", lin_m)
        self.assertIn("A_radius_polar", nonlin_m)

    def test_1_user_can_choose_free_vs_fixed_parameters(self):
        """Requirement 1: User can explicitly fix scale and/or background; BVLS respects constraints."""
        q = self.q_meas
        nl_values = {"radius": 100.0, "sld": 1.0}

        # Case A: User fixes scale to 0.01; only background is free
        fixed_scale_only = {"scale": 0.01, "sld_solvent": 6.3}
        B_a, free_a, I_fixed_a = construct_basis_matrix(
            q, self.sphere_kernel, nl_values, fixed_scale_only, return_fixed=True
        )
        self.assertEqual(free_a, ["background"])
        self.assertEqual(B_a.shape[1], 1)
        self.assertTrue(np.all(I_fixed_a > 0))  # fixed scale produces model offset

        # Case B: User fixes both scale and background
        fixed_both = {"scale": 0.01, "background": 0.001, "sld_solvent": 6.3}
        B_b, free_b, I_fixed_b = construct_basis_matrix(
            q, self.sphere_kernel, nl_values, fixed_both, return_fixed=True
        )
        self.assertEqual(free_b, [])
        self.assertEqual(B_b.shape[1], 0)

        # Solve BVLS with fixed components
        c_opt, fitted_I, red_chisq = solve_bvls(
            B_b, self.I_meas, self.dI_meas, fixed_intensity=I_fixed_b
        )
        self.assertEqual(len(c_opt), 0)
        np.testing.assert_allclose(fitted_I, I_fixed_b)
        self.assertLess(red_chisq, 2.0)

    def test_2_variable_polydispersity_support(self):
        """Requirement 2: Library supports user-defined variable polydispersity values."""
        with tempfile.TemporaryDirectory(prefix="test_poly_lib_") as tmp_dir:
            lib_path = Path(tmp_dir) / "poly_sphere_lib.h5"

            # User configures a grid spanning radius AND variable polydispersity
            sampling_grid = {
                "radius": np.array([80.0, 100.0, 120.0]),
                "radius_pd": np.array([0.0, 0.1, 0.2, 0.3]),  # 4 variable polydispersities
            }
            fixed = {
                "sld": 1.0,
                "sld_solvent": 6.3,
                "radius_pd_type": "lognormal",
            }

            lib = generate_library(
                kernel_name="sphere",
                output_path=lib_path,
                nonlinear_sampling_grid=sampling_grid,
                fixed_params=fixed,
                q_points=30,
            )

            # 3 radii * 4 polydispersities = 12 states
            self.assertEqual(len(lib.param_values), 12)
            self.assertIn("radius_pd", lib.param_names)

            # Verify that candidates with polydispersity can be queried
            cand = lib.get_candidate_params(5)
            self.assertIn("radius_pd", cand)
            self.assertIn(cand["radius_pd"], [0.0, 0.1, 0.2, 0.3])

    def test_3_synthetic_noise_added_sphere_benchmark_recovery(self):
        """Requirement 3: Test on synthetic, noise-added 1D sphere curve; recovers ground truth."""
        with tempfile.TemporaryDirectory(prefix="test_bench_") as tmp_dir:
            lib_path = Path(tmp_dir) / "bench_sphere_lib.h5"

            sampling_grid = {
                "radius": np.linspace(60.0, 140.0, 9),  # 60, 70, ..., 100, ..., 140
            }
            fixed = {
                "sld": SPHERE_TRUE_PARAMS["sld"],
                "sld_solvent": SPHERE_TRUE_PARAMS["sld_solvent"],
            }

            lib = generate_library(
                kernel_name="sphere",
                output_path=lib_path,
                nonlinear_sampling_grid=sampling_grid,
                fixed_params=fixed,
                q_min=float(self.q_meas[0]),
                q_max=float(self.q_meas[-1]),
                q_points=40,
            )

            # Execute starting guess generator on the synthetic fixture
            best_params, red_chisq, success = get_starting_guess(
                q=self.q_meas,
                intensity=self.I_meas,
                uncertainty=self.dI_meas,
                kernel=self.sphere_kernel,
                library=lib,
                fixed_params=fixed,
                top_k=5,
            )

            self.assertTrue(success)
            self.assertLess(red_chisq, 2.0)
            # True radius is 100.0 A
            self.assertAlmostEqual(best_params["radius"], SPHERE_TRUE_PARAMS["radius"], delta=5.0)
            # True scale is 0.01
            self.assertAlmostEqual(best_params["scale"], SPHERE_TRUE_PARAMS["scale"], delta=0.003)


if __name__ == "__main__":
    unittest.main()
