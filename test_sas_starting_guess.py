"""
Unit tests for sas_starting_guess.py
"""

import os
import shutil
import tempfile
import unittest
from pathlib import Path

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


class TestSasStartingGuess(unittest.TestCase):

    def setUp(self):
        self.test_dir = Path(tempfile.mkdtemp(prefix="test_sas_sg_"))

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_fingerprint_extraction(self):
        q = np.logspace(-3, 0, 100)
        # Synthetic curve: Guinier plateau at low q + Porod q^-4 at high q
        I = 1000.0 / (1.0 + (q * 100.0) ** 4) + 0.05
        fp = extract_fingerprint(q, I, n_shape_bins=10)

        self.assertIsInstance(fp, np.ndarray)
        self.assertEqual(len(fp), 13)
        self.assertTrue(np.all(np.isfinite(fp)))

    def test_inspect_model_parameters(self):
        kernel = load_model("Ellipsoid_Rasberry")
        linear_params, nonlinear_params = inspect_model_parameters(kernel)

        # Check linear params
        self.assertIn("A_scale", linear_params)
        self.assertIn("B_scale", linear_params)
        self.assertIn("C_scale", linear_params)
        self.assertIn("background", linear_params)

        # Check nonlinear params
        self.assertIn("A_radius_polar", nonlinear_params)
        self.assertIn("A_radius_equatorial", nonlinear_params)
        self.assertIn("B_radius_lg", nonlinear_params)
        self.assertIn("B_radius_sm", nonlinear_params)

    def test_solve_bvls(self):
        np.random.seed(42)
        q = np.linspace(0.01, 0.3, 50)
        # Two known basis columns + background
        b1 = np.exp(-q * 10)
        b2 = q ** (-2)
        b_bkg = np.ones_like(q)
        B = np.column_stack([b1, b2, b_bkg])

        true_c = np.array([5.0, 0.02, 0.15])
        I_true = B @ true_c
        uncertainty = 0.01 * np.maximum(I_true, 0.01)
        I_meas = I_true + np.random.normal(0, uncertainty)

        c_opt, fitted_I, red_chisq = solve_bvls(B, I_meas, uncertainty)

        np.testing.assert_allclose(c_opt, true_c, rtol=0.1)
        self.assertLess(red_chisq, 3.0)

    def test_construct_basis_matrix(self):
        q = np.logspace(-2, -0.5, 30)
        kernel = load_model("Ellipsoid_Rasberry")
        nl_values = {
            "A_radius_polar": 800.0,
            "A_radius_equatorial": 400.0,
            "A_sld": 0.7,
            "B_sld_lg": 0.0,
            "B_sld_sm": 3.8,
            "B_volfraction_lg": 0.5,
            "B_volfraction_sm": 0.05,
            "B_surface_fraction": 1.0,
            "B_radius_lg": 600.0,
            "B_radius_sm": 250.0,
            "B_penetration": -0.5,
        }
        fixed = {
            "A_solvent_sld": 0.0,
            "B_solvent_sld": 0.0,
            "C_power": 4.0,
        }
        B, col_names = construct_basis_matrix(q, kernel, nl_values, fixed)

        self.assertEqual(B.shape[0], len(q))
        self.assertEqual(B.shape[1], len(col_names))
        self.assertIn("A_scale", col_names)
        self.assertIn("B_scale", col_names)
        self.assertIn("C_scale", col_names)
        self.assertIn("background", col_names)
        self.assertTrue(np.all(np.isfinite(B)))

    def test_library_generation_and_retrieval(self):
        kernel_name = "Ellipsoid_Rasberry"
        kernel = load_model(kernel_name)
        lib_path = self.test_dir / "test_lib.h5"

        # Coarse sampling grid for testing
        sampling_grid = {
            "A_radius_polar": np.array([500.0, 1000.0]),
            "A_radius_equatorial": np.array([300.0, 600.0]),
            "B_radius_lg": np.array([500.0, 700.0]),
            "B_radius_sm": np.array([200.0, 300.0]),
        }
        fixed = {
            "A_sld": 0.7,
            "A_solvent_sld": 0.0,
            "B_sld_lg": 0.0,
            "B_sld_sm": 3.8,
            "B_solvent_sld": 0.0,
            "B_volfraction_lg": 0.7,
            "B_volfraction_sm": 0.05,
            "B_surface_fraction": 1.0,
            "B_penetration": -0.6,
            "C_power": 4.0,
        }

        lib = generate_library(
            kernel_name=kernel_name,
            output_path=lib_path,
            nonlinear_sampling_grid=sampling_grid,
            fixed_params=fixed,
            q_min=0.005,
            q_max=0.3,
            q_points=30,
        )

        self.assertTrue(lib_path.exists())
        self.assertIsNotNone(lib.tree)
        self.assertEqual(len(lib.param_values), 16)  # 2x2x2x2 = 16 states

        # Test querying with a synthetic curve generated from one known state
        target_nl = {
            "A_radius_polar": 1000.0,
            "A_radius_equatorial": 600.0,
            "B_radius_lg": 700.0,
            "B_radius_sm": 300.0,
        }
        test_q = np.logspace(np.log10(0.005), np.log10(0.3), 35)
        B_test, _ = construct_basis_matrix(test_q, kernel, target_nl, fixed)
        # Synthesize measured I with realistic amplitudes
        c_true = np.array([1.0, 1.0, 1e-9, 0.1])
        I_meas = B_test @ c_true
        dI = 0.02 * I_meas

        best_params, red_chisq, success = get_starting_guess(
            q=test_q,
            intensity=I_meas,
            uncertainty=dI,
            kernel=kernel,
            library=lib,
            fixed_params=fixed,
            top_k=8,
        )

        self.assertTrue(success)
        self.assertLess(red_chisq, 1.0)
        self.assertAlmostEqual(best_params["A_radius_polar"], 1000.0, delta=1.0)
        self.assertAlmostEqual(best_params["A_radius_equatorial"], 600.0, delta=1.0)


if __name__ == "__main__":
    unittest.main()
