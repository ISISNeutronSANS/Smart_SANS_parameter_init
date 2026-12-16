"""
Robustness and Edge-Case Tests.

Verifies system stability, exception handling, and boundary behavior
for pathological, missing, noisy, or extreme inputs.
"""

from pathlib import Path
import unittest
import numpy as np
from sasmodels.core import load_model

from sas_starting_guess import (
    extract_fingerprint,
    solve_bvls,
    construct_basis_matrix,
    get_starting_guess,
)


class TestRobustnessEdgeCases(unittest.TestCase):
    """Test resilience against edge cases, invalid inputs, and boundary conditions."""

    def test_fingerprint_empty_data(self):
        """Empty q and intensity arrays should return zero vector without crash."""
        q = np.array([])
        I = np.array([])
        fp = extract_fingerprint(q, I, n_shape_bins=10)

        self.assertEqual(len(fp), 13)
        self.assertTrue(np.all(fp == 0.0))

    def test_fingerprint_fewer_than_five_points(self):
        """Arrays with < 5 valid points should return zero vector without crash."""
        q = np.array([0.01, 0.02, 0.03])
        I = np.array([10.0, 5.0, 2.0])
        fp = extract_fingerprint(q, I, n_shape_bins=10)

        self.assertEqual(len(fp), 13)
        self.assertTrue(np.all(fp == 0.0))

    def test_fingerprint_nan_and_inf_handling(self):
        """Arrays containing NaNs and Infs should be filtered without leaking NaNs."""
        q = np.array([0.01, 0.02, np.nan, 0.04, 0.05, 0.06, np.inf, 0.08])
        I = np.array([10.0, np.nan, 5.0, 2.0, 1.0, -np.inf, 0.5, 0.2])
        fp = extract_fingerprint(q, I, n_shape_bins=10)

        self.assertEqual(len(fp), 13)
        self.assertTrue(np.all(np.isfinite(fp)))

    def test_fingerprint_all_negative_intensities(self):
        """All-negative intensity data should be handled gracefully."""
        q = np.linspace(0.01, 0.3, 20)
        I = -np.ones_like(q)
        fp = extract_fingerprint(q, I, n_shape_bins=10)

        self.assertEqual(len(fp), 13)
        self.assertTrue(np.all(np.isfinite(fp)))

    def test_solve_bvls_rank_deficient_matrix(self):
        """Collinear columns should not crash scipy lsq_linear and should return non-negative weights."""
        q = np.linspace(0.01, 0.3, 30)
        col1 = np.exp(-q * 10)
        col2 = 2.0 * col1  # perfectly collinear
        col_bkg = np.ones_like(q)
        B = np.column_stack([col1, col2, col_bkg])

        I_meas = 3.0 * col1 + 0.1
        sigma = 0.05 * np.ones_like(q)

        c_opt, fitted_I, red_chisq = solve_bvls(B, I_meas, sigma)

        self.assertEqual(len(c_opt), 3)
        self.assertTrue(np.all(c_opt >= 0.0))
        self.assertTrue(np.all(np.isfinite(c_opt)))
        self.assertLess(red_chisq, 2.0)

    def test_solve_bvls_zero_intensity(self):
        """All-zero measured intensity should yield non-negative weights near zero."""
        q = np.linspace(0.01, 0.3, 25)
        B = np.column_stack([np.exp(-q), np.ones_like(q)])
        I_meas = np.zeros_like(q)
        sigma = np.ones_like(q)

        c_opt, fitted_I, red_chisq = solve_bvls(B, I_meas, sigma)

        self.assertTrue(np.all(c_opt >= 0.0))
        np.testing.assert_allclose(c_opt, [0.0, 0.0], atol=1e-10)

    def test_get_starting_guess_missing_library_with_fallback(self):
        """Missing library path with fallback_values should return fallback without raising."""
        q = np.linspace(0.01, 0.3, 20)
        I = np.ones_like(q)
        sigma = 0.1 * np.ones_like(q)
        kernel = load_model("sphere")
        fallback = {"radius": 120.0, "scale": 0.05, "background": 0.01}

        best_params, red_chisq, success = get_starting_guess(
            q=q,
            intensity=I,
            uncertainty=sigma,
            kernel=kernel,
            library_path=Path("non_existent_library_file.h5"),
            fallback_values=fallback,
        )

        self.assertFalse(success)
        self.assertEqual(best_params, fallback)
        self.assertEqual(red_chisq, float("inf"))

    def test_get_starting_guess_missing_library_no_fallback(self):
        """Missing library path without fallback should raise ValueError."""
        q = np.linspace(0.01, 0.3, 20)
        I = np.ones_like(q)
        sigma = 0.1 * np.ones_like(q)
        kernel = load_model("sphere")

        with self.assertRaises(ValueError):
            get_starting_guess(
                q=q,
                intensity=I,
                uncertainty=sigma,
                kernel=kernel,
                library_path=Path("non_existent_library_file.h5"),
                fallback_values=None,
            )


if __name__ == "__main__":
    unittest.main()
