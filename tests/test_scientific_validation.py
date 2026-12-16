"""
Scientific Validation Tests.

Validates numerical calculations against independent analytical solutions,
asymptotic limits (Guinier and Porod laws), and physical invariants.
"""

import unittest
import numpy as np
from sasmodels.core import load_model
from sasmodels.data import empty_data1D
from sasmodels.direct_model import DirectModel

from sas_starting_guess import (
    extract_fingerprint,
    solve_bvls,
)


class TestScientificValidation(unittest.TestCase):
    """Scientific validation against analytical truths and physical invariants."""

    @classmethod
    def setUpClass(cls):
        cls.sphere_kernel = load_model("sphere")

    def test_analytical_guinier_radius_sphere(self):
        """
        Verify that extract_fingerprint recovers the analytical radius of gyration
        Rg = R * sqrt(3/5) for a sphere in the valid Guinier regime (q * Rg <= 1.3).
        """
        R_true = 80.0  # Angstrom
        Rg_analytical = R_true * np.sqrt(3.0 / 5.0)  # ~ 61.9677 A

        # Set up q-grid strictly within Guinier regime (q <= 1.3 / Rg ~ 0.02 1/A)
        q = np.linspace(0.002, 0.020, 50)
        direct = DirectModel(empty_data1D(q), self.sphere_kernel)
        I = direct(radius=R_true, scale=0.01, background=0.0, sld=1.0, sld_solvent=6.3)

        fp = extract_fingerprint(q, I, n_shape_bins=10)
        log_rg_est = fp[0]
        rg_est = 10.0 ** log_rg_est

        # Expect within 5% of analytical Rg
        rel_error = abs(rg_est - Rg_analytical) / Rg_analytical
        self.assertLess(
            rel_error,
            0.05,
            f"Estimated Rg ({rg_est:.2f} A) deviates from analytical Rg ({Rg_analytical:.2f} A) by {rel_error*100:.1f}%",
        )

    def test_analytical_porod_slope_sphere(self):
        """
        Verify that in the high-q asymptotic regime without background,
        scattering from a smooth sphere yields Porod exponent close to -4.0.
        """
        R = 100.0  # Angstrom
        # High q region where q >> 1/R (q > 0.05 1/A) and zero background
        q = np.logspace(np.log10(0.05), np.log10(0.35), 60)
        direct = DirectModel(empty_data1D(q), self.sphere_kernel)
        I = direct(radius=R, scale=0.01, background=0.0, sld=1.0, sld_solvent=6.3)

        fp = extract_fingerprint(q, I, n_shape_bins=10)
        porod_slope_est = fp[1]

        # In asymptotic Porod regime, slope must be close to -4.0
        self.assertAlmostEqual(porod_slope_est, -4.0, delta=0.5)

    def test_bvls_machine_precision_recovery_noise_free(self):
        """
        Verify that BVLS recovers exact known linear parameters to machine precision
        in the absence of measurement noise.
        """
        q = np.linspace(0.01, 0.3, 30)
        b1 = np.exp(-q * 10)
        b2 = 1.0 / (1.0 + (q * 100)**2)
        bkg = np.ones_like(q)
        B = np.column_stack([b1, b2, bkg])

        true_c = np.array([4.2, 0.75, 0.012])
        I_exact = B @ true_c
        uncertainty = 0.01 * np.ones_like(q)

        c_opt, fitted_I, red_chisq = solve_bvls(B, I_exact, uncertainty)

        np.testing.assert_allclose(c_opt, true_c, rtol=1e-6, atol=1e-9)
        self.assertLess(red_chisq, 1e-10)

    def test_bvls_non_negativity_preservation(self):
        """
        Verify that BVLS strictly enforces non-negativity (c_i >= 0),
        even when unconstrained least-squares would predict negative weights.
        """
        q = np.linspace(0.01, 0.3, 30)
        b1 = np.exp(-q * 10)
        bkg = np.ones_like(q)
        B = np.column_stack([b1, bkg])

        # Measured data with negative offset (e.g. over-subtracted background)
        I_meas = 2.0 * b1 - 0.5
        uncertainty = 0.05 * np.ones_like(q)

        c_opt, _, _ = solve_bvls(B, I_meas, uncertainty)

        # Background weight must be clamped to 0.0, never negative
        self.assertTrue(np.all(c_opt >= 0.0))
        self.assertAlmostEqual(c_opt[1], 0.0, places=6)

    def test_intensity_moment_size_scaling_invariant(self):
        """
        Verify the physical invariant: as particle size increases, the intensity
        centroid shifts to smaller q, so M1 = log10(<q>) must strictly decrease.
        """
        q = np.logspace(-3, -0.5, 100)
        direct = DirectModel(empty_data1D(q), self.sphere_kernel)

        radii = [30.0, 70.0, 150.0, 300.0]
        m1_values = []

        for r in radii:
            I = direct(radius=r, scale=0.01, background=0.0, sld=1.0, sld_solvent=6.3)
            fp = extract_fingerprint(q, I, n_shape_bins=10)
            m1_values.append(fp[2])

        # Verify strictly monotonic decrease
        for i in range(len(m1_values) - 1):
            self.assertGreater(
                m1_values[i],
                m1_values[i + 1],
                f"M1 failed to decrease monotonically for R={radii[i]} -> {radii[i+1]}",
            )


if __name__ == "__main__":
    unittest.main()
