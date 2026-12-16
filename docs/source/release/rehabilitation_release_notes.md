# Release Notes: Rehabilitation of Starting Parameter Guess Framework

## Highlights & New Features
- **Default Model Support:** Added standard default model `sphere` for testing and reproducible verification, with generalized support for arbitrary `sasmodels` kernels and composite mixtures.
- **Flexible Free vs. Fixed Parameter Specification:** Users can now explicitly choose which linear and nonlinear parameters are fixed vs. free. The BVLS solver strictly respects fixed parameters, subtracting fixed model contributions as an offset and guaranteeing that the initial $\chi^2_{\text{red}}$ from the starting guess matches the initial $\chi^2_{\text{red}}$ evaluated in BUMPS.
- **Variable Polydispersity Support:** Added native support for variable polydispersity values (`_pd`) in response library generation and fitting, automatically configuring polydispersity integration points (`_pd_n = 35`).
- **Standardized Feature Indexing:** Integrated z-score feature normalization into `BasisLibrary` and `scipy.spatial.KDTree`, ensuring equal weighting across physical dimensions ($\log_{10}(R_g)$, Porod slope, moments, relative shape profile).
- **Synthetic Sphere Benchmark Fixture:** Added analytical, noise-added 1D scattering curve fixture (`tests/fixtures/data/synthetic_sphere.dat`) with known ground truth for automated testing.
- **Packaging & Build System:** Established standard Python packaging via `pyproject.toml` and `.gitignore`, enabling editable installation (`pip install -e .`).
- **Command-Line Interface:** Added flexible CLI arguments (`--data-dir`, `--model`, `--steps`, `--skip-dream`, `--output-dir`) to batch fitting scripts with fallback defaults.

## Bug Fixes & Scientific Corrections
- Fixed Guinier radius estimation by implementing adaptive dynamic windowing ($q R_g \le 1.3$) and preventing background tail clipping from corrupting the low-$q$ slope.
- Fixed high-$q$ tail background subtraction and Porod slope estimation, distinguishing plateau background from power-law interfacial decay.
- Replaced dimensionally invalid fallback uncertainty $\sqrt{|I|}$ with statistically sound 5% relative uncertainty on calibrated cross sections.
- Removed hardcoded component checks (`C_scale`) in basis matrix construction, enabling general composite model evaluation.
- Added automatic fallback to native composite model `ellipsoid+raspberry+power_law` if the unversioned `Ellipsoid_Rasberry` plugin is not present in Python site-packages.
