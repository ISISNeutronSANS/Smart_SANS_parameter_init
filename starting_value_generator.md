Assume you have a script to fit data with a sasview model like Sasview_Fit+report how could one include a formalism like described in the md files and in the pySASA project to find suitable starting parameters.


Short answer
Add an automatic “starting-value generator” before you call BUMPS. Build an offline library of model responses + compact feature vectors, index it (KDTree / FAISS / HNSW), extract a small fingerprint from the measured curve, query the index for top-K candidates, evaluate each candidate by solving the linear parameters with BVLS (fast), pick the best seed(s) and then run the local SNLS optimizer. Integrate this into fit_one_file so every dataset first tries a library-based seed and only falls back to hard-coded INITIAL_VALUES when the library is unconfident.

What I’ll outline below
- overall architecture and where to hook it into Sasview_Fit+report.py
- fingerprint features to extract from measured q,I
- offline library format and generation notes (sensitivity-aware sampling)
- fast online evaluation (BVLS for linear params + chi² ranking)
- an example coarse→fine local search + ANN index usage
- code snippets you can plug into your script (fingerprint, BVLS solve, query + ranking)
- practical tips & tradeoffs (parallel evaluation, interpolation, fallbacks)

Where to hook it in (high level)
- Add a new module/startup step that either loads an existing library index (HDF5 + index files) or generates a minimal library on first run.
- In fit_one_file, before you set initial parameters from INITIAL_VALUES, call get_starting_guess(data,q,uncertainty, parameter_map, kernel). If the library returns a seed (nonlinear params + solved linear params or amplitudes), apply them to the model and set ranges. Then continue to create the BUMPS problem and run the nonlinear optimizer.

Key components

1) Fingerprint extraction (online)
Compute a short fixed-length fingerprint that is robust and cheap:
- Guinier Rg estimate (fit log I vs q^2 at low q)
- Porod exponent (slope of log I vs log q at high q)
- q positions of strong peaks/first minimum (scipy.signal.find_peaks)
- log I moments: ∫ I(q) dq, ∫ q I(q) dq (or low-order moments)
- oscillation frequency estimate from FFT or from peaks spacing
- kurtosis/skew of log I
- maximum intensity and q of max

These give a compact descriptor used for ANN lookup.

2) Offline library generation
For every sasmodels kernel you care about:
- define nonlinear parameter ranges and sampling strategy (see sensitivity-aware sampling)
- generate B(q; n) = model response(s) for a standard q-grid (store both I(q) and feature vector)
- store entries as: {nonlinear_params, feature_vector, I(q) sampled on canonical q grid, any metadata}
- persist to HDF5 (fast reads) and build ANN index (FAISS or hnswlib) on feature vectors
- sensitivity-aware sampling: compute finite-difference ∂I/∂θ for each parameter and increase sampling density where derivative magnitude is large

Library storage:
- HDF5 arrays: nonlinear_params (N×D), features (N×F), I_responses (N×M), q_grid (M)
- save index separately (faiss index file or hnswlib saved index)

3) ANN index & hierarchical search
- Stage 0: morphology classifier (optional). If you can detect sphere-like vs cylinder-like you restrict kernels/models to search.
- Stage 1: ANN with 10–100 nearest neighbors on the fingerprint using KDTree/FAISS/HNSW.
- Stage 2: coarse re-ranking by recomputing χ² on measured q using BVLS-solved linear params (fast).
- Stage 3: refine a local grid around the best candidate (fine sampling) or run short local optimizer on nonlinear params.

4) Fast evaluation: linear-solve (BVLS)
For a candidate nonlinear parameter vector n:
- evaluate basis functions Ki(q; n) for the model (the same functions you’d include as linear basis — often F(q,n), constant background, q^-c) on the measured q (interpolate the library response if you stored discrete q).
- build matrix B (shape len(q) × n_linear) and use scipy.optimize.lsq_linear with bounds (≥0 for amplitudes maybe) to solve l = argmin ||W(y - B l)||² (W = 1/uncertainty)
- compute predicted curve and chi² = sum(((y - pred)/unc)**2)
This is very fast and avoids running the expensive nonlinear optimizer for every library entry.

5) Coarse→fine search
- For each of top-K candidates from ANN: compute χ² using BVLS and keep top-N best candidates (N small, e.g. 3–10).
- For each best candidate: generate a local grid around nonlinear params (e.g., ±10–30% each param, coarse density) or use the library’s finer neighbors; re-evaluate via BVLS and pick best seed.
- Optionally run a low-iteration trust-region or short BFGS on nonlinear params while solving linear params at each step (a few iterations only) to refine before handing off to full SNLS.

Example code snippets (concise, ready to adapt)

Fingerprint extraction (minimal)
```python
import numpy as np
from scipy.signal import find_peaks
from numpy.fft import rfft, rfftfreq

def fingerprint(q, I):
    # Ensure q sorted ascending
    order = np.argsort(q)
    q = q[order]; I = np.maximum(I[order], 1e-30)
    # Guinier: fit log I ~ a + b q^2 at low q
    n_low = max(4, int(len(q)*0.05))
    p = np.polyfit(q[:n_low]**2, np.log(I[:n_low]), 1)
    guinier_Rg = np.sqrt(-3*p[0]) if p[0] < 0 else np.nan
    # Porod slope: high-q log-log slope
    n_high = max(4, int(len(q)*0.1))
    p2 = np.polyfit(np.log(q[-n_high:]), np.log(I[-n_high:]), 1)
    porod = p2[0]
    # Peak positions
    peaks, _ = find_peaks(np.log(I+1e-30), height=None, distance=3)
    q_peaks = q[peaks][:3] if peaks.size>0 else np.array([np.nan, np.nan, np.nan])
    # FFT-based oscillation frequency
    y_fft = np.abs(rfft(np.log(I+1e-30)-np.mean(np.log(I+1e-30))))
    freqs = rfftfreq(len(q), d=(q[1]-q[0]) if len(q)>1 else 1.0)
    dominant_freq = freqs[np.argmax(y_fft[1:])+1] if len(y_fft)>1 else 0.0
    # Moments
    m0 = np.trapz(I, q)
    m1 = np.trapz(I*q, q)
    feat = np.array([
        np.nan_to_num(guinier_Rg, nan=0.0), 
        np.nan_to_num(porod, nan=0.0),
        q_peaks[0] if q_peaks.size>0 else 0.0,
        q_peaks[1] if q_peaks.size>1 else 0.0,
        dominant_freq,
        m0, m1,
        np.log(np.max(I)+1e-30),
    ], dtype=float)
    return feat
```

BVLS linear solve + chi² (fast evaluator)
```python
import numpy as np
from scipy.optimize import lsq_linear
from scipy.interpolate import interp1d

def evaluate_candidate(measured_q, measured_I, measured_unc, lib_q, lib_I_response, linear_basis_funcs):
    # lib_I_response is I(q) for candidate nonlinear params on lib_q
    # Interpolate to measured q
    f = interp1d(lib_q, lib_I_response, kind='linear', bounds_error=False, fill_value='extrapolate')
    Fq = f(measured_q)  # one basis: F(q,n)
    # Build B matrix with linear basis columns:
    Bcols = [Fq, np.ones_like(Fq)]
    # add any other linear basis functions if used, e.g. q^-c
    B = np.vstack(Bcols).T  # shape (M, n_linear)
    W = 1.0 / measured_unc
    # Weighted least-squares: solve min ||W*(y-B a)||
    A = B * W[:, None]
    y = measured_I * W
    # bounds: amplitudes >= 0 maybe, background free
    lb = 0.0
    ub = np.inf
    # choose bounds per column if needed
    res = lsq_linear(A, y, bounds=(0, np.inf), lsmr_tol='auto', max_iter=1000)
    a = res.x
    predicted = B.dot(a)
    chi2 = np.sum(((measured_I - predicted)/measured_unc)**2)
    return chi2, a, predicted
```

Where to call in fit_one_file
- Replace the current initial-values selection with:
  1. extract feature = fingerprint(q, measured)
  2. query ANN index -> topK ids
  3. for each id compute chi² via evaluate_candidate (BVLS)
  4. choose best a and associated nonlinear params; set model parameters accordingly
  5. optionally run the coarse->fine local grid/refinement
  6. fall back to INITIAL_VALUES if the top chi² is worse than a threshold or if signal is too weak

Coarse→fine pseudo-code
```python
features = fingerprint(q, measured)
ids = index.search(features, k=K)
cands = []
for idx in ids:
    n_params = lib.nonlinear[idx]
    lib_I = lib.responses[idx]
    chi2, a, pred = evaluate_candidate(q, measured, unc, lib.q_grid, lib_I, ...)
    cands.append((chi2, idx, n_params, a))
cands.sort()
best = cands[:N_best]
# For each best, create small local grid around n_params, re-evaluate
# pick final seed
```

Offline library generation (sketch)
- For each kernel:
  - choose canonical q_grid spanning typical experimental q (log spaced)
  - draw nonlinear parameters using a sampling plan:
    - sensitivity-aware: for each parameter θ compute finite difference ∥I(θ+δ) - I(θ)∥ and allocate more points where response is sensitive
    - mix of log-uniform for size scales, linear for mixing fractions
  - evaluate model I(q;θ) and fingerprint( q, I )
  - store to HDF5
- Build ANN index on feature vectors and save.

Practical tips and hyperparameters
- K (ANN candidates): 50–200 initially; re-rank by BVLS keep N_best=3–10.
- Use joblib or multiprocessing to evaluate candidates in parallel.
- Interpolate stored I(q) to measured q: ensure lib q grid covers typical experimental q; otherwise resimulate kernel on measured q for the candidate (slower).
- For multicomponent linear combinations: store multi-column basis responses (one column per component) and include mixture fractions as linear variables in BVLS.
- Use bounds on linear amplitudes (e.g., non-negative) and enforce backgrounds by an explicit constant column.
- Signal strength check: if peak SNR low or Guinier fit fails, lower confidence and fall back to simpler morphology classifier + wide initial ranges.
- Caching: memoize evaluate_candidate results per dataset to avoid redundant resimulations.
- Use FAISS (for large libs) or sklearn KDTree for small libs. HNSW/hnswlib works well for high-dimensional features.

Integration considerations for your existing script
- Add a top-level config with LIB_PATH, INDEX_PATH, K_CANDIDATES, N_REFINEMENTS.
- Wrap library load/generation into a separate script or module so fit script imports it.
- Keep offline generation separate (expensive) — run once per kernel or when parameter ranges change.
- When you call BUMPS fit, set initial nonlinear parameters to the chosen seed and set linear parameters to the BVLS-solved amplitudes as starting values and bounds (or leave them free as BUMPS will re-solve but with a good start).

Validation & metrics
- Measure convergence rate improvement by running the same dataset set with/without library seeding and compare:
  - initial chi² before local fit
  - total iterations/time to converge
  - fraction of runs that reach acceptable reduced chi²
- Track top-K retrieval quality: how often the top-1 candidate already gives a low chi².

Summary / recommended minimal path to implement
1. Implement fingerprint(q,I) and a small library generator that samples coarse parameter grids and writes HDF5 entries (start small).
2. Implement evaluate_candidate (BVLS) that given a library response can quickly compute chi² on measured q.
3. Build an ANN (KDTree) index on the small library's feature vectors.
4. Modify fit_one_file to call the library-query → BVLS ranking → choose seed → set model params → run your existing BUMPS fit.
5. Iterate: expand the library, add sensitivity sampling and finer local searches, and switch to FAISS or hnswlib when the library grows.

If you want, I can:
- produce a concrete patch that modifies fit_one_file to call a simple on-disk KDTree-backed library with the functions above, or
- write a small library-generation script (HDF5) for a single sasmodels kernel and show how to build a KDTree and use it in the existing script.

Which of these would you like me to produce next?