# pySASA and SNLS-IG Summary for Agent Developers

## Core contribution
The paper introduces a pseudo-automatic SAS fitting strategy based on:
1. Separable Nonlinear Least Squares (SNLS)
2. Automatic initial guess generation from precomputed basis libraries
3. Parallel batch fitting using MPI
4. Modular implementation called pySASA

The essential insight is that any SAS model can be decomposed into:

I(q;n,l) = B(q;n) l

where:
- n = nonlinear parameters (shape, size, distribution widths, structure-factor parameters)
- l = linear parameters (scale factors and backgrounds)

This reduces optimization to nonlinear parameters only.

## Mathematical decomposition

Single-distribution model:

I(q) = Γ F(q,n) + c0 + c1*q^-c2

Linear parameters:
- Γ
- c0
- c1

Nonlinear parameters:
- μ (median radius)
- σ (lognormal width)
- ν (ellipsoid aspect ratio if used)
- η (Percus-Yevick packing fraction)
- α (hard sphere scaling)
- c2 (background exponent)

Construct basis functions:

b1(q;n)=F(q,n)
b2(q)=1
b3(q;n)=q^-c2

Then solve bounded linear least squares:

l(n)=argmin ||W(y-B(n)l)||²

using BVLS/QR.

Optimize only n.

## Key idea for automatic starting values

The initial guess generator is the most important contribution.

### Offline phase

Create basis libraries.

Each library stores model responses evaluated on a grid of nonlinear parameters.

Example:

μ ∈ [1,100] nm with Nμ samples
σ ∈ [0.1,1.0] with Nσ samples

Store basis matrix for every parameter combination.

### Online phase

For a measured SAS pattern:

1. Restrict library using fitting bounds.
2. Build coarse grid.
3. Evaluate χ² for all coarse-grid entries.
4. Pick best candidate.
5. Build fine grid around best candidate.
6. Re-evaluate χ².
7. Use best library element as optimizer starting point.

No sequential propagation from previous pattern is required.

## Coarse/fine search algorithm

For parameter dimension j containing |nj| grid points:

Coarse density:

5*log2(|nj|)

if |nj| > 6.

Otherwise use all points.

Fine search:

Take approximately |nj|/2 points around coarse optimum.

Respect library boundaries.

The paper uses only two refinement levels.

## Why it works

After separability reduction:

- parameter space is smaller
- objective surface is smoother
- evaluating χ² for a library state is cheap
- every dataset gets an independent start

This allows embarrassingly parallel fitting.

## Parameter correlation observations

Strong correlations consistently observed:

- μ ↔ σ
- c1 ↔ c2
- ν ↔ μ and σ (ellipsoids)
- Γ sensitive and difficult to recover for weak signals

Implication:

Starting-value search should prioritize:

1. μ
2. σ
3. shape/aspect-ratio terms

and treat scale parameters as linear quantities solved separately.

## Weak-signal failure regime

Both NLS and SNLS-IG fail when:

μ ≈ 1 nm

because intensity peaks become poorly defined.

Therefore automated starting value systems should:

- estimate signal strength
- lower confidence when no clear intensity peak exists
- possibly fall back to coarse morphology classification

## Parallelization architecture

Master:
- holds file queue
- receives results
- writes HDF5

Workers:
- compute initial guess
- run SNLS fit
- request next job

No dependency exists between neighboring patterns.

## Main implementation lesson

The basis library is not a fit result database.
It is a searchable surrogate model used solely for generating starting values.

The actual nonlinear optimization still runs afterwards.
