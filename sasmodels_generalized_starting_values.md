# Generalised Starting Value Framework for Arbitrary sasmodels Combinations

## Goal

Design a pySASA-inspired system which automatically produces starting values for:

- any sasmodels kernel
- sums of kernels
- kernels multiplied by structure factors
- linear combinations of multiple populations

without model-specific hand tuning.

Any SAS model can be decomposed into:

I(q;n,l) = B(q;n) l

where:
- n = nonlinear parameters (shape, size, distribution widths, structure-factor parameters)
- l = linear parameters (scale factors and backgrounds)

## Core abstraction

Represent every model by:

Model = LinearPart + NonlinearPart

Linear parameters:
- scale
- background
- component amplitudes
- mixture fractions

Nonlinear parameters:
- radii
- lengths
- aspect ratios
- shell thicknesses
- distribution widths
- structure-factor parameters

Whenever possible solve linear parameters via BVLS.

## Universal library architecture

Rather than storing intensity values only, store:

FeatureVector(model, params)

Examples:

- I(q)
- log I(q)
- Guinier slope
- Porod slope
- peak locations
- peak widths
- integrated intensity moments

This reduces storage.

## Model fingerprint stage

Given measured SAS data:

Extract:

- q_peak positions
- knees
- Porod exponent
- Guinier radius estimate
- oscillation frequencies

These become a fingerprint.

Compare against library fingerprints.

Return top-K candidates.

## Approximate nearest neighbour search

Instead of exhaustive search:

Build:

- KDTree
- BallTree
- FAISS/HNSW index

on feature vectors.

Then:

input pattern -> fingerprint -> nearest library entries.

This scales to millions of basis states.

## Hierarchical search

Stage 1
coarse morphology classification on the constituent kernels in the model

Stage 2
coarse parameter search

Stage 3
local refinement

Stage 4
nonlinear optimizer.

## Linear combination models

For:

I(q)=Σ ai Ki(q,ni)+background

Treat ai as linear.

Procedure:

1. select nonlinear seed for each component
2. generate component bases
3. solve amplitudes via BVLS
4. evaluate χ²
5. refine nonlinear parameters

This is a direct generalization of pySASA SNLS.

## Library generation strategy

For each sasmodels kernel:

Store grids over sensitive parameters only.

Example sphere:

radius
polydispersity

Example cylinder:

radius
length
pd(radius)
pd(length)

Adaptive sampling is preferable to regular grids.

## Sensitivity-aware sampling

Compute:

∂I/∂θ

for every parameter.

Sample more densely where intensity changes rapidly.

This improves starting-value accuracy while reducing library size.

## Agent implementation roadmap

Phase 1
- Build parameter metadata extractor from sasmodels.
- Identify linear vs nonlinear parameters.

Phase 2
- Generate response libraries.
- Generate fingerprints.

Phase 3
- Build ANN search index.

Phase 4
- BVLS linear solve.

Phase 5
- Trust-region least-squares refinement.

Phase 6
- Automatic model ranking.

## Important lessons from the paper

1. Initial guesses should be decoupled from previous datasets.
2. Library search must be coarse-to-fine.
3. Linear parameters should not be optimized together with shape parameters.
4. Weak signals remain fundamentally ambiguous.
5. Parallel fitting becomes trivial once starting values are independent.
6. Basis libraries may also be used for model selection and ranking.

## Recommended extension beyond the paper

Treat library search as a machine-learning retrieval problem:

measured curve
  -> feature extraction
  -> nearest-neighbour retrieval
  -> SNLS parameter seed
  -> final optimization

This should generalize naturally to arbitrary sasmodels combinations.
