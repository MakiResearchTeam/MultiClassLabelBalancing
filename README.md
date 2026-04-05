# `mlbalance`

Utilities for balancing multi-label datasets by optimizing unique labelset multiplicities.

The package now exposes one clean public API:

- `mlbalance.balance(...)` to compute the balanced distribution
- `BalanceResult.create_sampler(...)` to sample user sample IDs according to that distribution

## Installation

```bash
pip install --upgrade git+https://github.com/MakiResearchTeam/MultiClassLabelBalancing.git
```

The default backend is `numpy`, which keeps dependencies light.

If you want the Torch backend, install `torch` separately and call `backend="torch"`.

## Core idea

The method:

1. compresses sample-wise binary label vectors into unique labelsets,
2. optimizes their multiplicities for a target oversampling budget,
3. returns the balanced labelset distribution,
4. uses that distribution to drive sampling in your own data pipeline.

The package does not need access to your actual images, tensors, or dataset objects. It only needs binary class-presence vectors.

## Public API

### 1. Balance a dataset

```python
import numpy as np
from mlbalance import balance

labelsets = np.array([
    [1, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [1, 1, 0],
], dtype=np.int64)

result = balance(
    labelsets=labelsets,
    oversampling_budget=1.0,
    backend="numpy",  # "numpy" or "torch"
    regularization_weight_gamma=1.0,
)

print(result.pi)
print(result.alpha_rounded)
print(result.labelset_probabilities)
```

Important arguments:

- `labelsets`: array of shape `[n_samples, n_classes]` with binary class-presence vectors
- `oversampling_budget`: target oversampling budget `OB`
- `backend`: `"numpy"` or `"torch"`
- `regularization_weight_gamma`: regularizer exponent `gamma`
  - `gamma=1.0` reproduces the paper regularizer
  - `gamma=2.0` is the minority-favoring variant discussed in `regularization_gamma_derivation.md`
- `optimizer_params`: optional Newton settings override

The returned object is `BalanceResult`.

Useful `BalanceResult` fields:

- `lambda_u`: unique labelsets
- `alpha_init`: original multiplicities of unique labelsets
- `alpha`: optimized continuous multiplicities
- `alpha_rounded`: rounded integer multiplicities
- `pi`: balanced class frequencies
- `delta`: regularization coefficient found by binary search
- `oversampling_budget`: achieved budget
- `labelset_probabilities`: normalized balanced probability of each unique labelset

### 2. Create a sampler for your own sample IDs

After balancing, supply a mapping from your sample IDs to their binary label vectors:

```python
sample_to_labelset = {
    "img_001": [1, 0, 0],
    "img_002": [1, 0, 0],
    "img_003": [0, 1, 0],
    "img_004": [0, 0, 1],
    "img_005": [1, 1, 0],
}

sampler = result.create_sampler(
    sample_to_labelset=sample_to_labelset,
    rng=123,
    block_size=256,
    shuffle=True,
)
```

Then sample IDs:

```python
sample_id = sampler.sample_id()
batch_ids = sampler.sample_ids(32)
stream = sampler.iter_ids(block_size=512)
```

How sampling works:

1. the sampler uses the balanced labelset probabilities from `BalanceResult`
2. it allocates group counts close to the target probabilities in each block
3. inside each labelset group, it cycles through real sample IDs so all available samples remain usable

This gives you sampling batches whose empirical labelset frequencies closely track the balanced target distribution.

### 3. End-to-end example

```python
import numpy as np
from mlbalance import balance

sample_to_labelset = {
    "img_001": [1, 0, 0],
    "img_002": [1, 0, 0],
    "img_003": [0, 1, 0],
    "img_004": [0, 0, 1],
    "img_005": [1, 1, 0],
}

labelsets = np.array(list(sample_to_labelset.values()), dtype=np.int64)

result = balance(
    labelsets=labelsets,
    oversampling_budget=1.0,
    backend="numpy",
    regularization_weight_gamma=1.0,
)

sampler = result.create_sampler(sample_to_labelset, rng=123)
train_ids = sampler.sample_ids(64)
```

You can now use `train_ids` in your own `Dataset`, `DataLoader`, generator, or training loop.

## Backend choice

### `backend="numpy"`

Use this when you want:

- no Torch dependency
- lower overhead
- a lightweight CPU implementation

### `backend="torch"`

Use this when you want:

- autodiff-based implementation
- parity with the original Torch-oriented derivation

On the small example dataset shipped in this repository, the NumPy backend is substantially faster in CPU-only runs.

## Sampling requirements

`create_sampler(...)` expects a mapping:

```python
{sample_id: binary_label_vector}
```

Requirements:

- every label vector must match the same class order used during balancing
- every balanced labelset in `result.lambda_u` must be represented by at least one sample ID

If a balanced labelset is missing from `sample_to_labelset`, the sampler raises an error.

## Advanced usage

Backend-specific internal functions are also available:

- `balance_labelsets_numpy`
- `minimize_objective_numpy`
- `find_regularization_by_budget_numpy`
- `balance_labelsets_torch`
- `minimize_objective_torch`
- `find_regularization_by_budget_torch`

These are mainly useful if you need lower-level access. For most usage, prefer `mlbalance.balance(...)`.

## Included reference data

The repository includes a small example dataset description under [mlbalance/data](/workspace/dataset_balancing/MultiClassLabelBalancing/mlbalance/data) that can be used to test the package locally.
