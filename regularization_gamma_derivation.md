# Regularization Family With Weight Exponent `gamma`

This note describes a regularized family of balancing objectives that contains both:

- the regularizer stated in the method description, and
- the empirically interesting variant where the weights are moved "inside the square."

## 1. Starting point

The balancing method optimizes multiplicities of unique labelsets. Let:

- `lambda_hat_i` be the `i`-th unique binary label vector,
- `alpha_i^init` be its initial multiplicity,
- `sigma_i` be the multiplicative rescaling factor,
- `beta_i` be the unconstrained parameter with `sigma_i = exp(beta_i)`,
- `w_i = alpha_i^init / sum_k alpha_k^init` be the empirical weight of labelset `i`.

The class-frequency vector is

```text
pi = (sum_i alpha_i^init sigma_i lambda_hat_i) / (sum_i alpha_i^init sigma_i).
```

The entropy-style term is

```text
E = -(1 / C) sum_j log pi_j.
```

The paper regularizer is

```text
R_1 = sum_i w_i (sigma_i / min_k sigma_k - 1)^2.
```

The full objective is

```text
L = E + delta R_1.
```

## 2. A metric interpretation

The regularizer can be viewed as a weighted squared norm on the deviation

```text
d_i = sigma_i / min_k sigma_k - 1.
```

Then the paper regularizer is simply

```text
R_1 = sum_i w_i d_i^2.
```

This says that distortions of high-mass labelsets cost more than distortions of low-mass labelsets. In other words, the empirical labelset distribution defines the geometry of the trust region around the original dataset.

## 3. A generalized family

A natural extension is to define a one-parameter family

```text
R_gamma = sum_i w_i^gamma d_i^2,
```

where `gamma >= 0` controls how strongly the empirical weights affect the penalty.

This produces a family of objectives

```text
L_gamma = E + delta R_gamma.
```

Special cases:

- `gamma = 1`: the paper regularizer
- `gamma = 2`: the variant corresponding to "moving the weights into the square"

because

```text
sum_i (w_i d_i)^2 = sum_i w_i^2 d_i^2 = R_2.
```

## 4. Why `gamma = 2` changes the behavior

For `0 < w_i < 1`, we have

```text
w_i^2 < w_i.
```

So increasing `gamma` reduces the penalty assigned to low-weight labelsets faster than it reduces the penalty for high-weight labelsets. Since rare labelsets typically have smaller `w_i`, their multiplicative distortions become cheaper.

Therefore:

- `gamma = 1` preserves the empirical labelset distribution more directly
- `gamma > 1` increasingly relaxes the penalty on rare labelsets
- larger `gamma` makes the method more minority-sensitive

This is consistent with the empirical effect: at matched oversampling budgets, larger `gamma` tends to push more probability mass toward the rarest classes.

## 5. Possible theoretical interpretation

The generalized family can be justified as a choice of geometry rather than as an ad hoc modification.

### 5.1 Trust-region interpretation

`R_gamma` defines a diagonal quadratic metric in distortion space:

```text
R_gamma = d^T diag(w_1^gamma, ..., w_n^gamma) d.
```

So changing `gamma` means changing the norm used to measure distance from the original dataset. This is mathematically standard: the entropy term stays the same, while the regularizer changes the trust-region geometry.

### 5.2 Preservation-vs-minority-sensitivity tradeoff

The paper choice `gamma = 1` is the most direct way to preserve the empirical labelset distribution under a weighted `L2` norm.

The variant `gamma = 2` can be interpreted as saying that preservation of common labelsets should matter more strongly than preservation of rare ones. Equivalently, it gives the optimizer more freedom to alter low-support labelsets in order to improve rare-class frequencies.

So `gamma` becomes an explicit bias parameter:

- low `gamma`: more distribution-preserving
- high `gamma`: more minority-sensitive

## 6. What can and cannot be claimed

What can be claimed:

- `gamma = 1` reproduces the paper regularizer
- `gamma = 2` is a coherent member of the same quadratic regularization family
- varying `gamma` corresponds to choosing a different metric on multiplicity distortions

What should not be claimed:

- that `gamma = 2` follows from the original paper derivation without modification
- that `gamma = 2` is theoretically "the correct" regularizer in general

It is better presented as a principled variant:

```text
L_gamma = E + delta sum_i w_i^gamma (sigma_i / min_k sigma_k - 1)^2.
```

Then the original method is recovered at `gamma = 1`, while alternative values allow controlled reweighting of the regularization toward or away from rare labelsets.

## 7. Practical takeaway

If the goal is strict fidelity to the original method, use:

```text
gamma = 1.
```

If the goal is to bias the optimizer toward stronger rare-class correction while keeping the same overall method structure, use:

```text
gamma > 1,
```

with `gamma = 2` as the first natural variant to test.
