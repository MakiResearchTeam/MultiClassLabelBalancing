import numpy as np
import torch

from mlbalance.optim import Newton


DEFAULT_OPTIMIZER_PARAMS = {
    'it': 512,
    'hess_update_period': 8,
    'eig_correction': 2.0,
    'step_size': 1.0,
    'mu': 0.7,
}


def balance_labelsets(
    labelsets,
    oversampling_budget,
    optimizer_params=None,
    regularization_weight_gamma=1.0,
    delta_bounds=(1e-6, 1.0),
    delta_max_expansions=32,
    delta_search_iterations=32,
    budget_tolerance=1e-3,
    device='cpu',
    dtype='float64',
):
    """
    Balance a dataset of binary labelsets using the method described in `method_description.md`.

    Parameters
    ----------
    labelsets : array-like of shape [n_samples, n_classes]
        Binary class-presence vectors λ_i for dataset samples.
    oversampling_budget : float
        Target oversampling budget OB from the method description.
    optimizer_params : dict, optional
        Parameters passed to the custom Newton optimizer.
    regularization_weight_gamma : float
        Exponent γ in the regularizer family R_γ = Σ_i w_i^γ (σ_i / min_k σ_k - 1)^2.
        γ=1 recovers the paper regularizer. γ=2 matches the variant that moves weights into the square.
    delta_bounds : tuple[float, float]
        Initial search interval for the regularization parameter δ.
    delta_max_expansions : int
        Maximum number of interval expansions while bracketing the requested OB.
    delta_search_iterations : int
        Maximum number of binary-search iterations for δ.
    budget_tolerance : float
        Absolute tolerance for matching the requested oversampling budget.
    device : str
        Torch device used for autodiff.
    dtype : {'float32', 'float64'}
        Numeric dtype used for optimization.

    Returns
    -------
    dict
        Theory-aligned balancing result containing unique labelsets, α_init, β, σ, α, rounded α,
        class frequencies π, chosen δ, and the achieved oversampling budget.
    """
    if oversampling_budget < 0:
        raise ValueError('oversampling_budget must be non-negative')

    lambda_u, alpha_init = compress_labelsets(labelsets, dtype=dtype)
    delta, search_history = find_regularization_by_budget(
        lambda_u=lambda_u,
        alpha_init=alpha_init,
        oversampling_budget=oversampling_budget,
        optimizer_params=optimizer_params,
        regularization_weight_gamma=regularization_weight_gamma,
        delta_bounds=delta_bounds,
        max_expansions=delta_max_expansions,
        max_iterations=delta_search_iterations,
        budget_tolerance=budget_tolerance,
        device=device,
        dtype=dtype,
    )
    result = minimize_objective(
        lambda_u=lambda_u,
        alpha_init=alpha_init,
        delta=delta,
        optimizer_params=optimizer_params,
        regularization_weight_gamma=regularization_weight_gamma,
        device=device,
        dtype=dtype,
    )
    result.update({
        'delta': delta,
        'regularization_weight_gamma': float(regularization_weight_gamma),
        'target_oversampling_budget': float(oversampling_budget),
        'search_history': search_history,
        'labelsets': np.asarray(labelsets),
    })
    return result


def minimize_objective(
    lambda_u,
    alpha_init,
    delta,
    optimizer_params=None,
    regularization_weight_gamma=1.0,
    device='cpu',
    dtype='float64',
):
    """
    Minimize the paper objective L = E + δR in β-space and perform the required
    post-optimization standardization.
    """
    if delta < 0:
        raise ValueError('delta must be non-negative')

    state = _MethodState(
        lambda_u=lambda_u,
        alpha_init=alpha_init,
        regularization_weight_gamma=regularization_weight_gamma,
        device=device,
        dtype=dtype,
    )
    state.set_delta(delta)
    optimizer = Newton(**_build_optimizer_params(optimizer_params))

    beta_0 = np.zeros(state.n_unique, dtype=state.np_dtype)
    beta = optimizer.optimize(
        x0=beta_0,
        fn=state.compute_objective,
        grad_fn=state.compute_gradient,
        hess_fn=state.compute_hessian,
    )

    sigma = np.exp(beta)
    sigma = sigma / sigma.min()
    beta = np.log(sigma)
    alpha = state.alpha_init_np * sigma
    alpha_rounded = np.rint(alpha).astype(np.int64)
    pi = state.estimate_pi_from_alpha(alpha)
    oversampling_budget = compute_oversampling_budget(alpha, state.alpha_init_np)

    return {
        'lambda_u': state.lambda_u_np.copy(),
        'alpha_init': state.alpha_init_np.copy(),
        'beta': beta.copy(),
        'sigma': sigma.copy(),
        'alpha': alpha.copy(),
        'alpha_rounded': alpha_rounded,
        'pi': pi.copy(),
        'objective': float(state.compute_objective(beta)),
        'entropy_term': float(state.compute_entropy(beta)),
        'regularization_term': float(state.compute_regularization(beta)),
        'oversampling_budget': float(oversampling_budget),
    }


def find_regularization_by_budget(
    lambda_u,
    alpha_init,
    oversampling_budget,
    optimizer_params=None,
    regularization_weight_gamma=1.0,
    delta_bounds=(1e-6, 1.0),
    max_expansions=32,
    max_iterations=32,
    budget_tolerance=1e-3,
    device='cpu',
    dtype='float64',
):
    """
    Find the regularization parameter δ whose solution matches a target oversampling budget OB.
    """
    if oversampling_budget < 0:
        raise ValueError('oversampling_budget must be non-negative')

    delta_low, delta_high = delta_bounds
    if delta_low <= 0 or delta_high <= 0:
        raise ValueError('delta bounds must be strictly positive')
    if delta_low >= delta_high:
        raise ValueError('delta_bounds must satisfy low < high')

    history = []
    low_result = _minimize_for_search(
        lambda_u, alpha_init, delta_low, optimizer_params, regularization_weight_gamma, device, dtype
    )
    high_result = _minimize_for_search(
        lambda_u, alpha_init, delta_high, optimizer_params, regularization_weight_gamma, device, dtype
    )
    history.extend([
        {'delta': delta_low, 'oversampling_budget': low_result['oversampling_budget']},
        {'delta': delta_high, 'oversampling_budget': high_result['oversampling_budget']},
    ])

    for _ in range(max_expansions):
        if low_result['oversampling_budget'] + budget_tolerance < oversampling_budget:
            delta_low /= 10.0
            low_result = _minimize_for_search(
                lambda_u, alpha_init, delta_low, optimizer_params, regularization_weight_gamma, device, dtype
            )
            history.append({'delta': delta_low, 'oversampling_budget': low_result['oversampling_budget']})
            continue

        if high_result['oversampling_budget'] - budget_tolerance > oversampling_budget:
            delta_high *= 10.0
            high_result = _minimize_for_search(
                lambda_u, alpha_init, delta_high, optimizer_params, regularization_weight_gamma, device, dtype
            )
            history.append({'delta': delta_high, 'oversampling_budget': high_result['oversampling_budget']})
            continue

        break
    else:
        raise RuntimeError('Could not bracket the requested oversampling budget with the given delta bounds')

    if abs(low_result['oversampling_budget'] - oversampling_budget) <= budget_tolerance:
        return delta_low, history
    if abs(high_result['oversampling_budget'] - oversampling_budget) <= budget_tolerance:
        return delta_high, history

    for _ in range(max_iterations):
        delta_mid = np.sqrt(delta_low * delta_high)
        mid_result = _minimize_for_search(
            lambda_u, alpha_init, delta_mid, optimizer_params, regularization_weight_gamma, device, dtype
        )
        history.append({'delta': float(delta_mid), 'oversampling_budget': mid_result['oversampling_budget']})

        if abs(mid_result['oversampling_budget'] - oversampling_budget) <= budget_tolerance:
            return float(delta_mid), history

        if mid_result['oversampling_budget'] > oversampling_budget:
            delta_low = float(delta_mid)
        else:
            delta_high = float(delta_mid)

    return float(delta_mid), history


def compress_labelsets(labelsets, dtype='float64'):
    """
    Collapse sample-wise λ_i vectors to unique vectors λ̂_i and their initial multiplicities α_init.
    """
    labelsets = np.asarray(labelsets)
    if labelsets.ndim != 2:
        raise ValueError('labelsets must have shape [n_samples, n_classes]')
    lambda_u, alpha_init = np.unique(labelsets, axis=0, return_counts=True)
    return lambda_u.astype(dtype), alpha_init.astype(dtype)


def compute_oversampling_budget(alpha, alpha_init):
    """
    Compute OB = Σ_i ((α_i / α_i_init) - 1) w_i, with w_i = α_i_init / Σ_k α_k_init.
    """
    alpha = np.asarray(alpha, dtype=np.float64).reshape(-1)
    alpha_init = np.asarray(alpha_init, dtype=np.float64).reshape(-1)
    weights = alpha_init / alpha_init.sum()
    sigma = alpha / alpha_init
    return float(np.sum((sigma - 1.0) * weights))


def _build_optimizer_params(optimizer_params):
    params = dict(DEFAULT_OPTIMIZER_PARAMS)
    if optimizer_params is not None:
        params.update(optimizer_params)
    return params


def _minimize_for_search(
    lambda_u,
    alpha_init,
    delta,
    optimizer_params,
    regularization_weight_gamma,
    device,
    dtype,
):
    result = minimize_objective(
        lambda_u=lambda_u,
        alpha_init=alpha_init,
        delta=delta,
        optimizer_params=optimizer_params,
        regularization_weight_gamma=regularization_weight_gamma,
        device=device,
        dtype=dtype,
    )
    return {
        'oversampling_budget': result['oversampling_budget'],
        'delta': delta,
    }


class _MethodState:
    def __init__(self, lambda_u, alpha_init, regularization_weight_gamma=1.0, device='cpu', dtype='float64'):
        self.device = device
        self.dtype = dtype
        self.np_dtype = np.float64 if dtype == 'float64' else np.float32
        self.torch_dtype = torch.float64 if dtype == 'float64' else torch.float32

        lambda_u = np.asarray(lambda_u, dtype=self.np_dtype)
        alpha_init = np.asarray(alpha_init, dtype=self.np_dtype).reshape(-1)
        if lambda_u.ndim != 2:
            raise ValueError('lambda_u must have shape [n_unique, n_classes]')
        if alpha_init.ndim != 1:
            raise ValueError('alpha_init must have shape [n_unique]')
        if lambda_u.shape[0] != alpha_init.shape[0]:
            raise ValueError('lambda_u and alpha_init must agree on the number of unique labelsets')
        if np.any(alpha_init <= 0):
            raise ValueError('alpha_init must be strictly positive')

        self.lambda_u_np = lambda_u
        self.alpha_init_np = alpha_init
        self.n_unique = alpha_init.shape[0]
        self.regularization_weight_gamma = regularization_weight_gamma

        self.lambda_u = torch.tensor(lambda_u, dtype=self.torch_dtype, device=self.device)
        self.alpha_init = torch.tensor(alpha_init, dtype=self.torch_dtype, device=self.device)
        self.delta = torch.tensor(0.0, dtype=self.torch_dtype, device=self.device)

    def set_delta(self, delta):
        self.delta = torch.tensor(delta, dtype=self.torch_dtype, device=self.device)

    def to_beta_tensor(self, beta):
        beta = np.asarray(beta, dtype=self.np_dtype).reshape(-1)
        if beta.shape[0] != self.n_unique:
            raise ValueError('beta must have shape [n_unique]')
        return torch.tensor(beta, dtype=self.torch_dtype, device=self.device, requires_grad=True)

    def compute_sigma(self, beta):
        return torch.exp(beta)

    def compute_alpha(self, beta):
        return self.alpha_init * self.compute_sigma(beta)

    def compute_pi_torch(self, beta):
        alpha = self.compute_alpha(beta)
        return torch.matmul(alpha, self.lambda_u) / torch.sum(alpha)

    def compute_entropy_torch(self, beta):
        pi = self.compute_pi_torch(beta)
        return -torch.mean(torch.log(pi))

    def compute_regularization_torch(self, beta):
        sigma = self.compute_sigma(beta)
        sigma = sigma / torch.min(sigma)
        weights = self.alpha_init / torch.sum(self.alpha_init)
        diff = sigma - 1.0
        return torch.sum(diff ** 2 * (weights ** self.regularization_weight_gamma))

    def objective_torch(self, beta):
        entropy = self.compute_entropy_torch(beta)
        regularization = self.compute_regularization_torch(beta)
        return entropy + self.delta * regularization

    def compute_objective(self, beta):
        beta = self.to_beta_tensor(beta)
        return self.objective_torch(beta).detach().cpu().numpy()

    def compute_entropy(self, beta):
        beta = self.to_beta_tensor(beta)
        return self.compute_entropy_torch(beta).detach().cpu().numpy()

    def compute_regularization(self, beta):
        beta = self.to_beta_tensor(beta)
        return self.compute_regularization_torch(beta).detach().cpu().numpy()

    def compute_gradient(self, beta):
        beta = self.to_beta_tensor(beta)
        loss = self.objective_torch(beta)
        loss.backward()
        return beta.grad.detach().cpu().numpy()

    def compute_hessian(self, beta):
        beta = self.to_beta_tensor(beta)
        hessian = torch.autograd.functional.hessian(self.objective_torch, beta)
        return hessian.detach().cpu().numpy()

    def estimate_pi_from_alpha(self, alpha):
        alpha = np.asarray(alpha, dtype=self.np_dtype).reshape(-1)
        return alpha.dot(self.lambda_u_np) / alpha.sum()
