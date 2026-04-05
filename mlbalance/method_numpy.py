import numpy as np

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
    dtype='float64',
):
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
        dtype=dtype,
    )
    result = minimize_objective(
        lambda_u=lambda_u,
        alpha_init=alpha_init,
        delta=delta,
        optimizer_params=optimizer_params,
        regularization_weight_gamma=regularization_weight_gamma,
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
    dtype='float64',
):
    if delta < 0:
        raise ValueError('delta must be non-negative')

    state = _MethodStateNumpy(
        lambda_u=lambda_u,
        alpha_init=alpha_init,
        regularization_weight_gamma=regularization_weight_gamma,
        dtype=dtype,
    )
    state.set_delta(delta)
    optimizer = Newton(**_build_optimizer_params(optimizer_params))

    beta_0 = np.zeros(state.n_unique, dtype=state.dtype)
    beta = optimizer.optimize(
        x0=beta_0,
        fn=state.compute_objective,
        grad_fn=state.compute_gradient,
        hess_fn=state.compute_hessian,
    )

    sigma = np.exp(beta)
    sigma = sigma / sigma.min()
    beta = np.log(sigma)
    alpha = state.alpha_init.copy() * sigma
    alpha_rounded = np.rint(alpha).astype(np.int64)
    pi = state.estimate_pi_from_alpha(alpha)
    oversampling_budget = compute_oversampling_budget(alpha, state.alpha_init)

    return {
        'lambda_u': state.lambda_u.copy(),
        'alpha_init': state.alpha_init.copy(),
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
    dtype='float64',
):
    if oversampling_budget < 0:
        raise ValueError('oversampling_budget must be non-negative')

    delta_low, delta_high = delta_bounds
    if delta_low <= 0 or delta_high <= 0:
        raise ValueError('delta bounds must be strictly positive')
    if delta_low >= delta_high:
        raise ValueError('delta_bounds must satisfy low < high')

    history = []
    low_result = _minimize_for_search(
        lambda_u, alpha_init, delta_low, optimizer_params, regularization_weight_gamma, dtype
    )
    high_result = _minimize_for_search(
        lambda_u, alpha_init, delta_high, optimizer_params, regularization_weight_gamma, dtype
    )
    history.extend([
        {'delta': delta_low, 'oversampling_budget': low_result['oversampling_budget']},
        {'delta': delta_high, 'oversampling_budget': high_result['oversampling_budget']},
    ])

    for _ in range(max_expansions):
        if low_result['oversampling_budget'] + budget_tolerance < oversampling_budget:
            delta_low /= 10.0
            low_result = _minimize_for_search(
                lambda_u, alpha_init, delta_low, optimizer_params, regularization_weight_gamma, dtype
            )
            history.append({'delta': delta_low, 'oversampling_budget': low_result['oversampling_budget']})
            continue

        if high_result['oversampling_budget'] - budget_tolerance > oversampling_budget:
            delta_high *= 10.0
            high_result = _minimize_for_search(
                lambda_u, alpha_init, delta_high, optimizer_params, regularization_weight_gamma, dtype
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
            lambda_u, alpha_init, delta_mid, optimizer_params, regularization_weight_gamma, dtype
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
    labelsets = np.asarray(labelsets)
    if labelsets.ndim != 2:
        raise ValueError('labelsets must have shape [n_samples, n_classes]')
    lambda_u, alpha_init = np.unique(labelsets, axis=0, return_counts=True)
    return lambda_u.astype(dtype), alpha_init.astype(dtype)


def compute_oversampling_budget(alpha, alpha_init):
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
    dtype,
):
    result = minimize_objective(
        lambda_u=lambda_u,
        alpha_init=alpha_init,
        delta=delta,
        optimizer_params=optimizer_params,
        regularization_weight_gamma=regularization_weight_gamma,
        dtype=dtype,
    )
    return {
        'oversampling_budget': result['oversampling_budget'],
        'delta': delta,
    }


class _MethodStateNumpy:
    def __init__(self, lambda_u, alpha_init, regularization_weight_gamma=1.0, dtype='float64'):
        self.dtype = np.float64 if dtype == 'float64' else np.float32

        lambda_u = np.asarray(lambda_u, dtype=self.dtype)
        alpha_init = np.asarray(alpha_init, dtype=self.dtype).reshape(-1)
        if lambda_u.ndim != 2:
            raise ValueError('lambda_u must have shape [n_unique, n_classes]')
        if alpha_init.ndim != 1:
            raise ValueError('alpha_init must have shape [n_unique]')
        if lambda_u.shape[0] != alpha_init.shape[0]:
            raise ValueError('lambda_u and alpha_init must agree on the number of unique labelsets')
        if np.any(alpha_init <= 0):
            raise ValueError('alpha_init must be strictly positive')

        self.lambda_u = lambda_u
        self.alpha_init = alpha_init
        self.n_unique = alpha_init.shape[0]
        self.n_classes = lambda_u.shape[1]
        self.regularization_weight_gamma = regularization_weight_gamma
        self.weights = self.alpha_init / self.alpha_init.sum()
        self.weight_power = self.weights ** self.regularization_weight_gamma
        self.delta = self.dtype(0.0)

    def set_delta(self, delta):
        self.delta = self.dtype(delta)

    def compute_sigma(self, beta):
        beta = np.asarray(beta, dtype=self.dtype).reshape(-1)
        return np.exp(beta)

    def compute_alpha(self, beta):
        return self.alpha_init * self.compute_sigma(beta)

    def compute_q(self, beta):
        alpha = self.compute_alpha(beta)
        return alpha / alpha.sum()

    def compute_pi(self, beta):
        q = self.compute_q(beta)
        return q.dot(self.lambda_u)

    def compute_entropy(self, beta):
        pi = self.compute_pi(beta)
        return float(-np.mean(np.log(pi)))

    def compute_regularization(self, beta):
        sigma = self.compute_sigma(beta)
        sigma = sigma / sigma.min()
        diff = sigma - 1.0
        return float(np.sum((diff ** 2) * self.weight_power))

    def compute_objective(self, beta):
        return float(self.compute_entropy(beta) + self.delta * self.compute_regularization(beta))

    def compute_gradient(self, beta):
        beta = np.asarray(beta, dtype=self.dtype).reshape(-1)
        q = self.compute_q(beta)
        pi = q.dot(self.lambda_u)

        inv_pi = 1.0 / pi
        entropy_grad = q * (1.0 - (self.lambda_u.dot(inv_pi) / self.n_classes))
        regularization_grad = self._compute_regularization_gradient(beta)
        return entropy_grad + self.delta * regularization_grad

    def compute_hessian(self, beta):
        beta = np.asarray(beta, dtype=self.dtype).reshape(-1)
        q = self.compute_q(beta)
        pi = q.dot(self.lambda_u)
        inv_pi = 1.0 / pi
        inv_pi2 = inv_pi ** 2

        s = self.lambda_u.dot(inv_pi)
        t = 1.0 - s / self.n_classes
        u = (self.lambda_u * inv_pi2).dot(self.lambda_u.T)
        dt = (u - s[:, None]) * (q[None, :] / self.n_classes)

        entropy_hessian = np.diag(q * t) - np.outer(q * t, q) + q[:, None] * dt
        regularization_hessian = self._compute_regularization_hessian(beta)
        hessian = entropy_hessian + self.delta * regularization_hessian
        return 0.5 * (hessian + hessian.T)

    def estimate_pi_from_alpha(self, alpha):
        alpha = np.asarray(alpha, dtype=self.dtype).reshape(-1)
        return alpha.dot(self.lambda_u) / alpha.sum()

    def _compute_regularization_gradient(self, beta):
        sigma = self.compute_sigma(beta)
        min_index = int(np.argmin(beta))
        min_sigma = sigma[min_index]
        ratio = sigma / min_sigma
        diff = ratio - 1.0

        grad = np.zeros_like(beta)
        non_min = np.ones(self.n_unique, dtype=bool)
        non_min[min_index] = False

        term = 2.0 * self.weight_power[non_min] * ratio[non_min] * diff[non_min]
        grad[non_min] = term
        grad[min_index] = -np.sum(term)
        return grad

    def _compute_regularization_hessian(self, beta):
        sigma = self.compute_sigma(beta)
        min_index = int(np.argmin(beta))
        min_sigma = sigma[min_index]
        ratio = sigma / min_sigma

        hessian = np.zeros((self.n_unique, self.n_unique), dtype=self.dtype)
        non_min_indices = np.flatnonzero(np.arange(self.n_unique) != min_index)

        diagonal_terms = 2.0 * self.weight_power[non_min_indices] * ratio[non_min_indices] * (2.0 * ratio[non_min_indices] - 1.0)
        hessian[non_min_indices, non_min_indices] = diagonal_terms
        hessian[min_index, non_min_indices] = -diagonal_terms
        hessian[non_min_indices, min_index] = -diagonal_terms
        hessian[min_index, min_index] = diagonal_terms.sum()
        return hessian
