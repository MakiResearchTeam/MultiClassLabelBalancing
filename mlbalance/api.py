from importlib import import_module

from mlbalance.result import BalanceResult


_BACKEND_TO_MODULE = {
    'numpy': 'mlbalance.method_numpy',
    'torch': 'mlbalance.method',
}


def balance(
    labelsets,
    oversampling_budget,
    backend='numpy',
    optimizer_params=None,
    regularization_weight_gamma=1.0,
    delta_bounds=(1e-6, 1.0),
    delta_max_expansions=32,
    delta_search_iterations=32,
    budget_tolerance=1e-3,
    dtype='float64',
    device='cpu',
):
    """
    Public backend-agnostic API for the balancing method.
    """
    backend = backend.lower()
    if backend not in _BACKEND_TO_MODULE:
        raise ValueError(f'backend must be one of {sorted(_BACKEND_TO_MODULE)}, got {backend!r}')

    module = import_module(_BACKEND_TO_MODULE[backend])
    kwargs = dict(
        labelsets=labelsets,
        oversampling_budget=oversampling_budget,
        optimizer_params=optimizer_params,
        regularization_weight_gamma=regularization_weight_gamma,
        delta_bounds=delta_bounds,
        delta_max_expansions=delta_max_expansions,
        delta_search_iterations=delta_search_iterations,
        budget_tolerance=budget_tolerance,
        dtype=dtype,
    )
    if backend == 'torch':
        kwargs['device'] = device

    raw_result = module.balance_labelsets(**kwargs)
    return BalanceResult(
        backend=backend,
        lambda_u=raw_result['lambda_u'],
        alpha_init=raw_result['alpha_init'],
        alpha=raw_result['alpha'],
        alpha_rounded=raw_result['alpha_rounded'],
        beta=raw_result['beta'],
        sigma=raw_result['sigma'],
        pi=raw_result['pi'],
        delta=float(raw_result['delta']),
        oversampling_budget=float(raw_result['oversampling_budget']),
        target_oversampling_budget=float(raw_result['target_oversampling_budget']),
        regularization_weight_gamma=float(raw_result['regularization_weight_gamma']),
        objective=float(raw_result['objective']),
        entropy_term=float(raw_result['entropy_term']),
        regularization_term=float(raw_result['regularization_term']),
        optimizer_params=_resolve_optimizer_params(module, optimizer_params),
        dtype=dtype,
        search_history=raw_result['search_history'],
    )


def _resolve_optimizer_params(module, optimizer_params):
    params = dict(module.DEFAULT_OPTIMIZER_PARAMS)
    if optimizer_params is not None:
        params.update(optimizer_params)
    return params
