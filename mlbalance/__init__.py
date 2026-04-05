from .api import balance
from .result import BalanceResult
from .sampler import BalancedSampler, labelset_to_key

from .method_numpy import (
    balance_labelsets as balance_labelsets_numpy,
    compress_labelsets as compress_labelsets_numpy,
    compute_oversampling_budget as compute_oversampling_budget_numpy,
    find_regularization_by_budget as find_regularization_by_budget_numpy,
    minimize_objective as minimize_objective_numpy,
)

try:
    from .method import (
        balance_labelsets as balance_labelsets_torch,
        compress_labelsets as compress_labelsets_torch,
        compute_oversampling_budget as compute_oversampling_budget_torch,
        find_regularization_by_budget as find_regularization_by_budget_torch,
        minimize_objective as minimize_objective_torch,
    )
except ModuleNotFoundError:
    balance_labelsets_torch = None
    compress_labelsets_torch = None
    compute_oversampling_budget_torch = None
    find_regularization_by_budget_torch = None
    minimize_objective_torch = None

try:
    from .balancer import Balancer
except ModuleNotFoundError:
    Balancer = None


__all__ = [
    'balance',
    'BalanceResult',
    'BalancedSampler',
    'labelset_to_key',
    'Balancer',
    'balance_labelsets_numpy',
    'compress_labelsets_numpy',
    'compute_oversampling_budget_numpy',
    'find_regularization_by_budget_numpy',
    'minimize_objective_numpy',
    'balance_labelsets_torch',
    'compress_labelsets_torch',
    'compute_oversampling_budget_torch',
    'find_regularization_by_budget_torch',
    'minimize_objective_torch',
]
