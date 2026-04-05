from dataclasses import dataclass

import numpy as np

from mlbalance.sampler import BalancedSampler, build_sample_groups


@dataclass(frozen=True)
class BalanceResult:
    backend: str
    lambda_u: np.ndarray
    alpha_init: np.ndarray
    alpha: np.ndarray
    alpha_rounded: np.ndarray
    beta: np.ndarray
    sigma: np.ndarray
    pi: np.ndarray
    delta: float
    oversampling_budget: float
    target_oversampling_budget: float
    regularization_weight_gamma: float
    objective: float
    entropy_term: float
    regularization_term: float
    optimizer_params: dict
    dtype: str
    search_history: list

    @property
    def labelset_probabilities(self):
        probabilities = self.alpha.astype(np.float64)
        return probabilities / probabilities.sum()

    def create_sampler(self, sample_to_labelset, rng=None, block_size=1024, shuffle=True):
        sample_ids_by_group = build_sample_groups(sample_to_labelset, self.lambda_u)
        return BalancedSampler(
            sample_ids_by_group=sample_ids_by_group,
            group_probabilities=self.labelset_probabilities,
            rng=rng,
            block_size=block_size,
            shuffle=shuffle,
        )

    def to_dict(self):
        return {
            'backend': self.backend,
            'lambda_u': self.lambda_u.copy(),
            'alpha_init': self.alpha_init.copy(),
            'alpha': self.alpha.copy(),
            'alpha_rounded': self.alpha_rounded.copy(),
            'beta': self.beta.copy(),
            'sigma': self.sigma.copy(),
            'pi': self.pi.copy(),
            'delta': float(self.delta),
            'oversampling_budget': float(self.oversampling_budget),
            'target_oversampling_budget': float(self.target_oversampling_budget),
            'regularization_weight_gamma': float(self.regularization_weight_gamma),
            'objective': float(self.objective),
            'entropy_term': float(self.entropy_term),
            'regularization_term': float(self.regularization_term),
            'optimizer_params': dict(self.optimizer_params),
            'dtype': self.dtype,
            'search_history': list(self.search_history),
        }
