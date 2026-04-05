import numpy as np
import torch

try:
    from scipy.optimize import minimize
except ModuleNotFoundError:
    minimize = None

from mlbalance.optim import Newton


def newton_method():
    return Newton(
        it=512,
        hess_update_period=8,
        eig_correction=2.0,
        step_size=1.0,
        mu=0.7
    )


class Balancer:
    DEFAULT_REG1 = 0.5
    DEFAULT_REG2 = 0.001

    def __init__(self, H, init_alpha, device='cpu', dtype='float64'):
        """
        Does minimization of the objective function using Newton method.

        Parameters
        ----------
        H : ndarray of shape [n_vectors, n_classes]
            Matrix of unique binary vectors lambda_i
        init_alpha : ndarray of shape [n_vectors]
            Vector of initial alpha parameters.
        """
        self._device = device
        self._dtype = dtype
        self._dtype_torch = torch.float64 if dtype == 'float64' else torch.float32

        H = np.asarray(H, dtype=dtype)
        init_alpha = np.asarray(init_alpha, dtype=dtype).reshape(1, -1)
        # [1, n_vectors] * [n_vectors, n_classes] = [1, n_classes] == pi
        assert len(H.shape) == 2
        assert H.shape[0] == init_alpha.shape[1]
        self._H = torch.tensor(H, dtype=self._dtype_torch)
        self._n_vectors = H.shape[0]
        self._n_classes = H.shape[1]

        self._init_alpha_np = init_alpha
        self._init_alpha = torch.tensor(init_alpha, dtype=self._dtype_torch)
        self._reg_scale1 = 1e-4
        self._reg_scale2 = 1e-4
        self._rnd = 0.0

    def to_tensor(self, val):
        val = np.asarray(val, self._dtype).reshape(-1)
        val = torch.tensor(val, dtype=self._dtype_torch, requires_grad=True)
        val.to(self._device)
        return val

    def set_reg_scales(self, reg1: float, reg2: float):
        self._reg_scale1 = torch.tensor(reg1, dtype=self._dtype_torch)
        self._reg_scale2 = torch.tensor(reg2, dtype=self._dtype_torch)

    def set_rnd(self, rnd: float):
        # relative number of duplicates
        self._rnd = torch.tensor(rnd, dtype=self._dtype_torch)

    def set_device(self, device: str):
        self._device = device

    def compute_oversampling_budget(self, alpha):
        alpha = np.asarray(alpha, dtype=self._dtype).reshape(-1)
        alpha_init = self._init_alpha_np.reshape(-1)
        weights = alpha_init / np.sum(alpha_init)
        ratio = alpha / alpha_init
        return np.sum((ratio - 1.0) * weights)

    def loss(self, beta):
        alpha = self._init_alpha * torch.exp(beta)
        h_dist = alpha / torch.sum(alpha)
        class_frequencies = torch.matmul(h_dist, self._H)

        loss = -torch.log(class_frequencies)
        loss = torch.mean(loss)

        reg1 = self.regularization1(alpha)
        reg2 = self.regularization2(alpha)

        return loss + self._reg_scale1 * reg1 + self._reg_scale2 * reg2

    def regularization1(self, alpha):
        weights = self._init_alpha / torch.sum(self._init_alpha)
        ratio = alpha / self._init_alpha
        ratio = ratio / torch.min(ratio)
        reg = torch.sum((ratio - (1. + self._rnd)) * weights) ** 2
        return reg

    def regularization2(self, alpha):
        weights = self._init_alpha / torch.sum(self._init_alpha)
        ratio = alpha / self._init_alpha
        ratio = ratio / torch.min(ratio)
        rnd = torch.sum(ratio * weights)
        reg = torch.sum((ratio - rnd) ** 2 * weights)
        return reg

    def compute_gradient(self, params, is_alpha=True):
        params = np.asarray(params, dtype=self._dtype)
        if is_alpha:
            sigma = params / self._init_alpha_np
            beta = np.log(sigma)
        else:
            beta = params

        beta = self.to_tensor(beta)
        loss = self.loss(beta)
        loss.backward()
        return beta.grad.numpy()

    def compute_hessian(self, params, is_alpha=True):
        params = np.asarray(params, dtype=self._dtype)
        if is_alpha:
            sigma = params / self._init_alpha_np
            beta = np.log(sigma)
        else:
            beta = params

        beta = self.to_tensor(beta)
        hessian = torch.autograd.functional.hessian(self.loss, inputs=beta)
        return hessian.detach().numpy()

    def compute_loss(self, params, is_alpha=True):
        params = np.asarray(params, dtype=self._dtype)
        if is_alpha:
            sigma = params / self._init_alpha_np
            beta = np.log(sigma)
        else:
            beta = params

        beta = self.to_tensor(beta)
        loss = self.loss(beta)
        return loss.detach().numpy()

    def balance_scipy(self, rnd=0.0, reg1=DEFAULT_REG1, reg2=DEFAULT_REG2, method='Newton-CG', options=None):
        if minimize is None:
            raise ModuleNotFoundError('scipy is required for balance_scipy')
        self.set_reg_scales(reg1, reg2)
        self.set_rnd(rnd)
        loss = lambda x: self.compute_loss(x, is_alpha=False)
        grad = lambda x: self.compute_gradient(x, is_alpha=False)
        hess = lambda x: self.compute_hessian(x, is_alpha=False)
        beta = minimize(loss, x0=np.zeros_like(self._init_alpha_np), method=method, jac=grad, hess=hess,
                        options=options).x
        beta -= beta.min()
        return self._init_alpha_np * np.exp(beta)

    def balance(self, rnd=0.0, reg1=DEFAULT_REG1, reg2=DEFAULT_REG2, optimizer=None):
        if optimizer is None:
            optimizer = newton_method()
        self.set_reg_scales(reg1, reg2)
        self.set_rnd(rnd)
        loss = lambda x: self.compute_loss(x, is_alpha=False)
        grad = lambda x: self.compute_gradient(x, is_alpha=False)
        hess = lambda x: self.compute_hessian(x, is_alpha=False)
        beta = optimizer.optimize(
            x0=np.zeros_like(self._init_alpha_np), fn=loss, grad_fn=grad, hess_fn=hess)
        beta -= beta.min()
        return self._init_alpha_np * np.exp(beta)

    def balance_to_budget(
        self,
        oversampling_budget,
        rnd=0.0,
        reg2=DEFAULT_REG2,
        reg1_bounds=(1e-6, DEFAULT_REG1),
        max_expansions=32,
        max_iterations=32,
        budget_tolerance=1e-3,
        optimizer=None,
    ):
        if oversampling_budget < 0:
            raise ValueError('oversampling_budget must be non-negative')

        reg1_low, reg1_high = reg1_bounds
        if reg1_low <= 0 or reg1_high <= 0:
            raise ValueError('reg1_bounds must be strictly positive')
        if reg1_low >= reg1_high:
            raise ValueError('reg1_bounds must satisfy low < high')

        low_result = self._balance_for_reg1(reg1_low, rnd=rnd, reg2=reg2, optimizer=optimizer)
        high_result = self._balance_for_reg1(reg1_high, rnd=rnd, reg2=reg2, optimizer=optimizer)
        search_history = [
            {'reg1': float(reg1_low), 'oversampling_budget': float(low_result['oversampling_budget'])},
            {'reg1': float(reg1_high), 'oversampling_budget': float(high_result['oversampling_budget'])},
        ]

        for _ in range(max_expansions):
            if low_result['oversampling_budget'] + budget_tolerance < oversampling_budget:
                reg1_low /= 10.0
                low_result = self._balance_for_reg1(reg1_low, rnd=rnd, reg2=reg2, optimizer=optimizer)
                search_history.append({
                    'reg1': float(reg1_low),
                    'oversampling_budget': float(low_result['oversampling_budget']),
                })
                continue

            if high_result['oversampling_budget'] - budget_tolerance > oversampling_budget:
                reg1_high *= 10.0
                high_result = self._balance_for_reg1(reg1_high, rnd=rnd, reg2=reg2, optimizer=optimizer)
                search_history.append({
                    'reg1': float(reg1_high),
                    'oversampling_budget': float(high_result['oversampling_budget']),
                })
                continue

            break
        else:
            raise RuntimeError(
                'Could not bracket the requested oversampling budget with reg1_bounds: '
                f'low reg1={reg1_low}, OB={low_result["oversampling_budget"]}; '
                f'high reg1={reg1_high}, OB={high_result["oversampling_budget"]}'
            )

        if abs(low_result['oversampling_budget'] - oversampling_budget) <= budget_tolerance:
            low_result['search_history'] = search_history
            return low_result
        if abs(high_result['oversampling_budget'] - oversampling_budget) <= budget_tolerance:
            high_result['search_history'] = search_history
            return high_result

        mid_result = None
        reg1_mid = None
        for _ in range(max_iterations):
            reg1_mid = np.sqrt(reg1_low * reg1_high)
            mid_result = self._balance_for_reg1(reg1_mid, rnd=rnd, reg2=reg2, optimizer=optimizer)
            search_history.append({
                'reg1': float(reg1_mid),
                'oversampling_budget': float(mid_result['oversampling_budget']),
            })

            if abs(mid_result['oversampling_budget'] - oversampling_budget) <= budget_tolerance:
                mid_result['search_history'] = search_history
                return mid_result

            if mid_result['oversampling_budget'] > oversampling_budget:
                reg1_low = reg1_mid
            else:
                reg1_high = reg1_mid

        mid_result['search_history'] = search_history
        return mid_result

    def _balance_for_reg1(self, reg1, rnd=0.0, reg2=DEFAULT_REG2, optimizer=None):
        alpha = self.balance(rnd=rnd, reg1=reg1, reg2=reg2, optimizer=optimizer)
        alpha = np.asarray(alpha, dtype=self._dtype).reshape(-1)
        if not np.all(np.isfinite(alpha)):
            return {
                'reg1': float(reg1),
                'oversampling_budget': float('nan'),
                'alpha': alpha,
                'alpha_rounded': None,
                'pi': np.full(self._n_classes, np.nan, dtype=self._dtype),
            }
        pi = alpha.dot(self._H.cpu().numpy()) / np.sum(alpha)
        return {
            'reg1': float(reg1),
            'oversampling_budget': float(self.compute_oversampling_budget(alpha)),
            'alpha': alpha,
            'alpha_rounded': np.rint(alpha).astype(np.int64),
            'pi': pi,
        }
