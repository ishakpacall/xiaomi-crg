"""Fit-part-only empirical priors; no inferred age or chemical measurements."""
import numpy as np
from scipy.optimize import least_squares, lsq_linear
from sklearn.base import BaseEstimator, RegressorMixin
from scm_prx_models import SCMPrior


def composition(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] < 8 or not np.isfinite(x).all():
        raise ValueError('Expected finite raw composition columns first.')
    if (x[:, :8] < 0).any() or (x[:, :2] <= 0).any():
        raise ValueError('Nonnegative quantities and positive cement/water required.')
    b = x[:, 0] + x[:, 4:7].sum(axis=1)
    return x, b, x[:, 1] / b, x[:, 4:7] / b[:, None], x[:, 7] / b


def positive_target(y):
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError('Strength must be positive and finite.')
    return np.log(y)


class EffectiveBinderPrior(RegressorMixin, BaseEstimator):
    """log f = a - p log(W/B_eff) + b SP/B; empirical fitted efficiencies.

    B_eff = C + k_FA FA + k_SF SF + k_GG GGBFS. These k values are predictive
    coefficients, not measured chemical activity. Fixed 28-day data only.
    """
    def __init__(self, alpha=0.01):
        self.alpha = alpha

    def fit(self, x, y):
        x, binder, wb, scm, sp = composition(x)
        logy = positive_target(y)
        anchor = np.array([0., 2., 1., 1., 1., 0.])
        start = anchor.copy()
        start[0] = np.mean(logy + 2 * np.log(wb))
        def residual(theta):
            pred = self.log_predict(x, theta)
            penalty = np.sqrt(self.alpha) * (theta[1:] - anchor[1:])
            return np.r_[pred - logy, penalty]
        result = least_squares(residual, start,
                               bounds=([-15, .1, .1, .2, .1, -100],
                                       [15, 4, 1.2, 2, 1.2, 100]),
                               max_nfev=1000, ftol=1e-9, xtol=1e-9, gtol=1e-9)
        if not result.success:
            raise RuntimeError('Effective binder fit: ' + result.message)
        self.coef_ = result.x
        self.n_features_in_ = x.shape[1]
        return self

    def log_predict(self, x, theta):
        x, binder, wb, scm, sp = composition(x)
        effective = x[:, 0] + x[:, 4:7] @ theta[2:5]
        return theta[0] - theta[1] * np.log(x[:, 1] / effective) + theta[5] * sp

    def predict(self, x):
        return np.exp(np.clip(self.log_predict(x, self.coef_), -15, 15))


class MonotoneSplinePrior(RegressorMixin, BaseEstimator):
    """Negative linear/hinge WB terms plus quadratic SCM fractions and SP/B.

    Train-only knots at WB quartiles. Nonnegative water-term coefficients
    enforce decreasing prior strength in WB holding other ratios fixed.
    The residual-corrected total prediction has no monotonicity constraint.
    """
    def __init__(self, alpha=0.01):
        self.alpha = alpha

    def design(self, x):
        _, _, wb, s, sp = composition(x)
        water = np.column_stack([-wb] + [-np.maximum(wb - k, 0) for k in self.knots_])
        interactions = np.column_stack([s[:, 0]*s[:, 1], s[:, 0]*s[:, 2], s[:, 1]*s[:, 2]])
        return np.column_stack([np.ones(len(wb)), water, s, s*s, interactions, sp])

    def fit(self, x, y):
        _, _, wb, _, _ = composition(x)
        self.knots_ = np.unique(np.quantile(wb, [.25, .5, .75]))
        a = self.design(x)
        self.column_scale_ = np.maximum(a.std(axis=0), 1e-3)
        self.column_scale_[0] = 1
        a = a / self.column_scale_
        penalty = np.eye(a.shape[1]) * np.sqrt(self.alpha)
        penalty[0, 0] = 0
        lower = np.full(a.shape[1], -np.inf)
        lower[1:2+len(self.knots_)] = 0
        solution = lsq_linear(np.vstack([a, penalty]),
                              np.r_[positive_target(y), np.zeros(a.shape[1])],
                              bounds=(lower, np.full(a.shape[1], np.inf)))
        if not solution.success:
            raise RuntimeError('Spline prior fit: ' + solution.message)
        self.coef_ = solution.x
        self.n_features_in_ = np.asarray(x).shape[1]
        return self

    def predict(self, x):
        return np.exp(np.clip((self.design(x) / self.column_scale_) @ self.coef_, -15, 15))


def make_prior(kind, alpha=0.01):
    if kind == 'linear':
        return SCMPrior(alpha=alpha)
    if kind == 'effective':
        return EffectiveBinderPrior(alpha=alpha)
    if kind == 'spline':
        return MonotoneSplinePrior(alpha=alpha)
    raise ValueError('Unknown prior: ' + str(kind))
