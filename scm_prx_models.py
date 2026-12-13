"""SCM-PRX candidate models; no assertion of novelty or superior accuracy."""
import numpy as np
from scipy.optimize import lsq_linear
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler


def prior_design(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] < 8:
        raise ValueError('Expected the eight original composition columns first.')
    binder = x[:, 0] + x[:, 4] + x[:, 5] + x[:, 6]
    if np.any(binder <= 0) or not np.isfinite(x).all():
        raise ValueError('Invalid composition or total binder.')
    return np.column_stack([np.ones(len(x)), -x[:, 1] / binder,
                            x[:, 4] / binder, x[:, 5] / binder, x[:, 6] / binder])


class SCMPrior(RegressorMixin, BaseEstimator):
    """Constrained log-linear empirical prior, fitted only on fit-part labels.

    log(f) = a0 - a1 W/B + a2 FA/B + a3 SF/B + a4 GGBFS/B, a1 >= 0.
    Ridge penalty is fixed at 0.01 and excludes the intercept. No age,
    chemical reactivity, or source information is inferred from missing data.
    The monotonicity applies to the prior, not the residual-corrected model.
    """
    def __init__(self, alpha=0.01):
        self.alpha = alpha

    def fit(self, x, y):
        a = prior_design(x)
        y = np.asarray(y, dtype=float)
        if np.any(y <= 0) or not np.isfinite(y).all():
            raise ValueError('The empirical prior requires positive finite strength.')
        penalty = np.eye(a.shape[1]) * np.sqrt(self.alpha)
        penalty[0, 0] = 0
        lower = np.array([-np.inf, 0, -np.inf, -np.inf, -np.inf])
        solution = lsq_linear(np.vstack([a, penalty]),
                              np.concatenate([np.log(y), np.zeros(a.shape[1])]),
                              bounds=(lower, np.full(a.shape[1], np.inf)))
        if not solution.success:
            raise RuntimeError('Constrained prior fit failed: ' + solution.message)
        self.coef_ = solution.x
        self.n_features_in_ = np.asarray(x).shape[1]
        return self

    def predict(self, x):
        # Guard numerical overflow; this is not an extrapolation guarantee.
        return np.exp(np.clip(prior_design(x) @ self.coef_, -15, 15))


class SCMResidual(RegressorMixin, BaseEstimator):
    """Empirical prior plus a weighted XGBoost correction in MPa."""
    def __init__(self, config=None, correction_weight=1.0, seed=42, jobs=4):
        self.config = config
        self.correction_weight = correction_weight
        self.seed = seed
        self.jobs = jobs

    def fit(self, x, y):
        from xgboost import XGBRegressor
        self.prior_ = SCMPrior().fit(x, y)
        residual = np.asarray(y) - self.prior_.predict(x)
        self.residual_ = TransformedTargetRegressor(
            regressor=XGBRegressor(**dict(self.config or {}), random_state=self.seed,
                                   n_jobs=self.jobs, objective='reg:squarederror',
                                   tree_method='hist'),
            transformer=StandardScaler())
        self.residual_.fit(x, residual)
        return self

    def predict(self, x):
        # No silent clipping of final predictions; implausible values are audited.
        return self.prior_.predict(x) + self.correction_weight * self.residual_.predict(x)


class ApplicabilityDomain:
    """Training-only standardized raw-composition nearest-group distance.

    The threshold is the prespecified 95th percentile of each training row's
    nearest distance to a different group. It is a screening heuristic.
    """
    def fit(self, x, groups):
        from sklearn.metrics import pairwise_distances
        x = np.asarray(x)[:, :8]
        groups = np.asarray(groups)
        self.scaler_ = StandardScaler().fit(x)
        self.reference_ = self.scaler_.transform(x)
        distance = pairwise_distances(self.reference_)
        distance[groups[:, None] == groups[None, :]] = np.inf
        nearest = distance.min(axis=1)
        if not np.isfinite(nearest).all():
            raise ValueError('Applicability domain needs at least two independent groups.')
        self.threshold_ = float(np.quantile(nearest, 0.95, method='higher'))
        return self

    def distance(self, x):
        from sklearn.metrics import pairwise_distances
        return pairwise_distances(self.scaler_.transform(np.asarray(x)[:, :8]),
                                  self.reference_).min(axis=1)

    def accepted(self, x):
        return self.distance(x) <= self.threshold_ + 1e-12


def group_conformal_quantile(scores, groups, alpha):
    """Finite-sample corrected order statistic of per-group maximum scores.

    Exchangeable independent groups are the calibration units. This does not
    give conditional coverage after domain filtering, under distribution shift,
    or for candidates adaptively selected by an inverse-design optimizer.
    """
    scores = np.asarray(scores, dtype=float)
    groups = np.asarray(groups)
    maxima = np.array([scores[groups == group].max() for group in np.unique(groups)])
    n = len(maxima)
    if not 0 < alpha < 1 or not np.isfinite(maxima).all():
        raise ValueError('Invalid conformal scores or alpha.')
    order = int(np.ceil((n + 1) * (1 - alpha)))
    if order > n:
        raise ValueError(f'{n} calibration groups insufficient for alpha={alpha}. Increase calibration groups.')
    return float(np.sort(maxima)[order - 1]), n
