"""Four inspectable adapter components; no change to pretrained Transformer layers."""
import numpy as np
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge


def composition_features(raw, enabled=True):
    raw = np.asarray(raw, float)
    if raw.ndim != 2 or raw.shape[1] != 8 or not np.isfinite(raw).all():
        raise ValueError('Expected finite eight-column recipes.')
    b = raw[:, 0] + raw[:, 4:7].sum(axis=1)
    a = raw[:, 2:4].sum(axis=1)
    if (raw < 0).any() or (raw[:, :2] <= 0).any() or (a <= 0).any():
        raise ValueError('Invalid recipe components.')
    if not enabled:
        return raw.copy()
    # B1: measured composition descriptors; no inferred age/reactivity/densities.
    wb = raw[:, 1] / b
    fractions = raw[:, [0, 4, 5, 6, 7]] / b[:, None]
    scm = fractions[:, 1:4].sum(axis=1)
    return np.column_stack([raw, b, wb, fractions, scm, raw[:, 3]/a,
        np.log1p(b), np.log(wb), np.log1p(100*fractions[:, 1:4]),
        fractions[:, 1:4]*wb[:, None], (raw[:, 4:7] > 0).astype(float)])


class GroupMemory:
    """B2: group-balanced neighbours of honest cross-fitted residuals."""
    def __init__(self, composition=True, scales=(8, 32)):
        self.composition, self.scales = composition, tuple(scales)

    def fit(self, raw, residual, groups):
        raw, residual, groups = np.asarray(raw), np.asarray(residual), np.asarray(groups)
        self.groups_ = np.unique(groups)
        if len(self.groups_) < 2:
            raise ValueError('Retrieval needs two or more independent groups.')
        self.centres_ = np.vstack([raw[groups == g].mean(axis=0) for g in self.groups_])
        self.errors_ = np.array([residual[groups == g].mean() for g in self.groups_])
        features = composition_features(self.centres_, self.composition)
        self.scaler_ = StandardScaler().fit(features)
        self.reference_ = self.scaler_.transform(features)
        distance = pairwise_distances(self.reference_)
        np.fill_diagonal(distance, np.inf)
        self.threshold_ = max(float(np.quantile(distance.min(axis=1), .95, method='higher')), 1e-6)
        return self

    def features(self, raw, excluded_groups=None):
        features = composition_features(raw, self.composition)
        d = pairwise_distances(self.scaler_.transform(features), self.reference_)
        if excluded_groups is not None:
            d[np.asarray(excluded_groups)[:, None] == self.groups_[None, :]] = np.inf
        nearest = np.min(d, axis=1)
        if not np.isfinite(nearest).all():
            raise ValueError('No eligible independent neighbour.')
        order = np.argsort(d, axis=1)
        result = []
        for k in self.scales:
            idx = order[:, :min(k, d.shape[1])]
            dist = np.take_along_axis(d, idx, axis=1)
            weights = np.where(np.isfinite(dist), 1/(dist+1e-6), 0.)
            weights /= weights.sum(axis=1, keepdims=True)
            err = self.errors_[idx]
            mean = np.sum(weights*err, axis=1)
            std = np.sqrt(np.maximum(np.sum(weights*(err-mean[:, None])**2, axis=1), 0))
            result.extend([mean, std])
        return np.column_stack(result+[nearest, nearest/self.threshold_])

    def attenuation(self, raw):
        d = pairwise_distances(self.scaler_.transform(composition_features(raw, self.composition)), self.reference_).min(axis=1)
        return np.exp(-np.maximum(d/self.threshold_-1, 0))


class ResidualHead:
    """B3: nonlinear small-data expert, compared with the same-feature ridge head."""
    def __init__(self, nonlinear=True, seed=42, smoke=False):
        self.nonlinear, self.seed, self.smoke = nonlinear, seed, smoke

    def fit(self, features, residual):
        features, residual = np.asarray(features), np.asarray(residual, float)
        self.scaler_ = StandardScaler().fit(features)
        self.target_scale_ = max(float(np.std(residual)), 1.)
        self.target_mean_ = float(np.mean(residual))
        target = (residual-self.target_mean_)/self.target_scale_
        self.model_ = (HistGradientBoostingRegressor(max_iter=12 if self.smoke else 200,
            learning_rate=.05, max_leaf_nodes=7, min_samples_leaf=15, l2_regularization=5.,
            early_stopping=False, random_state=self.seed) if self.nonlinear else Ridge(alpha=10.))
        self.model_.fit(self.scaler_.transform(features), target)
        return self

    def predict(self, features):
        return self.target_mean_+self.target_scale_*self.model_.predict(self.scaler_.transform(features))


class DistanceGate:
    """B4: bounded shrinkage selected on a private group-disjoint gate holdout."""
    def fit(self, base, correction, actual, attenuation):
        base, correction, actual = map(lambda a: np.asarray(a, float), [base, correction, actual])
        c = correction*np.asarray(attenuation, float)
        # Fixed 0.01 normalized regularization, not selected on outer/test scores.
        penalty = .01*max(float(np.var(actual)), 1.)*len(actual)
        self.alpha_ = float(np.clip(np.dot(c, actual-base)/(np.dot(c, c)+penalty), 0, 1))
        return self

    def apply(self, base, correction, attenuation):
        return np.asarray(base)+self.alpha_*np.asarray(attenuation)*np.asarray(correction)
