"""Five empirical SCM variants. 2026-inspired adaptations, not reproductions."""
import numpy as np
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from scm_prx_models import SCMPrior


class SCMVariant(RegressorMixin, BaseEstimator):
    def __init__(self, config=None, seed=42, jobs=4, backend='xgboost', log_residual=False):
        self.config, self.seed, self.jobs = config, seed, jobs
        self.backend, self.log_residual = backend, log_residual

    def fit(self, x, y):
        y = np.asarray(y, dtype=float)
        self.prior_ = SCMPrior().fit(x, y)
        prior = self.prior_.predict(x)
        residual = np.log(y / prior) if self.log_residual else y - prior
        if self.backend == 'xgboost':
            from xgboost import XGBRegressor
            learner = XGBRegressor(**dict(self.config or {}), random_state=self.seed,
                                   n_jobs=self.jobs, objective='reg:squarederror', tree_method='hist')
        elif self.backend == 'catboost':
            from catboost import CatBoostRegressor
            learner = CatBoostRegressor(**dict(self.config or {}), random_seed=self.seed,
                                       thread_count=self.jobs, loss_function='RMSE',
                                       verbose=False, allow_writing_files=False)
        else:
            raise ValueError('Unknown residual backend.')
        self.residual_ = TransformedTargetRegressor(regressor=learner, transformer=StandardScaler())
        self.residual_.fit(x, residual)
        # No fitted-on-validation smearing correction; MPa loss selects log variant configs.
        return self

    def predict(self, x):
        prior, residual = self.prior_.predict(x), self.residual_.predict(x)
        return np.exp(np.clip(np.log(prior) + residual, -15, 15)) if self.log_residual else prior + residual


class SCMFusion(RegressorMixin, BaseEstimator):
    """Simplex weights learned from group-OOF predictions inside the fit partition.

    Every OOF submodel refits its own prior. Final base models refit all fit data.
    Convex fusion is an adaptation of heterogeneous residual fusion, not CADAE.
    """
    def __init__(self, config=None, cat_config=None, seed=42, jobs=4, folds=3):
        self.config, self.cat_config = config, cat_config
        self.seed, self.jobs, self.folds = seed, jobs, folds

    def bases(self):
        return [SCMVariant(self.config, self.seed, self.jobs),
                SCMVariant(self.cat_config, self.seed, self.jobs, backend='catboost')]

    def fit(self, x, y, groups=None):
        if groups is None or len(np.unique(groups)) < self.folds:
            raise ValueError('Fusion requires enough explicitly provided independent groups.')
        x, y, groups = np.asarray(x), np.asarray(y), np.asarray(groups)
        oof = np.full((len(y), 2), np.nan)
        self.fit_audit_ = []
        for fit, val in GroupKFold(n_splits=self.folds).split(x, y, groups):
            assert set(groups[fit]).isdisjoint(groups[val])
            self.fit_audit_.append({'fit_groups': np.unique(groups[fit]).tolist(),
                                    'validation_groups': np.unique(groups[val]).tolist()})
            for j, base in enumerate(self.bases()):
                oof[val, j] = base.fit(x[fit], y[fit]).predict(x[val])
        if not np.isfinite(oof).all():
            raise FloatingPointError('Incomplete fusion OOF predictions.')
        scale2 = max(float(np.var(y)), 1.0)
        def objective(w):
            return np.mean((y - oof @ w) ** 2) / scale2 + 0.01 * np.sum((w - 0.5) ** 2)
        result = minimize(objective, np.full(2, 0.5), method='SLSQP',
                          bounds=[(0, 1)] * 2,
                          constraints={'type': 'eq', 'fun': lambda w: w.sum() - 1},
                          options={'ftol': 1e-10, 'maxiter': 500})
        if not result.success:
            raise RuntimeError('Convex fusion fitting failed: ' + result.message)
        self.weights_ = result.x
        self.oof_ = oof
        self.models_ = [base.fit(x, y) for base in self.bases()]
        return self

    def predict(self, x):
        return np.column_stack([m.predict(x) for m in self.models_]) @ self.weights_


def build_network(features, width, dropout):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(features, width), nn.GELU(), nn.Dropout(dropout),
                         nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout),
                         nn.Linear(width, 1))


class SCMNeural(RegressorMixin, BaseEstimator):
    """Small regularized neural residual; all early stopping remains fit-internal.

    The penalty acts on the predicted MPa residual divided by train residual SD,
    and is annealed from lambda to 0.1*lambda. No total-model monotonicity claim.
    A group-disjoint internal split picks epochs, then all components are refit
    on the entire fit partition for that fixed number of epochs.
    """
    def __init__(self, config=None, seed=42, device='cpu', max_epochs=400, patience=35, jobs=4):
        self.config, self.seed, self.device = config, seed, device
        self.max_epochs, self.patience, self.jobs = max_epochs, patience, jobs

    def resolved_device(self):
        import torch
        if self.device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable. Use --device cpu or fix PyTorch CUDA installation.')
        return self.device

    def fit_components(self, x, y):
        prior = SCMPrior().fit(x, y)
        scaler = StandardScaler().fit(x)
        residual = np.asarray(y) - prior.predict(x)
        scale = max(float(np.std(residual)), 1.0)
        return prior, scaler, scale

    def run(self, x, y, components, epochs, validation=None):
        import torch
        torch.set_num_threads(self.jobs)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        # cuBLAS GEMMs may vary across devices; record device; don't promise bitwise CPU/GPU identity.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        device = self.resolved_device()
        cfg = dict(self.config or {})
        prior, scaler, scale = components
        net = build_network(x.shape[1], cfg.get('width', 32), cfg.get('dropout', 0.1)).to(device)
        xx = torch.tensor(scaler.transform(x), dtype=torch.float32, device=device)
        yy = torch.tensor((y - prior.predict(x)) / scale, dtype=torch.float32, device=device)
        if validation is not None:
            vx, vy = validation
            vxx = torch.tensor(scaler.transform(vx), dtype=torch.float32, device=device)
            vprior = prior.predict(vx)
        optimizer = torch.optim.AdamW(net.parameters(), lr=cfg.get('learning_rate', 0.001),
                                      weight_decay=cfg.get('weight_decay', 0.0001))
        generator = torch.Generator(device='cpu').manual_seed(self.seed + 739)
        best, chosen, stale = np.inf, 1, 0
        for epoch in range(epochs):
            net.train()
            order = torch.randperm(len(x), generator=generator).numpy()
            # Use the fixed max-epoch schedule also in the final, shorter refit.
            penalty = cfg.get('residual_penalty', 0.001) * (1 - 0.9 * epoch / max(self.max_epochs - 1, 1))
            for start in range(0, len(x), 64):
                ids = torch.tensor(order[start:start + 64], dtype=torch.long, device=device)
                output = net(xx[ids]).squeeze(-1)
                loss = ((output - yy[ids]) ** 2).mean() + penalty * (output ** 2).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite neural loss.')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                optimizer.step()
            if validation is not None:
                net.eval()
                with torch.no_grad():
                    vp = vprior + scale * net(vxx).squeeze(-1).cpu().numpy()
                mse = float(np.mean((vy - vp) ** 2))
                if mse < best - 1e-7:
                    best, chosen, stale = mse, epoch + 1, 0
                else:
                    stale += 1
                if stale >= self.patience:
                    break
        state = {key: value.detach().cpu().numpy().copy() for key, value in net.state_dict().items()}
        return state, chosen

    def fit(self, x, y, groups=None):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if groups is None or len(np.unique(groups)) < 3:
            raise ValueError('Neural early stopping requires at least three independent groups.')
        groups = np.asarray(groups)
        fit, val = next(GroupShuffleSplit(n_splits=1, test_size=0.15,
                                          random_state=self.seed + 211).split(x, y, groups))
        assert set(groups[fit]).isdisjoint(groups[val])
        self.early_stop_audit_ = {'fit_groups': np.unique(groups[fit]).tolist(),
                                  'validation_groups': np.unique(groups[val]).tolist()}
        components = self.fit_components(x[fit], y[fit])
        _, self.chosen_epochs_ = self.run(x[fit], y[fit], components, self.max_epochs,
                                          validation=(x[val], y[val]))
        self.prior_, self.scaler_, self.residual_scale_ = self.fit_components(x, y)
        self.state_, _ = self.run(x, y, (self.prior_, self.scaler_, self.residual_scale_),
                                  self.chosen_epochs_)
        return self

    def predict(self, x):
        import torch
        cfg = dict(self.config or {})
        x = np.asarray(x, dtype=float)
        net = build_network(x.shape[1], cfg.get('width', 32), cfg.get('dropout', 0.1))
        net.load_state_dict({key: torch.tensor(value) for key, value in self.state_.items()})
        net = net.to(self.resolved_device()).eval()
        with torch.no_grad():
            xx = torch.tensor(self.scaler_.transform(x), dtype=torch.float32, device=self.resolved_device())
            residual = net(xx).squeeze(-1).cpu().numpy() * self.residual_scale_
        return self.prior_.predict(x) + residual
