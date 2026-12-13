"""SCM residual adapters for six documented 2026 architectures."""
import scm_bootstrap
from pathlib import Path
import hashlib
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler, RobustScaler
from scm_v2_models import SCMVariant, SCMFusion, SCMNeural, build_network
from scm_2026_priors import make_prior

SWIFT_SHA256 = '16e324177be2ab9e2bac15e5edf7867329e6595e134a5c4c9b6d79d3b657b363'
SWIFT_CACHE = {}


def swift_checkpoint(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError('TabSwift checkpoint missing. Run python prepare_scm_2026.py first.')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SWIFT_SHA256:
        raise ValueError('TabSwift checkpoint SHA256 mismatch; refusing changed weights.')
    return path


def swift_model(path, device):
    import torch
    from scm_swift_vendor.tabswift import TabSwift
    key = (str(Path(path).resolve()), device)
    if key not in SWIFT_CACHE:
        verified = swift_checkpoint(path)
        checkpoint = torch.load(verified, map_location='cpu', weights_only=True)
        model = TabSwift(**checkpoint['config'])
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        SWIFT_CACHE[key] = model.to(device).eval().requires_grad_(False)
    return SWIFT_CACHE[key]


class AdvancedResidual(SCMVariant):
    def __init__(self, config=None, seed=42, jobs=4, backend='xgboost',
                 prior_kind='spline', prior_alpha=.01):
        super().__init__(config, seed, jobs, backend, False)
        self.prior_kind, self.prior_alpha = prior_kind, prior_alpha

    def fit(self, x, y):
        self.prior_ = make_prior(self.prior_kind, self.prior_alpha).fit(x, y)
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
        self.residual_.fit(x, np.asarray(y) - self.prior_.predict(x))
        return self


class AdvancedFusion(SCMFusion):
    def __init__(self, config=None, cat_config=None, seed=42, jobs=4, folds=3,
                 prior_kind='spline', prior_alpha=.01):
        super().__init__(config, cat_config, seed, jobs, folds)
        self.prior_kind, self.prior_alpha = prior_kind, prior_alpha

    def bases(self):
        return [AdvancedResidual(self.config, self.seed, self.jobs, 'xgboost', self.prior_kind, self.prior_alpha),
                AdvancedResidual(self.cat_config, self.seed, self.jobs, 'catboost', self.prior_kind, self.prior_alpha)]


class AdvancedNeural(SCMNeural):
    def __init__(self, config=None, seed=42, device='cpu', max_epochs=400, patience=35,
                 jobs=4, architecture='mlp', prior_alpha=.01):
        super().__init__(config, seed, device, max_epochs, patience, jobs)
        self.architecture, self.prior_alpha = architecture, prior_alpha

    def network(self, features, scaler=None):
        cfg = dict(self.config or {})
        if self.architecture == 'mlp':
            return build_network(features, cfg.get('width', 32), cfg.get('dropout', .1))
        if self.architecture == 'ple':
            from scm_2026_network import GuidedPLENetwork
            return GuidedPLENetwork(scaler.ple_bins_, scaler.ple_active_,
                                    cfg.get('d_embedding', 8), cfg.get('width', 64),
                                    cfg.get('breakpoint_dropout', .1), cfg.get('dropout', .1))
        raise ValueError('Unknown architecture.')

    def fit_components(self, x, y):
        prior = make_prior('spline', self.prior_alpha).fit(x, y)
        scaler = StandardScaler().fit(x)
        residual = np.asarray(y) - prior.predict(x)
        scale = max(float(np.std(residual)), 1.)
        if self.architecture == 'ple':
            import torch
            from gbdt_guided_piecewise_linear_embeddings_preprocessing import compute_bins
            cfg = dict(self.config or {})
            scaled = scaler.transform(x).astype('float32')
            active = np.flatnonzero(np.ptp(scaled, axis=0) > 1e-7)
            if not len(active):
                raise ValueError('PLE requires at least one nonconstant fit feature.')
            bins = compute_bins(torch.from_numpy(scaled[:, active]),
                                torch.tensor(residual / scale, dtype=torch.float32),
                                n_breakpoints=cfg.get('n_breakpoints', 32), task='regression',
                                method='xgb', cache=False,
                                gbdt_kwargs={'n_estimators': cfg.get('bin_trees', 32),
                                             'max_depth': 3, 'random_state': self.seed,
                                             'n_jobs': self.jobs})
            scaler.ple_active_ = active
            scaler.ple_bins_ = [v.detach().cpu().numpy().copy() for v in bins]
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
        net = self.network(x.shape[1], scaler).to(device)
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

    def predict(self, x):
        import torch
        x = np.asarray(x, dtype=float)
        net = self.network(x.shape[1], self.scaler_)
        net.load_state_dict({key: torch.tensor(value) for key, value in self.state_.items()})
        net = net.to(self.resolved_device()).eval()
        with torch.no_grad():
            xx = torch.tensor(self.scaler_.transform(x), dtype=torch.float32, device=self.resolved_device())
            residual = net(xx).squeeze(-1).cpu().numpy() * self.residual_scale_
        return self.prior_.predict(x) + residual


class TabSwiftResidual(RegressorMixin, BaseEstimator):
    """Frozen official TabSwift regression core; fit-only context and scalers.

    A local residual adapter, not upstream sklearn wrapper/preprocessing.
    In-context inference, no gradient fine tuning. No validation/test labels
    are provided to the pretrained model. Saved context contains fit data.
    """
    def __init__(self, config=None, seed=42, device='cpu', jobs=4,
                 checkpoint='model_cache/swift.ckpt', prior_alpha=.01):
        self.config, self.seed, self.device, self.jobs = config, seed, device, jobs
        self.checkpoint, self.prior_alpha = checkpoint, prior_alpha

    def fit(self, x, y):
        import torch
        if self.device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable.')
        swift_model(self.checkpoint, self.device)
        x, y = np.asarray(x, float), np.asarray(y, float)
        self.prior_ = make_prior('spline', self.prior_alpha).fit(x, y)
        self.scaler_ = (RobustScaler() if (self.config or {}).get('robust', False) else StandardScaler()).fit(x)
        self.target_ = StandardScaler().fit((y - self.prior_.predict(x)).reshape(-1, 1))
        self.context_x_ = self.scaler_.transform(x).astype('float32')
        self.context_y_ = self.target_.transform((y - self.prior_.predict(x)).reshape(-1, 1)).ravel().astype('float32')
        self.n_features_in_ = x.shape[1]
        rng = np.random.default_rng(self.seed)
        views = int((self.config or {}).get('views', 1))
        self.feature_orders_ = [np.arange(x.shape[1])] + [rng.permutation(x.shape[1]) for _ in range(views - 1)]
        self.row_orders_ = [rng.permutation(len(y)) for _ in range(views)]
        return self

    def predict(self, x):
        import torch
        torch.set_num_threads(self.jobs)
        x = np.asarray(x, float)
        if not len(x):
            return np.empty(0)
        query = self.scaler_.transform(x).astype('float32')
        model = swift_model(self.checkpoint, self.device)
        all_views = []
        batch = int((self.config or {}).get('query_batch', 64))
        for columns, rows in zip(self.feature_orders_, self.row_orders_):
            train = self.context_x_[rows][:, columns]
            labels = torch.tensor(self.context_y_[rows][None], device=self.device)
            parts = []
            for start in range(0, len(x), batch):
                table = np.vstack([train, query[start:start+batch][:, columns]])
                xx = torch.tensor(table[None], device=self.device)
                with torch.inference_mode():
                    pred = model(xx, labels, device=self.device, use_amp=False, if_regression=True)
                parts.append(pred.detach().cpu().numpy().reshape(-1))
            all_views.append(np.concatenate(parts))
        standardized = np.mean(all_views, axis=0)
        residual = self.target_.inverse_transform(standardized.reshape(-1, 1)).ravel()
        return self.prior_.predict(x) + residual
