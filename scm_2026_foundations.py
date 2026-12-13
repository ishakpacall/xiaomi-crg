"""Fit-only SCM residual adapters; official pretrained cores, local protocol.

Mitra is zero-shot inference of its released core, not the upstream fine-tuning
benchmark. All context/target transforms use fit labels only. Runtime modules
are rebuilt after loading; saved estimators contain no duplicated weight files.
"""
import scm_bootstrap
from dataclasses import replace
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import StandardScaler, RobustScaler
from scm_2026_priors import make_prior
from scm_checkpoints import checkpoint

class FoundationResidual(RegressorMixin, BaseEstimator):
    def __init__(self, backend='tabicl', config=None, seed=42, device='cpu', jobs=4,
                 checkpoint_root='model_cache', prior_alpha=.01):
        self.backend, self.config, self.seed = backend, config, seed
        self.device, self.jobs = device, jobs
        self.checkpoint_root, self.prior_alpha = checkpoint_root, prior_alpha

    def fit(self, x, y):
        import torch
        if self.device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable.')
        checkpoint(self.backend, self.checkpoint_root)
        x, y = np.asarray(x, float), np.asarray(y, float)
        if x.ndim != 2 or len(x) != len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('Finite fit features and targets are required.')
        self.prior_ = make_prior('spline', self.prior_alpha).fit(x, y)
        self.scaler_ = (RobustScaler() if (self.config or {}).get('robust', False) else StandardScaler()).fit(x)
        residual = y - self.prior_.predict(x)
        self.target_ = StandardScaler().fit(residual.reshape(-1, 1))
        self.context_x_ = self.scaler_.transform(x).astype('float32')
        self.context_y_ = self.target_.transform(residual.reshape(-1, 1)).ravel().astype('float32')
        self.n_features_in_ = x.shape[1]
        self._runtime_ = None
        return self

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop('_runtime_', None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._runtime_ = None

    def runtime(self):
        import torch
        torch.set_num_threads(self.jobs)
        if self._runtime_ is not None:
            return self._runtime_
        cfg = dict(self.config or {})
        views = int(cfg.get('views', 1))
        path = checkpoint(self.backend, self.checkpoint_root)
        if self.backend in ['tabicl', 'xiaomi']:
            if self.backend == 'tabicl':
                from tabicl import TabICLRegressor as Learner
                extra = {}
            else:
                from tabldm import TabLDMRegressor as Learner
                extra = dict(enhance_candidates=False, validation=False,
                             n_quantile_estimators=0, n_svd_ens_estimators=0,
                             enable_high_kurtosis_target_ensemble=False)
            learner = Learner(n_estimators=views, norm_methods=['none'], batch_size=1,
                              kv_cache=False, model_path=path, allow_auto_download=False,
                              device=self.device, use_amp=False, use_fa3=False,
                              offload_mode='auto', random_state=self.seed,
                              n_jobs=self.jobs, **extra)
            learner.fit(self.context_x_.copy(), self.context_y_.copy())
        elif self.backend == 'exaone':
            from exaonetabular import EXAONETabularRegressor
            from exaonetabular.presets import released_manifest
            manifest = released_manifest('regression')
            manifest = replace(manifest,
                               regression=replace(manifest.regression, n_svd=0,
                                                  svd_split=False, member_weighting='uniform'),
                               runtime=replace(manifest.runtime, query_batch_limit=64))
            learner = EXAONETabularRegressor.from_pretrained(
                weights=str(path), device=self.device, compute_dtype='float32',
                ensemble_count=views, seed=self.seed, manifest=manifest)
            # Outer checkpoint() already validates the pinned full-file SHA-256.
            learner.fit(self.context_x_.copy(), self.context_y_.copy())
        elif self.backend == 'mitra':
            import scm_mitra_vendor._internal.models.tab2d as core
            # Explicit pure PyTorch SDPA; no FlashAttention or compiled extension.
            core.FLASH_ATTN_AVAILABLE = False
            learner = core.Tab2D.from_pretrained(str(path.parent), device=self.device)
            # SCM_MITRA_DEVICE_FIX_V1: loading a state_dict does not move modules.
            learner = learner.to(self.device).eval().requires_grad_(False)
        else:
            raise ValueError('Unknown foundation backend: ' + self.backend)
        self._runtime_ = learner
        return learner

    def mitra_predict(self, query, model):
        import torch
        cfg = dict(self.config or {})
        batch = int(cfg.get('query_batch', 64))
        rng = np.random.default_rng(self.seed)
        views = int(cfg.get('views', 1))
        ymin, ymax = float(self.context_y_.min()), float(self.context_y_.max())
        span = max(ymax - ymin, 1e-8)
        bins = torch.linspace(-.5, 1.5, model.dim_output + 1, device=self.device)
        target = torch.tensor((self.context_y_ - ymin) / span, device=self.device)
        labels = (torch.bucketize(target.contiguous(), bins) - 1).clamp(0, model.dim_output-1).long()
        centers = (bins[1:] + bins[:-1]) / 2
        all_views = []
        for view in range(views):
            columns = np.arange(self.n_features_in_) if view == 0 else rng.permutation(self.n_features_in_)
            rows = rng.permutation(len(target))
            parts = []
            for start in range(0, len(query), batch):
                # Embedding normalizes tensors in-place: pass fresh fit/query copies.
                sx = torch.tensor(self.context_x_[rows][:, columns][None], device=self.device)
                sy = labels[torch.tensor(rows, device=self.device)][None].clone()
                qx = torch.tensor(query[start:start+batch][:, columns][None], device=self.device)
                pf = torch.zeros((1, sx.shape[2]), dtype=torch.bool, device=self.device)
                ps = torch.zeros((1, sx.shape[1]), dtype=torch.bool, device=self.device)
                pq = torch.zeros((1, qx.shape[1]), dtype=torch.bool, device=self.device)
                with torch.inference_mode():
                    logits = model(sx, sy, qx, pf, ps, pq)
                    pred = (torch.softmax(logits, dim=-1) * centers).sum(-1)
                parts.append(pred.detach().cpu().numpy().ravel() * span + ymin)
            all_views.append(np.concatenate(parts))
        return np.mean(all_views, axis=0)

    def predict(self, x):
        x = np.asarray(x, float)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_ or not np.isfinite(x).all():
            raise ValueError('Prediction features must be finite and match fit columns.')
        if not len(x):
            return np.empty(0)
        query = self.scaler_.transform(x).astype('float32')
        learner = self.runtime()
        if self.backend == 'mitra':
            standardized = self.mitra_predict(query, learner)
        else:
            standardized = np.asarray(learner.predict(query), float).ravel()
        if not np.isfinite(standardized).all():
            raise FloatingPointError('Non-finite foundation predictions.')
        return self.prior_.predict(x) + self.target_.inverse_transform(standardized.reshape(-1, 1)).ravel()
