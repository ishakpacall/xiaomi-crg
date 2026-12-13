"""Foundation feature/prior ablations, without changing original adapters."""
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler
from scm_2026_foundations import FoundationResidual
from scm_2026_priors import make_prior
from scm_checkpoints import checkpoint


class ZeroPrior:
    def predict(self, x):
        return np.zeros(len(x))


class AblationFoundation(FoundationResidual):
    def __init__(self, backend='exaone', config=None, seed=42, device='cpu', jobs=4,
                 checkpoint_root='model_cache', prior_alpha=.01, prior_kind='none'):
        super().__init__(backend, config, seed, device, jobs, checkpoint_root, prior_alpha)
        self.prior_kind = prior_kind

    def fit(self, x, y):
        import torch
        if self.device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable.')
        checkpoint(self.backend, self.checkpoint_root)
        x, y = np.asarray(x, float), np.asarray(y, float)
        if x.ndim != 2 or x.shape[1] not in (8, 17) or y.shape != (len(x),):
            raise ValueError('Expected aligned eight or seventeen feature inputs.')
        if not np.isfinite(x).all() or not np.isfinite(y).all() or (y <= 0).any():
            raise ValueError('Finite inputs and positive strengths required.')
        self.prior_ = (ZeroPrior() if self.prior_kind == 'none'
                       else make_prior(self.prior_kind, self.prior_alpha).fit(x, y))
        self.scaler_ = (RobustScaler() if (self.config or {}).get('robust', False)
                        else StandardScaler()).fit(x)
        residual = y - self.prior_.predict(x)
        self.target_ = StandardScaler().fit(residual.reshape(-1, 1))
        self.context_x_ = self.scaler_.transform(x).astype('float32')
        self.context_y_ = self.target_.transform(residual.reshape(-1, 1)).ravel().astype('float32')
        self.n_features_in_ = x.shape[1]
        self._runtime_ = None
        return self
