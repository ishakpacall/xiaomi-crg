"""Official KDD 2026 GBDT-guided PLE + a local regression head."""
import scm_bootstrap
import numpy as np
import torch
from torch import nn
from gbdt_guided_piecewise_linear_embeddings import GBDTGuidedPiecewiseLinearEmbeddings

class GuidedPLENetwork(nn.Module):
    def __init__(self, bins, active, d_embedding=8, width=64, breakpoint_dropout=.1, dropout=.1):
        super().__init__()
        self.register_buffer('active', torch.tensor(np.asarray(active), dtype=torch.long))
        self.embedding = GBDTGuidedPiecewiseLinearEmbeddings(
            [torch.tensor(v, dtype=torch.float32) for v in bins], d_embedding, breakpoint_dropout)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(len(active)*d_embedding, width),
                                  nn.GELU(), nn.Dropout(dropout), nn.Linear(width, 1))
    def forward(self, x):
        return self.head(self.embedding(x[:, self.active]))
