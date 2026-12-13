"""GBDT-guided piecewise-linear embeddings.

Validation and affine embeddings are independent implementations derived from
this project's public contract and PyTorch's public API.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import Parameter

__all__ = ["GBDTGuidedPiecewiseLinearEmbeddings"]


def _validate_bins(bins: list[Tensor]) -> None:
    """Validate feature-wise breakpoint tensors.

    Each tensor must contain finite, strictly increasing floating-point edges.
    All tensors must share one dtype and device.
    """
    if not isinstance(bins, list):
        raise ValueError("bins must be a list of tensors")
    if not bins:
        raise ValueError("bins must contain at least one feature")

    expected_dtype: torch.dtype | None = None
    expected_device: torch.device | None = None
    for feature_index, bin_edges in enumerate(bins):
        if not isinstance(bin_edges, Tensor):
            raise ValueError(f"bins[{feature_index}] must be a tensor")
        if bin_edges.ndim != 1:
            raise ValueError(f"bins[{feature_index}] must be one-dimensional")
        if bin_edges.numel() < 2:
            raise ValueError(f"bins[{feature_index}] must contain at least two edges")
        if not bin_edges.is_floating_point():
            raise ValueError(f"bins[{feature_index}] must have a floating dtype")
        if not bool(torch.isfinite(bin_edges).all()):
            raise ValueError(f"bins[{feature_index}] must contain only finite edges")
        if not bool((bin_edges[1:] > bin_edges[:-1]).all()):
            raise ValueError(f"bins[{feature_index}] must be strictly increasing")

        if expected_dtype is None:
            expected_dtype = bin_edges.dtype
            expected_device = bin_edges.device
        else:
            if bin_edges.dtype != expected_dtype:
                raise ValueError("all bins must have the same dtype")
            if bin_edges.device != expected_device:
                raise ValueError("all bins must be on the same device")


class _LinearEmbeddings(nn.Module):
    """Map each scalar feature to an independently learned affine vector.

    Input shape: ``(batch_size, n_features)``.
    Output shape: ``(batch_size, n_features, d_embedding)``.
    """

    def __init__(self, n_features: int, d_embedding: int) -> None:
        super().__init__()
        self.weight = Parameter(torch.empty(n_features, d_embedding))
        self.bias = Parameter(torch.empty(n_features, d_embedding))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = self.weight.shape[-1] ** -0.5
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        return torch.addcmul(self.bias, self.weight, x[..., None])


def _masked_segment_sum(x: Tensor, mask: Tensor) -> Tensor:
    """Sum consecutive interval values at positions selected by ``mask``."""
    if x.ndim == 2:
        x = x.unsqueeze(-1)
        do_squeeze = True
    else:
        do_squeeze = False

    n_features, max_n_bins, d = x.shape

    # Build segment IDs that collect values into the next surviving bin.
    cumulative_mask = torch.cumsum(mask, dim=1)
    segment_id = torch.where(mask, cumulative_mask - 1, cumulative_mask)

    # The number of segments per row is at most max_n_bins. Using this static
    # upper bound avoids the GPU-to-CPU synchronization of max().item().
    batch_offsets = (
        torch.arange(n_features, device=x.device).view(n_features, 1) * max_n_bins
    )
    global_segment_id = segment_id + batch_offsets

    accumulated = torch.zeros(
        (n_features * max_n_bins, d), dtype=x.dtype, device=x.device
    )
    accumulated.index_add_(
        0,
        global_segment_id.reshape(-1),
        x.reshape(-1, d),
    )

    result = torch.zeros_like(x)
    global_segment_write = (cumulative_mask - 1) + batch_offsets
    result[mask] = accumulated[global_segment_write[mask]]

    if do_squeeze:
        result = result[..., 0]

    return result


class _MaskedNLinear(nn.Module):
    """Apply feature-specific projections after breakpoint deactivation.

    Deactivated interval weights are accumulated into the next active
    interval before applying the projections.
    """

    def __init__(
        self, n: int, in_features: int, out_features: int, bias: bool = True
    ) -> None:
        super().__init__()
        self.weight = Parameter(torch.empty(n, in_features, out_features))
        self.bias = Parameter(torch.empty(n, out_features)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        d_in_rsqrt = self.weight.shape[-2] ** -0.5
        nn.init.uniform_(self.weight, -d_in_rsqrt, d_in_rsqrt)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -d_in_rsqrt, d_in_rsqrt)

    def forward(self, x: Tensor, deactivation_mask: Tensor | None) -> Tensor:
        if x.ndim != 3:
            raise ValueError(
                "_NLinear supports only inputs with exactly one batch dimension,"
                " so `x` must have a shape like (BATCH_SIZE, N_FEATURES, D_EMBEDDING)."
            )
        if x.shape[1:] != self.weight.shape[:-1]:
            raise ValueError(
                "x shape after the batch dimension must match the projection weight"
            )

        weight = (
            self.weight
            if deactivation_mask is None
            else _masked_segment_sum(self.weight, ~deactivation_mask)
        )

        x = x.transpose(0, 1)
        x = x @ weight
        x = x.transpose(0, 1)
        if self.bias is not None:
            x = x + self.bias
        return x


class _GBDTGuidedPiecewiseLinearEncoding(nn.Module):
    """Compute paper-aligned piecewise-linear encoding components.

    The outer breakpoints remain fixed. Internal breakpoint positions are
    represented by trainable interval-width logits.
    """

    valid_interval_mask: Tensor
    feature_range: Tensor
    interval_logits: Tensor

    def __init__(self, bins: list[Tensor]) -> None:
        super().__init__()

        self.n_features = len(bins)
        self.n_intervals = [len(edges) - 1 for edges in bins]
        self.max_n_intervals = max(self.n_intervals)

        single_interval_mask = torch.tensor(self.n_intervals) == 1
        self.register_buffer("single_interval_mask", single_interval_mask)

        valid_interval_mask = torch.row_stack(
            [
                torch.cat(
                    [
                        torch.ones(len(edges) - 1, dtype=torch.bool),
                        torch.zeros(
                            self.max_n_intervals - (len(edges) - 1),
                            dtype=torch.bool,
                        ),
                    ]
                )
                for edges in bins
            ]
        )
        self.register_buffer("valid_interval_mask", valid_interval_mask)

        first_interval_mask = torch.row_stack(
            [
                torch.cat(
                    [
                        torch.ones(1, dtype=torch.bool),
                        torch.zeros(self.max_n_intervals - 1, dtype=torch.bool),
                    ]
                )
                for _ in bins
            ]
        )
        last_interval_mask = torch.row_stack(
            [
                torch.cat(
                    [
                        torch.zeros(len(edges) - 2, dtype=torch.bool),
                        torch.ones(
                            self.max_n_intervals - (len(edges) - 2),
                            dtype=torch.bool,
                        ),
                    ]
                )
                for edges in bins
            ]
        )
        self.register_buffer("last_interval_mask", last_interval_mask)

        lower_clamp_bound = torch.where(
            first_interval_mask,
            torch.full_like(first_interval_mask, float("-inf"), dtype=torch.float32),
            torch.zeros_like(first_interval_mask, dtype=torch.float32),
        )
        upper_clamp_bound = torch.where(
            last_interval_mask,
            torch.full_like(last_interval_mask, float("+inf"), dtype=torch.float32),
            torch.ones_like(last_interval_mask, dtype=torch.float32),
        )
        self.register_buffer("lower_clamp_bound", lower_clamp_bound)
        self.register_buffer("upper_clamp_bound", upper_clamp_bound)

        left_boundary = torch.zeros(self.n_features)
        feature_range = torch.zeros(self.n_features)
        initial_interval_logits = torch.zeros(self.n_features, self.max_n_intervals)
        for feature_index, edges in enumerate(bins):
            edges = edges.detach()
            interval_width = edges.diff()
            left_boundary[feature_index] = edges[0]
            feature_range[feature_index] = edges[-1] - edges[0]
            initial_interval_logits[feature_index, : len(interval_width)] = (
                interval_width / interval_width.mean()
            ).log()
        self.register_buffer("left_boundary", left_boundary)
        self.register_buffer("feature_range", feature_range)
        self.interval_logits = nn.Parameter(initial_interval_logits)

        self.register_buffer(
            "_cached_encoding_weight",
            torch.zeros(self.n_features, self.max_n_intervals),
            persistent=False,
        )
        self.register_buffer(
            "_cached_encoding_bias",
            torch.zeros(self.n_features, self.max_n_intervals),
            persistent=False,
        )
        self._cache_is_valid = False
        self.register_load_state_dict_post_hook(self._invalidate_cache_after_load)

    def _invalidate_cache_after_load(
        self, _module: nn.Module, _incompatible_keys: object
    ) -> None:
        self._cache_is_valid = False

    @torch.no_grad()
    def _refresh_cache(self) -> None:
        weight, bias = self._compute_encoding_coefficients(deactivation_mask=None)
        self._cached_encoding_weight.copy_(weight.detach())
        self._cached_encoding_bias.copy_(bias.detach())
        self._cache_is_valid = True

    def train(self, mode: bool = True) -> _GBDTGuidedPiecewiseLinearEncoding:
        super().train(mode)
        if mode:
            self._cache_is_valid = False
        else:
            self._refresh_cache()
        return self

    def _compute_breakpoints(
        self, deactivation_mask: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        """Return effective breakpoints and interval widths."""
        min_value = torch.finfo(self.interval_logits.dtype).min
        tiny_value = torch.finfo(self.interval_logits.dtype).tiny

        interval_width = self.interval_logits.masked_fill(
            ~self.valid_interval_mask, min_value
        ).softmax(-1)
        interval_width = interval_width * self.feature_range.unsqueeze(-1)
        interval_width = interval_width.masked_fill(
            ~self.valid_interval_mask, tiny_value
        )
        if deactivation_mask is not None:
            interval_width = _masked_segment_sum(interval_width, ~deactivation_mask)
            interval_width = interval_width.masked_fill(deactivation_mask, tiny_value)

        right_boundaries = interval_width.cumsum(-1)
        breakpoints = self.left_boundary.view(-1, 1).repeat(1, self.max_n_intervals + 1)
        breakpoints[:, 1:] += right_boundaries
        return breakpoints, interval_width

    def _compute_encoding_coefficients(
        self, deactivation_mask: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        """Return affine coefficients for the PLE components."""
        breakpoints, interval_width = self._compute_breakpoints(deactivation_mask)
        raw_weight = 1.0 / interval_width
        raw_bias = -breakpoints[:, :-1] / interval_width
        keep_mask = (
            self.valid_interval_mask
            if deactivation_mask is None
            else self.valid_interval_mask & ~deactivation_mask
        )
        weight = torch.where(keep_mask, raw_weight, torch.zeros_like(raw_weight))
        bias = torch.where(keep_mask, raw_bias, torch.zeros_like(raw_bias))
        return weight, bias

    def forward(self, x: Tensor, deactivation_mask: Tensor | None) -> Tensor:
        if not self.training and deactivation_mask is None:
            if not self._cache_is_valid:
                self._refresh_cache()
            weight = self._cached_encoding_weight
            bias = self._cached_encoding_bias
        else:
            weight, bias = self._compute_encoding_coefficients(deactivation_mask)

        encoded = torch.addcmul(bias, weight, x[..., None])
        if encoded.shape[-1] > 1:
            clamped = torch.clamp(
                encoded, self.lower_clamp_bound, self.upper_clamp_bound
            )
            encoded = torch.where(
                self.single_interval_mask[..., None], encoded, clamped
            )
        return encoded


class GBDTGuidedPiecewiseLinearEmbeddings(nn.Module):
    """Embed scalar numerical features as learnable piecewise-linear curves.

    The outer edges of each feature stay fixed. Every internal breakpoint is
    learnable through an ordered simplex parameterization; there is no
    fixed-breakpoint mode. During training, stochastic breakpoint
    regularization can temporarily merge adjacent intervals. Evaluation uses
    all breakpoints and caches derived affine coefficients.

    Args:
        bins: Feature-wise breakpoint tensors in the same column order as the
            input. Each tensor must be one-dimensional, finite, strictly
            increasing, and contain at least two edges. All tensors must share
            one floating-point dtype and device. The constructor snapshots the
            values and does not propagate gradients to the input tensors.
        d_embedding: Positive embedding dimension.
        dropout_ratio: Probability of deactivating each internal breakpoint during
            training. Must satisfy ``0 <= dropout_ratio < 1``. The default
            disables stochastic breakpoint regularization.

    Shape:
        - Input: ``(batch_size, n_features)``.
        - Output: ``(batch_size, n_features, d_embedding)``.

    Notes:
        Inputs must use the same floating dtype and device as the module; no
        implicit conversion is performed. The first and last intervals extend
        linearly beyond the outer edges. A feature with only two edges is a
        valid single-interval affine embedding.

        Save and restore the canonical ``state_dict`` together with ``bins`` and
        constructor arguments. Derived evaluation caches are intentionally not
        serialized and are rebuilt on the first evaluation forward after load.
    """

    def __init__(
        self,
        bins: list[Tensor],
        d_embedding: int,
        dropout_ratio: float = 0.0,
    ) -> None:
        if (
            isinstance(d_embedding, bool)
            or not isinstance(d_embedding, int)
            or d_embedding <= 0
        ):
            raise ValueError("d_embedding must be a positive integer")
        if (
            isinstance(dropout_ratio, bool)
            or not isinstance(dropout_ratio, (int, float))
            or not 0.0 <= dropout_ratio < 1.0
        ):
            raise ValueError("dropout_ratio must be finite and satisfy 0 <= value < 1")
        _validate_bins(bins)
        super().__init__()

        n_features = len(bins)
        self.base_embedding = _LinearEmbeddings(n_features, d_embedding)
        self.encoding = _GBDTGuidedPiecewiseLinearEncoding(bins)
        self.residual_projection = _MaskedNLinear(
            n_features,
            self.encoding.max_n_intervals,
            d_embedding,
            bias=False,
        )
        nn.init.zeros_(self.residual_projection.weight)
        self.dropout_ratio = float(dropout_ratio)

    def forward(self, x: Tensor) -> Tensor:
        """Return feature-wise embeddings for a batch of numerical inputs."""
        if not isinstance(x, Tensor):
            raise ValueError("x must be a tensor")
        if x.ndim != 2:
            raise ValueError("x must have shape (batch_size, n_features)")
        if x.shape[1] != self.encoding.n_features:
            raise ValueError(
                f"x must contain {self.encoding.n_features} features, got {x.shape[1]}"
            )
        if not x.is_floating_point():
            raise ValueError("x must have a floating dtype")
        if x.dtype != self.base_embedding.weight.dtype:
            raise ValueError("x and the module must have the same dtype")
        if x.device != self.base_embedding.weight.device:
            raise ValueError("x and the module must be on the same device")

        if self.training and self.dropout_ratio > 0:
            deactivation_mask = (
                torch.rand(
                    x.shape[1],
                    self.encoding.max_n_intervals,
                    device=x.device,
                )
                < self.dropout_ratio
            )
            deactivation_mask = deactivation_mask & ~self.encoding.last_interval_mask
        else:
            deactivation_mask = None

        base = self.base_embedding(x)
        components = self.encoding(x, deactivation_mask)
        residual = self.residual_projection(components, deactivation_mask)
        return base + residual
