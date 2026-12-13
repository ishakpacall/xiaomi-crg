"""GBDT-guided breakpoint construction for numerical embeddings."""

from __future__ import annotations

import json
import math
import tempfile
from collections.abc import Callable
from typing import Any, Literal

import torch
from torch import Tensor

__all__ = ["compute_bins"]

Task = Literal["regression", "classification"]
Method = Literal["xgb", "lgbm", "catb"]
ThresholdScores = dict[int, dict[float, float]]


def _validate_inputs(
    x_num: Tensor,
    y: Tensor,
    n_breakpoints: int,
    task: str,
    method: str,
    x_cat: Tensor | None,
    gbdt_kwargs: dict[str, object] | None,
    cache: bool,
) -> None:
    if not isinstance(x_num, Tensor):
        raise ValueError("x_num must be a tensor")
    if x_num.ndim != 2:
        raise ValueError("x_num must have shape (n_samples, n_features)")
    if x_num.shape[0] < 2:
        raise ValueError("x_num must contain at least two samples")
    if x_num.shape[1] < 1:
        raise ValueError("x_num must contain at least one feature")
    if not x_num.is_floating_point():
        raise ValueError("x_num must have a floating dtype")
    if not bool(torch.isfinite(x_num).all()):
        raise ValueError("x_num must contain only finite values")
    if bool((x_num == x_num[0]).all(dim=0).any()):
        raise ValueError("every numerical feature must contain two distinct values")

    if not isinstance(y, Tensor):
        raise ValueError("y must be a tensor")
    if y.ndim != 1:
        raise ValueError("y must have shape (n_samples,)")
    if len(y) != len(x_num):
        raise ValueError("x_num and y must contain the same number of samples")
    if not bool(torch.isfinite(y).all()):
        raise ValueError("y must contain only finite values")

    if isinstance(n_breakpoints, bool) or not isinstance(n_breakpoints, int):
        raise ValueError("n_breakpoints must be a non-negative integer")
    if n_breakpoints < 0:
        raise ValueError("n_breakpoints must be a non-negative integer")
    if task not in ("regression", "classification"):
        raise ValueError("task must be 'regression' or 'classification'")
    if method not in ("xgb", "lgbm", "catb"):
        raise ValueError("method must be 'xgb', 'lgbm', or 'catb'")
    if not isinstance(cache, bool):
        raise ValueError("cache must be a boolean")
    if gbdt_kwargs is not None and not isinstance(gbdt_kwargs, dict):
        raise ValueError("gbdt_kwargs must be a dictionary or None")

    if x_cat is not None:
        if not isinstance(x_cat, Tensor):
            raise ValueError("x_cat must be a tensor or None")
        if x_cat.ndim != 2:
            raise ValueError("x_cat must have shape (n_samples, n_features)")
        if len(x_cat) != len(x_num):
            raise ValueError("x_num and x_cat must contain the same number of samples")


def _feature_index(feature: Any, n_num_features: int) -> int | None:
    if isinstance(feature, str):
        if not feature.startswith("num_"):
            return None
        suffix = feature.removeprefix("num_")
        if not suffix.isdecimal():
            return None
        feature_index = int(suffix)
    else:
        try:
            feature_index = int(feature)
        except (TypeError, ValueError, OverflowError):
            return None
    return feature_index if 0 <= feature_index < n_num_features else None


def _add_score(
    scores: ThresholdScores,
    feature_index: int,
    threshold: float,
    score: float,
) -> None:
    if feature_index not in scores:
        scores[feature_index] = {}
    feature_scores = scores[feature_index]
    if threshold in feature_scores:
        feature_scores[threshold] += score
    else:
        feature_scores[threshold] = score


def _make_frame(x_num: Any, x_cat: Any) -> tuple[Any, list[str]]:
    try:
        import pandas as pd
    except ImportError as error:
        raise ImportError("compute_bins requires pandas") from error

    num_columns = [f"num_{index}" for index in range(x_num.shape[1])]
    frame = pd.DataFrame(x_num, columns=num_columns)
    if x_cat is None:
        return frame, []

    cat_columns = [f"cat_{index}" for index in range(x_cat.shape[1])]
    cat_frame = pd.DataFrame(x_cat, columns=cat_columns)
    return pd.concat([frame, cat_frame], axis=1), cat_columns


def _fit_xgb(
    x_num: Any,
    x_cat: Any,
    y: Any,
    task: Task,
    gbdt_kwargs: dict[str, object],
) -> ThresholdScores:
    try:
        import xgboost as xgb
    except ImportError as error:
        raise ImportError("method='xgb' requires xgboost") from error

    frame, cat_columns = _make_frame(x_num, x_cat)
    for column in cat_columns:
        frame[column] = frame[column].astype("category")

    kwargs: dict[str, object] = {
        "enable_categorical": True,
        "tree_method": "hist",
        "n_jobs": 16 if frame.shape[0] > 30_000 and frame.shape[1] > 500 else 1,
    }
    kwargs.update(gbdt_kwargs)
    model_class = xgb.XGBRegressor if task == "regression" else xgb.XGBClassifier
    model = model_class(**kwargs)
    model.fit(frame, y)

    scores: ThresholdScores = {}
    tree_frame = model.get_booster().trees_to_dataframe()
    for row in tree_frame.itertuples(index=False):
        feature_index = _feature_index(row.Feature, x_num.shape[1])
        if feature_index is None:
            continue
        _add_score(
            scores,
            feature_index,
            float(row.Split),
            float(row.Gain),
        )
    return scores


def _fit_lgbm(
    x_num: Any,
    x_cat: Any,
    y: Any,
    task: Task,
    gbdt_kwargs: dict[str, object],
) -> ThresholdScores:
    try:
        import lightgbm as lgb
    except ImportError as error:
        raise ImportError("method='lgbm' requires lightgbm") from error

    frame, cat_columns = _make_frame(x_num, x_cat)
    for column in cat_columns:
        frame[column] = frame[column].astype("category")

    kwargs: dict[str, object] = {
        "n_jobs": 16 if frame.shape[0] > 30_000 and frame.shape[1] > 500 else 1,
    }
    kwargs.update(gbdt_kwargs)
    model_class = lgb.LGBMRegressor if task == "regression" else lgb.LGBMClassifier
    model = model_class(**kwargs)
    model.fit(
        frame,
        y,
        categorical_feature=cat_columns if cat_columns else "auto",
    )

    scores: ThresholdScores = {}
    tree_frame = model.booster_.trees_to_dataframe()
    for row in tree_frame.itertuples(index=False):
        feature_index = _feature_index(row.split_feature, x_num.shape[1])
        if feature_index is None:
            continue
        try:
            threshold = float(row.threshold)
            score = float(row.split_gain)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(threshold) and math.isfinite(score):
            _add_score(scores, feature_index, threshold, score)
    return scores


def _fit_catb(
    x_num: Any,
    x_cat: Any,
    y: Any,
    task: Task,
    gbdt_kwargs: dict[str, object],
) -> ThresholdScores:
    try:
        import catboost as catb
    except ImportError as error:
        raise ImportError("method='catb' requires catboost") from error

    frame, cat_columns = _make_frame(x_num, x_cat)
    for column in cat_columns:
        frame[column] = frame[column].astype(str)

    kwargs: dict[str, object] = {
        "verbose": False,
        "thread_count": 16 if frame.shape[0] > 30_000 and frame.shape[1] > 500 else 1,
        "task_type": "CPU",
        "allow_writing_files": False,
    }
    kwargs.update(gbdt_kwargs)
    model_class = (
        catb.CatBoostRegressor if task == "regression" else catb.CatBoostClassifier
    )
    model = model_class(**kwargs)
    model.fit(frame, y, cat_features=cat_columns if cat_columns else None)

    with tempfile.NamedTemporaryFile(suffix=".json") as model_file:
        model.save_model(model_file.name, format="json")
        model_file.seek(0)
        dump = json.load(model_file)

    scores: ThresholdScores = {}
    if "oblivious_trees" not in dump:
        return scores
    for tree in dump["oblivious_trees"]:
        if "splits" not in tree or tree["splits"] is None:
            continue
        for split in tree["splits"]:
            if "float_feature_index" not in split:
                continue
            feature_index = int(split["float_feature_index"])
            if not 0 <= feature_index < x_num.shape[1]:
                continue
            _add_score(
                scores,
                feature_index,
                float(split["border"]),
                1.0,
            )
    return scores


def _fit_gbdt(
    method: Method,
    x_num: Any,
    x_cat: Any,
    y: Any,
    task: Task,
    gbdt_kwargs: dict[str, object],
    cache: bool,
) -> ThresholdScores:
    fit_function: Callable[..., ThresholdScores]
    if method == "xgb":
        fit_function = _fit_xgb
    elif method == "lgbm":
        fit_function = _fit_lgbm
    else:
        fit_function = _fit_catb

    if cache:
        try:
            from joblib import Memory
        except ImportError as error:
            raise ImportError("cache=True requires joblib") from error
        memory = Memory(location="./joblib_tmp", verbose=2)
        fit_function = memory.cache(fit_function)
    return fit_function(x_num, x_cat, y, task, gbdt_kwargs)


def _select_breakpoints(
    scores: ThresholdScores,
    minimum: list[float],
    maximum: list[float],
    n_breakpoints: int,
) -> list[list[float]]:
    candidates: list[tuple[float, int, float]] = []
    for feature_index, feature_scores in scores.items():
        if not 0 <= feature_index < len(minimum):
            raise RuntimeError("GBDT returned an invalid numerical feature index")
        for threshold, score in feature_scores.items():
            if not math.isfinite(threshold) or not math.isfinite(score):
                raise RuntimeError("GBDT returned a non-finite threshold or score")
            if minimum[feature_index] < threshold < maximum[feature_index]:
                candidates.append((-score, feature_index, threshold))
    candidates.sort()

    selected: list[list[float]] = [[] for _ in minimum]
    for _, feature_index, threshold in candidates[:n_breakpoints]:
        selected[feature_index].append(threshold)

    bins: list[list[float]] = []
    for feature_index, feature_thresholds in enumerate(selected):
        bins.append(
            [
                minimum[feature_index],
                *sorted(feature_thresholds),
                maximum[feature_index],
            ]
        )
    return bins


def compute_bins(
    x_num: Tensor,
    y: Tensor,
    *,
    n_breakpoints: int,
    task: Task,
    method: Method = "xgb",
    x_cat: Tensor | None = None,
    gbdt_kwargs: dict[str, object] | None = None,
    cache: bool = True,
) -> list[Tensor]:
    """Fit one GBDT and construct globally selected numerical breakpoints.

    The selected model is fitted on the supplied training split. Split scores
    are aggregated for identical ``(feature, threshold)`` pairs, then the best
    thresholds are selected globally across numerical features. Feature-wise
    minima and maxima are added as fixed outer edges.

    Args:
        x_num: Finite floating tensor of shape ``(n_samples, n_num_features)``.
            Every column must contain at least two distinct values.
        y: Finite target tensor of shape ``(n_samples,)``.
        n_breakpoints: Non-negative total budget for internal breakpoints across
            all numerical features. The returned total can be smaller when the
            fitted GBDT exposes too few distinct valid thresholds.
        task: Whether to fit a regression or classification estimator.
        method: GBDT backend. ``"xgb"`` uses summed XGBoost node gains,
            ``"lgbm"`` uses summed LightGBM split gains, and ``"catb"`` uses
            CatBoost float-border occurrence counts as a score proxy.
        x_cat: Optional categorical tensor of shape
            ``(n_samples, n_cat_features)``. It is used for fitting but does not
            receive returned breakpoints.
        gbdt_kwargs: Optional keyword arguments passed to the selected backend's
            estimator constructor.
        cache: If true, wrap GBDT fitting with ``joblib.Memory.cache`` at
            ``./joblib_tmp``. If false, Joblib is neither imported nor used.

    Returns:
        One strictly increasing edge tensor per numerical feature, preserving
        the dtype and device of ``x_num``. Each tensor contains at least the
        observed feature minimum and maximum.

    Raises:
        ValueError: If an input violates the documented shape, value, or literal
            contract.
        ImportError: If pandas, the selected GBDT backend, or Joblib when caching
            is enabled is not installed.

    Notes:
        Only the selected backend is imported. Use training data only; passing a
        validation or test split would leak information into preprocessing.
    """
    _validate_inputs(
        x_num,
        y,
        n_breakpoints,
        task,
        method,
        x_cat,
        gbdt_kwargs,
        cache,
    )

    minimum = [float(value) for value in x_num.amin(dim=0).detach().cpu()]
    maximum = [float(value) for value in x_num.amax(dim=0).detach().cpu()]
    selected: list[list[float]]
    if n_breakpoints == 0:
        selected = [
            [minimum[feature_index], maximum[feature_index]]
            for feature_index in range(x_num.shape[1])
        ]
    else:
        x_num_numpy = x_num.detach().cpu().numpy()
        x_cat_numpy = None if x_cat is None else x_cat.detach().cpu().numpy()
        y_numpy = y.detach().cpu().numpy()
        kwargs = {} if gbdt_kwargs is None else dict(gbdt_kwargs)
        scores = _fit_gbdt(
            method,
            x_num_numpy,
            x_cat_numpy,
            y_numpy,
            task,
            kwargs,
            cache,
        )
        selected = _select_breakpoints(
            scores,
            minimum,
            maximum,
            n_breakpoints,
        )

    return [
        torch.unique_consecutive(
            torch.tensor(edges, dtype=x_num.dtype, device=x_num.device)
        )
        for edges in selected
    ]
