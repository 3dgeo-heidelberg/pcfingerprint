from __future__ import annotations

import logging
from collections.abc import Sequence
from enum import Enum
from typing import Literal, overload

import numpy as np
import pandas as pd

logger = logging.getLogger("pcfingerprint")


class MetricKind(str, Enum):
    """Kind of a scalar metric. It decides how a metric is formatted and how its
    deviation from the reference is shown.

    - ``COUNT``: number of points, e.g. "total points". Deviation: absolute and relative (%).
    - ``SCALE``: spread in the unit of the attribute, e.g. std dev, iqr. Deviation: absolute
      and relative (%).
    - ``FRACTION``: share between 0 and 1, e.g. fraction of first returns. Deviation:
      percentage points.
    - ``LOCATION``: position in the unit of the attribute, e.g. mean, percentiles. Deviation:
      absolute (optionally divided by the reference std).
    - ``BOUNDED_INDEX``: unit-free index with a fixed range, e.g. normalized vertical
      entropy (0 to 1). Deviation: absolute.
    - ``UNITLESS``: unit-free, unbounded statistic that can be negative or near zero, e.g.
      coefficient of variation, skewness, kurtosis. Deviation: absolute.

    The functions ``compute_*`` in this module return the kind of each metric they compute
    when called with ``return_kinds=True``.
    """

    COUNT = "count"
    SCALE = "scale"
    FRACTION = "fraction"
    LOCATION = "location"
    BOUNDED_INDEX = "bounded index"
    UNITLESS = "unitless"


@overload
def compute_statistics(
    data: np.ndarray,
    location_stats=...,
    spread_stats=...,
    shape_stats=...,
    percentiles: Sequence[float] | None = ...,
    return_kinds: Literal[False] = ...,
) -> dict: ...
@overload
def compute_statistics(
    data: np.ndarray,
    location_stats=...,
    spread_stats=...,
    shape_stats=...,
    percentiles: Sequence[float] | None = ...,
    *,
    return_kinds: Literal[True],
) -> tuple[dict, dict[str, MetricKind]]: ...


def compute_statistics(
    data: np.ndarray,
    location_stats=True,
    spread_stats=True,
    shape_stats=False,
    percentiles: Sequence[float] | None = None,
    return_kinds: bool = False,
) -> dict | tuple[dict, dict[str, MetricKind]]:
    """Compute summary statistics for a given data array

    :param data: Input data array
    :type data: np.ndarray
    :param location_stats: Whether to compute location statistics (mean, median, mode)
    :type location_stats: bool
    :param spread_stats: Whether to compute spread statistics (std dev, variance, min, max, range, iqr, cov)
    :type spread_stats: bool
    :param shape_stats: Whether to compute shape statistics (skewness, kurtosis)
    :type shape_stats: bool
    :param percentiles: Percentiles to compute, each between 0 and 100, e.g. (5, 25, 50, 75, 95).
        They are added under the keys "p5", "p25", etc. If None (default), no percentiles are computed.
    :type percentiles: Sequence[float] | None
    :param return_kinds: If True, also return the kind of each statistic
        (see :class:`MetricKind`)
    :type return_kinds: bool

    :return: Dictionary of computed statistics; with ``return_kinds=True`` a tuple of this
        dictionary and a dictionary with the same keys mapping to the kind of each statistic
    :rtype: dict | tuple[dict, dict[str, MetricKind]]
    """
    mean = np.nanmean(data)
    stats = {}
    kinds = {}
    if location_stats:
        location_stats = {
            "mean": mean,
            "median": np.nanmedian(data),
            # only compute mode if data is type int
            "mode": int(pd.Series(data).mode()[0]) if data.dtype == int else None,
        }
        stats.update(location_stats)
        kinds.update(dict.fromkeys(location_stats, MetricKind.LOCATION))
    if spread_stats:
        std = np.nanstd(data)
        min = np.nanmin(data)
        max = np.nanmax(data)
        spread_stats = {
            "std dev": std,
            "variance": np.nanvar(data),
            "min": min,
            "max": max,
            "range": max - min,
            "iqr": np.nanpercentile(data, 75) - np.nanpercentile(data, 25),
            "cov": std / mean if mean != 0 else np.nan,
        }
        stats.update(spread_stats)
        kinds.update(
            {
                "std dev": MetricKind.SCALE,
                "variance": MetricKind.SCALE,
                "min": MetricKind.LOCATION,
                "max": MetricKind.LOCATION,
                "range": MetricKind.SCALE,
                "iqr": MetricKind.SCALE,
                # unit-free; the mean can be near zero or negative (e.g. for z)
                "cov": MetricKind.UNITLESS,
            }
        )
    if percentiles:
        values = np.nanpercentile(data, percentiles)
        percentile_stats = {f"p{q:g}": value for q, value in zip(percentiles, values)}
        stats.update(percentile_stats)
        kinds.update(dict.fromkeys(percentile_stats, MetricKind.LOCATION))
    if shape_stats:
        shape_stats = {
            "skewness": pd.Series(data).skew(),
            "kurtosis": pd.Series(data).kurtosis(),
        }
        stats.update(shape_stats)
        kinds.update(dict.fromkeys(shape_stats, MetricKind.UNITLESS))
    if return_kinds:
        return stats, kinds
    return stats


@overload
def compute_return_number_metrics(
    return_number, number_of_returns, return_kinds: Literal[False] = ...
) -> dict: ...
@overload
def compute_return_number_metrics(
    return_number, number_of_returns, return_kinds: Literal[True]
) -> tuple[dict, dict[str, MetricKind]]: ...


def compute_return_number_metrics(
    return_number, number_of_returns, return_kinds: bool = False
) -> dict | tuple[dict, dict[str, MetricKind]]:
    """
    Function to compute
    - fraction of first returns
    - fraction of intermediate returns
    - fraction of multiple returns

    :param return_number: Array of return numbers
    :type return_number: sequence or np.ndarray (or laspy SubFieldView)
    :param number_of_returns: Array of number of returns
    :type number_of_returns: sequence or np.ndarray (or laspy SubFieldView)
    :param return_kinds: If True, also return the kind of each metric (see :class:`MetricKind`)
    :type return_kinds: bool

    :return: Dictionary of return number metrics; with ``return_kinds=True`` a tuple of this
        dictionary and a dictionary with the same keys mapping to the kind of each metric
    :rtype: dict | tuple[dict, dict[str, MetricKind]]
    """
    assert return_number.shape == number_of_returns.shape, (
        "return_number and number_of_returns must have the same shape"
    )
    # convert to numpy arrays if not already
    return_number = np.array(return_number)
    number_of_returns = np.array(number_of_returns)
    total_points = int(return_number.shape[0])
    first_returns = int(np.sum(return_number == 1))
    last_returns = int(np.sum(return_number == number_of_returns))
    intermediate_returns = int(
        np.sum((return_number > 1) & (return_number < number_of_returns))
    )
    multiple_returns = int(np.sum(number_of_returns > 1))
    single_returns = int(np.sum(number_of_returns == 1))
    counts = {
        "number of returns": total_points,
        "number of first returns": first_returns,
        "number of intermediate returns": intermediate_returns,
        "number of last returns": last_returns,
        "number of single returns": single_returns,
        "number of multiple returns": multiple_returns,
    }
    fractions = {
        "fraction of first returns": first_returns / total_points,
        "fraction of intermediate returns": intermediate_returns / total_points,
        "fraction of last returns": last_returns / total_points,
        "fraction of single returns": single_returns / total_points,
        "fraction of multiple returns": multiple_returns / total_points,
    }
    metrics = {**counts, **fractions}

    if return_kinds:
        kinds = {
            **dict.fromkeys(counts, MetricKind.COUNT),
            **dict.fromkeys(fractions, MetricKind.FRACTION),
        }
        return metrics, kinds
    return metrics


@overload
def compute_class_distribution_metrics(
    class_labels,
    target_classes: list[int],
    class_mapping: dict[int, str] | None = ...,
    return_kinds: Literal[False] = ...,
) -> dict: ...
@overload
def compute_class_distribution_metrics(
    class_labels,
    target_classes: list[int],
    class_mapping: dict[int, str] | None = ...,
    *,
    return_kinds: Literal[True],
) -> tuple[dict, dict[str, MetricKind]]: ...


def compute_class_distribution_metrics(
    class_labels,
    target_classes: list[int],
    class_mapping: dict[int, str] | None = None,
    return_kinds: bool = False,
) -> dict | tuple[dict, dict[str, MetricKind]]:
    """
    Function to compute simple class distribution metrics, including:
    - number of points in each class
    - fraction of points in each class

    :param class_labels: Array of class labels
    :type class_labels: sequence or np.ndarray (or laspy SubFieldView)
    :param target_classes: List of target classes to include in the metrics
    :type target_classes: list[int]
    :param class_mapping: Optional dict mapping class values to class names
    :type class_mapping: dict[int, str] | None
    :param return_kinds: If True, also return the kind of each metric (see :class:`MetricKind`)
    :type return_kinds: bool

    :return: Dictionary of class distribution metrics; with ``return_kinds=True`` a tuple of
        this dictionary and a dictionary with the same keys mapping to the kind of each metric
    :rtype: dict | tuple[dict, dict[str, MetricKind]]
    """
    class_labels = np.array(class_labels)
    total_points = int(class_labels.shape[0])
    unique_classes, counts = np.unique(class_labels, return_counts=True)
    # compare with target classes and set counts to 0 for missing classes
    target_classes = np.asarray(target_classes, dtype=unique_classes.dtype)
    count_map = dict(zip(unique_classes.tolist(), counts.tolist()))
    unique_classes = np.array(target_classes, dtype=unique_classes.dtype)
    # fill counts from count map, defaulting to 0 for missing classes
    counts = np.array([count_map.get(cls, 0) for cls in target_classes], dtype=int)

    for cls in target_classes:
        if cls not in unique_classes:
            unique_classes = np.append(unique_classes, cls)
            counts = np.append(counts, 0)

    # check if class_mapping is provided and unique classes are equal to the keys of class_mapping
    if class_mapping is not None and set(unique_classes) != set(class_mapping.keys()):
        logger.warning(
            "Unique classes in class_labels do not match keys in class_mapping. "
            "Some classes may be missing or extra."
        )
    metrics = {"total points": total_points}
    kinds = {"total points": MetricKind.COUNT}
    for cls, count in zip(unique_classes, counts):
        class_name = (
            class_mapping.get(cls, f"Class {cls}") if class_mapping else f"Class {cls}"
        )
        metrics[f"number of points in class {class_name}"] = count
        metrics[f"fraction of points in class {class_name}"] = count / total_points
        kinds[f"number of points in class {class_name}"] = MetricKind.COUNT
        kinds[f"fraction of points in class {class_name}"] = MetricKind.FRACTION
    if return_kinds:
        return metrics, kinds
    return metrics


def compute_height_bin_edges(
    z_min: float,
    z_max: float,
    bin_width: float = 1.0,
    start: float | None = None,
) -> np.ndarray:
    """Compute equally spaced height bin edges covering ``z_min`` to ``z_max``.

    By default, the first edge is the largest value of the form ``(k + 0.5) * bin_width``
    (k an integer) that is not above ``z_min``. The bins are then centred on multiples of
    the bin width, e.g. -0.5 to 0.5, 0.5 to 1.5, ... for a bin width of 1. This keeps
    a flat ground at a round height (such as z = 0) in the middle of a bin instead of
    on a bin edge, where small height differences would move ground points between bins.
    Set ``start`` to choose the first edge yourself, e.g. for terrain at a non-round height.

    Bins are added until ``z_max`` is covered, with at least one bin. To compare several
    point clouds, compute the edges once from the minimum and maximum height of all of
    them and use the same edges for each cloud.

    :param z_min: Minimum height that the bins must cover
    :type z_min: float
    :param z_max: Maximum height that the bins must cover
    :type z_max: float
    :param bin_width: Width of each bin, in the units of z
    :type bin_width: float
    :param start: First bin edge. If None (default), it is derived from ``z_min`` as
        described above. If it is above ``z_min``, heights below it are not covered.
    :type start: float | None

    :return: Bin edges
    :rtype: np.ndarray
    """
    if not bin_width > 0:
        raise ValueError(f"bin_width must be positive, got {bin_width}")
    if not (np.isfinite(z_min) and np.isfinite(z_max)):
        raise ValueError(f"z_min and z_max must be finite, got {z_min} and {z_max}")
    if z_min > z_max:
        raise ValueError(f"z_min must not be larger than z_max, got {z_min} > {z_max}")
    if start is None:
        start = (np.floor(z_min / bin_width - 0.5) + 0.5) * bin_width
    elif not np.isfinite(start):
        raise ValueError(f"start must be finite, got {start}")
    elif start > z_min:
        logger.warning(
            f"Height bins start at {start:g}, above the minimum height {z_min:g}. "
            "Points below the first bin are not binned."
        )
    n_bins = max(1, int(np.ceil((z_max - start) / bin_width)))
    return start + np.arange(n_bins + 1) * bin_width


@overload
def compute_height_bin_metrics(
    z, bin_edges: Sequence[float] | np.ndarray, return_kinds: Literal[False] = ...
) -> dict: ...
@overload
def compute_height_bin_metrics(
    z, bin_edges: Sequence[float] | np.ndarray, return_kinds: Literal[True]
) -> tuple[dict, dict[str, MetricKind]]: ...


def compute_height_bin_metrics(
    z, bin_edges: Sequence[float] | np.ndarray, return_kinds: bool = False
) -> dict | tuple[dict, dict[str, MetricKind]]:
    """
    Function to compute height distribution metrics from binned heights, including:
    - number of points in each height bin
    - fraction of points in each height bin
    - normalized vertical entropy of the height distribution

    Bins are numbered from 0 (the lowest bin) upwards. They are half-open
    ``[lower, upper)``, except the last bin, which also includes its upper edge. Points outside the bin edges (and NaN heights) are not binned; they are
    counted under "number of points outside height bins". Fractions and the entropy are
    computed from the binned points only.

    The vertical entropy is the Shannon entropy of the bin fractions divided by
    ``log(number of bins)``, so it lies between 0 (all points in one bin) and 1 (points
    spread evenly over all bins). It depends on the bin edges, so it is only comparable
    between point clouds binned with the same edges.

    :param z: Array of heights
    :type z: sequence or np.ndarray
    :param bin_edges: Monotonically increasing bin edges, at least two
    :type bin_edges: Sequence[float] | np.ndarray
    :param return_kinds: If True, also return the kind of each metric (see :class:`MetricKind`)
    :type return_kinds: bool

    :return: Dictionary of height bin metrics; with ``return_kinds=True`` a tuple of this
        dictionary and a dictionary with the same keys mapping to the kind of each metric
    :rtype: dict | tuple[dict, dict[str, MetricKind]]
    """
    z = np.asarray(z, dtype=float)
    bin_edges = np.asarray(bin_edges, dtype=float)
    if bin_edges.ndim != 1 or bin_edges.shape[0] < 2:
        raise ValueError("bin_edges must be a 1D sequence of at least two edges")
    if np.any(np.diff(bin_edges) <= 0):
        raise ValueError("bin_edges must be strictly increasing")

    counts, _ = np.histogram(z[~np.isnan(z)], bins=bin_edges)
    total_points = int(z.shape[0])
    binned_points = int(counts.sum())
    n_bins = counts.shape[0]

    if binned_points > 0:
        fractions = counts / binned_points
    else:
        fractions = np.full(n_bins, np.nan)

    if binned_points > 0 and n_bins > 1:
        p = fractions[fractions > 0]
        entropy = float(-np.sum(p * np.log(p)) / np.log(n_bins))
    else:
        entropy = np.nan

    metrics: dict[str, float] = {
        "total points": total_points,
        "number of points outside height bins": total_points - binned_points,
    }
    kinds = dict.fromkeys(metrics, MetricKind.COUNT)
    for i, (count, fraction) in enumerate(zip(counts, fractions)):
        metrics[f"number of points in height bin {i}"] = int(count)
        metrics[f"fraction of points in height bin {i}"] = fraction
        kinds[f"number of points in height bin {i}"] = MetricKind.COUNT
        kinds[f"fraction of points in height bin {i}"] = MetricKind.FRACTION
    metrics["vertical entropy (normalized)"] = entropy
    kinds["vertical entropy (normalized)"] = MetricKind.BOUNDED_INDEX
    if return_kinds:
        return metrics, kinds
    return metrics
