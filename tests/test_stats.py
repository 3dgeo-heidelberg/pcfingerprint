import numpy as np
import pytest

from pcfingerprint.stats import (
    MetricKind,
    compute_class_distribution_metrics,
    compute_height_bin_edges,
    compute_height_bin_metrics,
    compute_return_number_metrics,
    compute_statistics,
)


def test_compute_statistics_no_percentiles_by_default():
    stats = compute_statistics(np.arange(101, dtype=float))
    assert not any(
        k.startswith("p") and k[1:].replace(".", "").isdigit() for k in stats
    )


def test_compute_statistics_percentiles():
    data = np.arange(101, dtype=float)  # 0..100, so percentile q == q
    stats = compute_statistics(data, percentiles=(5, 25, 50, 75, 95))
    for q in (5, 25, 50, 75, 95):
        assert stats[f"p{q}"] == pytest.approx(q)


def test_compute_statistics_percentile_keys_and_nan():
    data = np.array([np.nan, 0.0, 10.0])
    stats = compute_statistics(data, percentiles=[2.5, 50.0])
    # keys drop trailing zeros, NaN values are ignored
    assert [k for k in stats if k in ("p2.5", "p50")] == ["p2.5", "p50"]
    assert stats["p50"] == pytest.approx(5.0)
    assert stats["p2.5"] == pytest.approx(0.25)


def test_compute_statistics_percentiles_with_other_groups_disabled():
    stats = compute_statistics(
        np.arange(11, dtype=float),
        location_stats=False,
        spread_stats=False,
        percentiles=[10],
    )
    assert stats == {"p10": pytest.approx(1.0)}


def test_compute_statistics_invalid_percentile():
    with pytest.raises(ValueError):
        compute_statistics(np.arange(10, dtype=float), percentiles=[150])


@pytest.mark.parametrize(
    "z_min,z_max,bin_width,expected",
    [
        # bins are centred on multiples of the bin width: ground at z = 0 is in bin 0
        (0.0, 25.0, 1.0, np.arange(27) - 0.5),
        (-0.1181, 25.2287, 1.0, np.arange(27) - 0.5),
        (0.2, 24.3, 1.0, np.arange(26) - 0.5),
        (0.0, 5.0, 2.0, np.array([-1.0, 1.0, 3.0, 5.0])),
        (312.7, 315.0, 1.0, np.array([312.5, 313.5, 314.5, 315.5])),
        # z_min exactly on a half-width value
        (-1.5, 0.5, 1.0, np.array([-1.5, -0.5, 0.5])),
        (-3.0, 1.0, 2.0, np.array([-3.0, -1.0, 1.0])),
        (3.0, 3.0, 1.0, np.array([2.5, 3.5])),
    ],
)
def test_compute_height_bin_edges(z_min, z_max, bin_width, expected):
    np.testing.assert_allclose(
        compute_height_bin_edges(z_min, z_max, bin_width), expected
    )


@pytest.mark.parametrize(
    "start,expected",
    [
        (0.1, np.array([0.1, 1.1, 2.1, 3.1])),
        (-1.0, np.array([-1.0, 0.0, 1.0, 2.0, 3.0])),
    ],
)
def test_compute_height_bin_edges_start(start, expected):
    np.testing.assert_allclose(
        compute_height_bin_edges(0.2, 3.0, 1.0, start=start), expected
    )


def test_compute_height_bin_edges_start_above_min_warns(caplog):
    caplog.set_level("WARNING")
    edges = compute_height_bin_edges(0.2, 3.0, 1.0, start=1.0)
    np.testing.assert_allclose(edges, [1.0, 2.0, 3.0])
    assert "above the minimum height" in caplog.text


def test_compute_height_bin_edges_invalid_start():
    with pytest.raises(ValueError):
        compute_height_bin_edges(0.0, 1.0, 1.0, start=np.nan)


@pytest.mark.parametrize("bin_width", [0.0, -1.0])
def test_compute_height_bin_edges_invalid_width(bin_width):
    with pytest.raises(ValueError):
        compute_height_bin_edges(0.0, 10.0, bin_width)


@pytest.mark.parametrize("z_min,z_max", [(np.nan, 1.0), (0.0, np.inf), (2.0, 1.0)])
def test_compute_height_bin_edges_invalid_range(z_min, z_max):
    with pytest.raises(ValueError):
        compute_height_bin_edges(z_min, z_max, 1.0)


def test_compute_height_bin_metrics_counts_and_fractions():
    # bins [0, 1), [1, 2), [2, 3]; 3.0 falls into the last (closed) bin
    z = np.array([0.0, 0.5, 1.0, 2.5, 3.0, -0.1, 3.5, np.nan])
    metrics = compute_height_bin_metrics(z, [0, 1, 2, 3])

    assert metrics["total points"] == 8
    assert metrics["number of points outside height bins"] == 3
    assert metrics["number of points in height bin 0"] == 2
    assert metrics["number of points in height bin 1"] == 1
    assert metrics["number of points in height bin 2"] == 2
    assert metrics["fraction of points in height bin 0"] == pytest.approx(0.4)
    assert metrics["fraction of points in height bin 1"] == pytest.approx(0.2)
    assert metrics["fraction of points in height bin 2"] == pytest.approx(0.4)


def test_compute_height_bin_metrics_key_order():
    metrics = compute_height_bin_metrics([0.5, 1.5], [0, 1, 2])
    assert list(metrics) == [
        "total points",
        "number of points outside height bins",
        "number of points in height bin 0",
        "fraction of points in height bin 0",
        "number of points in height bin 1",
        "fraction of points in height bin 1",
        "vertical entropy (normalized)",
    ]


def test_compute_height_bin_metrics_entropy_uniform():
    z = np.array([0.5, 1.5, 2.5, 3.5])
    metrics = compute_height_bin_metrics(z, [0, 1, 2, 3, 4])
    assert metrics["vertical entropy (normalized)"] == pytest.approx(1.0)


def test_compute_height_bin_metrics_entropy_single_bin_occupied():
    z = np.full(10, 0.5)
    metrics = compute_height_bin_metrics(z, [0, 1, 2, 3])
    assert metrics["vertical entropy (normalized)"] == pytest.approx(0.0)


def test_compute_height_bin_metrics_entropy_value():
    # fractions 0.5, 0.25, 0.25, 0 over four bins
    z = np.array([0.5, 0.5, 1.5, 2.5])
    metrics = compute_height_bin_metrics(z, [0, 1, 2, 3, 4])
    p = np.array([0.5, 0.25, 0.25])
    expected = -np.sum(p * np.log(p)) / np.log(4)
    assert metrics["vertical entropy (normalized)"] == pytest.approx(expected)


def test_compute_height_bin_metrics_entropy_independent_of_point_count():
    z = np.array([0.5, 0.5, 1.5, 2.5])
    edges = [0, 1, 2, 3, 4]
    assert compute_height_bin_metrics(z, edges)[
        "vertical entropy (normalized)"
    ] == pytest.approx(
        compute_height_bin_metrics(np.repeat(z, 100), edges)[
            "vertical entropy (normalized)"
        ]
    )


def test_compute_height_bin_metrics_one_bin_entropy_nan():
    metrics = compute_height_bin_metrics([0.5, 0.7], [0, 1])
    assert np.isnan(metrics["vertical entropy (normalized)"])
    assert metrics["fraction of points in height bin 0"] == pytest.approx(1.0)


def test_compute_height_bin_metrics_no_points_in_bins():
    metrics = compute_height_bin_metrics([5.0, 6.0], [0, 1, 2])
    assert metrics["number of points outside height bins"] == 2
    assert np.isnan(metrics["fraction of points in height bin 0"])
    assert np.isnan(metrics["vertical entropy (normalized)"])


def test_compute_height_bin_metrics_non_integer_and_negative_edges():
    metrics = compute_height_bin_metrics([-0.4, 0.1, 0.6], [-0.5, 0, 0.5, 1.0])
    assert metrics["number of points in height bin 0"] == 1
    assert metrics["number of points in height bin 1"] == 1
    assert metrics["number of points in height bin 2"] == 1


@pytest.mark.parametrize("edges", [[0], [0, 1, 1], [2, 1], [[0, 1], [1, 2]]])
def test_compute_height_bin_metrics_invalid_edges(edges):
    with pytest.raises(ValueError):
        compute_height_bin_metrics([0.5], edges)


def test_compute_statistics_kinds():
    data = np.arange(101, dtype=float)
    stats, kinds = compute_statistics(
        data, shape_stats=True, percentiles=(5, 50), return_kinds=True
    )
    # same keys in the same order as the statistics
    assert list(kinds) == list(stats)
    location = ["mean", "median", "mode", "min", "max", "p5", "p50"]
    scale = ["std dev", "variance", "range", "iqr"]
    unitless = ["cov", "skewness", "kurtosis"]
    assert all(kinds[k] is MetricKind.LOCATION for k in location)
    assert all(kinds[k] is MetricKind.SCALE for k in scale)
    assert all(kinds[k] is MetricKind.UNITLESS for k in unitless)


@pytest.mark.parametrize(
    "options",
    [
        {"location_stats": False, "spread_stats": False, "percentiles": [25]},
        {"location_stats": True, "spread_stats": False},
        {"location_stats": False, "spread_stats": True, "shape_stats": True},
    ],
)
def test_compute_statistics_kinds_follow_options(options):
    stats, kinds = compute_statistics(
        np.arange(10, dtype=float), return_kinds=True, **options
    )
    assert list(kinds) == list(stats)


def test_compute_statistics_without_kinds_returns_dict():
    assert isinstance(compute_statistics(np.arange(10, dtype=float)), dict)


def test_compute_return_number_metrics_kinds():
    return_number = np.array([1, 1, 2, 1, 2, 3])
    number_of_returns = np.array([1, 2, 2, 3, 3, 3])
    metrics, kinds = compute_return_number_metrics(
        return_number, number_of_returns, return_kinds=True
    )
    assert metrics == compute_return_number_metrics(return_number, number_of_returns)
    assert list(kinds) == list(metrics)
    for key, kind in kinds.items():
        expected = (
            MetricKind.FRACTION if key.startswith("fraction") else MetricKind.COUNT
        )
        assert kind is expected, key


def test_compute_class_distribution_metrics_kinds():
    labels = np.array([2, 2, 5, 6])
    metrics, kinds = compute_class_distribution_metrics(
        labels,
        target_classes=[2, 5, 6, 9],
        class_mapping={2: "Ground", 5: "High Vegetation", 6: "Building", 9: "Water"},
        return_kinds=True,
    )
    assert list(kinds) == list(metrics)
    assert kinds["total points"] is MetricKind.COUNT
    assert kinds["number of points in class Water"] is MetricKind.COUNT
    assert kinds["fraction of points in class Ground"] is MetricKind.FRACTION
    assert kinds["fraction of points in class Water"] is MetricKind.FRACTION


def test_compute_height_bin_metrics_kinds():
    metrics, kinds = compute_height_bin_metrics(
        [0.5, 1.5, 1.6, 5.0], [0, 1, 2, 3], return_kinds=True
    )
    assert list(kinds) == list(metrics)
    assert kinds["total points"] is MetricKind.COUNT
    assert kinds["number of points outside height bins"] is MetricKind.COUNT
    for i in range(3):
        assert kinds[f"number of points in height bin {i}"] is MetricKind.COUNT
        assert kinds[f"fraction of points in height bin {i}"] is MetricKind.FRACTION
    assert kinds["vertical entropy (normalized)"] is MetricKind.BOUNDED_INDEX
