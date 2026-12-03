import numpy as np
import pytest

from pcfingerprint.stats import compute_statistics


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
