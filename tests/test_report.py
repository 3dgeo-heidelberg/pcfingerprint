import numpy as np

import pcfingerprint
from pcfingerprint.report import Metric, _metrics_table, _summary_stats_table


def _z_metric():
    z_ref = np.arange(101, dtype=float)
    z_cmp = np.arange(101, dtype=float) * 2
    ref = pcfingerprint.PointCloud(coords=np.column_stack([z_ref, z_ref, z_ref]))
    cmp = pcfingerprint.PointCloud(coords=np.column_stack([z_cmp, z_cmp, z_cmp]))
    return Metric(
        key="z", display_name="z", reference=(ref, "z"), compares=[(cmp, "z")]
    )


def test_summary_stats_table_without_percentiles():
    df = _summary_stats_table(_z_metric()).table_df
    assert "p50" not in list(df["Statistics"])


def test_summary_stats_table_with_percentiles():
    df = _summary_stats_table(_z_metric(), percentiles=(5, 95)).table_df
    rows = df.set_index("Statistics")
    assert list(rows.loc["p5"]) == ["5.0000", "10.0000"]
    assert list(rows.loc["p95"]) == ["95.0000", "190.0000"]


def test_metrics_table_layout_and_formatting():
    metrics_reference = {
        "total points": 1234,
        "number of points in class ground": 1000,
        "fraction of points in class ground": 0.5,
        "vertical entropy": 0.25,
    }
    metrics_compare = [
        {
            "total points": 10,
            "number of points in class ground": 2,
            "fraction of points in class ground": 0.2,
            "vertical entropy": 0.75,
        },
        {
            "total points": 1000000,
            "number of points in class ground": 0,
            "fraction of points in class ground": 0.0,
            "vertical entropy": 1.0,
        },
    ]

    table = _metrics_table(
        metrics_reference, metrics_compare, caption="My caption", label_column="Label"
    )
    df = table.table_df

    assert list(df.columns) == ["Label", "Reference", "Comparison 1", "Comparison 2"]
    assert list(df["Label"]) == list(metrics_reference.keys())

    rows = df.set_index("Label")
    # integer formatting with thousand separator
    assert list(rows.loc["total points"]) == ["1,234", "10", "1,000,000"]
    assert list(rows.loc["number of points in class ground"]) == ["1,000", "2", "0"]
    # percentage formatting
    assert list(rows.loc["fraction of points in class ground"]) == [
        "50.000%",
        "20.000%",
        "0.000%",
    ]
    # other values are left unformatted
    assert list(rows.loc["vertical entropy"]) == [0.25, 0.75, 1.0]


def test_metrics_table_default_label_column():
    table = _metrics_table({"a": 1.0}, [{"a": 2.0}], caption="c")
    assert list(table.table_df.columns) == ["Metrics", "Reference", "Comparison 1"]
