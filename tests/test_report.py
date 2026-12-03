import numpy as np
import pytest
from numerous.html_report_generator import DataFrameTable

import pcfingerprint
from pcfingerprint.report import (
    DEVIATION_HIGHLIGHT_NOTE,
    DEVIATION_NOTE,
    Metric,
    _closest_and_farthest,
    _deviation,
    _deviation_colour,
    _deviations_table,
    _format_deviation,
    _metrics_content,
    _metrics_table,
    _ScopedTabs,
    _summary_stats_content,
    _summary_stats_table,
)
from pcfingerprint.stats import MetricKind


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

    kinds = {
        "total points": MetricKind.COUNT,
        "number of points in class ground": MetricKind.COUNT,
        "fraction of points in class ground": MetricKind.FRACTION,
        "vertical entropy": MetricKind.BOUNDED_INDEX,
    }
    table = _metrics_table(
        metrics_reference,
        metrics_compare,
        kinds,
        caption="My caption",
        label_column="Label",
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
    # other numbers with four decimal places
    assert list(rows.loc["vertical entropy"]) == ["0.2500", "0.7500", "1.0000"]


def test_metrics_table_nan_shown_as_na():
    table = _metrics_table(
        {"fraction of x": np.nan, "number of x": 3, "vertical entropy": np.nan},
        [{"fraction of x": 0.5, "number of x": 4, "vertical entropy": 0.5}],
        {
            "fraction of x": MetricKind.FRACTION,
            "number of x": MetricKind.COUNT,
            "vertical entropy": MetricKind.BOUNDED_INDEX,
        },
        caption="c",
    )
    rows = table.table_df.set_index("Metrics")
    assert list(rows.loc["fraction of x"]) == ["n/a", "50.000%"]
    assert list(rows.loc["vertical entropy"]) == ["n/a", "0.5000"]


def test_metrics_table_default_label_column():
    table = _metrics_table(
        {"a": 1.0}, [{"a": 2.0}], {"a": MetricKind.LOCATION}, caption="c"
    )
    assert list(table.table_df.columns) == ["Metrics", "Reference", "Comparison 1"]


def test_metrics_table_formats_by_kind_not_by_name():
    # the key names suggest other formats; the kinds decide
    table = _metrics_table(
        {"fraction-like name": 0.5, "number-like name": 1234.5},
        [{"fraction-like name": 0.25, "number-like name": 2.0}],
        {
            "fraction-like name": MetricKind.LOCATION,
            "number-like name": MetricKind.SCALE,
        },
        caption="c",
    )
    rows = table.table_df.set_index("Metrics")
    assert list(rows.loc["fraction-like name"]) == ["0.5000", "0.2500"]
    assert list(rows.loc["number-like name"]) == ["1234.5000", "2.0000"]


def test_metrics_table_missing_kind_raises():
    with pytest.raises(ValueError, match="b"):
        _metrics_table(
            {"a": 1.0, "b": 2.0},
            [{"a": 1.0, "b": 2.0}],
            {"a": MetricKind.LOCATION},
            caption="c",
        )


def test_metrics_table_integer_values_without_decimals():
    table = _metrics_table(
        {"mode": 3, "share": 1},
        [{"mode": np.int64(1234), "share": 0}],
        {"mode": MetricKind.LOCATION, "share": MetricKind.FRACTION},
        caption="c",
    )
    rows = table.table_df.set_index("Metrics")
    assert list(rows.loc["mode"]) == ["3", "1,234"]
    # fractions stay percentages, also for integer values
    assert list(rows.loc["share"]) == ["100.000%", "0.000%"]


def test_summary_stats_table_formats_by_kind():
    intensity_ref = np.array([1, 2, 2, 3, 10], dtype=int)
    intensity_cmp = np.array([2, 4, 4, 6, 20], dtype=int)
    ref = pcfingerprint.PointCloud(coords=np.zeros((5, 3)))
    cmp = pcfingerprint.PointCloud(coords=np.zeros((5, 3)))
    ref.intensity = intensity_ref
    cmp.intensity = intensity_cmp
    metric = Metric(
        key="intensity",
        display_name="intensity",
        reference=(ref, "intensity"),
        compares=[(cmp, "intensity")],
    )
    rows = _summary_stats_table(metric).table_df.set_index("Statistics")
    # integer mode, min and max without decimals
    assert list(rows.loc["mode"]) == ["2", "4"]
    assert list(rows.loc["max"]) == ["10", "20"]
    # float statistics with four decimal places
    assert list(rows.loc["mean"]) == ["3.6000", "7.2000"]
    assert list(rows.loc["cov"]) == [
        f"{np.std(intensity_ref) / 3.6:.4f}",
        f"{np.std(intensity_cmp) / 7.2:.4f}",
    ]


def test_summary_stats_table_nan_shown_as_na():
    # cov is NaN when the mean is 0
    ref = pcfingerprint.PointCloud(coords=np.zeros((4, 3)))
    cmp = pcfingerprint.PointCloud(
        coords=np.column_stack([np.zeros(4), np.zeros(4), [1.0, 2.0, 3.0, 4.0]])
    )
    metric = Metric(
        key="z", display_name="z", reference=(ref, "z"), compares=[(cmp, "z")]
    )
    rows = _summary_stats_table(metric).table_df.set_index("Statistics")
    assert list(rows.loc["cov"]) == ["n/a", f"{np.std([1, 2, 3, 4]) / 2.5:.4f}"]


def _report_html(output_folder) -> str:
    return (output_folder / "index.html").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "vis_backend,profile_file",
    [("matplotlib", "vertical_profile.png"), ("plotly", "vertical_profile.html")],
)
def test_report_height_metrics_vertical_profile(
    tmp_path, pc_pair_with_coords, vis_backend, profile_file
):
    pc_pair_with_coords.generate_report(
        output_folder=tmp_path,
        attribute_list=["z"],
        summary_statistics=False,
        height_metrics=True,
        visualizations=[],
        vis_backend=vis_backend,
        preview=False,
    )
    assert any(tmp_path.rglob(profile_file))
    assert profile_file in _report_html(tmp_path)


def test_report_height_metrics_section(tmp_path):
    ref = pcfingerprint.PointCloud(
        coords=np.column_stack([np.zeros(4), np.zeros(4), [0.5, 1.5, 2.5, 3.5]])
    )
    cmp = pcfingerprint.PointCloud(
        coords=np.column_stack([np.zeros(3), np.zeros(3), [0.5, 0.6, 7.2]])
    )
    pair = pcfingerprint.PointCloudPair()
    pair.reference = ref
    pair.compare = [cmp]
    pair.generate_report(
        output_folder=tmp_path,
        attribute_list=["z"],
        summary_statistics=False,
        height_metrics=True,
        height_bin_width=2.0,
        visualizations=[],
        preview=False,
    )
    html = _report_html(tmp_path)
    assert "Height Distribution Metrics" in html
    # shared bins over the overall z range (0.5 to 7.2), centred on multiples of 2:
    # -1 to 1, 1 to 3, 3 to 5, 5 to 7, 7 to 9
    for i in range(5):
        assert f"number of points in height bin {i}<" in html
    assert "height bin 5<" not in html
    assert "5 height bins of width 2, bin 0 starting at z = -1" in html
    assert "vertical entropy (normalized)" in html


def test_report_height_metrics_bins_start_at_min_z(tmp_path):
    """With absolute heights far from 0, the bins start below min z, centred on whole metres."""
    z_ref = np.array([312.7, 313.2, 314.9])
    z_cmp = np.array([312.4, 315.5])
    pair = pcfingerprint.PointCloudPair()
    pair.reference = pcfingerprint.PointCloud(
        coords=np.column_stack([np.zeros(3), np.zeros(3), z_ref])
    )
    pair.compare = [
        pcfingerprint.PointCloud(
            coords=np.column_stack([np.zeros(2), np.zeros(2), z_cmp])
        )
    ]
    pair.generate_report(
        output_folder=tmp_path,
        attribute_list=["z"],
        summary_statistics=False,
        height_metrics=True,
        visualizations=[],
        preview=False,
    )
    html = _report_html(tmp_path)
    # bins 311.5-312.5, ..., 314.5-315.5
    assert "4 height bins of width 1, bin 0 starting at z = 311.5" in html
    assert "height bin 3<" in html
    assert "height bin 4<" not in html


def test_report_height_bin_start(tmp_path, pc_pair_with_coords):
    pc_pair_with_coords.generate_report(
        output_folder=tmp_path,
        attribute_list=["z"],
        summary_statistics=False,
        height_metrics=True,
        height_bin_width=2.5,
        height_bin_start=-0.25,
        visualizations=[],
        preview=False,
    )
    assert "width 2.5, bin 0 starting at z = -0.25" in _report_html(tmp_path)


def test_report_without_height_metrics(tmp_path, pc_pair_with_coords):
    pc_pair_with_coords.generate_report(
        output_folder=tmp_path,
        attribute_list=["z"],
        visualizations=[],
        preview=False,
    )
    assert "Height Distribution Metrics" not in _report_html(tmp_path)


def test_report_class_distribution_only(tmp_path, pc_pair_with_coords_and_attr):
    """Class distribution must work without summary statistics or return number metrics."""
    pc_pair_with_coords_and_attr.generate_report(
        output_folder=tmp_path,
        attribute_list=["z"],
        summary_statistics=False,
        class_distribution=True,
        return_number_metrics=False,
        visualizations=[],
        preview=False,
    )
    assert "Class Distribution Metrics" in _report_html(tmp_path)


@pytest.mark.parametrize(
    "vis_backend,suffix", [("matplotlib", "png"), ("plotly", "html")]
)
def test_report_transect(tmp_path, pc_pair_with_coords_and_attr, vis_backend, suffix):
    pc_pair_with_coords_and_attr.generate_report(
        output_folder=tmp_path,
        attribute_list=["z"],
        summary_statistics=False,
        visualizations=["transect"],
        vis_backend=vis_backend,
        transect_attributes=["classification", "intensity"],
        transect_axis="y",
        transect_width=2.0,
        transect_position=4.0,
        preview=False,
    )
    html = _report_html(tmp_path)
    assert "Transects" in html
    assert "centred at x = 4.00 (x from 3.00 to 5.00)" in html
    for attribute in ["classification", "intensity"]:
        assert f"transect_y_{attribute}.{suffix}" in html
        assert any(tmp_path.rglob(f"transect_y_{attribute}.{suffix}"))


@pytest.mark.parametrize("vis_backend", ["matplotlib", "plotly"])
def test_report_transect_several_positions(
    tmp_path, pc_pair_with_coords_and_attr, vis_backend
):
    pc_pair_with_coords_and_attr.generate_report(
        output_folder=tmp_path,
        attribute_list=["z"],
        summary_statistics=False,
        visualizations=["transect"],
        vis_backend=vis_backend,
        transect_attributes=["z"],
        transect_n_positions=3,
        preview=False,
    )
    html = _report_html(tmp_path)
    assert "at 3 positions from y = " in html
    if vis_backend == "matplotlib":
        assert "select with the dropdown" in html
        for k in range(3):
            assert f"transect_x_z_{k}.png" in html
        # the middle position is shown first
        assert "switchImage_" in html and "(1);" in html
    else:
        assert "select with the slider" in html
        assert "transect_x_z.html" in html


@pytest.mark.parametrize(
    "reference,compare,kind,expected",
    [
        # counts: absolute and relative
        (1000, 1100, MetricKind.COUNT, "+100 (+10.00%)"),
        (np.int64(2000), np.int64(500), MetricKind.COUNT, "-1,500 (-75.00%)"),
        (0, 5, MetricKind.COUNT, "+5 (n/a)"),
        # spreads: absolute and relative
        (2.0, 2.5, MetricKind.SCALE, "+0.5000 (+25.00%)"),
        (0.0, 0.1, MetricKind.SCALE, "+0.1000 (n/a)"),
        # fractions: percentage points
        (0.5, 0.4875, MetricKind.FRACTION, "-1.250 pp"),
        (1, 0, MetricKind.FRACTION, "-100.000 pp"),
        # location and unit-free statistics: absolute only
        (10.0, 10.4, MetricKind.LOCATION, "+0.4000"),
        (-3.0, -5.0, MetricKind.LOCATION, "-2.0000"),
        (0.25, 0.75, MetricKind.BOUNDED_INDEX, "+0.5000"),
        (0.0, -0.3, MetricKind.UNITLESS, "-0.3000"),
        # integer location values (e.g. mode, min/max of integer data)
        (1200, 3, MetricKind.LOCATION, "-1,197"),
        # unsigned integers do not wrap around
        (np.uint16(10), np.uint16(5), MetricKind.LOCATION, "-5"),
        # missing values
        (np.nan, 1.0, MetricKind.SCALE, "n/a"),
        (1.0, np.nan, MetricKind.FRACTION, "n/a"),
        (3, None, MetricKind.LOCATION, "n/a"),
    ],
)
def test_format_deviation(reference, compare, kind, expected):
    assert _format_deviation(reference, compare, kind) == expected


def test_deviations_table():
    table = _deviations_table(
        {"total points": 1000, "fraction of x": 0.5, "mean": 2.0},
        [
            {"total points": 1500, "fraction of x": 0.25, "mean": 1.5},
            {"total points": 1000, "fraction of x": 0.5, "mean": 2.0},
        ],
        {
            "total points": MetricKind.COUNT,
            "fraction of x": MetricKind.FRACTION,
            "mean": MetricKind.LOCATION,
        },
        caption="c",
        label_column="Label",
    )
    df = table.table_df
    assert list(df.columns) == ["Label", "Reference", "Comparison 1", "Comparison 2"]
    rows = df.set_index("Label")
    # the reference column keeps the absolute reference values
    assert list(rows["Reference"]) == ["1,000", "50.000%", "2.0000"]
    assert list(rows["Comparison 1"]) == ["+500 (+50.00%)", "-25.000 pp", "-0.5000"]
    assert list(rows["Comparison 2"]) == ["+0 (+0.00%)", "+0.000 pp", "+0.0000"]
    assert table.caption.notes == [DEVIATION_NOTE, DEVIATION_HIGHLIGHT_NOTE]


def test_deviations_table_missing_kind_raises():
    with pytest.raises(ValueError, match="b"):
        _deviations_table(
            {"a": 1.0, "b": 2.0},
            [{"a": 1.0, "b": 2.0}],
            {"a": MetricKind.LOCATION},
            caption="c",
        )


def test_metrics_content_with_reference_has_absolute_and_deviation_tabs():
    content = _metrics_content(
        {"a": 1.0}, [{"a": 2.0}], {"a": MetricKind.LOCATION}, caption="c"
    )
    assert isinstance(content, _ScopedTabs)
    assert list(content.tabs) == ["Absolute", "Deviations"]
    assert list(content.tabs["Absolute"].table_df["Comparison 1"]) == ["2.0000"]
    assert list(content.tabs["Deviations"].table_df["Comparison 1"]) == ["+1.0000"]


def test_metrics_content_without_reference_is_absolute_table():
    content = _metrics_content(
        None, [{"a": 1.0}, {"a": 2.0}], {"a": MetricKind.LOCATION}, caption="c"
    )
    assert isinstance(content, DataFrameTable)
    assert list(content.table_df.columns) == ["Metrics", "Comparison 1", "Comparison 2"]


def test_summary_stats_content_with_reference():
    content = _summary_stats_content(_z_metric(), percentiles=(50,))
    assert isinstance(content, _ScopedTabs)
    deviations = content.tabs["Deviations"].table_df.set_index("Statistics")
    # z of the comparison is twice the reference z (0 to 100)
    # locations also in reference standard deviations (std of 0..100 is 29.15)
    sigma = 50 / np.std(np.arange(101))
    assert deviations.loc["mean", "Comparison 1"] == f"+50.0000 (+{sigma:.2f} σ)"
    assert deviations.loc["std dev", "Comparison 1"].endswith("(+100.00%)")
    assert deviations.loc["p50", "Comparison 1"] == f"+50.0000 (+{sigma:.2f} σ)"
    # spreads and unit-free statistics are not standardized
    assert "σ" not in deviations.loc["std dev", "Comparison 1"]
    assert "σ" not in deviations.loc["cov", "Comparison 1"]


def test_summary_stats_content_without_reference():
    metric = _z_metric()
    metric.reference = None
    content = _summary_stats_content(metric)
    assert isinstance(content, DataFrameTable)
    assert "Reference" not in content.table_df.columns


def test_summary_stats_table_without_reference():
    metric = _z_metric()
    metric.reference = None
    df = _summary_stats_table(metric).table_df
    assert list(df.columns) == ["Statistics", "Comparison 1"]


class _FakeReport:
    """The parts of a report that tabs and tables use when rendered."""

    def __init__(self):
        self.table_number = 0
        self._next_tabs_id = 0
        self._next_tab_panel_id = 0

    def _allocate_tabs_id(self):
        self._next_tabs_id += 1
        return self._next_tabs_id - 1

    def _allocate_tab_panel_id(self):
        self._next_tab_panel_id += 1
        return self._next_tab_panel_id - 1


def test_scoped_tabs_only_switch_their_own_children():
    inner = _ScopedTabs()
    inner.add_tabs({"Absolute": "<p>abs</p>", "Deviations": "<p>dev</p>"})
    outer = _ScopedTabs()
    outer.add_tabs({"z": inner, "intensity": "<p>i</p>"})
    html = outer._as_html(_FakeReport())
    # each tabs block has its own root and script, and the scripts only select
    # direct children of their root, so switching the outer tabs keeps the inner ones
    assert f'id="tabs_{outer.id}"' in html
    assert f'id="tabs_{inner.id}"' in html
    assert html.count(":scope > .tabcontent") == 2
    assert "getElementsByClassName" not in html
    for label in ["Absolute", "Deviations", "z", "intensity"]:
        assert f">{label}</button>" in html


def test_report_metric_tables_have_deviation_tabs(tmp_path, pc_pair_with_coords):
    pc_pair_with_coords.generate_report(
        output_folder=tmp_path,
        attribute_list=["z"],
        summary_statistics=True,
        height_metrics=True,
        visualizations=[],
        preview=False,
    )
    html = _report_html(tmp_path)
    assert ">Absolute</button>" in html
    assert ">Deviations</button>" in html
    assert "Height Distribution Metrics: " in html
    assert "deviations from the reference" in html


@pytest.mark.parametrize(
    "reference,compare,std,expected",
    [
        (10.0, 10.4, 2.0, "+0.4000 (+0.20 σ)"),
        (10.0, 9.0, 0.5, "-1.0000 (-2.00 σ)"),
        (5, 3, 4.0, "-2 (-0.50 σ)"),
        # no standardization without a usable std
        (10.0, 10.4, 0.0, "+0.4000"),
        (10.0, 10.4, np.nan, "+0.4000"),
        (10.0, 10.4, None, "+0.4000"),
    ],
)
def test_format_deviation_location_standardized(reference, compare, std, expected):
    assert _format_deviation(reference, compare, MetricKind.LOCATION, std) == expected


@pytest.mark.parametrize("kind", [MetricKind.SCALE, MetricKind.UNITLESS])
def test_format_deviation_std_only_for_locations(kind):
    assert "σ" not in _format_deviation(1.0, 2.0, kind, reference_std=1.0)


@pytest.mark.parametrize(
    "deviations,closest,farthest",
    [
        ([0.1, -0.5, 0.3], {0}, {1}),
        ([-0.2, 0.2, 1.0], {0, 1}, {2}),  # ties are all marked
        ([0.4, None, -0.1], {2}, {0}),  # missing deviations are ignored
        ([0.3, 0.3], set(), set()),  # all equal: nothing marked
        ([0.3], set(), set()),  # one comparison: nothing marked
        ([0.3, None], set(), set()),
    ],
)
def test_closest_and_farthest(deviations, closest, farthest):
    assert _closest_and_farthest(deviations) == (closest, farthest)


def test_deviation_colour_direction_and_strength():
    below = _deviation_colour(
        _deviation(0.5, 0.45, MetricKind.FRACTION), MetricKind.FRACTION
    )
    above = _deviation_colour(
        _deviation(0.5, 0.6, MetricKind.FRACTION), MetricKind.FRACTION
    )
    # 5 pp below: full colour (opacity 0.6) in blue; 10 pp above: capped, in orange
    assert below == "rgba(33, 102, 172, 0.600)"
    assert above == "rgba(230, 97, 1, 0.600)"
    # 10 % relative deviation of a count: 0.4 of the full colour
    half = _deviation_colour(_deviation(100, 110, MetricKind.COUNT), MetricKind.COUNT)
    assert half == "rgba(230, 97, 1, 0.240)"


@pytest.mark.parametrize(
    "deviation,kind",
    [
        (_deviation(1.0, 1.0, MetricKind.SCALE), MetricKind.SCALE),  # no deviation
        (_deviation(0, 5, MetricKind.COUNT), MetricKind.COUNT),  # reference 0
        (_deviation(1.0, 2.0, MetricKind.LOCATION), MetricKind.LOCATION),  # no std
        (_deviation(np.nan, 2.0, MetricKind.SCALE), MetricKind.SCALE),  # missing
    ],
)
def test_deviation_colour_none(deviation, kind):
    assert _deviation_colour(deviation, kind) is None


def test_deviations_table_highlights_closest_and_farthest():
    table = _deviations_table(
        {"mean": 2.0, "total points": 100},
        [
            {"mean": 2.5, "total points": 100},
            {"mean": 1.9, "total points": 100},
            {"mean": 3.0, "total points": 100},
        ],
        {"mean": MetricKind.LOCATION, "total points": MetricKind.COUNT},
        caption="c",
        reference_std=1.0,
    )
    # the style frame holds only CSS, so index it by the labels of the table
    styles = table.cell_styles.set_axis(table.table_df["Metrics"], axis=0)
    assert "font-weight: bold" in styles.loc["mean", "Comparison 2"]
    assert "text-decoration: underline" in styles.loc["mean", "Comparison 3"]
    middle = styles.loc["mean", "Comparison 1"]
    assert "bold" not in middle and "underline" not in middle
    # 0.5 σ above the reference: half of the full colour, in orange
    assert "background-color: rgba(230, 97, 1, 0.300)" in middle
    # no deviation at all: no colour and no marks
    assert set(styles.loc["total points"]) == {""}
    # the reference and label columns are never styled
    assert set(styles["Reference"]) == {""}


def test_deviations_table_html_keeps_table_class_and_cell_styles():
    table = _deviations_table(
        {"mean": 2.0},
        [{"mean": 2.5}, {"mean": 1.0}],
        {"mean": MetricKind.LOCATION},
        caption="c",
        reference_std=1.0,
    )
    html = table.as_html_figure_content()
    assert 'class="dataframe"' in html
    assert "font-weight: bold" in html
    assert "text-decoration: underline" in html
    assert "+0.5000 (+0.50 σ)" in html
