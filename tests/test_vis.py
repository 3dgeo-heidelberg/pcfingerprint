import matplotlib.pyplot as plt
import numpy as np
import pytest

from pcfingerprint import vis_matplotlib, vis_plotly
from pcfingerprint.vis_common import vertical_profile_steps

EDGES = np.array([0.0, 1.0, 2.0, 3.0])
PROFILES = [np.array([0.5, 0.3, 0.2]), np.array([0.1, 0.1, 0.8])]
LABELS = ["Reference Point Cloud", "Comparison Point Cloud 1"]


def test_vertical_profile_steps():
    x, y = vertical_profile_steps([0.5, 0.3, 0.2], EDGES)
    np.testing.assert_allclose(x, [0.5, 0.5, 0.3, 0.3, 0.2, 0.2])
    np.testing.assert_allclose(y, [0.0, 1.0, 1.0, 2.0, 2.0, 3.0])


def test_vertical_profile_steps_length_mismatch():
    with pytest.raises(ValueError):
        vertical_profile_steps([0.5, 0.5], EDGES)


def test_plot_vertical_profile_matplotlib():
    fig = vis_matplotlib.plot_vertical_profile(PROFILES, EDGES, LABELS)
    ax = fig.axes[0]
    lines = ax.get_lines()
    assert [line.get_label() for line in lines] == LABELS
    # fractions are shown in percent
    np.testing.assert_allclose(lines[1].get_xdata(), [10, 10, 10, 10, 80, 80])
    assert ax.get_ylim() == (0.0, 3.0)
    plt.close(fig)


def test_plot_vertical_profile_plotly():
    fig = vis_plotly.plot_vertical_profile(PROFILES, EDGES, LABELS)
    assert [trace.name for trace in fig.data] == LABELS
    np.testing.assert_allclose(fig.data[0].x, [50, 50, 30, 30, 20, 20])
    np.testing.assert_allclose(fig.data[0].y, [0, 1, 1, 2, 2, 3])
    # hover shows the bin index and its edges
    np.testing.assert_allclose(fig.data[0].customdata[2], [1, 1, 2])


def _transect_pcs():
    """Reference and one comparison cloud on a regular grid, y from 0 to 10."""
    import pcfingerprint

    xs, ys = np.meshgrid(np.arange(0.0, 20.0, 0.5), np.arange(0.0, 10.5, 0.5))
    x, y = xs.ravel(), ys.ravel()
    ref = pcfingerprint.PointCloud(coords=np.column_stack([x, y, x * 0.1]))
    ref.classification = (x > 10).astype(int) + 1
    cmp = pcfingerprint.PointCloud(coords=np.column_stack([x, y, x * 0.2]))
    cmp.classification = np.full(x.size, 2)
    return ref, cmp


def test_prepare_transect_data_center_and_width():
    from pcfingerprint.vis_common import prepare_transect_data

    ref, cmp = _transect_pcs()
    data = prepare_transect_data(ref, [cmp], attribute="z", axis="x", width=1.0)
    # centred at y = 5, keeps y = 4.5, 5.0, 5.5 (40 x values each)
    assert data.position == 5.0
    assert data.across_axis == "y"
    assert data.n_in_slice == [120, 120]
    np.testing.assert_allclose(data.z[1], data.horizontal[1] * 0.2)
    assert data.vmin == 0.0
    assert data.vmax == pytest.approx(19.5 * 0.2)


def test_prepare_transect_data_y_axis_position_and_subsampling():
    from pcfingerprint.vis_common import prepare_transect_data

    ref, cmp = _transect_pcs()
    data = prepare_transect_data(
        ref, [cmp], attribute="z", axis="y", width=0.4, position=3.0, max_n_points=10
    )
    assert data.across_axis == "x"
    # x = 3.0 only, 21 y values, subsampled to 10
    assert data.n_in_slice == [21, 21]
    assert [h.size for h in data.horizontal] == [10, 10]
    np.testing.assert_allclose(data.z[0], 0.3)


def test_prepare_transect_data_classification_and_errors():
    from pcfingerprint.vis_common import prepare_transect_data

    ref, cmp = _transect_pcs()
    data = prepare_transect_data(ref, [cmp], attribute="classification")
    np.testing.assert_array_equal(data.class_values, [1, 2])
    assert data.class_colors == ["#e41a1c", "#377eb8"]
    assert data.vmin is None
    with pytest.raises(ValueError):
        prepare_transect_data(ref, [cmp], axis="z")
    with pytest.raises(ValueError):
        prepare_transect_data(ref, [cmp], width=0)


def test_prepare_transect_data_empty_slice():
    from pcfingerprint.vis_common import prepare_transect_data

    ref, cmp = _transect_pcs()
    data = prepare_transect_data(ref, [cmp], position=100.0)
    assert data.n_in_slice == [0, 0]
    assert data.vmin is None


@pytest.mark.parametrize("attribute", ["z", "classification"])
def test_plot_transect_matplotlib(attribute):
    ref, cmp = _transect_pcs()
    fig = vis_matplotlib.plot_transect(ref, [cmp], attribute=attribute)
    panels = [ax for ax in fig.axes if ax.get_title()]
    assert [ax.get_title() for ax in panels] == [
        "Reference Point Cloud",
        "Comparison Point Cloud 1",
    ]
    assert panels[-1].get_xlabel() == "x"
    plt.close(fig)


def test_plot_transect_plotly_numeric():
    ref, cmp = _transect_pcs()
    fig = vis_plotly.plot_transect(ref, [cmp], attribute="z", axis="y")
    assert len(fig.data) == 2
    assert fig.data[0].marker.showscale and not fig.data[1].marker.showscale
    assert fig.layout.yaxis2.scaleanchor == "x2"
    assert fig.layout.xaxis2.title.text == "y"
    assert fig.layout.height > 0


def test_plot_transect_plotly_classification():
    ref, cmp = _transect_pcs()
    fig = vis_plotly.plot_transect(ref, [cmp], attribute="classification")
    # one trace per class present in a point cloud, one legend entry per class
    assert [(t.name, t.showlegend) for t in fig.data] == [
        ("1", True),
        ("2", True),
        ("2", False),
    ]


def test_transect_layout_wide_and_tall():
    from pcfingerprint.vis_common import prepare_transect_data, transect_layout

    ref, cmp = _transect_pcs()
    # wide: x extent 19.5, z extent 3.9 -> stacked
    wide = prepare_transect_data(ref, [cmp], axis="x")
    assert transect_layout(wide)[:2] == (2, 1)
    # tall: stretch z by 100 -> side by side
    ref.coords[:, 2] *= 100
    cmp.coords[:, 2] *= 100
    tall = prepare_transect_data(ref, [cmp], axis="x")
    assert transect_layout(tall)[:2] == (1, 2)
    fig = vis_plotly.plot_transect(ref, [cmp], attribute="z")
    assert fig.layout.yaxis2.scaleanchor == "x2"
    fig = vis_matplotlib.plot_transect(ref, [cmp], attribute="z")
    plt.close(fig)


def test_transect_positions():
    from pcfingerprint.vis_common import transect_center, transect_positions

    ref, cmp = _transect_pcs()
    # y extent 0 to 10, split into strips of equal width
    np.testing.assert_allclose(transect_positions([ref, cmp], "x", 1), [5.0])
    np.testing.assert_allclose(
        transect_positions([ref, cmp], "x", 5), [1.0, 3.0, 5.0, 7.0, 9.0]
    )
    assert transect_center([ref, cmp], "x") == 5.0
    with pytest.raises(ValueError):
        transect_positions([ref, cmp], "x", 0)


def test_prepare_transects_shared_colors():
    from pcfingerprint.vis_common import prepare_transects

    ref, cmp = _transect_pcs()
    # class 1 only exists at x <= 10, so the y transect at x = 15 has class 2 only
    datas = prepare_transects(
        ref, [cmp], attribute="classification", axis="y", positions=[5.0, 15.0]
    )
    for d in datas:
        np.testing.assert_array_equal(d.class_values, [1, 2])
        assert d.class_colors == ["#e41a1c", "#377eb8"]
    datas = prepare_transects(
        ref, [cmp], attribute="z", axis="y", positions=[1.0, 15.0]
    )
    # range over both slices (x in 0.5..1.5 and 14.5..15.5): min of z = 0.1 * x in the
    # first, max of z = 0.2 * x in the second
    for d in datas:
        assert (d.vmin, d.vmax) == (pytest.approx(0.05), pytest.approx(3.1))


def test_plot_transects_matplotlib_shared_limits():
    ref, cmp = _transect_pcs()
    figs = vis_matplotlib.plot_transects(
        ref, [cmp], attribute="z", axis="y", positions=[1.0, 15.0]
    )
    assert len(figs) == 2
    limits = {(fig.axes[0].get_xlim(), fig.axes[0].get_ylim()) for fig in figs}
    assert len(limits) == 1
    for fig in figs:
        plt.close(fig)


def test_plot_transect_plotly_slider():
    ref, cmp = _transect_pcs()
    positions = [1.0, 5.0, 9.0]
    fig = vis_plotly.plot_transect(ref, [cmp], attribute="z", position=positions)
    # one trace per point cloud and position, the middle position visible first
    assert len(fig.data) == 6
    assert [t.visible for t in fig.data] == [False, False, True, True, False, False]
    slider = fig.layout.sliders[0]
    assert slider.active == 1
    assert [s.label for s in slider.steps] == ["1.00", "5.00", "9.00"]
    assert slider.steps[2].args[0]["visible"] == [False] * 4 + [True] * 2
    assert "y = 9.00" in slider.steps[2].args[1]["title.text"]


def test_plot_transect_plotly_point_budget():
    ref, cmp = _transect_pcs()
    fig = vis_plotly.plot_transect(
        ref, [cmp], position=np.array([4.0, 5.0]), max_total_points=40
    )
    # 40 points over 2 positions and 2 point clouds
    assert all(t.x.size == 10 for t in fig.data)
