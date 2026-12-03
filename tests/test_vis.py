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
