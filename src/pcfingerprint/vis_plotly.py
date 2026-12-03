"""
Module for visualisations on comparisons between point clouds.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import pcfingerprint
from pcfingerprint.vis_common import (
    TransectData,
    classification_color_mapping,
    histogram_bin_edges,
    plot_grid_layout,
    prepare_attribute_data,
    prepare_distance_scatter_comp_data,
    prepare_distance_scatter_ref_data,
    prepare_histogram_data_per_class,
    prepare_transects,
    transect_extent,
    transect_layout,
    vertical_profile_steps,
)

logger = logging.getLogger("pcfingerprint")


def _linked_3d_camera_post_script() -> str:
    """Return JavaScript that syncs camera updates across all 3D scenes."""
    return """
const gd = document.getElementById('{plot_id}');
if (!gd) {
    return;
}

let syncing = false;

function getSceneKeys(layout) {
    return Object.keys(layout || {}).filter((key) => /^scene\\d*$/.test(key));
}

gd.on('plotly_relayout', (eventData) => {
    if (syncing || !eventData) {
        return;
    }

    let sourceScene = null;
    let camera = null;

    for (const [key, value] of Object.entries(eventData)) {
        const match = key.match(/^(scene\\d*)\\.camera$/);
        if (match) {
            sourceScene = match[1];
            camera = value;
            break;
        }
    }

    if (!camera) {
        for (const key of Object.keys(eventData)) {
            const match = key.match(/^(scene\\d*)\\.camera\\./);
            if (match) {
                sourceScene = match[1];
                break;
            }
        }
        if (sourceScene && gd.layout[sourceScene] && gd.layout[sourceScene].camera) {
            camera = gd.layout[sourceScene].camera;
        }
    }

    if (!camera) {
        return;
    }

    const updates = {};
    for (const scene of getSceneKeys(gd.layout)) {
        if (scene !== sourceScene) {
            updates[`${scene}.camera`] = camera;
        }
    }

    if (Object.keys(updates).length === 0) {
        return;
    }

    syncing = true;
    Plotly.relayout(gd, updates)
        .finally(() => {
            syncing = false;
        });
});
"""


def write_html_with_linked_3d_camera(fig: go.Figure, file, **kwargs):
    """Write a Plotly figure to standalone HTML with linked 3D camera behavior."""
    existing_post_script = kwargs.pop("post_script", None)
    linked_script = _linked_3d_camera_post_script()

    kwargs.setdefault("config", {"responsive": True})

    post_script: str | list[str]
    if existing_post_script is None:
        post_script = linked_script
    elif isinstance(existing_post_script, str):
        post_script = [existing_post_script, linked_script]
    else:
        post_script = [*existing_post_script, linked_script]

    fig.write_html(file, post_script=post_script, **kwargs)


def _histogram_bar_trace(
    values,
    bin_edges: np.ndarray,
    name: str,
    marker_color: str,
    opacity: float,
    histnorm: str | None = None,
    showlegend: bool = True,
) -> go.Bar:
    """Create a lightweight bar trace that mimics a Plotly histogram."""
    array = np.asarray(values)
    array = array[np.isfinite(array)]

    if array.size == 0:
        counts = np.zeros(len(bin_edges) - 1)
    else:
        counts, _ = np.histogram(array, bins=bin_edges)

    counts = counts.astype(float)
    bin_widths = np.diff(bin_edges)
    bin_centers = bin_edges[:-1] + bin_widths / 2

    if histnorm == "probability density":
        total = counts.sum()
        if total > 0:
            counts = counts / (total * bin_widths)

    return go.Bar(
        x=bin_centers,
        y=counts,
        width=bin_widths,
        name=name,
        marker_color=marker_color,
        opacity=opacity,
        showlegend=showlegend,
        marker_line_width=0,
    )


def plot_3d_scatter(
    reference_pc,
    compare_pcs: list,
    attribute: str | None = None,
    max_n_points: int = 50_000,
):

    if attribute is None:
        logger.info(
            "No attribute specified for coloring. Plotting 3D scatter plot colored by z coordinate instead."
        )
        attribute = "z"
    logger.info(f"Generating 3D scatter plot colored by {attribute}...")

    # prepare data and coords using the shared helper
    (
        reference_pc_pl,
        compare_pc_pl,
        reference_data,
        compare_data,
        vmin,
        vmax,
        class_values,
        mapped_colors,
    ) = prepare_attribute_data(
        reference_pc, compare_pcs, attribute=attribute, max_n_points=max_n_points
    )
    # determine plot grid based on inputs
    total_plots = len(compare_pcs) + 1
    nrows, ncols, subplot_titles = plot_grid_layout(total_plots)
    fig = make_subplots(
        rows=nrows,
        cols=ncols,
        subplot_titles=subplot_titles,
        specs=[[{"type": "scatter3d"} for _ in range(ncols)] for _ in range(nrows)],
    )

    # compute global vmin/vmax for a consistent color scale across subplots
    colorscale: str | list[list[object]]
    if attribute == "classification":
        # build colorscale for plotly from mapped colors
        if class_values is None or mapped_colors is None:
            class_values, mapped_colors = classification_color_mapping(
                [reference_data, *compare_data]
            )
        reference_data = np.searchsorted(class_values, np.asarray(reference_data))
        compare_data = [
            np.searchsorted(class_values, np.asarray(data)) for data in compare_data
        ]
        vmin = 0
        vmax = max(len(class_values) - 1, 0)
        colorscale = []
        n_colors = len(mapped_colors)
        for i, color in enumerate(mapped_colors):
            start = i / n_colors
            end = (i + 1) / n_colors
            colorscale.extend([[start, color], [end, color]])
        colorbar = {
            "title": attribute,
            "tickmode": "array",
            "tickvals": list(range(len(class_values))),
            "ticktext": [str(value) for value in class_values],
        }
    else:
        # vmin/vmax come from prepare_attribute_data; if they are None, plotly
        # falls back to automatic color scaling
        colorscale = "Viridis"
        colorbar = {"title": attribute}

    # reference world
    fig.add_trace(
        go.Scatter3d(
            x=reference_pc_pl[:, 0],
            y=reference_pc_pl[:, 1],
            z=reference_pc_pl[:, 2],
            mode="markers",
            marker={
                "size": 2,
                "color": reference_data,
                "colorscale": colorscale,
                "cmin": vmin,
                "cmax": vmax,
                "opacity": 0.8,
                "colorbar": colorbar,
            },
            name="Reference Point Cloud",
        ),
        row=1,
        col=1,
    )

    # comparison
    for i, compare_pc in enumerate(compare_pcs):
        subplot_index = i + 1
        row = subplot_index // ncols + 1
        col = subplot_index % ncols + 1
        fig.add_trace(
            go.Scatter3d(
                x=compare_pc_pl[i][:, 0],
                y=compare_pc_pl[i][:, 1],
                z=compare_pc_pl[i][:, 2],
                mode="markers",
                marker={
                    "size": 2,
                    "color": compare_data[i],
                    "colorscale": colorscale,
                    "cmin": vmin,
                    "cmax": vmax,
                    "opacity": 0.8,
                },
                name=f"Comparison Point Cloud {i + 1}",
            ),
            row=row,
            col=col,
        )
    fig.update_scenes(aspectmode="data")
    fig.update_layout(template="plotly_white", showlegend=False)

    return fig


def plot_3d_scatter_dist_ref(
    pc, attribute_list: list, max_n_points: int = 50_000, vmax: float | None = None
):
    pc_pl, values, vmin, inferred_vmax = prepare_distance_scatter_ref_data(
        pc, attribute_list, max_n_points=max_n_points
    )
    if vmax is not None:
        inferred_vmax = vmax

    nrows, ncols, subplot_titles = plot_grid_layout(
        len(attribute_list), all_comparison=True
    )
    fig = make_subplots(
        rows=nrows,
        cols=ncols,
        subplot_titles=subplot_titles,
        specs=[[{"type": "scatter3d"} for _ in range(ncols)] for _ in range(nrows)],
    )

    colorscale = "Viridis"
    colorbar = {"title": "Distance"}

    for i in range(len(attribute_list)):
        row = i // ncols + 1
        col = i % ncols + 1
        fig.add_trace(
            go.Scatter3d(
                x=pc_pl[:, 0],
                y=pc_pl[:, 1],
                z=pc_pl[:, 2],
                mode="markers",
                marker={
                    "size": 2,
                    "color": values[i],
                    "colorscale": colorscale,
                    "cmin": vmin,
                    "cmax": inferred_vmax,
                    "opacity": 0.8,
                    "colorbar": colorbar,
                },
                name="Reference Point Cloud",
            ),
            row=row,
            col=col,
        )

    fig.update_scenes(aspectmode="data")
    fig.update_layout(template="plotly_white", showlegend=False)
    return fig


def plot_3d_scatter_dist_comp(
    pc_list: list,
    attribute: str,
    max_n_points: int = 50_000,
    vmax: float | None = None,
):
    pc_pl_list, values, vmin, inferred_vmax = prepare_distance_scatter_comp_data(
        pc_list, attribute, max_n_points=max_n_points
    )
    if vmax is not None:
        inferred_vmax = vmax

    nrows, ncols, subplot_titles = plot_grid_layout(len(pc_list), all_comparison=True)
    fig = make_subplots(
        rows=nrows,
        cols=ncols,
        subplot_titles=subplot_titles,
        specs=[[{"type": "scatter3d"} for _ in range(ncols)] for _ in range(nrows)],
    )

    colorscale = "Viridis"
    colorbar = {"title": "Distance"}

    for i in range(len(pc_pl_list)):
        row = i // ncols + 1
        col = i % ncols + 1
        fig.add_trace(
            go.Scatter3d(
                x=pc_pl_list[i][:, 0],
                y=pc_pl_list[i][:, 1],
                z=pc_pl_list[i][:, 2],
                mode="markers",
                marker={
                    "size": 2,
                    "color": values[i],
                    "colorscale": colorscale,
                    "cmin": vmin,
                    "cmax": inferred_vmax,
                    "opacity": 0.8,
                    "colorbar": colorbar,
                },
                name=f"Comparison Point Cloud {i + 1}",
            ),
            row=row,
            col=col,
        )

    fig.update_scenes(aspectmode="data")
    fig.update_layout(template="plotly_white", showlegend=False)
    return fig


def plot_histogram(
    series: list,
    reference=None,
    xlabel: str = "",
    bins: int = 100,
    overlay: bool = False,
    normalize: bool = False,
):
    """
    Plot histograms of one or more data series side by side.

    :param series: List of ``(PointCloud, attribute)`` pairs, one per comparison panel.
    :type series: list[tuple[PointCloud, str]]
    :param reference: Optional ``(PointCloud, attribute)`` pair for the reference panel.
    :type reference: tuple[PointCloud, str] | None
    :param xlabel: Label used for the x-axis and plot titles/captions.
    :type xlabel: str
    :param bins: Number of bins for the histogram
    :type bins: int
    :param overlay: Whether to overlay the histograms.
    :type overlay: bool
    :param normalize: Whether to normalize the histogram values to show probability density instead of counts.
    :type normalize: bool
    """
    # y-label based on normalization
    if normalize:
        ylabel = "Density"
        histnorm = "probability density"
    else:
        ylabel = "Frequency"
        histnorm = None

    # get data for each series
    all_data = []
    if reference is not None:
        reference_data = pcfingerprint.pcfingerprint.get_attribute_data(*reference)
        all_data.append(reference_data)
    else:
        reference_data = None

    compare_data = [
        pcfingerprint.pcfingerprint.get_attribute_data(pc, attribute)
        for pc, attribute in series
    ]
    attr_name = xlabel
    all_data.extend(compare_data)

    if xlabel == "classification":
        bins = np.unique(
            reference_data if reference is not None else compare_data[0]
        ).size

    bin_edges = histogram_bin_edges(all_data, bins)

    if overlay:  # overlay histograms with transparency
        fig = go.Figure()
        n_colours = len(all_data)
        colors = (
            px.colors.qualitative.Plotly
            if n_colours <= len(px.colors.qualitative.Plotly)
            else px.colors.qualitative.Dark24
        )
        # reference
        if reference_data is not None:
            fig.add_trace(
                _histogram_bar_trace(
                    reference_data,
                    bin_edges,
                    name="Reference Point Cloud",
                    marker_color=colors[0],
                    opacity=0.8,
                    histnorm=histnorm,
                )
            )
        # comparison
        for i, data in enumerate(compare_data):
            color = colors[i + 1]
            fig.add_trace(
                _histogram_bar_trace(
                    data,
                    bin_edges,
                    name=f"Comparison Point Cloud {i + 1}",
                    marker_color=color,
                    opacity=0.2,
                    histnorm=histnorm,
                )
            )
        fig.update_layout(barmode="overlay", xaxis_title=attr_name, yaxis_title=ylabel)

        return fig
    else:  # plot histograms side by side
        # determine plot grid based on inputs
        total_plots = len(all_data)
        has_ref = reference_data is not None
        nrows, ncols, subplot_titles = plot_grid_layout(total_plots)
        fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=subplot_titles)

        # get max frequency to scale y-axis equally
        histnorm = "probability density" if normalize else None
        max_freq = 0.0
        for data in all_data:
            counts, _ = np.histogram(data, bins=bin_edges)
            max_freq = max(max_freq, float(np.max(counts)) if counts.size else 0)

        # ax 0 is always reference pc - if present
        if reference_data is not None:
            fig.add_trace(
                _histogram_bar_trace(
                    reference_data,
                    bin_edges,
                    name="Reference Point Cloud",
                    marker_color="blue",
                    opacity=0.7,
                    histnorm=histnorm,
                    showlegend=False,
                ),
                row=1,
                col=1,
            )
            fig.update_xaxes(title_text="", row=1, col=1)
            fig.update_yaxes(title_text=ylabel, row=1, col=1)
            if not normalize:
                fig.update_yaxes(range=[0, max_freq * 1.1], row=1, col=1)
        for i, data in enumerate(compare_data):
            subplot_index = i + has_ref
            row = subplot_index // ncols + has_ref
            col = subplot_index % ncols + has_ref
            fig.add_trace(
                _histogram_bar_trace(
                    data,
                    bin_edges,
                    name=f"Comparison Point Cloud {i + 1}",
                    marker_color=px.colors.qualitative.Plotly[
                        i % len(px.colors.qualitative.Plotly)
                    ],
                    opacity=0.7,
                    histnorm=histnorm,
                    showlegend=False,
                ),
                row=row,
                col=col,
            )
            fig.update_xaxes(title_text="", row=row, col=col)
            fig.update_yaxes(title_text=ylabel, row=row, col=col)
            if not normalize:
                fig.update_yaxes(range=[0, max_freq * 1.1], row=row, col=col)

        # hide any unused subplots
        for subplot_index in range(total_plots, nrows * ncols):
            row = subplot_index // ncols + 1
            col = subplot_index % ncols + 1
            fig.update_xaxes(visible=False, row=row, col=col)
            fig.update_yaxes(visible=False, row=row, col=col)

        fig.update_layout(template="plotly_white", showlegend=False)

        return fig


def plot_histogram_per_class(
    series: list,
    reference=None,
    xlabel: str = "",
    bins: int = 100,
    normalize: bool = False,
):
    """
    Plot histograms of one or more data series side by side, separated by class.
    If a class is present in one series but not in another, there will be one empty histogram.

    :param series: List of ``(PointCloud, attribute)`` pairs, one per comparison panel.
    :type series: list[tuple[PointCloud, str]]
    :param reference: Optional ``(PointCloud, attribute)`` pair for the reference panel.
    :type reference: tuple[PointCloud, str] | None
    :param xlabel: Label used for the x-axis and plot titles/captions.
    :type xlabel: str
    :param bins: Number of bins for the histogram
    :type bins: int
    :param normalize: Whether to normalize the histogram values to show probability density instead of counts.
    :type normalize: bool
    """
    classes, reference_per_class, compare_per_class = prepare_histogram_data_per_class(
        series, reference
    )
    figs = []

    for class_value, reference_class, compare_class in zip(
        classes, reference_per_class, compare_per_class
    ):
        fig = plot_histogram(
            series=compare_class,
            reference=reference_class,
            xlabel=xlabel,
            bins=bins,
            overlay=True,
            normalize=normalize,
        )
        fig.update_layout(title_text=f"Class {class_value}")
        figs.append(fig)

    return figs, classes


def _transect_title(data: TransectData) -> str:
    return (
        f"Transect along {data.axis} at {data.across_axis} = {data.position:.2f} "
        f"(width {data.width:g})"
    )


def plot_transect(
    reference_pc,
    compare_pcs: list,
    attribute: str = "z",
    axis: str = "x",
    width: float = 1.0,
    position: float | Sequence[float] | None = None,
    max_n_points: int = 100_000,
    max_total_points: int = 1_000_000,
    active_index: int | None = None,
) -> go.Figure:
    """
    Plot the same vertical slice (transect) through the reference and each comparison point
    cloud as 2D scatter plots, one panel per point cloud, with linked axes and equal scales.
    Wide transects are stacked in one column, tall ones placed side by side (see
    :func:`vis_common.transect_layout`). The figure height is chosen to fit the panels; it is
    stored in ``fig.layout.height``.

    With several positions, a slider below the plot switches between them. All positions
    share the axis ranges and the colour scale.

    :param reference_pc: Reference point cloud.
    :type reference_pc: PointCloud
    :param compare_pcs: Comparison point clouds.
    :type compare_pcs: list[PointCloud]
    :param attribute: Attribute to colour the points by. "classification" adds one legend
        entry per class, which can be toggled.
    :type attribute: str
    :param axis: Axis the transect runs along ("x" or "y"); it is the horizontal plot axis.
    :type axis: str
    :param width: Total width (thickness) of the slice across the transect.
    :type width: float
    :param position: Centre of the slice across the transect, or several centres for a
        slider. If None, the centre of the combined extent of all point clouds is used.
    :type position: float | Sequence[float] | None
    :param max_n_points: Maximum number of points plotted per point cloud and position.
    :type max_n_points: int
    :param max_total_points: Maximum number of points in the whole figure, which is stored
        completely in the HTML file. With many positions or point clouds, each slice is
        subsampled further to stay below it.
    :type max_total_points: int
    :param active_index: Index of the position shown first. If None, the middle one.
    :type active_index: int | None
    """
    positions: list[float] | None
    if position is None:
        positions = None
    elif np.ndim(position) == 0:
        positions = [float(position)]  # type: ignore[arg-type]
    else:
        positions = [float(p) for p in position]  # type: ignore[union-attr]
    n_positions = 1 if positions is None else len(positions)
    n_clouds = len(compare_pcs) + 1
    per_slice = min(max_n_points, max(1, max_total_points // (n_positions * n_clouds)))
    if per_slice < max_n_points:
        logger.info(
            f"Plotting at most {per_slice} points per transect slice, to keep the "
            f"figure below {max_total_points} points."
        )
    datas = prepare_transects(
        reference_pc,
        compare_pcs,
        attribute=attribute,
        axis=axis,
        width=width,
        positions=positions,
        max_n_points=per_slice,
    )
    if active_index is None:
        active_index = len(datas) // 2

    titles = ["Reference Point Cloud"] + [
        f"Comparison Point Cloud {i + 1}" for i in range(len(compare_pcs))
    ]
    nrows, ncols, aspect = transect_layout(datas)
    fig = make_subplots(
        rows=nrows,
        cols=ncols,
        shared_xaxes=True,
        shared_yaxes=True,
        vertical_spacing=0.25 / nrows,
        horizontal_spacing=0.15 / ncols,
        subplot_titles=titles,
    )
    hover = (
        f"{axis}: %{{x:.2f}}<br>z: %{{y:.2f}}<br>{attribute}: "
        "%{customdata:.4g}<extra>%{fullData.name}</extra>"
    )

    # position index of each trace, to switch the visible traces with the slider
    trace_step: list[int] = []
    for step, data in enumerate(datas):
        visible = step == active_index
        legend_shown: set = set()
        for i, (title, h, z, values) in enumerate(
            zip(titles, data.horizontal, data.z, data.values)
        ):
            row, col = (i + 1, 1) if ncols == 1 else (1, i + 1)
            # float32 halves the size of the HTML file; precision is plenty for plotting
            h = h.astype(np.float32)
            z = z.astype(np.float32)
            if data.class_values is not None and data.class_colors is not None:
                for k, (class_value, color) in enumerate(
                    zip(data.class_values, data.class_colors)
                ):
                    in_class = values == class_value
                    if not np.any(in_class):
                        continue
                    # one legend entry per class, from the first panel that contains it
                    show = class_value not in legend_shown
                    legend_shown.add(class_value)
                    fig.add_trace(
                        go.Scattergl(
                            x=h[in_class],
                            y=z[in_class],
                            mode="markers",
                            marker={"size": 2, "color": color},
                            name=str(class_value),
                            legendgroup=str(class_value),
                            legendrank=1000 + k,
                            showlegend=show,
                            visible=visible,
                            customdata=values[in_class],
                            hovertemplate=hover,
                        ),
                        row=row,
                        col=col,
                    )
                    trace_step.append(step)
            else:
                marker = {
                    "size": 2,
                    "color": values.astype(np.float32),
                    "colorscale": "Viridis",
                    "cmin": data.vmin,
                    "cmax": data.vmax,
                    "showscale": i == 0,
                }
                if i == 0:
                    marker["colorbar"] = {"title": attribute}
                fig.add_trace(
                    go.Scattergl(
                        x=h,
                        y=z,
                        mode="markers",
                        marker=marker,
                        name=title,
                        showlegend=False,
                        visible=visible,
                        customdata=values.astype(np.float32),
                        hovertemplate=hover,
                    ),
                    row=row,
                    col=col,
                )
                trace_step.append(step)

    for i in range(n_clouds):
        row, col = (i + 1, 1) if ncols == 1 else (1, i + 1)
        # equal scale of the horizontal axis and z
        fig.update_yaxes(
            scaleanchor="x" if i == 0 else f"x{i + 1}",
            scaleratio=1,
            row=row,
            col=col,
        )
    if ncols == 1:
        fig.update_yaxes(title_text="z")
        fig.update_xaxes(title_text=axis, row=nrows, col=1)
    else:
        # make_subplots only links the x axes within a column
        fig.update_xaxes(title_text=axis, matches="x")
        fig.update_yaxes(title_text="z", row=1, col=1)

    # common ranges for all panels and positions, so that they line up
    extent = transect_extent(datas)
    if extent is not None:
        h_min, h_max, z_min, z_max = extent
        h_pad = 0.02 * max(h_max - h_min, 1e-9)
        z_pad = 0.03 * max(z_max - z_min, 1e-9)
        fig.update_xaxes(range=[h_min - h_pad, h_max + h_pad])
        fig.update_yaxes(range=[z_min - z_pad, z_max + z_pad])

    # size the panels close to the data aspect at a typical width of ~1000 px
    if ncols == 1:
        panel_height = int(np.clip(1000 * aspect, 150, 450))
        height = nrows * panel_height + 150
    else:
        panel_height = int(np.clip(1000 / ncols * aspect, 300, 700))
        height = panel_height + 170

    if len(datas) > 1:
        steps = [
            {
                "method": "update",
                "label": f"{data.position:.2f}",
                "args": [
                    {"visible": [s == step for s in trace_step]},
                    {"title.text": _transect_title(data)},
                ],
            }
            for step, data in enumerate(datas)
        ]
        fig.update_layout(
            sliders=[
                {
                    "active": active_index,
                    "currentvalue": {"prefix": f"{datas[0].across_axis} = "},
                    "pad": {"t": 60},
                    "steps": steps,
                }
            ]
        )
        height += 100

    fig.update_layout(
        template="plotly_white",
        title=_transect_title(datas[active_index]),
        height=height,
        legend={"itemsizing": "constant", "title": {"text": attribute}},
    )
    return fig


def plot_vertical_profile(
    profiles: list,
    bin_edges,
    labels: list[str],
    ylabel: str = "z",
) -> go.Figure:
    """
    Plot the vertical profiles (fraction of points per height bin) of several point clouds
    in one figure, with height on the y-axis.

    :param profiles: Fraction of points per height bin (0 to 1), one array per point cloud.
        All arrays use the same ``bin_edges``.
    :type profiles: list[np.ndarray]
    :param bin_edges: Height bin edges, one more than the number of bins
    :type bin_edges: np.ndarray
    :param labels: Legend label per profile, e.g. "Reference Point Cloud"
    :type labels: list[str]
    :param ylabel: Label of the height axis
    :type ylabel: str
    """
    bin_edges = np.asarray(bin_edges, dtype=float)
    colors = px.colors.qualitative.Plotly
    n_bins = bin_edges.shape[0] - 1
    # per step point: bin index, lower edge, upper edge (each bin has two points)
    customdata = np.repeat(
        np.column_stack([np.arange(n_bins), bin_edges[:-1], bin_edges[1:]]), 2, axis=0
    )
    fig = go.Figure()
    for i, (fractions, label) in enumerate(zip(profiles, labels)):
        x, y = vertical_profile_steps(fractions, bin_edges)
        fig.add_trace(
            go.Scatter(
                x=x * 100,
                y=y,
                mode="lines",
                name=label,
                line={"color": colors[i % len(colors)], "width": 2},
                customdata=customdata,
                hovertemplate=(
                    "bin %{customdata[0]:.0f} (%{customdata[1]:g} to "
                    "%{customdata[2]:g}): %{x:.2f}%<extra>%{fullData.name}</extra>"
                ),
            )
        )
    fig.update_layout(
        template="plotly_white",
        title="Vertical profile",
        xaxis_title="Fraction of points (%)",
        yaxis_title=ylabel,
        hovermode="y unified",
    )
    # start at 0 and leave some headroom so the largest value does not touch the edge
    x_max = max((np.nanmax(p) for p in profiles if np.any(np.isfinite(p))), default=0.0)
    fig.update_xaxes(range=[0, max(x_max * 100 * 1.05, 1.0)])
    fig.update_yaxes(range=[bin_edges[0], bin_edges[-1]])
    return fig
