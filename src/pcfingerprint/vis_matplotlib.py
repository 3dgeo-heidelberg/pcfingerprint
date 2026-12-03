"""
Module for visualisations on comparisons between point clouds.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np

import pcfingerprint
from pcfingerprint.vis_common import (
    TransectData,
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

plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.grid"] = True
# grid for minor ticks
plt.rcParams["axes.grid.which"] = "both"
plt.rcParams["grid.alpha"] = 1
plt.rcParams["grid.color"] = "#cccccc"


def style_axis(ax):
    """Utility function to style the axes of the 3D scatter plot for a cleaner look."""
    ax.set_xlabel("X", labelpad=-10)
    ax.set_ylabel("Y", labelpad=-10)
    ax.set_zlabel("Z", labelpad=-10)
    # disable tick labels for cleaner look
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zticklabels([])


def plot_3d_scatter(
    reference_pc,
    compare_pcs: list,
    attribute: str | None = None,
    max_n_points: int = 500_000,
    overlay: bool = False,
):
    """
    Create a 3D scatter plot of the reference and comparison point clouds, colored by the specified attribute if provided.

    :param reference_pc: PointCloud object representing the reference point cloud
    :param compare_pcs: List of PointCloud objects representing the comparison point clouds
    :param attribute: Name of the attribute to color by. If None, points will not be colored by z-coordinate.
    :type attribute: str
    :param max_n_points: Maximum number of points to plot for each point cloud. If a point cloud has more points, it will be randomly subsampled to this number for visualization purposes.
    :type max_n_points: int
    :param overlay: Whether to overlay all point clouds in one plot (True) or plot them side by side (False). Overlaying only makes sense for two point clouds.
    :type overlay: bool

    :return: The matplotlib figure object containing the 3D scatter plot.
    :rtype: matplotlib.figure.Figure
    """
    (
        reference_pc_pl,
        compare_pc_pl,
        reference_data,
        compare_data,
        vmin,
        vmax,
        class_values,
        _,
    ) = prepare_attribute_data(
        reference_pc, compare_pcs, attribute=attribute, max_n_points=max_n_points
    )

    if attribute is None:
        logger.info(
            "No attribute specified for coloring. Plotting 3D scatter plot colored by z coordinate instead."
        )
        attribute = "z"
    logger.info(f"Generating 3D scatter plot colored by {attribute}...")

    if overlay:
        # overlay all point clouds in one plot - only really makes sense for two point clouds
        fig, ax = plt.subplots(figsize=(8, 6), subplot_kw={"projection": "3d"})
        n_colours = len(compare_pcs) + 1
        colors = plt.cm.get_cmap("tab10", n_colours)
        # reference
        p = ax.scatter(
            reference_pc_pl[:, 0],
            reference_pc_pl[:, 1],
            reference_pc_pl[:, 2],
            c=colors(0),
            s=0.1,
            label="Reference Point Cloud",
        )
        # comparison
        for i in range(len(compare_pcs)):
            color = colors(i + 1)
            ax.scatter(
                compare_pc_pl[i][:, 0],
                compare_pc_pl[i][:, 1],
                compare_pc_pl[i][:, 2],
                c=color,
                s=0.1,
                label=f"Comparison Point Cloud {i + 1}",
            )
        ax.set_title("3D Scatter Plot of Point Clouds")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_box_aspect(
            (
                np.ptp(reference_pc_pl[:, 0]),
                np.ptp(reference_pc_pl[:, 1]),
                np.ptp(reference_pc_pl[:, 2]),
            )
        )
        plt.legend()
    else:
        # determine plot grid based on inputs
        total_plots = len(compare_pcs) + 1
        nrows, ncols, _ = plot_grid_layout(total_plots)
        fig, axs = plt.subplots(
            nrows,
            ncols,
            figsize=(14, 9),
            dpi=100,
            subplot_kw={"projection": "3d"},
            layout="constrained",
        )

        # Ensure axs is always 2D for consistent indexing
        if nrows == 1:
            axs = axs.reshape(1, -1)

        # compute vmin/vmax (fall back to prepared values)
        vmin = (
            vmin
            if vmin is not None
            else min(reference_data.min(), min([data.min() for data in compare_data]))
        )
        vmax = (
            vmax
            if vmax is not None
            else max(reference_data.max(), max([data.max() for data in compare_data]))
        )

        # viridis for most attributes, but use a different colorscale for classification to better distinguish classes
        if attribute == "classification":
            cmap = plt.get_cmap(
                "Set1",
                (
                    class_values.size
                    if class_values is not None
                    else np.unique(reference_data).size
                ),
            )
        else:
            cmap = "viridis"

        # ax 0 is always reference pc
        p = axs[0, 0].scatter(
            reference_pc_pl[:, 0],
            reference_pc_pl[:, 1],
            reference_pc_pl[:, 2],
            c=reference_data,
            cmap=cmap,
            s=0.2,
            vmin=vmin,
            vmax=vmax,
        )
        axs[0, 0].set_title("Reference Point Cloud")
        style_axis(axs[0, 0])
        # equal scaling
        axs[0, 0].set_aspect("equal")
        for i in range(len(compare_pcs)):
            row = (i + 1) // ncols
            col = (i + 1) % ncols
            axs[row, col].scatter(
                compare_pc_pl[i][:, 0],
                compare_pc_pl[i][:, 1],
                compare_pc_pl[i][:, 2],
                c=compare_data[i],
                cmap=cmap,
                s=0.2,
                vmin=vmin,
                vmax=vmax,
            )
            axs[row, col].set_title(f"Comparison Point Cloud {i + 1}")
            style_axis(axs[row, col])
            # equal scaling
            axs[row, col].set_aspect("equal")
        # colorbar to the right side spanning all rows
        if attribute == "classification":
            cbar = fig.colorbar(
                p, label=attribute, ax=axs[:, :], location="right", ticks=[]
            )
            cbar.ax.set_yticklabels([])
        else:
            fig.colorbar(p, label=attribute, ax=axs[:, :], location="right")
        # hide any unused subplots
        if len(compare_pcs) + 1 < nrows * ncols:
            axs[row, -1].axis("off")
    return fig


def plot_3d_scatter_dist_ref(
    pc, attribute_list: list, max_n_points: int = 50_000, vmax: float | None = None
):
    """
    Create a 3D scatter plot of the reference point cloud, colored by the specified distance attributes.

    :param pc: PointCloud object representing the reference point cloud
    :param attribute_list: List of distance attributes to color by
    :type attribute_list: list
    :param max_n_points: Maximum number of points to plot. If the point cloud has more points, it will be randomly subsampled to this number for visualization purposes.
    :type max_n_points: int
    :param vmax: Maximum value for the color scale. If None, it will be determined from the data.
    :type vmax: float

    :return: The matplotlib figure object containing the 3D scatter plot.
    :rtype: matplotlib.figure.Figure
    """
    pc_pl, values, vmin, inferred_vmax = prepare_distance_scatter_ref_data(
        pc, attribute_list, max_n_points=max_n_points
    )
    if vmax is not None:
        inferred_vmax = vmax

    colorscale = "viridis"

    # determine plot grid based on number of attributes
    if len(attribute_list) == 1:
        nrows, ncols = 1, 1
    elif len(attribute_list) <= 4:
        nrows, ncols = 2, 2
    elif len(attribute_list) <= 6:
        nrows, ncols = 2, 3
    fig, axs = plt.subplots(
        nrows,
        ncols,
        figsize=(14, 9),
        dpi=100,
        subplot_kw={"projection": "3d"},
        layout="constrained",
    )
    # Ensure axs is always 2D for consistent indexing
    if nrows == 1:
        axs = axs.reshape(1, -1)

    for i, attribute in enumerate(attribute_list):
        row = i // ncols
        col = i % ncols
        p = axs[row, col].scatter(
            pc_pl[:, 0],
            pc_pl[:, 1],
            pc_pl[:, 2],
            c=values[i],
            cmap=colorscale,
            s=0.2,
            vmin=vmin,
            vmax=inferred_vmax,
        )
        style_axis(axs[row, col])
        axs[row, col].set_title(f"Reference Point Cloud - {attribute}")
        axs[row, col].set_aspect("equal")
    # colorbar to the right side spanning all rows
    fig.colorbar(p, label="Distance", ax=axs[:, :], location="right")
    # hide any unused subplots
    if len(attribute_list) < nrows * ncols:
        axs[row, -1].axis("off")
    return fig


def plot_3d_scatter_dist_comp(
    pc_list: list,
    attribute: str,
    max_n_points: int = 50_000,
    vmax: float | None = None,
):
    """
    Create a 3D scatter plot of the comparison point clouds, colored by the specified distance attribute.

    :param pc_list: List of PointCloud objects representing the comparison point clouds
    :param attribute: Name of the distance attribute to color by
    :type attribute: str
    :param max_n_points: Maximum number of points to plot for each point cloud. If a point cloud has more points, it will be randomly subsampled to this number for visualization purposes.
    :type max_n_points: int
    :param vmax: Maximum value for the color scale. If None, it will be determined from the data.
    :type vmax: float

    :return: The matplotlib figure object containing the 3D scatter plot.
    :rtype: matplotlib.figure.Figure
    """
    pc_pl_list, values, vmin, inferred_vmax = prepare_distance_scatter_comp_data(
        pc_list, attribute, max_n_points=max_n_points
    )
    if vmax is not None:
        inferred_vmax = vmax

    colorscale = "viridis"

    # determine plot grid based on number of comparison point clouds
    if len(pc_list) == 1:
        nrows, ncols = 1, 1
    elif len(pc_list) <= 4:
        nrows, ncols = 2, 2
    elif len(pc_list) <= 6:
        nrows, ncols = 2, 3
    fig, axs = plt.subplots(
        nrows,
        ncols,
        figsize=(14, 9),
        dpi=100,
        subplot_kw={"projection": "3d"},
        layout="constrained",
    )
    # Ensure axs is always 2D for consistent indexing
    if nrows == 1:
        axs = axs.reshape(1, -1)

    for i in range(len(pc_pl_list)):
        row = i // ncols
        col = i % ncols
        p = axs[row, col].scatter(
            pc_pl_list[i][:, 0],
            pc_pl_list[i][:, 1],
            pc_pl_list[i][:, 2],
            c=values[i],
            cmap=colorscale,
            s=0.2,
            vmin=vmin,
            vmax=inferred_vmax,
        )
        style_axis(axs[row, col])
        axs[row, col].set_title(f"Comparison Point Cloud {i + 1} - {attribute}")
        axs[row, col].set_aspect("equal")

    # colorbar to the right side spanning all rows
    fig.colorbar(p, label="Distance", ax=axs[:, :], location="right")
    # hide any unused subplots
    if len(pc_list) < nrows * ncols:
        axs[row, -1].axis("off")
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
    :param overlay: Whether to overlay the histograms (True) or plot them side by side (False)
    :type overlay: bool
    :param bins: Number of bins for the histogram
    :type bins: int
    :param normalize: Whether to normalize the histogram values to show probability density instead of counts.
    :type normalize: bool
    """
    # y-label based on normalization
    if normalize:
        ylabel = "Density"
    else:
        ylabel = "Frequency"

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
    all_data.extend(compare_data)
    total_n_plots = len(all_data)

    if xlabel == "classification":
        bins = np.unique(
            reference_data if reference is not None else compare_data[0]
        ).size

    if overlay:  # overlay histograms with transparency
        fig, ax = plt.subplots(figsize=(8, 6))
        n_colours = total_n_plots
        colors = plt.get_cmap("tab10", n_colours)
        # reference
        if reference_data is not None:
            ax.hist(
                reference_data,
                bins=bins,
                color="blue",
                alpha=0.7,
                label="Reference Point Cloud",
                histtype="step",
                density=normalize,
            )
        # comparison
        for i, data in enumerate(compare_data):
            color = colors(i + 1)
            # 1. draw: inner area with alpha
            ax.hist(
                data,
                bins=bins,
                color=color,
                alpha=0.3,
                label=f"Comparison Point Cloud {i + 1}",
                density=normalize,
            )
            # 2. draw: only edges with full color
            ax.hist(
                data,
                bins=bins,
                color=color,
                edgecolor=color,
                fc="None",
                lw=1,
                histtype="step",
                density=normalize,
            )
        ax.set_axisbelow(True)
        plt.title(f"Histogram of {xlabel}")
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        # add minor ticks
        plt.minorticks_on()
        plt.legend()
        plt.tight_layout()

        return plt.gcf()
    else:  # plot histograms side by side
        # determine plot grid based on inputs
        has_reference = reference_data is not None
        nrows, ncols, _ = plot_grid_layout(
            total_n_plots, all_comparison=not has_reference
        )
        fig, axs = plt.subplots(nrows, ncols, figsize=(12, 5))

        # Ensure axs is always 2D for consistent indexing
        if nrows == 1:
            axs = axs.reshape(1, -1)

        # get max frequency to scale y-axis equally
        max_freq = 0
        if reference_data is not None:
            max_freq = max(max_freq, max(np.histogram(reference_data, bins=bins)[0]))
        for data in compare_data:
            max_freq = max(max_freq, max(np.histogram(data, bins=bins)[0]))
        # ax 0 is always reference pc
        if has_reference:
            axs[0, 0].hist(
                reference_data, bins=bins, color="blue", alpha=0.7, density=normalize
            )
            axs[0, 0].set_title("Reference Point Cloud")
            axs[0, 0].set_xlabel(xlabel)
            axs[0, 0].set_ylabel(ylabel)
            # add minor ticks
            axs[0, 0].minorticks_on()
            if not normalize:
                axs[0, 0].set_ylim(0, max_freq * 1.1)
            axs[0, 0].set_axisbelow(True)
        for i, data in enumerate(compare_data):
            row = (i + has_reference) // ncols
            col = (i + has_reference) % ncols
            axs[row, col].hist(
                data, bins=bins, color="orange", alpha=0.7, density=normalize
            )
            axs[row, col].set_title(f"Comparison Point Cloud {i + 1}")
            axs[row, col].set_ylabel(ylabel)
            # add minor ticks
            axs[row, col].minorticks_on()
            if not normalize:
                axs[row, col].set_ylim(0, max_freq * 1.1)
            axs[row, col].set_axisbelow(True)
        # hide any unused subplots
        if len(series) + has_reference < nrows * ncols:
            axs[row, -1].axis("off")
        plt.tight_layout()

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

    for reference_class, compare_class in zip(reference_per_class, compare_per_class):
        fig = plot_histogram(
            series=compare_class,
            reference=reference_class,
            xlabel=xlabel,
            bins=bins,
            overlay=True,
            normalize=normalize,
        )
        figs.append(fig)

    return figs, classes


def _draw_transect(
    data: TransectData, layout: tuple[int, int, float], extent, attribute: str
):
    """Draw one transect position as a figure with one panel per point cloud.

    :param layout: ``(nrows, ncols, aspect)`` from :func:`vis_common.transect_layout`
    :param extent: ``(h_min, h_max, z_min, z_max)`` used as axis limits, or None
    """
    titles = ["Reference Point Cloud"] + [
        f"Comparison Point Cloud {i + 1}" for i in range(len(data.horizontal) - 1)
    ]
    nrows, ncols, aspect = layout
    # size the panels close to the data aspect, so that little space is left empty
    if ncols == 1:
        fig_width = 12.0
        panel_height = float(np.clip(10 * aspect, 1.2, 4.0))
        figsize = (fig_width, 1.0 + (panel_height + 0.6) * nrows)
    else:
        panel_height = 7.0
        panel_width = float(np.clip(panel_height / aspect, 1.8, 14.0 / ncols))
        figsize = ((panel_width + 0.6) * ncols + 2.0, panel_height + 1.4)
    fig, axs = plt.subplots(
        nrows,
        ncols,
        sharex=True,
        sharey=True,
        squeeze=False,
        figsize=figsize,
        layout="constrained",
    )
    axs = axs.ravel()

    class_values, class_colors = data.class_values, data.class_colors
    mappable = None
    for ax, title, h, z, values in zip(
        axs, titles, data.horizontal, data.z, data.values
    ):
        if class_values is not None and class_colors is not None:
            color_index = np.searchsorted(class_values, values)
            colors = np.asarray(class_colors, dtype=object)[color_index]
            ax.scatter(h, z, c=list(colors), s=1, linewidths=0)
        else:
            sc = ax.scatter(
                h,
                z,
                c=values,
                cmap="viridis",
                vmin=data.vmin,
                vmax=data.vmax,
                s=1,
                linewidths=0,
            )
            if values.size:
                mappable = sc
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_axisbelow(True)
    if extent is not None:
        h_min, h_max, z_min, z_max = extent
        h_pad = 0.02 * max(h_max - h_min, 1e-9)
        z_pad = 0.03 * max(z_max - z_min, 1e-9)
        # shared axes: setting the limits once applies them to all panels
        axs[0].set_xlim(h_min - h_pad, h_max + h_pad)
        axs[0].set_ylim(z_min - z_pad, z_max + z_pad)
    # label only the outer axes
    for ax in axs[::ncols]:
        ax.set_ylabel("z")
    for ax in axs[-ncols:]:
        ax.set_xlabel(data.axis)

    if class_values is not None and class_colors is not None:
        handles = [
            plt.Line2D([], [], ls="", marker="o", color=color, label=str(value))
            for value, color in zip(class_values, class_colors)
        ]
        if handles:
            fig.legend(handles=handles, title=attribute, loc="outside right center")
    elif data.vmin is not None:
        if mappable is None:
            # no points at this position: still show the shared colour scale
            mappable = plt.cm.ScalarMappable(
                norm=plt.Normalize(data.vmin, data.vmax), cmap="viridis"
            )
        fig.colorbar(mappable, ax=axs, label=attribute, location="right")

    fig.suptitle(
        f"Transect along {data.axis} at {data.across_axis} = {data.position:.2f} "
        f"(width {data.width:g})"
    )
    return fig


def plot_transects(
    reference_pc,
    compare_pcs: list,
    attribute: str = "z",
    axis: str = "x",
    width: float = 1.0,
    positions: Sequence[float] | None = None,
    max_n_points: int = 100_000,
) -> list:
    """
    Plot vertical slices (transects) at several positions, one figure per position.

    All figures share the panel layout, axis limits and colour scale, so that they can be
    compared by flicking through them. See :func:`plot_transect` for one figure.

    :param positions: Centres of the slices across the transect. If None, one slice at the
        centre of the combined extent of all point clouds.
    :type positions: Sequence[float] | None
    :return: One matplotlib figure per position, in the order of ``positions``.
    :rtype: list[matplotlib.figure.Figure]

    The other parameters are as in :func:`plot_transect`.
    """
    datas = prepare_transects(
        reference_pc,
        compare_pcs,
        attribute=attribute,
        axis=axis,
        width=width,
        positions=positions,
        max_n_points=max_n_points,
    )
    layout = transect_layout(datas)
    extent = transect_extent(datas)
    return [_draw_transect(data, layout, extent, attribute) for data in datas]


def plot_transect(
    reference_pc,
    compare_pcs: list,
    attribute: str = "z",
    axis: str = "x",
    width: float = 1.0,
    position: float | None = None,
    max_n_points: int = 100_000,
):
    """
    Plot the same vertical slice (transect) through the reference and each comparison point
    cloud as 2D scatter plots, one panel per point cloud, with shared axes and equal scales.
    Wide transects are stacked in one column, tall ones placed side by side (see
    :func:`vis_common.transect_layout`).

    :param reference_pc: Reference point cloud.
    :type reference_pc: PointCloud
    :param compare_pcs: Comparison point clouds.
    :type compare_pcs: list[PointCloud]
    :param attribute: Attribute to colour the points by. "classification" uses one colour per class.
    :type attribute: str
    :param axis: Axis the transect runs along ("x" or "y"); it is the horizontal plot axis.
    :type axis: str
    :param width: Total width (thickness) of the slice across the transect.
    :type width: float
    :param position: Centre of the slice across the transect. If None, the centre of the
        combined extent of all point clouds is used.
    :type position: float | None
    :param max_n_points: Maximum number of points plotted per point cloud.
    :type max_n_points: int

    :return: The matplotlib figure.
    :rtype: matplotlib.figure.Figure
    """
    return plot_transects(
        reference_pc,
        compare_pcs,
        attribute=attribute,
        axis=axis,
        width=width,
        positions=None if position is None else [position],
        max_n_points=max_n_points,
    )[0]


def plot_vertical_profile(
    profiles: list,
    bin_edges,
    labels: list[str],
    ylabel: str = "z",
):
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
    fig, ax = plt.subplots(figsize=(7, 7))
    colors = plt.get_cmap("tab10")
    for i, (fractions, label) in enumerate(zip(profiles, labels)):
        x, y = vertical_profile_steps(fractions, bin_edges)
        ax.plot(x * 100, y, color=colors(i % 10), lw=2, label=label)
    ax.set_xlabel("Fraction of points (%)")
    ax.set_ylabel(ylabel)
    ax.set_title("Vertical profile")
    ax.set_xlim(left=0)
    ax.set_ylim(bin_edges[0], bin_edges[-1])
    ax.minorticks_on()
    ax.set_axisbelow(True)
    ax.legend()
    fig.tight_layout()
    return fig
