"""
Shared visualization helpers for pcfingerprint renderers.

This module centralises common data-preparation and small utility
functions used by both `vis_matplotlib.py` and `vis_plotly.py` to
reduce duplication and keep renderer modules thin.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import plotly.express as px
from plotly.colors import unlabel_rgb

import pcfingerprint
from pcfingerprint.utils import _validate_classes

logger = logging.getLogger("pcfingerprint")


def prepare_attribute_data(
    reference_pc,
    compare_pcs: list,
    attribute: str | None = None,
    max_n_points: int = 50_000,
) -> tuple[
    np.ndarray,
    list[np.ndarray],
    np.ndarray,
    list[np.ndarray],
    float | None,
    float | None,
    np.ndarray | None,
    list[str] | None,
]:
    """Prepare coordinates and attribute arrays for rendering.

    Returns:
      reference_coords, compare_coords_list, reference_data, compare_data,
      vmin, vmax, class_values, mapped_colors

    Notes:
      - If `attribute` is voxel-based (exists in `reference_pc.voxel_features`)
        the centroid points are returned as coords and attribute values are
        taken from the voxel_features arrays. Otherwise point subsampling is
        applied via `pcfingerprint.utils.subsample_points`.
    """
    # lazy import to avoid circular imports in some environments
    from pcfingerprint.utils import subsample_points

    # decide whether to use voxel centroids or raw points
    if attribute is not None and attribute in getattr(
        reference_pc, "voxel_features", {}
    ):
        reference_coords = reference_pc.voxel_features[attribute][1]
        compare_coords_list = [pc.voxel_features[attribute][1] for pc in compare_pcs]
        reference_data = pcfingerprint.pcfingerprint.get_attribute_data(
            reference_pc, attribute
        )
        compare_data = [
            pcfingerprint.pcfingerprint.get_attribute_data(compare_pc, attribute)
            for compare_pc in compare_pcs
        ]
    elif attribute is not None:
        reference_pc_sub, _ = subsample_points(reference_pc, max_n_points)
        compare_sub = [subsample_points(pc, max_n_points)[0] for pc in compare_pcs]
        reference_coords = reference_pc_sub.coords
        compare_coords_list = [pc.coords for pc in compare_sub]

        # obtain attribute arrays from the same subsampled clouds used for plotting
        reference_data = pcfingerprint.pcfingerprint.get_attribute_data(
            reference_pc_sub, attribute
        )
        compare_data = [
            pcfingerprint.pcfingerprint.get_attribute_data(compare_pc, attribute)
            for compare_pc in compare_sub
        ]

    # classification handling
    class_values = None
    mapped_colors = None
    if attribute == "classification":
        class_values = np.unique(
            np.concatenate(
                [
                    np.asarray(reference_data).ravel(),
                    *[np.asarray(d).ravel() for d in compare_data],
                ]
            )
        )
        colors = px.colors.qualitative.Set1
        mapped_colors = [colors[i % len(colors)] for i in range(len(class_values))]

    # compute vmin/vmax for numeric attributes
    vmin = None
    vmax = None
    if attribute != "classification":
        try:
            arrs = [np.asarray(reference_data)] + [np.asarray(d) for d in compare_data]
            finite = np.concatenate([a[np.isfinite(a)] for a in arrs if a.size])
            if finite.size:
                vmin = float(np.min(finite))
                vmax = float(np.max(finite))
        except (ValueError, TypeError):
            # no arrays to concatenate, or non-numeric dtype (np.isfinite fails)
            logger.debug(
                f"Could not infer value range for attribute '{attribute}'; "
                "falling back to automatic color scaling."
            )
            vmin = None
            vmax = None

    return (
        reference_coords,
        compare_coords_list,
        reference_data,
        compare_data,
        vmin,
        vmax,
        class_values,
        mapped_colors,
    )


def prepare_histogram_data_per_class(
    series: list[tuple],
    reference: tuple | None = None,
):
    """Split each ``(pc, attribute)`` series by class value found on its own point cloud.

    :param series: List of ``(PointCloud, attribute)`` pairs to split by class.
    :type series: list[tuple[PointCloud, str]]
    :param reference: Optional ``(PointCloud, attribute)`` pair for the reference series.
    :type reference: tuple[PointCloud, str] | None

    :return: ``(classes, reference_per_class, compare_per_class)`` where
        ``reference_per_class`` is a list of ``(pc, attribute)`` pairs (or ``None``
        entries if ``reference`` was ``None``) and ``compare_per_class`` is a list of
        lists of ``(pc, attribute)`` pairs, both indexed in parallel with ``classes``.
        Each ``pc`` is masked by its own ``classification`` attribute.
    """
    all_pcs = [pc for pc, _ in series] + (
        [reference[0]] if reference is not None else []
    )
    for pc in all_pcs:
        _validate_classes(pc)

    classes = np.unique(
        np.concatenate([np.unique(pc.classification) for pc in all_pcs])
    )

    reference_per_class: list[tuple | None] = []
    compare_per_class: list[list[tuple]] = []
    for class_value in classes:
        if reference is not None:
            ref_pc, ref_attr = reference
            reference_per_class.append(
                (ref_pc.mask(ref_pc.classification == class_value), ref_attr)
            )
        else:
            reference_per_class.append(None)
        compare_per_class.append(
            [(pc.mask(pc.classification == class_value), attr) for pc, attr in series]
        )

    return classes, reference_per_class, compare_per_class


def plot_grid_layout(
    num_plots: int, all_comparison: bool = False
) -> tuple[int, int, list[str]]:
    """Return nrows, ncols and subplot titles for a grid with `num_plots` slots.

    Uses the same simple heuristic as the original modules: 2 columns up to
    four plots, otherwise 3 columns.
    """
    ncols = 2 if num_plots <= 4 else 3
    nrows = math.ceil(num_plots / ncols)
    subplot_titles = [""] * (nrows * ncols)
    if all_comparison:
        for i in range(num_plots):
            subplot_titles[i] = f"Comparison Point Cloud {i + 1}"
    else:
        if num_plots > 0:
            subplot_titles[0] = "Reference Point Cloud"
        for i in range(num_plots - 1):
            subplot_titles[i + 1] = f"Comparison Point Cloud {i + 1}"

    return nrows, ncols, subplot_titles


def prepare_distance_scatter_ref_data(
    pc,
    attribute_list: list[str],
    max_n_points: int = 50_000,
):
    """Prepare reference point cloud data for distance attribute scatter plots."""
    from pcfingerprint.utils import subsample_points

    pc_sub, _ = subsample_points(pc, max_n_points)
    pc_pl = pc_sub.coords
    values = [np.asarray(pc_sub.c2c[attribute]) for attribute in attribute_list]

    finite_values = np.concatenate(
        [val[np.isfinite(val)] for val in values if val.size]
    )
    if finite_values.size:
        vmin = float(np.min(finite_values))
        vmax = float(np.max(finite_values))
    else:
        vmin = None
        vmax = None

    return pc_pl, values, vmin, vmax


def prepare_distance_scatter_comp_data(
    pc_list: list,
    attribute: str,
    max_n_points: int = 50_000,
):
    """Prepare comparison point cloud data for distance attribute scatter plots."""
    from pcfingerprint.utils import subsample_points

    pc_list_sub = [subsample_points(pc, max_n_points)[0] for pc in pc_list]
    coords_list = [pc.coords for pc in pc_list_sub]
    values = [np.asarray(pc.c2c[attribute]) for pc in pc_list_sub]

    finite_values = np.concatenate(
        [val[np.isfinite(val)] for val in values if val.size]
    )
    if finite_values.size:
        vmin = float(np.min(finite_values))
        vmax = float(np.max(finite_values))
    else:
        vmin = None
        vmax = None

    return coords_list, values, vmin, vmax


def histogram_bin_edges(values_list: list, bins: int) -> np.ndarray:
    """Return shared histogram bin edges for multiple data series."""
    arrays = [np.asarray(values) for values in values_list if values is not None]
    if not arrays:
        return np.linspace(0.0, 1.0, bins + 1)

    combined = np.concatenate([array[np.isfinite(array)] for array in arrays])
    if combined.size == 0:
        return np.linspace(0.0, 1.0, bins + 1)

    min_value = float(np.min(combined))
    max_value = float(np.max(combined))
    if min_value == max_value:
        padding = 0.5 if min_value == 0 else max(abs(min_value) * 0.05, 0.5)
        min_value -= padding
        max_value += padding
    elif np.issubdtype(combined.dtype, np.integer):
        min_value -= 0.5
        max_value += 0.5

    return np.linspace(min_value, max_value, bins + 1)


def classification_color_mapping(values_list: list) -> tuple[np.ndarray, list[str]]:
    """Return class values and a list of mapped hex colors for discrete classes."""
    class_values = np.unique(
        np.concatenate([np.asarray(values).ravel() for values in values_list])
    )
    colors = px.colors.qualitative.Set1
    mapped_colors = [colors[i % len(colors)] for i in range(len(class_values))]
    return class_values, mapped_colors


TRANSECT_AXES = ("x", "y")
"""Horizontal axes a transect can run along."""


@dataclass
class TransectData:
    """Points of a vertical slice through each point cloud, ready for plotting.

    Lists are ordered like ``[reference, *compare]``.
    """

    axis: str
    """Axis the transect runs along ("x" or "y"); it is the horizontal plot axis."""
    across_axis: str
    """Axis the slice is thin in ("y" for an x transect, "x" for a y transect)."""
    position: float
    """Centre of the slice along ``across_axis``."""
    width: float
    """Total width (thickness) of the slice along ``across_axis``."""
    horizontal: list[np.ndarray]
    """Coordinate along ``axis`` per point cloud."""
    z: list[np.ndarray]
    """z coordinate per point cloud."""
    values: list[np.ndarray]
    """Attribute value per point cloud, used for colouring."""
    vmin: float | None
    vmax: float | None
    class_values: np.ndarray | None = None
    """Sorted class values, if the attribute is "classification"."""
    class_colors: list[str] | None = None
    """Hex colour per entry of ``class_values``."""
    n_in_slice: list[int] = field(default_factory=list)
    """Number of points in the slice per point cloud, before subsampling."""


def _as_list(data: TransectData | Sequence[TransectData]) -> list[TransectData]:
    return [data] if isinstance(data, TransectData) else list(data)


def transect_extent(
    data: TransectData | Sequence[TransectData],
) -> tuple[float, float, float, float] | None:
    """Return ``(h_min, h_max, z_min, z_max)`` over all slices, or None if they are all empty."""
    datas = _as_list(data)
    all_h = np.concatenate([h for d in datas for h in d.horizontal])
    all_z = np.concatenate([z for d in datas for z in d.z])
    if all_h.size == 0:
        return None
    return (
        float(all_h.min()),
        float(all_h.max()),
        float(all_z.min()),
        float(all_z.max()),
    )


def transect_layout(
    data: TransectData | Sequence[TransectData],
) -> tuple[int, int, float]:
    """Return the panel grid for a transect plot and the data aspect ratio.

    Transects wider than tall (e.g. through a forest stand) are stacked in one column, so that
    they share the long horizontal axis; taller ones (e.g. through a single tree) are placed
    side by side in one row, sharing z. With several slices (positions), their combined
    extent is used, so that all positions get the same layout.

    :param data: One slice, or several slices through the same point clouds.
    :type data: TransectData | Sequence[TransectData]
    :return: ``(nrows, ncols, aspect)`` with ``aspect`` = z extent / horizontal extent
    :rtype: tuple[int, int, float]
    """
    datas = _as_list(data)
    n = len(datas[0].horizontal)
    extent = transect_extent(datas)
    if extent is None:
        return n, 1, 0.25
    h_min, h_max, z_min, z_max = extent
    aspect = (z_max - z_min) / max(h_max - h_min, 1e-9)
    if aspect > 1:
        return 1, n, aspect
    return n, 1, aspect


def _attribute_coords_and_values(pc, attribute: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the coordinates the attribute is located at and its values.

    Voxel features are located at their voxel coordinates, all other attributes at the points.
    """
    if attribute in getattr(pc, "voxel_features", {}):
        coords = np.asarray(pc.voxel_features[attribute][1])
    else:
        coords = pc.coords
    values = np.asarray(pcfingerprint.pcfingerprint.get_attribute_data(pc, attribute))
    return coords, values


def _check_transect_axis(axis: str) -> None:
    if axis not in TRANSECT_AXES:
        raise ValueError(f"Transect axis must be one of {TRANSECT_AXES}, got {axis!r}.")


def transect_positions(pcs: list, axis: str = "x", n: int = 1) -> list[float]:
    """Return ``n`` evenly spaced transect positions across the combined extent of the point clouds.

    The extent across the transect is split into ``n`` strips of equal width, and the strip
    centres are returned. ``n = 1`` gives the centre of the extent; an odd ``n`` always
    includes it.

    :param pcs: Point clouds; the extent of all of them together is used.
    :type pcs: list[PointCloud]
    :param axis: Axis the transect runs along, "x" or "y". The positions are along the
        other horizontal axis.
    :type axis: str
    :param n: Number of positions, at least 1.
    :type n: int
    :return: Positions in increasing order.
    :rtype: list[float]
    """
    _check_transect_axis(axis)
    if n < 1:
        raise ValueError(f"Number of transect positions must be at least 1, got {n}.")
    across_index = 1 if axis == "x" else 0
    lo = min(float(np.nanmin(pc.coords[:, across_index])) for pc in pcs)
    hi = max(float(np.nanmax(pc.coords[:, across_index])) for pc in pcs)
    step = (hi - lo) / n
    return [lo + (i + 0.5) * step for i in range(n)]


def transect_center(pcs: list, axis: str = "x") -> float:
    """Return the centre of the combined extent of the point clouds across a transect.

    :param pcs: Point clouds; the extent of all of them together is used.
    :type pcs: list[PointCloud]
    :param axis: Axis the transect runs along, "x" or "y". The centre is computed along
        the other horizontal axis.
    :type axis: str
    :return: Centre coordinate along the axis across the transect.
    :rtype: float
    """
    return transect_positions(pcs, axis, 1)[0]


def _transect_colors(
    values: list[np.ndarray], attribute: str
) -> tuple[float | None, float | None, np.ndarray | None, list[str] | None]:
    """Return ``(vmin, vmax, class_values, class_colors)`` shared by all value arrays."""
    if attribute == "classification":
        class_values, class_colors = classification_color_mapping(
            values or [np.empty(0)]
        )
        # plotly's qualitative colours are "rgb(r,g,b)" strings; hex works in both backends
        hex_colors = [
            "#{:02x}{:02x}{:02x}".format(*(int(c) for c in unlabel_rgb(color)))
            for color in class_colors
        ]
        return None, None, class_values, hex_colors
    finite = np.concatenate(
        [v[np.isfinite(v)] for v in values if v.size] or [np.empty(0, dtype=float)]
    )
    if finite.size:
        return float(np.min(finite)), float(np.max(finite)), None, None
    return None, None, None, None


def prepare_transect_data(
    reference_pc,
    compare_pcs: list,
    attribute: str = "z",
    axis: str = "x",
    width: float = 1.0,
    position: float | None = None,
    max_n_points: int = 100_000,
    seed: int | None = 0,
) -> TransectData:
    """Cut the same vertical slice out of the reference and each comparison point cloud.

    The slice runs along ``axis`` and keeps all points within ``width / 2`` of ``position``
    along the other horizontal axis.

    :param reference_pc: Reference point cloud.
    :type reference_pc: PointCloud
    :param compare_pcs: Comparison point clouds.
    :type compare_pcs: list[PointCloud]
    :param attribute: Attribute to colour the points by.
    :type attribute: str
    :param axis: Axis the transect runs along, "x" or "y".
    :type axis: str
    :param width: Total width (thickness) of the slice, in the units of the coordinates.
    :type width: float
    :param position: Centre of the slice along the axis across the transect. If None, the
        centre of the combined extent of all point clouds is used.
    :type position: float | None
    :param max_n_points: Maximum number of points kept per slice; larger slices are randomly subsampled.
    :type max_n_points: int
    :param seed: Seed for the random subsampling, so repeated reports show the same points.
    :type seed: int | None
    :raises ValueError: If ``axis`` is not "x" or "y" or ``width`` is not positive.
    :return: The sliced coordinates and values.
    :rtype: TransectData
    """
    _check_transect_axis(axis)
    if not width > 0:
        raise ValueError(f"Transect width must be positive, got {width}.")

    pcs = [reference_pc, *compare_pcs]
    if position is None:
        position = transect_center(pcs, axis)
    along_index = 0 if axis == "x" else 1
    across_index = 1 - along_index
    rng = np.random.default_rng(seed)

    horizontal, z, values, n_in_slice = [], [], [], []
    for pc in pcs:
        coords, attr_values = _attribute_coords_and_values(pc, attribute)
        in_slice = np.flatnonzero(
            np.abs(coords[:, across_index] - position) <= width / 2
        )
        n_in_slice.append(int(in_slice.size))
        if in_slice.size == 0:
            logger.warning(
                f"No points of {pc.display_name} in the transect at "
                f"{'xy'[across_index]} = {position:g} (width {width:g})."
            )
        elif in_slice.size > max_n_points:
            in_slice = np.sort(rng.choice(in_slice, max_n_points, replace=False))
        horizontal.append(coords[in_slice, along_index])
        z.append(coords[in_slice, 2])
        values.append(attr_values[in_slice])

    vmin, vmax, class_values, class_colors = _transect_colors(values, attribute)
    return TransectData(
        axis=axis,
        across_axis="xy"[across_index],
        position=float(position),
        width=float(width),
        horizontal=horizontal,
        z=z,
        values=values,
        vmin=vmin,
        vmax=vmax,
        class_values=class_values,
        class_colors=class_colors,
        n_in_slice=n_in_slice,
    )


def prepare_transects(
    reference_pc,
    compare_pcs: list,
    attribute: str = "z",
    axis: str = "x",
    width: float = 1.0,
    positions: Sequence[float] | None = None,
    max_n_points: int = 100_000,
    seed: int | None = 0,
) -> list[TransectData]:
    """Cut slices at several positions, with a colour scale shared by all of them.

    The value range (``vmin``/``vmax``) or the class colours are computed over all
    positions, so that a colour means the same at every position.

    :param positions: Centres of the slices across the transect. If None, one slice at the
        centre of the combined extent of all point clouds.
    :type positions: Sequence[float] | None
    :return: One :class:`TransectData` per position, in the order of ``positions``.
    :rtype: list[TransectData]

    The other parameters are as in :func:`prepare_transect_data`.
    """
    if positions is None:
        positions = [transect_center([reference_pc, *compare_pcs], axis)]
    if len(positions) == 0:
        raise ValueError("At least one transect position is needed.")
    datas = [
        prepare_transect_data(
            reference_pc,
            compare_pcs,
            attribute=attribute,
            axis=axis,
            width=width,
            position=position,
            max_n_points=max_n_points,
            seed=seed,
        )
        for position in positions
    ]
    vmin, vmax, class_values, class_colors = _transect_colors(
        [v for d in datas for v in d.values], attribute
    )
    for d in datas:
        d.vmin, d.vmax = vmin, vmax
        d.class_values, d.class_colors = class_values, class_colors
    return datas


def vertical_profile_steps(fractions, bin_edges) -> tuple[np.ndarray, np.ndarray]:
    """Return the outline of a vertical profile as step-line coordinates.

    Each bin becomes a vertical segment at its fraction, spanning the bin from its
    lower to its upper edge; consecutive bins are joined by horizontal segments.

    :param fractions: Fraction of points per bin, one value per bin
    :type fractions: sequence or np.ndarray
    :param bin_edges: Bin edges, one more than the number of bins
    :type bin_edges: sequence or np.ndarray

    :return: x (fractions) and y (heights) coordinates of the step line
    :rtype: tuple[np.ndarray, np.ndarray]
    """
    fractions = np.asarray(fractions, dtype=float)
    bin_edges = np.asarray(bin_edges, dtype=float)
    if bin_edges.shape[0] != fractions.shape[0] + 1:
        raise ValueError("bin_edges must have one more entry than fractions")
    x = np.repeat(fractions, 2)
    y = np.column_stack([bin_edges[:-1], bin_edges[1:]]).ravel()
    return x, y
