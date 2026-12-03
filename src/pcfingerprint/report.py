"""
Module for generating comparison reports between point clouds.
"""

from __future__ import annotations

import base64
import http.server
import logging
import socketserver
import webbrowser
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from importlib.resources import files
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numerous.html_report_generator import DataFrameTable, Report, Section, Tabs
from numerous.html_report_generator.abstract import ReportInterface
from numerous.html_report_generator.block import Block
from numerous.html_report_generator.components.figure import Figure

import pcfingerprint
from pcfingerprint.stats import MetricKind

logger = logging.getLogger("pcfingerprint")

IMG_FOLDER = "images"


def wrap_div(html, class_=None):
    """Wrap HTML content in a ``div`` element.

    :param html: HTML string to wrap.
    :type html: str
    :param class_: Optional CSS class to add to the wrapper.
    :type class_: str | None
    :return: A ``div``-wrapped HTML string.
    :rtype: str
    """
    if class_:
        return f"<div class='{class_}'>\n{html}\n</div>\n"
    else:
        return f"<div>\n{html}\n</div>\n"


def serve_report_folder(output_folder: str | Path, open_browser: bool = True):
    """Serve a generated report folder over HTTP.

    :param output_folder: Folder containing the generated report files.
    :type output_folder: str
    :param open_browser: Whether to open the report URL in a web browser.
    :type open_browser: bool
    :return: None
    :rtype: None
    """
    folder = Path(output_folder).resolve()
    handler = partial(http.server.SimpleHTTPRequestHandler, directory=str(folder))

    with socketserver.TCPServer(("", 0), handler) as httpd:
        port = httpd.server_address[1]
        url = f"http://localhost:{port}/index.html"
        logger.info(f"Starting server on {url}")

        if open_browser:
            webbrowser.open(url)

        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            logger.info("\nServer stopped.")


def inline_report_header_logo(report_file: Path) -> None:
    """Replace the header logo reference with a self-contained data URI."""

    # Try development path first (most reliable for active development)
    logo_path = Path(__file__).resolve().parents[2] / "pcfingerprint_logo.png"

    # If not found in development location, try installed package location
    if not logo_path.exists():
        try:
            # Traversable has no ``parent``, so go through a concrete Path
            package_dir = Path(str(files("pcfingerprint")))
            logo_path = package_dir.parent / "pcfingerprint_logo.png"
        except (TypeError, AttributeError, ModuleNotFoundError):
            pass

    if not report_file.exists() or not logo_path.exists():
        return

    old_logo_reference = 'const logoUrl = "../pcfingerprint_logo.png";'
    report_content = report_file.read_text(encoding="utf-8")
    if old_logo_reference not in report_content:
        return

    logo_base64 = base64.b64encode(logo_path.read_bytes()).decode("ascii")
    logo_data_uri = f"data:image/png;base64,{logo_base64}"
    report_content = report_content.replace(
        old_logo_reference, f'const logoUrl = "{logo_data_uri}";'
    )
    report_file.write_text(report_content, encoding="utf-8")


class MatplotlibFigure(Figure):
    """
    Class representing a matplotlib figure in the report
    """

    def __init__(
        self,
        image_path: Path | str,
        caption: str = "",
        notes: list[str] | None = None,
    ):
        """Initialize a matplotlib-backed report figure.

        :param image_name: Path to the matplotlib figure image.
        :type image_name: pathlib.Path | str
        :param caption: Caption text for the figure.
        :type caption: str
        :param notes: Optional notes to be added to the caption.
        :type notes: list[str] | None
        """
        super().__init__(caption, notes)
        self.image_path = image_path

    def _as_html_figure_content(self, report: ReportInterface):
        """Render the matplotlib figure as HTML content.

        :param report: Report instance used for figure numbering.
        :type report: ReportInterface
        :return: HTML fragment for embedding the image.
        :rtype: str
        """

        html = f"""
                <div style='display: inline-flex;'>
                    <img src="{self.image_path}" alt=Figure {report.figure_number} style="max-width: 100%"/>
                </div>
                """
        return html


class IFrameFigure(Figure):
    """Class representing an HTML iframe-based figure in the report."""

    def __init__(
        self,
        html_path: Path | str,
        caption: str = "",
        notes: list[str] | None = None,
        height: str = "600px",
    ):
        """Initialize an iframe-backed report figure.

        :param html_path: Path to the HTML file rendered in the iframe.
        :type html_path: pathlib.Path | str
        :param caption: Caption text for the figure.
        :type caption: str
        :param notes: Optional notes to include with the caption.
        :type notes: list[str] | None
        :param height: CSS height of the iframe.
        :type height: str
        """
        super().__init__(caption, notes)
        self.html_path = html_path
        self.height = height

    def _as_html_figure_content(self, report: ReportInterface):
        """Render the iframe figure as HTML content.

        :param report: Report instance used for figure numbering.
        :type report: ReportInterface
        :return: HTML fragment for embedding the iframe.
        :rtype: str
        """
        html = f"""
                <div style='display: inline-flex; width: 100%;'>
                    <iframe data-src="{self.html_path}" src="about:blank" title="Figure {report.figure_number}" width="100%" height="{self.height}" style="border:none;"></iframe>
                </div>
                """
        return html


class FigureSelection(Figure):
    """
    Class representing a set of figures in the report with a dropdown menu to switch between.
    Supports either image files (matplotlib) or HTML iframes (plotly).
    """

    def __init__(
        self,
        figure_paths: list[Path],
        figure_labels: list[str],
        render_mode: str = "image",
        caption: str = "",
        notes: list[str] | None = None,
        default_index: int = 0,
    ):
        """Initialize a dropdown-controlled figure selection.

        :param figure_paths: Paths to files available in the selector.
        :type figure_paths: list[pathlib.Path]
        :param figure_labels: Labels shown for each selectable file.
        :type figure_labels: list[str]
        :param render_mode: Rendering mode, either ``image`` or ``iframe``.
        :type render_mode: str
        :param caption: Caption text for the figure block.
        :type caption: str
        :param notes: Optional notes to include with the caption.
        :type notes: list[str] | None
        :param default_index: Index of the figure shown first.
        :type default_index: int
        :raises ValueError: If file and label counts differ, no files are provided, or mode is invalid.
        """
        super().__init__(caption, notes)

        if len(figure_paths) != len(figure_labels):
            raise ValueError("figure_paths and figure_labels must have the same length")
        if len(figure_paths) == 0:
            raise ValueError("At least one figure must be provided")
        if render_mode not in ("image", "iframe"):
            raise ValueError("render_mode must be either 'image' or 'iframe'")
        if not 0 <= default_index < len(figure_paths):
            raise ValueError("default_index must point to one of the figures")

        self.figure_paths = figure_paths
        self.figure_labels = figure_labels
        self.render_mode = render_mode
        self.default_index = default_index

    def _as_html_figure_content(self, report: ReportInterface) -> str:
        """Render figure-selection HTML with dropdown and switchable images.

        :param report: Report instance used to provide unique figure context.
        :type report: ReportInterface
        :return: HTML fragment with selector, image elements, and JavaScript.
        :rtype: str
        """
        figure_id = (self.id or f"{id(self):x}").replace("-", "_")
        element_id = f"fig_sel_{figure_id}"

        # Create the dropdown options
        options_html = ""
        for i, label in enumerate(self.figure_labels):
            selected = "selected" if i == self.default_index else ""
            options_html += f'<option value="{i}" {selected}>{label}</option>\n'

        # Create the content tags
        images_html = ""
        for i, figure_path in enumerate(self.figure_paths):
            display_style = "block" if i == self.default_index else "none"
            if self.render_mode == "image":
                images_html += f"""
                <img id="{element_id}_img_{i}"
                    src="{figure_path}"
                    alt="{self.figure_labels[i]}"
                    style="max-width: 100%; display: {display_style};" />
                """
            else:
                images_html += f"""
                <iframe id="{element_id}_img_{i}"
                    data-src="{figure_path}"
                    src="about:blank"
                    width="100%"
                    height="600px"
                    style="border:none; display: {display_style};"></iframe>
                """

        html = f"""
        <br><br>
        <div style="margin-bottom: 20px;">
            <div style="margin-bottom: 10px;">
                <label for="{element_id}_dropdown" style="font-weight: bold; margin-right: 10px;"></label>
                <select id="{element_id}_dropdown"
                        onchange="switchImage_{element_id}(this.value)"
                        style="padding: 8px; border-radius: 4px; border: 1px solid #ccc; min-width: 200px;">
                    {options_html}
                </select>
            </div>
            <div style="text-align: center; background-color: white; padding: 10px; border-radius: 4px;">
                {images_html}
            </div>
        </div>

        <script>
        function loadIframe_{element_id}(iframe) {{
            if (!iframe || iframe.dataset.loaded === 'true') {{
                return;
            }}

            const iframeSrc = iframe.dataset.src;
            if (!iframeSrc) {{
                return;
            }}

            iframe.addEventListener('load', function () {{
                try {{
                    iframe.contentWindow.dispatchEvent(new iframe.contentWindow.Event('resize'));
                }} catch (error) {{
                    // Ignore timing issues while the iframe finishes loading.
                }}
            }}, {{ once: true }});

            iframe.dataset.loaded = 'true';
            iframe.src = iframeSrc;
        }}

        function switchImage_{element_id}(index) {{
            for (let i = 0; i < {len(self.figure_paths)}; i++) {{
                let img = document.getElementById('{element_id}_img_' + i);
                if (!img) continue;

                const isActive = i == parseInt(index);
                img.style.display = isActive ? 'block' : 'none';
                if (isActive && '{self.render_mode}' === 'iframe') {{
                    loadIframe_{element_id}(img);
                }}
            }}
        }}
        // Ensure first image is visible when page loads
        document.addEventListener('DOMContentLoaded', function() {{
              const container = document.getElementById('{element_id}');
              if (container && container.getClientRects().length > 0) {{
                 switchImage_{element_id}({self.default_index});
              }}
        }});
        </script>
        """

        return html


@dataclass
class Metric:
    """A single renderable metric: one set of table/histogram/histogram-per-class panels.

    ``reference`` and each entry in ``compares`` are ``(PointCloud, attribute)`` pairs.
    The attribute name may differ per entry (and ``reference`` may be ``None``), which is
    what lets one ``Metric`` represent direction-asymmetric distances (e.g. c2c forward/
    backward) using the same rendering path as plain, symmetric attributes.
    """

    key: str
    display_name: str
    reference: tuple | None = None
    compares: list[tuple] = field(default_factory=list)
    skip_summary: bool = False
    skip_per_class: bool = False


def _attribute_metrics(
    reference_pc,
    compare_pcs: list,
    attribute_list: list,
    class_distribution: bool,
    return_number_metrics: bool,
) -> list[Metric]:
    """Build one Metric per attribute in ``attribute_list``."""
    metrics = []
    for attribute in attribute_list:
        skip_summary = (class_distribution and attribute == "classification") or (
            return_number_metrics
            and attribute in ["return_number", "number_of_returns"]
        )
        metrics.append(
            Metric(
                key=attribute,
                display_name=attribute,
                reference=(reference_pc, attribute),
                compares=[(pc, attribute) for pc in compare_pcs],
                skip_summary=skip_summary,
                skip_per_class=(attribute == "classification"),
            )
        )
    return metrics


def _distance_metrics(
    reference_pc,
    compare_pcs: list,
    distance_list: list,
) -> list[Metric]:
    """Build forward/backward Metrics per distance category (e.g. "c2c") in ``distance_list``.

    Distances have no true reference-side counterpart: forward distances
    (reference to compare) all live on ``reference_pc`` under one key per compare
    cloud, and backward distances (compare to reference) live on each compare
    cloud under one shared key. Both are modelled as ``reference=None`` metrics
    whose ``compares`` list carries the asymmetry via differing ``(pc, attribute)``
    pairs.
    """
    if not distance_list:
        return []
    categories = sorted({d.split("_")[0] for d in distance_list})
    metrics = []
    for category in categories:
        metrics.append(
            Metric(
                key=f"{category}_to-compare",
                display_name=f"{category} (reference to compare)",
                compares=[
                    (reference_pc, f"{category}_to-compare-{i}")
                    for i in range(len(compare_pcs))
                ],
            )
        )
        metrics.append(
            Metric(
                key=f"{category}_to-reference",
                display_name=f"{category} (compare to reference)",
                compares=[
                    (compare_pc, f"{category}_to-reference")
                    for compare_pc in compare_pcs
                ],
            )
        )
    return metrics


class _ScopedTabs(Tabs):
    """Tabs that can be nested inside other tabs.

    The script of :class:`Tabs` hides every element of class "tabcontent" inside the tabs,
    including the contents of nested tabs, so a nested tab is empty after the outer tab is
    switched. Here, the script only switches the direct children of these tabs. The HTML
    classes are the same as for :class:`Tabs`, so the styling is unchanged.

    The ids of the tabs and their panels are allocated by the report, as in :class:`Tabs`
    of numerous-html-report-generator 1.8 (``Tabs._ensure_ids``).
    """

    def _as_html(self, report: ReportInterface) -> str:
        self._ensure_ids(report)
        root_id = f"tabs_{self.id}"
        function_name = f"openTab_{self.id}"
        buttons = []
        divs = []
        for label, content in self.tabs.items():
            tab_id = f"tab_{self._panel_ids[label]}"
            html = content._as_html(report) if isinstance(content, Block) else content
            buttons.append(
                f'<button class="tablinks" '
                f"onclick=\"{function_name}(this, '{tab_id}')\">{label}</button>"
            )
            divs.append(
                f'<div id="{tab_id}" class="tabcontent" style="display: block;" '
                f'width="100%">{html}</div>'
            )
        script = f"""<script>
            function {function_name}(button, tabId) {{
              var root = document.getElementById('{root_id}');
              root.querySelectorAll(':scope > .tabcontent').forEach(function (el) {{
                el.style.display = 'none';
              }});
              root.querySelectorAll(':scope > .tab > .tablinks').forEach(function (el) {{
                el.classList.remove('active');
              }});
              document.getElementById(tabId).style.display = 'block';
              button.classList.add('active');
            }}
            (function () {{
              var first = document.querySelector('#{root_id} > .tab > .tablinks');
              if (first) {{ first.click(); }}
            }})();
            </script>"""
        return (
            f'<div id="{root_id}"><div class="tab">{"".join(buttons)}</div>'
            f"{''.join(divs)}</div>{script}"
        )


def _metrics_table(
    metrics_reference: dict | None,
    metrics_compare: list[dict],
    kinds: dict[str, MetricKind],
    caption: str,
    label_column: str = "Metrics",
) -> DataFrameTable:
    """Build a table of scalar metrics with one column per point cloud.

    Rows are taken from the keys of ``metrics_reference`` (or of the first comparison, if
    there is no reference). Each row is formatted by the kind of its metric (see
    :func:`_format_by_kind`). Missing values (NaN or None) are shown as "n/a".

    :param metrics_reference: Metrics of the reference point cloud. None leaves out the
        reference column.
    :type metrics_reference: dict | None
    :param metrics_compare: Metrics of each comparison point cloud, same keys as the reference
    :type metrics_compare: list[dict]
    :param kinds: Kind of each metric, as returned by the ``stats.compute_*`` functions
        with ``return_kinds=True``. Must contain every metric of the table.
    :type kinds: dict[str, MetricKind]
    :param caption: Table caption
    :type caption: str
    :param label_column: Header of the column holding the metric names
    :type label_column: str

    :return: Formatted table
    :rtype: DataFrameTable
    """
    keys = list((metrics_reference or metrics_compare[0]).keys())
    _check_kinds(keys, kinds)
    # object columns keep the type of each value (int or float) for formatting
    df = pd.DataFrame({label_column: keys})
    if metrics_reference is not None:
        df["Reference"] = pd.Series([metrics_reference[k] for k in keys], dtype=object)
    # add a column for each comparison pc
    for i, s_metrics in enumerate(metrics_compare):
        df[f"Comparison {i + 1}"] = pd.Series(
            [s_metrics[k] for k in keys], dtype=object
        )
    _format_rows(df, label_column, kinds)
    return DataFrameTable(df, caption=caption)


DEVIATION_NOTE = (
    "Deviations are comparison minus reference; the reference column shows the "
    "reference values. Counts and spreads: absolute deviation (relative deviation in %). "
    "Fractions: deviation in percentage points (pp). Locations: absolute deviation "
    "(in reference standard deviations, σ, where available). Other metrics: absolute "
    "deviation. n/a: value missing, or relative deviation with a reference of 0."
)

DEVIATION_HIGHLIGHT_NOTE = (
    "Colours: blue = below the reference, orange = above; the stronger the colour, the "
    "larger the deviation (full colour at 25 % for counts and spreads, 5 pp for fractions, "
    "1 σ for locations, 0.1 for bounded indices, 0.5 for other unit-free statistics; "
    "locations without σ are not coloured). Bold: comparison closest to the reference "
    "in the row; underlined: farthest from it."
)


class _StyledDataFrameTable(DataFrameTable):
    """A :class:`DataFrameTable` with a CSS style for each cell.

    ``cell_styles`` has the same shape, index and columns as ``table_df``; each entry is a
    CSS declaration string (empty for no style). The table keeps the HTML class
    "dataframe" and the border of :meth:`pandas.DataFrame.to_html`, so it is styled like the
    other tables of the report.
    """

    def __init__(self, table_df: pd.DataFrame, cell_styles: pd.DataFrame, **kwargs):
        super().__init__(table_df, **kwargs)
        self.cell_styles = cell_styles

    def as_html_figure_content(self):
        styler = (
            self.table_df.style.apply(lambda _: self.cell_styles, axis=None)
            .hide(axis="index")
            .set_table_attributes('border="1" class="dataframe"')
        )
        return styler.to_html()


def _deviations_table(
    metrics_reference: dict,
    metrics_compare: list[dict],
    kinds: dict[str, MetricKind],
    caption: str,
    label_column: str = "Metrics",
    reference_std: float | None = None,
) -> _StyledDataFrameTable:
    """Build a table of the deviations of each comparison point cloud from the reference.

    Same layout as :func:`_metrics_table`. The reference column keeps the formatted
    reference values; each comparison column shows ``comparison - reference`` in the form
    that fits the kind of the metric (see :func:`_deviation`). The deviation cells are
    coloured by the direction and size of the deviation (see :func:`_deviation_colour`).
    With at least two comparisons, the comparison closest to the reference in each row is
    shown in bold and the farthest underlined (see :func:`_closest_and_farthest`).

    :param metrics_reference: Metrics of the reference point cloud
    :type metrics_reference: dict
    :param metrics_compare: Metrics of each comparison point cloud, same keys as the reference
    :type metrics_compare: list[dict]
    :param kinds: Kind of each metric. Must contain every key of ``metrics_reference``.
    :type kinds: dict[str, MetricKind]
    :param caption: Table caption
    :type caption: str
    :param label_column: Header of the column holding the metric names
    :type label_column: str
    :param reference_std: Standard deviation of the reference data, used to standardize
        the deviations of location metrics. None (default) does not standardize them.
    :type reference_std: float | None

    :return: Formatted table
    :rtype: _StyledDataFrameTable
    """
    keys = list(metrics_reference.keys())
    _check_kinds(keys, kinds)
    compare_columns = [f"Comparison {i + 1}" for i in range(len(metrics_compare))]
    texts = {}
    styles = {}
    for k in keys:
        deviations = [
            _deviation(metrics_reference[k], s_metrics[k], kinds[k], reference_std)
            for s_metrics in metrics_compare
        ]
        closest, farthest = _closest_and_farthest([d.absolute for d in deviations])
        texts[k] = [d.text for d in deviations]
        styles[k] = [
            _deviation_style(d, kinds[k], i in closest, i in farthest)
            for i, d in enumerate(deviations)
        ]
    df = pd.DataFrame(
        {
            label_column: keys,
            "Reference": [
                _format_by_kind(metrics_reference[k], kinds[k]) for k in keys
            ],
        }
    )
    cell_styles = pd.DataFrame({label_column: [""] * len(keys), "Reference": ""})
    for i, column in enumerate(compare_columns):
        df[column] = [texts[k][i] for k in keys]
        cell_styles[column] = [styles[k][i] for k in keys]
    return _StyledDataFrameTable(
        df,
        cell_styles,
        caption=caption,
        notes=[DEVIATION_NOTE, DEVIATION_HIGHLIGHT_NOTE],
    )


def _metrics_content(
    metrics_reference: dict | None,
    metrics_compare: list[dict],
    kinds: dict[str, MetricKind],
    caption: str,
    label_column: str = "Metrics",
    reference_std: float | None = None,
) -> DataFrameTable | _ScopedTabs:
    """Build the report content for a table of scalar metrics.

    With a reference, this is a pair of tabs: "Absolute" (:func:`_metrics_table`) and
    "Deviations" (:func:`_deviations_table`, which uses ``reference_std``). Without a
    reference, there is nothing to compare to, and only the absolute table is returned.
    """
    absolute = _metrics_table(
        metrics_reference, metrics_compare, kinds, caption, label_column
    )
    if metrics_reference is None:
        return absolute
    deviations = _deviations_table(
        metrics_reference,
        metrics_compare,
        kinds,
        f"{caption}: deviations from the reference",
        label_column,
        reference_std=reference_std,
    )
    tabs = _ScopedTabs()
    tabs.add_tabs({"Absolute": absolute, "Deviations": deviations})
    return tabs


def _check_kinds(keys: list[str], kinds: dict[str, MetricKind]) -> None:
    """Raise a ValueError if a metric in ``keys`` has no kind in ``kinds``."""
    missing = [k for k in keys if k not in kinds]
    if missing:
        raise ValueError(f"No metric kind given for: {', '.join(missing)}")


def _format_rows(
    df: pd.DataFrame, label_column: str, kinds: dict[str, MetricKind]
) -> None:
    """Format the value cells of each row of ``df`` in place, by the kind of the row's metric."""
    value_columns = df.columns != label_column
    for k in df[label_column]:
        rows = df[label_column] == k
        df.loc[rows, value_columns] = df.loc[rows, value_columns].map(
            partial(_format_by_kind, kind=kinds[k])
        )


# display format for each metric kind
_KIND_FORMATS = {
    MetricKind.COUNT: "{:,.0f}",  # integer with comma as thousand separator
    MetricKind.FRACTION: "{:.3%}",
    MetricKind.SCALE: "{:.4f}",
    MetricKind.LOCATION: "{:.4f}",
    MetricKind.BOUNDED_INDEX: "{:.4f}",
    MetricKind.UNITLESS: "{:.4f}",
}


def _is_integer(value) -> bool:
    """Whether ``value`` is an integer number (not a bool)."""
    return isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.bool_)
    )


def _format_by_kind(value, kind: MetricKind) -> str:
    """Format a metric value by its kind.

    Integer values (e.g. the mode, or the min and max of integer data) are shown without
    decimal places, except for fractions.
    """
    fmt = _KIND_FORMATS[kind]
    if kind is not MetricKind.FRACTION and _is_integer(value):
        fmt = _KIND_FORMATS[MetricKind.COUNT]
    return _format_metric_value(value, fmt)


def _format_metric_value(value, fmt: str) -> str:
    """Format a numeric table value with ``fmt``; NaN and None become "n/a", non-numbers are kept as text."""
    if _is_missing(value):
        return "n/a"
    try:
        return fmt.format(value)
    except (TypeError, ValueError):
        return str(value)


def _is_missing(value) -> bool:
    """Whether ``value`` is None or NaN. Other non-numbers are not missing."""
    if value is None:
        return True
    try:
        return bool(np.isnan(value))
    except TypeError:
        return False


# a reference value with an absolute value up to this is treated as 0 for relative deviations
_RELATIVE_ZERO_TOLERANCE = 1e-12


@dataclass
class _Deviation:
    """Deviation ``compare - reference`` of one metric for one comparison point cloud."""

    text: str
    """Formatted deviation, see :func:`_deviation`"""
    absolute: float | None = None
    """``compare - reference`` in the unit of the metric; None if a value is missing"""
    size: float | None = None
    """Unit-free size of the deviation for the colour scale (relative deviation, pp, σ, ...);
    None for no colour"""


def _deviation(
    reference, compare, kind: MetricKind, reference_std: float | None = None
) -> _Deviation:
    """Compute and format the deviation ``compare - reference`` of a metric by its kind.

    - ``COUNT`` and ``SCALE``: absolute and relative deviation, e.g. "+1,234 (+5.20%)".
      The relative deviation is "n/a" if the reference is 0 (up to
      ``_RELATIVE_ZERO_TOLERANCE``). Colour size: |relative deviation|.
    - ``FRACTION``: deviation in percentage points, e.g. "-1.250 pp". Colour size: |pp|.
    - ``LOCATION``: absolute deviation, and the deviation in reference standard deviations
      if ``reference_std`` is given and above 0, e.g. "+0.4000 (+0.12 σ)". Colour size:
      |deviation in σ|; no colour without σ.
    - ``BOUNDED_INDEX`` and ``UNITLESS``: absolute deviation, e.g. "+0.4000". Colour
      size: |deviation|.

    Integer deviations (of integer values) are shown without decimal places, as in
    :func:`_format_by_kind`. If either value is missing, the text is "n/a".
    """
    if _is_missing(reference) or _is_missing(compare):
        return _Deviation("n/a")
    # Python ints: numpy unsigned integers (e.g. uint16 intensity) would wrap around below 0
    if _is_integer(reference):
        reference = int(reference)
    if _is_integer(compare):
        compare = int(compare)
    deviation = compare - reference
    if kind is MetricKind.FRACTION:
        return _Deviation(f"{deviation * 100:+.3f} pp", deviation, abs(deviation) * 100)
    if _is_integer(deviation):
        absolute = f"{deviation:+,}"
    elif kind is MetricKind.COUNT:
        absolute = f"{deviation:+,.0f}"
    else:
        absolute = f"{deviation:+.4f}"

    if kind in (MetricKind.COUNT, MetricKind.SCALE):
        if abs(reference) <= _RELATIVE_ZERO_TOLERANCE:
            return _Deviation(f"{absolute} (n/a)", deviation)
        relative = deviation / abs(reference)
        return _Deviation(f"{absolute} ({relative:+.2%})", deviation, abs(relative))
    if kind is MetricKind.LOCATION:
        if (
            reference_std is None
            or _is_missing(reference_std)
            or reference_std <= _RELATIVE_ZERO_TOLERANCE
        ):
            return _Deviation(absolute, deviation)
        standardized = deviation / reference_std
        return _Deviation(
            f"{absolute} ({standardized:+.2f} σ)", deviation, abs(standardized)
        )
    return _Deviation(absolute, deviation, abs(deviation))


def _format_deviation(
    reference, compare, kind: MetricKind, reference_std: float | None = None
) -> str:
    """Format the deviation ``compare - reference`` of a metric by its kind (see :func:`_deviation`)."""
    return _deviation(reference, compare, kind, reference_std).text


def _closest_and_farthest(
    deviations: list[float | None],
) -> tuple[set[int], set[int]]:
    """Find the comparisons closest to and farthest from the reference.

    Compares the absolute values of the deviations of one metric (all in the same unit).
    Missing deviations (None) are ignored. Ties are all marked. Nothing is marked with
    fewer than two deviations, or if all deviations are equally large.

    :return: Indices of the closest and of the farthest comparisons
    """
    sizes = {i: abs(d) for i, d in enumerate(deviations) if d is not None}
    if len(sizes) < 2:
        return set(), set()
    smallest = min(sizes.values())
    largest = max(sizes.values())
    if smallest == largest:
        return set(), set()
    closest = {i for i, size in sizes.items() if size == smallest}
    farthest = {i for i, size in sizes.items() if size == largest}
    return closest, farthest


# deviation size (see _Deviation.size) at which a cell gets the full colour, per kind
_FULL_COLOUR_AT = {
    MetricKind.COUNT: 0.25,  # relative deviation
    MetricKind.SCALE: 0.25,  # relative deviation
    MetricKind.FRACTION: 5.0,  # percentage points
    MetricKind.LOCATION: 1.0,  # reference standard deviations
    MetricKind.BOUNDED_INDEX: 0.1,
    MetricKind.UNITLESS: 0.5,
}


def _deviation_style(
    deviation: _Deviation, kind: MetricKind, closest: bool, farthest: bool
) -> str:
    """CSS declarations for a deviation cell: background colour (see
    :func:`_deviation_colour`), bold if closest to the reference, underlined if farthest."""
    declarations = []
    colour = _deviation_colour(deviation, kind)
    if colour is not None:
        declarations.append(f"background-color: {colour}")
    if closest:
        declarations.append("font-weight: bold")
    if farthest:
        declarations.append("text-decoration: underline")
    return "; ".join(declarations)


# diverging colours (colour-blind safe): below and above the reference
_COLOUR_BELOW = (33, 102, 172)
_COLOUR_ABOVE = (230, 97, 1)
# opacity of the full colour; lower keeps the text readable
_MAX_COLOUR_OPACITY = 0.6


def _deviation_colour(deviation: _Deviation, kind: MetricKind) -> str | None:
    """CSS background colour for a deviation, or None for no colour.

    The hue gives the direction (blue below the reference, orange above), the opacity the
    size, growing linearly up to the full colour at ``_FULL_COLOUR_AT[kind]``.
    """
    if deviation.size is None or deviation.absolute is None or deviation.absolute == 0:
        return None
    strength = min(deviation.size / _FULL_COLOUR_AT[kind], 1.0)
    r, g, b = _COLOUR_BELOW if deviation.absolute < 0 else _COLOUR_ABOVE
    return f"rgba({r}, {g}, {b}, {strength * _MAX_COLOUR_OPACITY:.3f})"


def _summary_stats(
    metric: Metric, percentiles: Sequence[float] | None = None
) -> tuple[dict | None, list[dict], dict[str, MetricKind]]:
    """Compute the summary statistics of a metric's reference (if any) and compare series.

    Statistics that are missing (NaN or None) for every point cloud are left out.

    :return: Statistics of the reference (None without reference), statistics of each
        comparison, and the kind of each statistic
    """
    from pcfingerprint import stats

    stats_reference = None
    kinds: dict[str, MetricKind] = {}
    if metric.reference is not None:
        ref_pc, ref_attr = metric.reference
        stats_reference, kinds = stats.compute_statistics(
            pcfingerprint.pcfingerprint.get_attribute_data(ref_pc, ref_attr),
            percentiles=percentiles,
            return_kinds=True,
        )
    stats_compares = []
    for pc, attr in metric.compares:
        s_stats, s_kinds = stats.compute_statistics(
            pcfingerprint.pcfingerprint.get_attribute_data(pc, attr),
            percentiles=percentiles,
            return_kinds=True,
        )
        stats_compares.append(s_stats)
        # the kinds do not depend on the data, so they are the same for every cloud
        kinds.update(s_kinds)

    all_stats = (
        [stats_reference] if stats_reference is not None else []
    ) + stats_compares
    keys = [k for k in all_stats[0] if not all(_is_missing(s[k]) for s in all_stats)]
    stats_compares = [{k: s[k] for k in keys} for s in stats_compares]
    if stats_reference is not None:
        stats_reference = {k: stats_reference[k] for k in keys}
    return stats_reference, stats_compares, kinds


def _summary_stats_table(metric: Metric, percentiles: Sequence[float] | None = None):
    """Build a summary-statistics table for a metric's reference (if any) and compare series.

    Each row is formatted by the kind of its statistic (see :func:`_format_by_kind`).

    :param metric: Metric to summarize
    :type metric: Metric
    :param percentiles: Percentiles (0-100) to add as rows, e.g. (5, 25, 50, 75, 95). None adds no percentile rows.
    :type percentiles: Sequence[float] | None
    """
    stats_reference, stats_compares, kinds = _summary_stats(metric, percentiles)
    return _metrics_table(
        stats_reference,
        stats_compares,
        kinds,
        caption=f"Summary statistics for {metric.display_name}",
        label_column="Statistics",
    )


def _summary_stats_content(metric: Metric, percentiles: Sequence[float] | None = None):
    """Build the summary-statistics content for a metric: "Absolute" and "Deviations" tabs
    with a reference, only the absolute table without (see :func:`_metrics_content`)."""
    stats_reference, stats_compares, kinds = _summary_stats(metric, percentiles)
    # locations are standardized by the standard deviation of the reference data
    reference_std = (
        stats_reference.get("std dev") if stats_reference is not None else None
    )
    return _metrics_content(
        stats_reference,
        stats_compares,
        kinds,
        caption=f"Summary statistics for {metric.display_name}",
        label_column="Statistics",
        reference_std=reference_std,
    )


def _histogram_content(report, metric: Metric, overlay: bool, vis_backend: str):
    """Build a FigureSelection with frequency/density histogram panels for a metric."""
    if vis_backend == "matplotlib":
        from pcfingerprint.vis_matplotlib import plot_histogram

        ext = "png"
    elif vis_backend == "plotly":
        from pcfingerprint.vis_plotly import plot_histogram

        ext = "html"
    else:
        raise NotImplementedError(
            f"Visualization backend {vis_backend} not supported for histogram plot."
        )

    figs = []
    for norm, norm_str in ((False, "frequency"), (True, "density")):
        fig = plot_histogram(
            series=metric.compares,
            reference=metric.reference,
            xlabel=metric.display_name,
            overlay=overlay,
            normalize=norm,
        )
        fig_file = (
            report.target_folder
            / IMG_FOLDER
            / f"{metric.key}_histogram_{norm_str}.{ext}"
        )
        if vis_backend == "matplotlib":
            fig.savefig(fig_file, format="png")
            plt.close(fig)
        else:
            fig.write_html(fig_file, config={"responsive": True})
        figs.append((norm_str, fig_file))

    return FigureSelection(
        figure_paths=[p.relative_to(report.target_folder) for _, p in figs],
        figure_labels=[label for label, _ in figs],
        render_mode="image" if vis_backend == "matplotlib" else "iframe",
        caption=f"Histogram of {metric.display_name}",
    )


def _histogram_per_class_content(
    report, metric: Metric, vis_backend: str, class_mapping: dict | None
):
    """Build a FigureSelection with one panel per class value for a metric (both norm variants)."""
    if vis_backend == "matplotlib":
        from pcfingerprint.vis_matplotlib import plot_histogram_per_class

        ext = "png"
    elif vis_backend == "plotly":
        from pcfingerprint.vis_plotly import plot_histogram_per_class

        ext = "html"
    else:
        raise NotImplementedError(
            f"Visualization backend {vis_backend} not supported for histogram plot."
        )

    figure_paths = []
    figure_labels = []
    for norm, norm_str in ((False, "frequency"), (True, "density")):
        figs, classes = plot_histogram_per_class(
            series=metric.compares,
            reference=metric.reference,
            xlabel=metric.display_name,
            normalize=norm,
        )
        for fig, class_val in zip(figs, classes):
            if class_mapping is not None and class_val in class_mapping:
                class_label = class_mapping[class_val]
            else:
                class_label = str(class_val)
            fig_file = (
                report.target_folder
                / IMG_FOLDER
                / f"{metric.key}_histogram_class{class_label}_{norm_str}.{ext}"
            )
            if vis_backend == "matplotlib":
                fig.savefig(fig_file, format="png")
                plt.close(fig)
            else:
                fig.write_html(fig_file, config={"responsive": True})
            figure_paths.append(fig_file.relative_to(report.target_folder))
            figure_labels.append(f"class_{class_label}_{norm_str}")

    if len(figure_paths) == 0:
        return None

    return FigureSelection(
        figure_paths=figure_paths,
        figure_labels=figure_labels,
        render_mode="image" if vis_backend == "matplotlib" else "iframe",
        caption=f"Histogram of {metric.display_name} per class",
    )


def _render_metric(
    report,
    metric: Metric,
    *,
    summary_statistics: bool,
    visualizations: list,
    vis_backend: str,
    class_mapping: dict | None,
    summary_percentiles: Sequence[float] | None = None,
) -> dict:
    """Render one metric's requested content pieces (table / histogram / histogram-per-class)."""
    content = {}

    if summary_statistics and not metric.skip_summary:
        content["table"] = _summary_stats_content(metric, summary_percentiles)

    if "histogram" in visualizations or "histogram_overlay" in visualizations:
        overlay = "histogram_overlay" in visualizations
        content["hist"] = _histogram_content(report, metric, overlay, vis_backend)

    if "histogram_per_class" in visualizations and not metric.skip_per_class:
        hist_per_class = _histogram_per_class_content(
            report, metric, vis_backend, class_mapping
        )
        if hist_per_class is not None:
            content["hist_per_class"] = hist_per_class

    return content


def _add_metrics_to_section(
    report,
    section,
    metrics: list[Metric],
    *,
    summary_statistics: bool,
    visualizations: list,
    vis_backend: str,
    class_mapping: dict | None,
    summary_percentiles: Sequence[float] | None = None,
) -> bool:
    """Render ``metrics`` and attach non-empty table/histogram/per-class tabs to ``section``.

    :return: Whether any content was added to the section.
    """
    # the tables can contain absolute/deviation tabs, so these tabs must allow nesting
    tab_tables = _ScopedTabs()
    tab_hists = Tabs()
    tab_hists_per_class = Tabs()
    content_tables = {}
    content_hists = {}
    content_hists_per_class = {}

    for metric in metrics:
        content = _render_metric(
            report,
            metric,
            summary_statistics=summary_statistics,
            visualizations=visualizations,
            vis_backend=vis_backend,
            class_mapping=class_mapping,
            summary_percentiles=summary_percentiles,
        )
        if "table" in content:
            content_tables[metric.key] = content["table"]
        if "hist" in content:
            content_hists[metric.key] = content["hist"]
        if "hist_per_class" in content:
            content_hists_per_class[metric.key] = content["hist_per_class"]

    if len(content_tables) > 0:
        tab_tables.add_tabs(content_tables)
        section.add_content({"tables": tab_tables})
    if len(content_hists) > 0:
        tab_hists.add_tabs(content_hists)
        section.add_content({"histograms": tab_hists})
    if len(content_hists_per_class) > 0:
        tab_hists_per_class.add_tabs(content_hists_per_class)
        section.add_content({"histograms_per_class": tab_hists_per_class})

    return bool(content_tables or content_hists or content_hists_per_class)


def _vertical_profile_figure(
    report, metrics: list[dict], bin_edges: np.ndarray, vis_backend: str
):
    """Plot the vertical profiles from height bin metrics, save the figure and return the report figure.

    :param report: Report the figure is saved for
    :param metrics: Height bin metrics (see :func:`stats.compute_height_bin_metrics`), reference first
    :type metrics: list[dict]
    :param bin_edges: Height bin edges used for the metrics
    :type bin_edges: np.ndarray
    :param vis_backend: "matplotlib" or "plotly"
    :type vis_backend: str
    """
    n_bins = len(bin_edges) - 1
    profiles = [
        np.array(
            [m[f"fraction of points in height bin {i}"] for i in range(n_bins)],
            dtype=float,
        )
        for m in metrics
    ]
    labels = ["Reference Point Cloud"] + [
        f"Comparison Point Cloud {i + 1}" for i in range(len(metrics) - 1)
    ]
    caption = "Vertical profile: fraction of points per height bin"

    if vis_backend == "matplotlib":
        from pcfingerprint.vis_matplotlib import plot_vertical_profile

        fig = plot_vertical_profile(profiles, bin_edges, labels)
        fig_file = report.target_folder / IMG_FOLDER / "vertical_profile.png"
        fig.savefig(fig_file, format="png")
        plt.close(fig)
        return MatplotlibFigure(
            image_path=fig_file.relative_to(report.target_folder), caption=caption
        )
    elif vis_backend == "plotly":
        from pcfingerprint.vis_plotly import plot_vertical_profile

        fig = plot_vertical_profile(profiles, bin_edges, labels)
        fig_file = report.target_folder / IMG_FOLDER / "vertical_profile.html"
        fig.write_html(fig_file, config={"responsive": True})
        return IFrameFigure(
            html_path=fig_file.relative_to(report.target_folder), caption=caption
        )
    raise NotImplementedError(
        f"Visualization backend {vis_backend} not supported for the vertical profile."
    )


def _transect_section(
    report,
    reference_pc,
    compare_pcs: list,
    attributes: list[str],
    axis: str,
    width: float,
    position: float | Sequence[float] | None,
    n_positions: int,
    vis_backend: str,
) -> Section:
    """Return a report section with one transect figure per attribute, in tabs.

    With several positions, the plotly figure gets a slider and the matplotlib figures a
    dropdown to switch between the positions.

    :param attributes: Attributes to colour the transect by, one tab each.
    :type attributes: list[str]
    :param axis: Axis the transect runs along, "x" or "y".
    :type axis: str
    :param width: Total width of the slice.
    :type width: float
    :param position: Centre(s) of the slice across the transect; None for ``n_positions``
        evenly spaced positions across the data.
    :type position: float | Sequence[float] | None
    :param n_positions: Number of evenly spaced positions if ``position`` is None.
    :type n_positions: int
    :param vis_backend: "matplotlib" or "plotly"
    :type vis_backend: str
    """
    from pcfingerprint.vis_common import transect_positions

    if vis_backend not in ("matplotlib", "plotly"):
        raise NotImplementedError(
            f"Visualization backend {vis_backend} not supported for the transect."
        )

    # computed once, so that all tabs show the same slices
    if position is None:
        positions = transect_positions([reference_pc, *compare_pcs], axis, n_positions)
    elif np.ndim(position) == 0:
        positions = [float(position)]  # type: ignore[arg-type]
    else:
        positions = [float(p) for p in position]  # type: ignore[union-attr]
    across_axis = "y" if axis == "x" else "x"
    active = len(positions) // 2

    if len(positions) == 1:
        p = positions[0]
        where = (
            f"centred at {across_axis} = {p:.2f} ({across_axis} from "
            f"{p - width / 2:.2f} to {p + width / 2:.2f})"
        )
    else:
        control = "slider" if vis_backend == "plotly" else "dropdown"
        where = (
            f"at {len(positions)} positions from {across_axis} = {positions[0]:.2f} "
            f"to {positions[-1]:.2f} (select with the {control})"
        )
    logger.info(f"Generating transects along {axis}, {width:g} wide, {where}...")

    tab_content: dict = {}
    for attribute in attributes:
        caption = (
            f"Transect along the {axis} axis, {width:g} wide, {where}, "
            f"coloured by {attribute}"
        )
        stem = f"transect_{axis}_{attribute}"
        if vis_backend == "matplotlib":
            from pcfingerprint.vis_matplotlib import plot_transects

            figs = plot_transects(
                reference_pc,
                compare_pcs,
                attribute=attribute,
                axis=axis,
                width=width,
                positions=positions,
            )
            fig_files = []
            for k, fig in enumerate(figs):
                suffix = "" if len(figs) == 1 else f"_{k}"
                fig_file = report.target_folder / IMG_FOLDER / f"{stem}{suffix}.png"
                fig.savefig(fig_file, format="png", dpi=150)
                plt.close(fig)
                fig_files.append(fig_file.relative_to(report.target_folder))
            if len(fig_files) == 1:
                tab_content[attribute] = MatplotlibFigure(
                    image_path=fig_files[0], caption=caption
                )
            else:
                tab_content[attribute] = FigureSelection(
                    figure_paths=fig_files,
                    figure_labels=[f"{across_axis} = {p:.2f}" for p in positions],
                    render_mode="image",
                    caption=caption,
                    default_index=active,
                )
        else:
            from pcfingerprint.vis_plotly import plot_transect

            fig = plot_transect(
                reference_pc,
                compare_pcs,
                attribute=attribute,
                axis=axis,
                width=width,
                position=positions,
                active_index=active,
            )
            fig_file = report.target_folder / IMG_FOLDER / f"{stem}.html"
            fig.write_html(fig_file, config={"responsive": True})
            tab_content[attribute] = IFrameFigure(
                html_path=fig_file.relative_to(report.target_folder),
                caption=caption,
                height=f"{int(fig.layout.height) + 20}px",
            )

    section = Section(section_title="Transects")
    tabs = Tabs()
    tabs.add_tabs(tab_content)
    section.add_content({"transect_tabs": tabs})
    return section


def generate_report(
    reference_pc,
    compare_pcs: list,
    output_folder: str | Path,
    attribute_list: list[str],
    distance_list: list[str] | None = None,
    summary_statistics: bool = True,
    summary_percentiles: Sequence[float] | None = None,
    outlier_statistics: bool = False,
    return_number_metrics: bool = False,
    class_distribution: bool = False,
    height_metrics: bool = False,
    height_bin_width: float = 1.0,
    height_bin_start: float | None = None,
    class_mapping: dict[int, str] | None = None,
    visualizations: list[str] | None = None,
    vis_backend: str = "matplotlib",
    transect_attributes: list[str] | None = None,
    transect_axis: str = "x",
    transect_width: float = 1.0,
    transect_position: float | Sequence[float] | None = None,
    transect_n_positions: int = 1,
    preview: bool = True,
):
    """Generate an HTML report comparing reference and comparison point clouds.

    :param reference_pc: Reference point cloud object.
    :type reference_pc: PointCloud
    :param compare_pcs: Comparison point cloud objects to compare against ``reference_pc``.
    :type compare_pcs: list
    :param output_folder: Output folder for the generated HTML report.
    :type output_folder: str
    :param attribute_list: Point attributes to analyze and visualize.
    :type attribute_list: list[str]
    :param distance_list: Distance attributes to analyze and visualize, e.g. "c2c"
    :type distance_list: list[str]
    :param summary_statistics: Whether to include summary statistics tables.
    :type summary_statistics: bool
    :param summary_percentiles: Percentiles (0-100) to add to the summary statistics tables, e.g. (5, 25, 50, 75, 95). None adds no percentile rows.
    :type summary_percentiles: Sequence[float] | None
    :param return_number_metrics: Whether to include return-number metrics.
    :type return_number_metrics: bool
    :param class_distribution: Whether to include class distribution metrics.
    :type class_distribution: bool
    :param height_metrics: Whether to include height distribution metrics (points per height bin and vertical entropy) and a vertical profile plot, computed from z as stored.
    :type height_metrics: bool
    :param height_bin_width: Width of the height bins. The bins cover the z range of all point clouds and are the same for all point clouds.
    :type height_bin_width: float
    :param height_bin_start: First height bin edge. If None, the bins are centred on multiples of the bin width, starting at the largest ``(k + 0.5) * height_bin_width`` not above the minimum z (see :func:`stats.compute_height_bin_edges`).
    :type height_bin_start: float | None
    :param visualizations: Visualization types to include.
    :type visualizations: list[str]
    :param vis_backend: Visualization backend to use.
    :type vis_backend: str
    :param transect_attributes: Attributes to colour the transect by, one tab each. If None, ``attribute_list`` is used (or "z" if it is empty). Only used with the "transect" visualization.
    :type transect_attributes: list[str] | None
    :param transect_axis: Axis the transect runs along, "x" or "y". The slice is thin along the other horizontal axis.
    :type transect_axis: str
    :param transect_width: Total width (thickness) of the transect slice.
    :type transect_width: float
    :param transect_position: Centre of the slice across the transect, or several centres to switch between. If None, ``transect_n_positions`` evenly spaced positions across the combined extent of all point clouds are used.
    :type transect_position: float | Sequence[float] | None
    :param transect_n_positions: Number of evenly spaced transect positions if ``transect_position`` is None. 1 gives one transect through the centre.
    :type transect_n_positions: int
    :param preview: Whether to start a local web server and open the report in a browser.
    :type preview: bool
    :raises NotImplementedError: If an unsupported visualization backend is requested.
    :return: None
    :rtype: None
    """
    if visualizations is None:
        visualizations = ["histogram"]

    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)

    from pcfingerprint import stats

    # Create report
    filename = "index.html"
    report = Report(
        target_folder=output_path,
        filename=filename,
        template="src/pcfingerprint/templates/report_template_fingerprint.html",
    )
    (report.target_folder / IMG_FOLDER).mkdir(parents=True, exist_ok=True)

    # Add info for the header and title page
    report.add_header_info(
        header="Point Cloud Fingerprint",
        title="Report",
        sub_title=f"Comparison between {reference_pc.source} and {len(compare_pcs)} comparison point clouds",
        sub_sub_title=f"Attributes: {', '.join(attribute_list)}",
    )

    block_content = {}

    section = Section(section_title="Overview of Point Cloud Files")
    # start with overview of files, as table

    # create a pandas dataframe from this
    df = pd.DataFrame(columns=["Dataset", "Filename"])
    df["Dataset"] = ["Reference"] + [
        f"Comparison {i + 1}" for i in range(len(compare_pcs))
    ]
    filenames: list[str | None] = []
    try:
        filenames.append(Path(reference_pc.source).as_posix())
    except TypeError:
        filenames.append(None)
    for compare_pc in compare_pcs:
        try:
            filenames.append(Path(compare_pc.source).as_posix())
        except TypeError:
            filenames.append(None)
    df["Filename"] = filenames
    table = DataFrameTable(df, caption="Point Cloud Files Used in Comparison")
    section.add_content({"file_table": table})
    block_content["section_overview"] = section

    # section for 3D scatter plot
    if "3d_scatter" in visualizations and len(attribute_list) > 0:
        section = Section(section_title="3D Scatter Plot Comparison")
        scatter_tabs = Tabs()
        if len(attribute_list) == 0:
            plot_attribute_list = ["z"]
        else:
            plot_attribute_list = attribute_list
        tab_content_scatter = {}

        # generate 3d scatter plot
        if vis_backend == "matplotlib":
            # if using matplotlib, we generate a static PNG image file and reference it from the HTML report
            from pcfingerprint.vis_matplotlib import (
                plot_3d_scatter as plot_3d_scatter_mpl,
            )

            for attribute in plot_attribute_list:
                fig = plot_3d_scatter_mpl(
                    reference_pc, compare_pcs, attribute=attribute
                )
                # save the figure to a file in the report folder and add it to the report
                img_file = (
                    report.target_folder
                    / IMG_FOLDER
                    / Path(f"3d_scatter_{attribute}.png")
                )
                fig.savefig(img_file, format="png")
                plt.close(fig)
                tab_content_scatter[attribute] = MatplotlibFigure(
                    image_path=img_file.relative_to(report.target_folder),
                    caption=f"3D scatter plot colored by {attribute}",
                )
        elif vis_backend == "plotly":
            from pcfingerprint.vis_plotly import (
                plot_3d_scatter as plot_3d_scatter_plotly,
            )
            from pcfingerprint.vis_plotly import (
                write_html_with_linked_3d_camera,
            )

            for attribute in plot_attribute_list:
                fig = plot_3d_scatter_plotly(
                    reference_pc, compare_pcs, attribute=attribute
                )
                fig_file = (
                    report.target_folder
                    / IMG_FOLDER
                    / Path(f"3d_scatter_{attribute}.html")
                )
                write_html_with_linked_3d_camera(fig, fig_file)
                tab_content_scatter[attribute] = IFrameFigure(
                    html_path=fig_file.relative_to(report.target_folder),
                    caption=f"3D scatter plot colored by {attribute}",
                )
        else:
            # other backends not supported yet
            raise NotImplementedError(
                f"Visualization backend {vis_backend} not supported for 3D scatter plot."
            )

        if len(tab_content_scatter) > 0:
            scatter_tabs.add_tabs(tab_content_scatter)
            section.add_content({"3d_scatter_tabs": scatter_tabs})
        block_content["section_3d_scatter"] = section

    if "transect" in visualizations:
        block_content["section_transect"] = _transect_section(
            report,
            reference_pc,
            compare_pcs,
            attributes=transect_attributes or attribute_list or ["z"],
            axis=transect_axis,
            width=transect_width,
            position=transect_position,
            n_positions=transect_n_positions,
            vis_backend=vis_backend,
        )

    # Section for attribute comparisons
    section = Section(section_title="Attribute Comparisons")
    attribute_metrics = _attribute_metrics(
        reference_pc,
        compare_pcs,
        attribute_list,
        class_distribution,
        return_number_metrics,
    )
    has_content = _add_metrics_to_section(
        report,
        section,
        attribute_metrics,
        summary_statistics=summary_statistics,
        summary_percentiles=summary_percentiles,
        visualizations=visualizations,
        vis_backend=vis_backend,
        class_mapping=class_mapping,
    )
    if has_content:
        block_content["section_attribute_comparisons"] = section

    if outlier_statistics:
        section = Section(section_title="Outlier Statistics")
        logger.info("Computing outlier statistics...")
        # compute outlier statistics
        if len(reference_pc.sor.keys()) == 0 or any(
            len(compare_pc.sor.keys()) == 0 for compare_pc in compare_pcs
        ):
            logger.warning(
                "Outlier statistics requested but SOR outlier flags not computed for all point clouds. Skipping outlier statistics."
            )
        else:
            if len(reference_pc.sor.keys()) > 1:
                logger.warning("Multiple SOR outlier flags found. Using the first one.")
            outliers_reference = reference_pc.sor[
                next(iter(reference_pc.sor.keys()))
            ].astype(bool)
            outliers_compare = [
                compare_pc.sor[next(iter(compare_pc.sor.keys()))].astype(bool)
                for compare_pc in compare_pcs
            ]
            num_outliers_reference = np.sum(outliers_reference)
            num_outliers_compare = [np.sum(outliers) for outliers in outliers_compare]

            # create a pandas dataframe which contains number of inliers and outliers and percentage of outliers in each point cloud
            outlier_df = pd.DataFrame(
                {
                    "Point Cloud": ["Reference"]
                    + [f"Comparison {i + 1}" for i in range(len(compare_pcs))],
                    "Number of Inliers": [np.sum(~outliers_reference)]
                    + [np.sum(~outliers) for outliers in outliers_compare],
                    "Number of Outliers": [num_outliers_reference]
                    + [*num_outliers_compare],
                    "Percentage of Outliers": [
                        num_outliers_reference / reference_pc.coords.shape[0]
                    ]
                    + [
                        num_outliers / compare_pc.coords.shape[0]
                        for num_outliers, compare_pc in zip(
                            num_outliers_compare, compare_pcs
                        )
                    ],
                }
            )
            # add a thousand separator to the number of inliers and outliers columns
            outlier_df["Number of Inliers"] = outlier_df["Number of Inliers"].map(
                lambda x: f"{int(x):,}"
            )
            outlier_df["Number of Outliers"] = outlier_df["Number of Outliers"].map(
                lambda x: f"{int(x):,}"
            )
            # format the percentage of outliers as a percentage with 2 decimal places
            outlier_df["Percentage of Outliers"] = outlier_df[
                "Percentage of Outliers"
            ].map(lambda x: f"{x:.2%}")
            table = DataFrameTable(
                outlier_df,
                caption="Statistical Outlier Removal (SOR) Outlier Statistics",
            )
            section.add_content({"outlier_table": table})
            block_content["section_outlier_statistics"] = section

    if class_distribution:
        section = Section(section_title="Class Distribution Metrics")
        logger.info("Computing class distribution metrics...")
        # determine all unique classes (also non-overlapping)
        unique_classes = np.unique(
            np.concatenate(
                [np.unique(reference_pc.classification)]
                + [np.unique(pc.classification) for pc in compare_pcs]
            )
        )

        # compute class distribution metrics
        metrics_reference, kinds = stats.compute_class_distribution_metrics(
            reference_pc.classification,
            target_classes=unique_classes,
            class_mapping=class_mapping,
            return_kinds=True,
        )
        metrics_compare = [
            stats.compute_class_distribution_metrics(
                compare_pc.classification,
                target_classes=unique_classes,
                class_mapping=class_mapping,
            )
            for compare_pc in compare_pcs
        ]

        table = _metrics_content(
            metrics_reference,
            metrics_compare,
            kinds,
            caption="Class Distribution Metrics",
            label_column="Metrics",
        )

        section.add_content({"class_distribution_table": table})
        block_content["section_class_distribution_metrics"] = section

    if height_metrics:
        section = Section(section_title="Height Distribution Metrics")
        logger.info("Computing height distribution metrics...")
        z_reference = reference_pc.coords[:, 2]
        z_compares = [compare_pc.coords[:, 2] for compare_pc in compare_pcs]
        # shared bin edges, so that the metrics are comparable between point clouds
        z_min = min(np.nanmin(z) for z in [z_reference] + z_compares)
        z_max = max(np.nanmax(z) for z in [z_reference] + z_compares)
        bin_edges = stats.compute_height_bin_edges(
            z_min, z_max, height_bin_width, start=height_bin_start
        )

        metrics_reference, kinds = stats.compute_height_bin_metrics(
            z_reference, bin_edges, return_kinds=True
        )
        metrics_compare = [
            stats.compute_height_bin_metrics(z, bin_edges) for z in z_compares
        ]
        table = _metrics_content(
            metrics_reference,
            metrics_compare,
            kinds,
            caption=(
                f"Height Distribution Metrics: {len(bin_edges) - 1} height bins of "
                f"width {height_bin_width:g}, bin 0 starting at z = {bin_edges[0]:g}"
            ),
            label_column="Metrics",
        )
        profile_figure = _vertical_profile_figure(
            report,
            [metrics_reference] + metrics_compare,
            bin_edges,
            vis_backend,
        )
        section.add_content({"vertical_profile": profile_figure})
        section.add_content({"height_distribution_table": table})
        block_content["section_height_distribution_metrics"] = section

    # section for distance metrics
    if distance_list is not None and len(distance_list) > 0:
        section = Section(section_title="Distance Metrics")

        tab_categories = {d.split("_")[0] for d in distance_list}
        if "3d_scatter_distances" in visualizations:
            scatter_tabs_ref = Tabs()
            scatter_tabs_comp = Tabs()
            tab_content_scatter_ref = {}
            tab_content_scatter_comp = {}
            if vis_backend == "matplotlib":
                for dist_category in tab_categories:
                    from pcfingerprint.vis_matplotlib import (
                        plot_3d_scatter_dist_comp,
                        plot_3d_scatter_dist_ref,
                    )

                    dist_ref = [
                        d
                        for d in distance_list
                        if dist_category in d and "to-compare" in d
                    ]
                    dist_comp = f"{dist_category}_to-reference"

                    fig_ref = plot_3d_scatter_dist_ref(reference_pc, dist_ref, vmax=0.1)
                    fig_comp = plot_3d_scatter_dist_comp(
                        compare_pcs, dist_comp, vmax=0.1
                    )
                    ref_fig_file = (
                        report.target_folder
                        / IMG_FOLDER
                        / Path(f"3d_scatter_{dist_comp.split('_')[0]}_ref.png")
                    )
                    comp_fig_file = (
                        report.target_folder
                        / IMG_FOLDER
                        / Path(f"3d_scatter_{dist_comp.split('_')[0]}_comp.png")
                    )
                    fig_ref.savefig(ref_fig_file, format="png")
                    fig_comp.savefig(comp_fig_file, format="png")
                    plt.close(fig_ref)
                    plt.close(fig_comp)

                    tab_content_scatter_ref[dist_category] = MatplotlibFigure(
                        image_path=ref_fig_file.relative_to(report.target_folder),
                        caption=f"3D scatter plot of {dist_category} distances from reference to comparison point clouds",
                    )
                    tab_content_scatter_comp[dist_category] = MatplotlibFigure(
                        image_path=comp_fig_file.relative_to(report.target_folder),
                        caption=f"3D scatter plot of {dist_category} distances from comparison to reference point clouds",
                    )
            elif vis_backend == "plotly":
                for dist_category in tab_categories:
                    from pcfingerprint.vis_plotly import (
                        plot_3d_scatter_dist_comp,
                        plot_3d_scatter_dist_ref,
                        write_html_with_linked_3d_camera,
                    )

                    dist_ref = [
                        d
                        for d in distance_list
                        if dist_category in d and "to-compare" in d
                    ]
                    dist_comp = f"{dist_category}_to-reference"

                    fig_ref = plot_3d_scatter_dist_ref(reference_pc, dist_ref, vmax=0.1)
                    fig_comp = plot_3d_scatter_dist_comp(
                        compare_pcs, dist_comp, vmax=0.1
                    )
                    ref_fig_file = (
                        report.target_folder
                        / IMG_FOLDER
                        / Path(f"3d_scatter_{dist_comp.split('_')[0]}_ref.html")
                    )
                    comp_fig_file = (
                        report.target_folder
                        / IMG_FOLDER
                        / Path(f"3d_scatter_{dist_comp.split('_')[0]}_comp.html")
                    )
                    write_html_with_linked_3d_camera(fig_ref, ref_fig_file)
                    write_html_with_linked_3d_camera(fig_comp, comp_fig_file)

                    tab_content_scatter_ref[dist_category] = IFrameFigure(
                        html_path=ref_fig_file.relative_to(report.target_folder),
                        caption=f"3D scatter plot of {dist_category} distances from reference to comparison point clouds",
                    )
                    tab_content_scatter_comp[dist_category] = IFrameFigure(
                        html_path=comp_fig_file.relative_to(report.target_folder),
                        caption=f"3D scatter plot of {dist_category} distances from comparison to reference point clouds",
                    )
            else:
                raise NotImplementedError(
                    f"Visualization backend {vis_backend} not supported for distance metrics."
                )

            if len(tab_content_scatter_ref) > 0:
                scatter_tabs_ref.add_tabs(tab_content_scatter_ref)
                section.add_content({"distance_scatter_tabs_ref": scatter_tabs_ref})
            if len(tab_content_scatter_comp) > 0:
                scatter_tabs_comp.add_tabs(tab_content_scatter_comp)
                section.add_content({"distance_scatter_tabs_comp": scatter_tabs_comp})

        distance_metrics = _distance_metrics(reference_pc, compare_pcs, distance_list)
        _add_metrics_to_section(
            report,
            section,
            distance_metrics,
            summary_statistics=summary_statistics,
            summary_percentiles=summary_percentiles,
            visualizations=visualizations,
            vis_backend=vis_backend,
            class_mapping=class_mapping,
        )

        block_content["section_distance_metrics"] = section

    # section for return number metrics
    if return_number_metrics:
        section = Section(section_title="Return Number Metrics")

        logger.info("Computing return number metrics...")
        # compute return number statistics
        metrics_reference, kinds = stats.compute_return_number_metrics(
            reference_pc.return_number,
            reference_pc.number_of_returns,
            return_kinds=True,
        )
        metrics_compare = [
            stats.compute_return_number_metrics(
                compare_pc.return_number, compare_pc.number_of_returns
            )
            for compare_pc in compare_pcs
        ]

        table = _metrics_content(
            metrics_reference,
            metrics_compare,
            kinds,
            caption="Return Number Metrics",
            label_column="Statistics",
        )

        section.add_content({"return_number_table": table})
        block_content["section_return_number_metrics"] = section

    # Add the sections to the report
    report.add_blocks(block_content)

    # Save the report - creates the html output file
    report.save()
    inline_report_header_logo(report.target_folder / filename)

    if preview:
        serve_report_folder(output_folder=output_folder, open_browser=True)
