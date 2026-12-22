"""Draws the journal version of figure 6: method counts in three projections.

The 137 methods are grouped by pairs of axes of the scheme <P, G, R, W, M>.
The figure shows three of the five projections discussed in the article:
P x R, G x R and R x M (in R x M the rows are the values of M, so that all
three maps share the R columns). The number in a cell is the number of
methods; the fill gets darker as the number grows (one scale for the three
maps). Hatching marks a logically impossible combination, a dashed frame
marks a cell that is possible but holds no method. Every number in the
figure is computed here by counting the rows of the input table directly.

Input:
    article/tables/preview/T6_concept_matrix.csv, which is not stored in the
    repository (scripts/build_tables.py generates it). When that file is
    missing, webapp/methods.csv is read instead; it has the same 137 rows
    and the columns P, G, R, W, M.

Output:
    article/bmj/fig-clusters.pdf. When the environment variable FIG_PNG is
    set to a path, a raster copy for preview is written there as well.

Run from the repository root (input and output paths are resolved from the
project root, not from the working directory):
    uv run python scripts/figures/fig06_bmj.py
    FIG_PNG=preview.png uv run python scripts/figures/fig06_bmj.py
"""

import collections
from collections.abc import Collection, Mapping, Sequence
import csv
import os
from pathlib import Path
from typing import NamedTuple

import matplotlib
from matplotlib.axes import Axes
from matplotlib.colors import Colormap
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
CSV_CANDIDATES = (
    ROOT / "article" / "tables" / "preview" / "T6_concept_matrix.csv",
    ROOT / "webapp" / "methods.csv",
)
OUT_PATH = ROOT / "article" / "bmj" / "fig-clusters.pdf"

# The order of the values and the logically impossible combinations are the
# same as in fig06.py (the full version of the figure).
P_VALS = ("none", "disjoint", "overlapping", "learned-index")
G_VALS = ("given-taxonomy", "learned", "none")
R_VALS = ("0", "1", "2", "3", "4")
M_VALS = ("text", "image", "cross-modal-in-domain", "cross-domain")
N_EXPECTED = 137
# P!=none with R=0: a method that covers the label space already depends on
# the structure, so R>=1.
IMPOSSIBLE_PR = frozenset((value, "0") for value in P_VALS if value != "none")
# G=none with R in {3, 4}: a loss term or the generation of a path needs a
# structure.
IMPOSSIBLE_GR = frozenset({("none", "3"), ("none", "4")})

FONT_FAMILY = "DejaVu Sans"
FONT_SIZE = 6.5  # Size of all labels, in points.
# Sequential scale of one hue (light to dark): steps 100, 400 and 700 of the
# blue scale.
COLORMAP_COLORS = ("#cce3fd", "#338ced", "#0e3d7e")
INK = "#111111"
GREY_FILL = "#e3e3e3"
GREY_EDGE = "#8c8c8c"
LINE_COLOR = "#555555"
IMPOSSIBLE_HATCH = "/////"
EMPTY_CELL_DASHES = (0, (1.8, 1.3))

# All lengths and coordinates below are in points; the y axis points down.
# The figure takes half of the text width of the journal (165 mm).
WIDTH_PT = 235.0
CELL_WIDTH = 11.8
CELL_HEIGHT = 10.5
HEADER_HEIGHT = 9.5  # Height of the row of column labels.
LABEL_PAD = 3.0  # Gap between a row label and the grid.
PANEL_GAP_X = 8.0
PANEL_GAP_Y = 7.0


class MethodCounts(NamedTuple):
    """Number of methods in the cells of the three projections.

    Attributes:
        p_by_r: Counts keyed by (P value, R value).
        g_by_r: Counts keyed by (G value, R value).
        r_by_m: Counts keyed by (R value, M value).
        uncoded: Keys of the methods whose value of M is not coded.
    """

    p_by_r: dict[tuple[str, str], int]
    g_by_r: dict[tuple[str, str], int]
    r_by_m: dict[tuple[str, str], int]
    uncoded: list[str]

    @property
    def max_count(self) -> int:
        """Largest count over the three projections."""
        return max(
            *self.p_by_r.values(), *self.g_by_r.values(), *self.r_by_m.values()
        )


class Style(NamedTuple):
    """Fonts, colours and the text ruler shared by the drawing functions.

    Attributes:
        font: Regular font of the labels.
        bold_font: Bold font of the corner marks.
        cmap: Colour map of the filled cells.
        ruler: Figure at 72 dpi that is used only to measure text.
    """

    font: FontProperties
    bold_font: FontProperties
    cmap: Colormap
    ruler: Figure


class Panel(NamedTuple):
    """Content of one map.

    Attributes:
        counts: Number of methods keyed by (row value, column value).
        row_values: Values of the row axis, top to bottom.
        col_values: Values of the column axis, left to right.
        impossible: Logically impossible (row value, column value) pairs.
        corner: Mark of the form "row axis ∖ column axis" above the row
            labels.
    """

    counts: Mapping[tuple[str, str], int]
    row_values: Sequence[str]
    col_values: Sequence[str]
    impossible: Collection[tuple[str, str]]
    corner: str


class Panels(NamedTuple):
    """The three maps of the figure.

    Attributes:
        p_by_r: Upper left map, P in rows and R in columns.
        g_by_r: Upper right map, G in rows and R in columns.
        m_by_r: Lower map, M in rows and R in columns.
    """

    p_by_r: Panel
    g_by_r: Panel
    m_by_r: Panel


class Layout(NamedTuple):
    """Sizes and positions that follow from the measured label widths.

    Attributes:
        height: Height of the figure.
        g_panel_x: Left edge of the upper right map.
        lower_y: Top edge of the lower map.
    """

    height: float
    g_panel_x: float
    lower_y: float


def configure_matplotlib() -> None:
    """Selects the non-interactive backend and sets the style of the figure."""
    matplotlib.use("Agg")
    plt.rcParams.update(
        {
            "font.family": FONT_FAMILY,
            "font.size": FONT_SIZE,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "hatch.linewidth": 0.4,
        }
    )


def create_style() -> Style:
    """Creates the fonts, the colour map and the figure that measures text.

    Returns:
        The drawing resources of the figure.
    """
    font = FontProperties(family=FONT_FAMILY, size=FONT_SIZE)
    bold_font = FontProperties(
        family=FONT_FAMILY, size=FONT_SIZE, weight="bold"
    )
    cmap = LinearSegmentedColormap.from_list("seq_blue", COLORMAP_COLORS)
    # At 72 dpi one pixel is one point, so measured widths are in points.
    ruler = plt.figure(figsize=(1, 1), dpi=72)
    return Style(font, bold_font, cmap, ruler)


def load_rows() -> list[dict[str, str]]:
    """Loads the concept matrix from the first input file that exists.

    The name of the file that is used is printed.

    Returns:
        The rows of the table, keyed by column name.

    Raises:
        ValueError: If the table does not have the expected number of rows.
        SystemExit: If none of the input files exists.
    """
    for path in CSV_CANDIDATES:
        if path.exists():
            with path.open(encoding="utf-8", newline="") as csv_file:
                rows = list(csv.DictReader(csv_file))
            if len(rows) != N_EXPECTED:
                raise ValueError(
                    f"{path}: expected {N_EXPECTED} rows, got {len(rows)}"
                )
            print("дані:", path.relative_to(ROOT))
            return rows
    raise SystemExit("немає ні T6_concept_matrix.csv, ні webapp/methods.csv")


def crosstab(
    rows: Sequence[Mapping[str, str]],
    row_column: str,
    row_values: Sequence[str],
    col_column: str,
    col_values: Sequence[str],
) -> dict[tuple[str, str], int]:
    """Counts the methods for every pair of values of two axes.

    Args:
        rows: Rows of the concept matrix.
        row_column: Name of the column of the first axis.
        row_values: Values of the first axis in display order.
        col_column: Name of the column of the second axis.
        col_values: Values of the second axis in display order.

    Returns:
        The number of methods for every (first value, second value) pair.
    """
    counter = collections.Counter(
        (row[row_column], row[col_column]) for row in rows
    )
    return {
        (row_value, col_value): counter.get((row_value, col_value), 0)
        for row_value in row_values
        for col_value in col_values
    }


def count_methods(rows: Sequence[Mapping[str, str]]) -> MethodCounts:
    """Computes the three projections.

    Args:
        rows: Rows of the concept matrix.

    Returns:
        The counts the figure displays.
    """
    return MethodCounts(
        crosstab(rows, "P", P_VALS, "R", R_VALS),
        crosstab(rows, "G", G_VALS, "R", R_VALS),
        crosstab(rows, "R", R_VALS, "M", M_VALS),
        [row["key"] for row in rows if row["M"] not in M_VALS],
    )


def validate_counts(counts: MethodCounts) -> None:
    """Checks that every method is counted in every projection.

    Args:
        counts: Counts computed from the concept matrix.

    Raises:
        ValueError: If a projection does not hold all methods; R x M holds
            only the methods whose value of M is coded.
    """
    if (
        sum(counts.p_by_r.values()) != N_EXPECTED
        or sum(counts.g_by_r.values()) != N_EXPECTED
    ):
        raise ValueError(f"P x R and G x R must each hold {N_EXPECTED} methods")
    if sum(counts.r_by_m.values()) != N_EXPECTED - len(counts.uncoded):
        raise ValueError("R x M must hold every method with a coded M")


def report(counts: MethodCounts) -> None:
    """Prints the non-empty cells of the projections and the largest count.

    Args:
        counts: Counts computed from the concept matrix.
    """
    for name, table in (
        ("P×R", counts.p_by_r),
        ("G×R", counts.g_by_r),
        ("R×M", counts.r_by_m),
    ):
        print(name, {key: count for key, count in table.items() if count})
    print(
        "M не закодовано:",
        counts.uncoded,
        "| найбільша клітинка:",
        counts.max_count,
    )


def make_panels(counts: MethodCounts) -> Panels:
    """Describes the three maps of the figure.

    Args:
        counts: Counts computed from the concept matrix.

    Returns:
        The content of the maps. The lower map shows R x M transposed, with
        the values of M in rows.
    """
    m_by_r = {
        (m_value, r_value): count
        for (r_value, m_value), count in counts.r_by_m.items()
    }
    return Panels(
        Panel(counts.p_by_r, P_VALS, R_VALS, IMPOSSIBLE_PR, "P ∖ R"),
        Panel(counts.g_by_r, G_VALS, R_VALS, IMPOSSIBLE_GR, "G ∖ R"),
        Panel(m_by_r, M_VALS, R_VALS, frozenset(), "M ∖ R"),
    )


def text_width(style: Style, text: str, bold: bool = False) -> float:
    """Returns the width of a label as matplotlib will draw it.

    Args:
        style: Drawing resources of the figure.
        text: Label text.
        bold: Whether the label is set in the bold font.

    Returns:
        The width in points.
    """
    probe = style.ruler.text(
        0, 0, text, fontproperties=style.bold_font if bold else style.font
    )
    width = probe.get_window_extent().width
    probe.remove()
    return width + 0.6


def label_column_width(style: Style, panel: Panel) -> float:
    """Returns the width of the widest row label or corner mark of a map.

    Args:
        style: Drawing resources of the figure.
        panel: Content of the map.

    Returns:
        The width in points.
    """
    widths = [text_width(style, value) for value in panel.row_values]
    widths.append(text_width(style, panel.corner, bold=True))
    return max(widths)


def compute_layout(style: Style, panels: Panels) -> Layout:
    """Computes the height of the figure and the positions of the maps.

    The width of the figure is fixed; the height follows from the content.

    Args:
        style: Drawing resources of the figure.
        panels: Content of the three maps.

    Returns:
        The layout of the figure.

    Raises:
        ValueError: If the upper row of maps is wider than the figure.
    """
    grid_width = len(R_VALS) * CELL_WIDTH
    p_labels = label_column_width(style, panels.p_by_r) + LABEL_PAD
    g_labels = label_column_width(style, panels.g_by_r) + LABEL_PAD
    upper_width = p_labels + grid_width + PANEL_GAP_X + g_labels + grid_width
    if upper_width > WIDTH_PT + 0.5:
        raise ValueError(
            "the upper row is wider than the figure: "
            f"{upper_width:.1f} > {WIDTH_PT}"
        )
    upper_height = HEADER_HEIGHT + len(P_VALS) * CELL_HEIGHT
    lower_height = HEADER_HEIGHT + len(M_VALS) * CELL_HEIGHT
    return Layout(
        height=upper_height + PANEL_GAP_Y + lower_height + 1.0,
        g_panel_x=WIDTH_PT - (g_labels + grid_width) - 0.5,
        lower_y=upper_height + PANEL_GAP_Y,
    )


def create_canvas(height: float) -> tuple[Figure, Axes]:
    """Creates the figure and axes that use points as data units.

    Args:
        height: Height of the figure in points.

    Returns:
        The figure and its only axes.
    """
    fig = plt.figure(figsize=(WIDTH_PT / 72, height / 72))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, WIDTH_PT)
    ax.set_ylim(height, 0)  # The y axis points down.
    ax.axis("off")
    return fig, ax


def put_text(
    ax: Axes,
    x: float,
    y: float,
    text: str,
    font: FontProperties,
    *,
    ha: str = "center",
    color: str = INK,
) -> None:
    """Places a vertically centred label.

    Args:
        ax: Axes to draw on.
        x: X coordinate of the anchor point.
        y: Y coordinate of the centre line of the label.
        text: Label text.
        font: Font of the label.
        ha: Horizontal alignment relative to the anchor point.
        color: Text colour.
    """
    ax.text(x, y, text, ha=ha, va="center", fontproperties=font, color=color)


def draw_cell(
    ax: Axes,
    style: Style,
    x: float,
    y: float,
    count: int,
    max_count: int,
    impossible: bool,
) -> None:
    """Draws one cell of a map.

    An impossible cell is hatched, an empty cell has a dashed frame and a
    zero, any other cell is filled by its count and shows the count.

    Args:
        ax: Axes to draw on.
        style: Drawing resources of the figure.
        x: Left edge of the cell.
        y: Top edge of the cell.
        count: Number of methods in the cell.
        max_count: Count that maps to the darkest fill.
        impossible: Whether the combination is logically impossible.
    """
    centre_x = x + CELL_WIDTH / 2
    centre_y = y + CELL_HEIGHT / 2
    if impossible:
        ax.add_patch(
            Rectangle(
                (x, y),
                CELL_WIDTH,
                CELL_HEIGHT,
                fc=GREY_FILL,
                ec=GREY_EDGE,
                lw=0,
                hatch=IMPOSSIBLE_HATCH,
            )
        )
    elif count == 0:
        ax.add_patch(
            Rectangle(
                (x + 1.1, y + 1.1),
                CELL_WIDTH - 2.2,
                CELL_HEIGHT - 2.2,
                fc="white",
                ec=INK,
                lw=0.55,
                ls=EMPTY_CELL_DASHES,
            )
        )
        put_text(ax, centre_x, centre_y, "0", style.font)
    else:
        rgba = style.cmap(count / max_count)
        # Rec. 709 luminance weights; dark fills get white digits.
        luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
        ax.add_patch(
            Rectangle(
                (x, y), CELL_WIDTH, CELL_HEIGHT, fc=rgba, ec="white", lw=0.6
            )
        )
        put_text(
            ax,
            centre_x,
            centre_y,
            str(count),
            style.font,
            color="white" if luminance < 0.45 else INK,
        )


def draw_panel(
    ax: Axes, style: Style, panel: Panel, x0: float, y0: float, max_count: int
) -> float:
    """Draws one map with its row labels, column labels and frame.

    Args:
        ax: Axes to draw on.
        style: Drawing resources of the figure.
        panel: Content of the map.
        x0: Left edge of the row labels.
        y0: Top edge of the row of column labels.
        max_count: Count that maps to the darkest fill.

    Returns:
        The x coordinate of the right edge of the grid.

    Raises:
        ValueError: If a logically impossible cell holds a method.
    """
    grid_x = x0 + label_column_width(style, panel) + LABEL_PAD
    grid_y = y0 + HEADER_HEIGHT
    header_y = y0 + HEADER_HEIGHT / 2
    put_text(
        ax,
        grid_x - LABEL_PAD,
        header_y,
        panel.corner,
        style.bold_font,
        ha="right",
    )
    for j, col_value in enumerate(panel.col_values):
        put_text(
            ax, grid_x + (j + 0.5) * CELL_WIDTH, header_y, col_value, style.font
        )
    for i, row_value in enumerate(panel.row_values):
        put_text(
            ax,
            grid_x - LABEL_PAD,
            grid_y + (i + 0.5) * CELL_HEIGHT,
            row_value,
            style.font,
            ha="right",
        )
        for j, col_value in enumerate(panel.col_values):
            key = (row_value, col_value)
            count = panel.counts[key]
            impossible = key in panel.impossible
            if impossible and count != 0:
                raise ValueError(
                    f"logically impossible cell {key} is not empty: {count}"
                )
            draw_cell(
                ax,
                style,
                grid_x + j * CELL_WIDTH,
                grid_y + i * CELL_HEIGHT,
                count,
                max_count,
                impossible,
            )
    width = len(panel.col_values) * CELL_WIDTH
    height = len(panel.row_values) * CELL_HEIGHT
    ax.add_patch(
        Rectangle(
            (grid_x, grid_y), width, height, fc="none", ec=LINE_COLOR, lw=0.6
        )
    )
    return grid_x + width


def draw_legend(
    ax: Axes, style: Style, x: float, y: float, max_count: int
) -> None:
    """Draws the legend to the right of the lower map.

    Args:
        ax: Axes to draw on.
        style: Drawing resources of the figure.
        x: Left edge of the legend swatches.
        y: Centre line of the first legend entry.
        max_count: Largest count, the upper end of the colour scale.

    Raises:
        ValueError: If the legend does not fit into the width of the figure.
    """
    swatch_width = 10.0
    swatch_height = 8.0
    text_x = x + swatch_width + 3
    impossible_label = "логічно неможлива"
    empty_label = "змістовно порожня"
    ax.add_patch(
        Rectangle(
            (x, y - swatch_height / 2),
            swatch_width,
            swatch_height,
            fc=GREY_FILL,
            ec=GREY_EDGE,
            lw=0,
            hatch=IMPOSSIBLE_HATCH,
        )
    )
    put_text(ax, text_x, y, impossible_label, style.font, ha="left")
    y += 1.25 * CELL_HEIGHT
    ax.add_patch(
        Rectangle(
            (x + 0.8, y - swatch_height / 2 + 0.6),
            swatch_width - 1.6,
            swatch_height - 1.2,
            fc="white",
            ec=INK,
            lw=0.55,
            ls=EMPTY_CELL_DASHES,
        )
    )
    put_text(ax, x + swatch_width / 2, y, "0", style.font)
    put_text(ax, text_x, y, empty_label, style.font, ha="left")
    y += 1.25 * CELL_HEIGHT
    n_steps = 5
    for k in range(n_steps):
        ax.add_patch(
            Rectangle(
                (x + k * swatch_width / n_steps, y - swatch_height / 2),
                swatch_width / n_steps + 0.05,
                swatch_height,
                fc=style.cmap(k / (n_steps - 1)),
                ec="none",
            )
        )
    put_text(ax, text_x, y, f"кількість: 1–{max_count}", style.font, ha="left")
    right_edge = text_x + max(
        text_width(style, empty_label), text_width(style, impossible_label)
    )
    if right_edge > WIDTH_PT:
        raise ValueError(
            f"the legend does not fit: {right_edge:.1f} > {WIDTH_PT}"
        )


def save_figure(fig: Figure, height: float) -> None:
    """Writes the PDF and, when FIG_PNG is set, a raster copy.

    Args:
        fig: The finished figure.
        height: Height of the figure in points, reported on the console.
    """
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH)
    png_path = os.environ.get("FIG_PNG")
    if png_path:
        fig.savefig(png_path, dpi=300)
    print(
        f"записано: {OUT_PATH.relative_to(ROOT)}  "
        f"({WIDTH_PT:.0f} × {height:.1f} pt)"
    )


def main() -> None:
    """Builds the journal version of figure 6 and writes its files."""
    configure_matplotlib()
    style = create_style()
    counts = count_methods(load_rows())
    validate_counts(counts)
    report(counts)
    max_count = counts.max_count

    panels = make_panels(counts)
    layout = compute_layout(style, panels)
    fig, ax = create_canvas(layout.height)
    draw_panel(ax, style, panels.p_by_r, 0.0, 0.0, max_count)
    draw_panel(ax, style, panels.g_by_r, layout.g_panel_x, 0.0, max_count)
    lower_right = draw_panel(
        ax, style, panels.m_by_r, 0.0, layout.lower_y, max_count
    )
    draw_legend(
        ax,
        style,
        lower_right + 6.0,
        layout.lower_y + HEADER_HEIGHT + 0.5 * CELL_HEIGHT,
        max_count,
    )
    save_figure(fig, layout.height)


if __name__ == "__main__":
    main()
