"""Draws figure 6: the <P, G, R, W, M> scheme and three projection heat maps.

The upper tier shows the classification scheme <P, G, R, W, M> as a row of
blocks; the values of every axis are listed under its block together with
the number of methods that take each value. The lower tier shows heat maps
of three pairwise projections of the scheme: P x R, G x R and R x M. Every
number in the figure is computed here by counting the rows of the input
table directly.

Input:
    article/tables/preview/T6_concept_matrix.csv (137 rows). The file is not
    stored in the repository; scripts/build_tables.py generates it.

Outputs, written to article/figures/out/ (created when missing):
    fig06.pdf, fig06.png, fig06.caption.txt, fig06.width.txt

The layout follows the figure specification of the unpublished full
article; the section numbers in the comments refer to that article.

Run from the repository root (input and output paths are resolved from the
project root, not from the working directory):
    uv run python scripts/figures/fig06.py
"""

import collections
from collections.abc import Collection, Mapping, Sequence
import csv
import dataclasses
from pathlib import Path
from typing import Any, NamedTuple

import matplotlib
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Colormap
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch
from matplotlib.patches import FancyBboxPatch
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt

# The script lives in scripts/figures/, two levels below the project root.
ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "article" / "tables" / "preview" / "T6_concept_matrix.csv"
OUT_DIR = ROOT / "article" / "figures" / "out"
FIG_NAME = "fig06"

# The order of the values follows the figure specification (article
# section 6.2).
P_VALS = ("none", "disjoint", "overlapping", "learned-index")
G_VALS = ("given-taxonomy", "learned", "none")
R_VALS = ("0", "1", "2", "3", "4")
W_VALS = (
    "none",
    "label-features",
    "reweighting",
    "transfer",
    "augmentation",
    "propensity",
)
M_VALS = ("text", "image", "cross-modal-in-domain", "cross-domain")
AXIS_VALUES = {"P": P_VALS, "G": G_VALS, "R": R_VALS, "W": W_VALS, "M": M_VALS}
N_EXPECTED = 137

# Logically impossible combinations (grey cells without a number), by the
# criteria of article sections 6.3 and 6.4:
#   * Section 6.3: all 37 methods with R=0 have P=none, because a flat
#     baseline has no partition by definition; hence no P!=none with R=0.
#   * Section 6.3: G=none together with R=3 would be a loss term over a
#     structure that does not exist.
#   * Section 6.4: G=none with R=4 is empty logically, not only empirically.
IMPOSSIBLE_PR = frozenset((value, "0") for value in P_VALS if value != "none")
IMPOSSIBLE_GR = frozenset({("none", "3"), ("none", "4")})
# No cell of R x M is logically impossible.
IMPOSSIBLE_RM: frozenset[tuple[str, str]] = frozenset()

FONT_SIZE = 7  # Base size of the labels, in points.
COLORMAP_COLORS = ("#ffffff", "#c6dbef", "#6baed6", "#2171b5", "#08306b")
GREY = "#d4d4d4"
GREY_EDGE = "#8c8c8c"
BAR_FILL = "#dbe9f6"  # Light bar that shows a share in the value lists.
EMPTY_CELL_DASHES = (0, (2.2, 1.4))

# All lengths and coordinates below are in inches; the axes use inches as
# data units with the origin in the bottom left corner of the figure.
WIDTH_IN = 7.0
HEIGHT_IN = 4.2
LEFT_MARGIN = 0.02

# Upper tier: left edge and width of the column of every axis.
AXIS_COLUMNS = {
    "P": (0.05, 0.95),
    "G": (1.12, 1.05),
    "R": (2.29, 0.55),
    "W": (2.96, 1.05),
    "M": (4.13, 1.40),
}
AXIS_TITLES = {
    "P": "покриття\nпростору міток",
    "G": "генеза\nструктури",
    "R": "роль\nструктури",
    "W": "механізм\nхвоста",
    "M": "модальність",
}
BOX_TOP_Y = HEIGHT_IN - 0.56
BOX_HEIGHT = 0.42
BOX_BOTTOM_Y = BOX_TOP_Y - BOX_HEIGHT

# Lower tier.
PANEL_TITLE_Y = HEIGHT_IN - 1.84 - 0.06  # Centre line of the panel titles.
CALLOUT_ROW_Y = PANEL_TITLE_Y - 0.15  # Row of the callouts above the maps.
GRID_TOP_Y = CALLOUT_ROW_Y - 0.47  # Common top edge of the three grids.
CELL_WIDTH = 0.25
WIDE_CELL_WIDTH = 0.48
CELL_HEIGHT = 0.24
COLORBAR_WIDTH = 0.06
PANEL_GAP = 0.14  # Gap between a colour bar and the next heat map.
M_COLUMN_LABELS = (
    "text",
    "image",
    "cross-\nmodal-\nin-domain",
    "cross-\ndomain",
)

CAPTION = (
    "Класифікаційна схема ⟨P,G,R,W,M⟩ (угорі, з розподілом 137 методів за "
    "кожною віссю) і три проєкції як теплові карти кількості методів: "
    "(а) P × R, (б) G × R, (в) R × M. Пунктир — логічно можлива, але порожня "
    "клітинка; сірий — логічно неможлива. За Табл. 6."
)
MAX_CAPTION_WORDS = 45


class Projection(NamedTuple):
    """Number of methods in every cell of a pairwise projection.

    Attributes:
        name: Name of the projection in the console report.
        counts: Number of methods for every (row value, column value) pair.
        row_values: Values of the row axis in display order.
        col_values: Values of the column axis in display order.
    """

    name: str
    counts: dict[tuple[str, str], int]
    row_values: tuple[str, ...]
    col_values: tuple[str, ...]


class MethodCounts(NamedTuple):
    """Everything the figure counts in the input table.

    Attributes:
        marginals: Number of methods per value for every axis of the scheme.
        p_by_r: Projection P x R.
        g_by_r: Projection G x R.
        r_by_m: Projection R x M.
    """

    marginals: dict[str, dict[str, int]]
    p_by_r: Projection
    g_by_r: Projection
    r_by_m: Projection


class Canvas(NamedTuple):
    """Drawing surface shared by all parts of the figure.

    Attributes:
        fig: The figure.
        ax: Axes that cover the whole figure, with inches as data units.
        cmap: Colour map of the heat maps.
    """

    fig: Figure
    ax: Axes
    cmap: Colormap


class BoxSpan(NamedTuple):
    """Horizontal extent of the block of one axis in the upper tier.

    Attributes:
        centre: X coordinate of the centre of the block.
        left: X coordinate of the left edge.
        right: X coordinate of the right edge.
    """

    centre: float
    left: float
    right: float


@dataclasses.dataclass(frozen=True)
class HeatmapGrid:
    """Position and size of the cell grid of one heat map.

    Attributes:
        x_left: X coordinate of the left edge of the grid.
        y_top: Y coordinate of the top edge of the grid.
        cell_width: Width of a cell.
        cell_height: Height of a cell.
        n_rows: Number of rows.
        n_cols: Number of columns.
    """

    x_left: float
    y_top: float
    cell_width: float
    cell_height: float
    n_rows: int
    n_cols: int

    @property
    def width(self) -> float:
        """Width of the grid."""
        return self.n_cols * self.cell_width

    @property
    def height(self) -> float:
        """Height of the grid."""
        return self.n_rows * self.cell_height

    @property
    def x_right(self) -> float:
        """X coordinate of the right edge of the grid."""
        return self.x_left + self.n_cols * self.cell_width

    @property
    def y_bottom(self) -> float:
        """Y coordinate of the bottom edge of the grid."""
        return self.y_top - self.n_rows * self.cell_height

    @property
    def colorbar_x(self) -> float:
        """X coordinate of the left edge of the colour bar of the map."""
        return self.x_right + 0.05

    def col_centre(self, col: int) -> float:
        """Returns the x coordinate of the centre of a column.

        Args:
            col: Zero-based index of the column.

        Returns:
            The x coordinate of the centre of the column.
        """
        return self.x_left + (col + 0.5) * self.cell_width


class PanelGrids(NamedTuple):
    """Grids of the three heat maps, left to right.

    Attributes:
        p_by_r: Grid of panel (a), P x R.
        g_by_r: Grid of panel (b), G x R.
        r_by_m: Grid of panel (c), R x M.
    """

    p_by_r: HeatmapGrid
    g_by_r: HeatmapGrid
    r_by_m: HeatmapGrid


def configure_matplotlib() -> None:
    """Selects the non-interactive backend and sets the style of the figure."""
    matplotlib.use("Agg")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "hatch.linewidth": 0.4,
        }
    )


def load_rows() -> list[dict[str, str]]:
    """Loads the concept matrix, one dictionary per method.

    Returns:
        The rows of the table, keyed by column name.

    Raises:
        ValueError: If the table does not have the expected number of rows.
    """
    with CSV_PATH.open(encoding="utf-8", newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    if len(rows) != N_EXPECTED:
        raise ValueError(f"expected {N_EXPECTED} rows, got {len(rows)}")
    return rows


def marginal(
    rows: Sequence[Mapping[str, str]], column: str, values: Sequence[str]
) -> dict[str, int]:
    """Counts the methods that take each value of one axis.

    Args:
        rows: Rows of the concept matrix.
        column: Name of the column of the axis.
        values: Values of the axis in display order.

    Returns:
        The number of methods for every listed value, in the given order.
    """
    counter = collections.Counter(row[column] for row in rows)
    return {value: counter.get(value, 0) for value in values}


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
    """Computes the axis totals and the three projections.

    Args:
        rows: Rows of the concept matrix.

    Returns:
        The counts the figure displays.
    """
    marginals = {
        key: marginal(rows, key, values) for key, values in AXIS_VALUES.items()
    }
    return MethodCounts(
        marginals,
        Projection(
            "P x R", crosstab(rows, "P", P_VALS, "R", R_VALS), P_VALS, R_VALS
        ),
        Projection(
            "G x R", crosstab(rows, "G", G_VALS, "R", R_VALS), G_VALS, R_VALS
        ),
        Projection(
            "R x M", crosstab(rows, "R", R_VALS, "M", M_VALS), R_VALS, M_VALS
        ),
    )


def report(rows: Sequence[Mapping[str, str]], counts: MethodCounts) -> None:
    """Prints the row count, the axis totals and the three projections.

    Args:
        rows: Rows of the concept matrix.
        counts: Counts computed from the rows.
    """
    print(f"rows: {len(rows)}")
    for key, axis_counts in counts.marginals.items():
        listed = ", ".join(
            f"{value} {count}" for value, count in axis_counts.items()
        )
        print(f"{key}: {listed}  (sum {sum(axis_counts.values())})")
    uncoded = [row["key"] for row in rows if row["M"] not in M_VALS]
    print(f"M not coded (excluded from R×M): {uncoded}")
    for projection in (counts.p_by_r, counts.g_by_r, counts.r_by_m):
        print(f"\n{projection.name}")
        for row_value in projection.row_values:
            row_counts = [
                projection.counts[(row_value, col_value)]
                for col_value in projection.col_values
            ]
            print(f"  {row_value:22s}", row_counts)
    print()


def validate_counts(counts: MethodCounts) -> None:
    """Checks the counts against the statements the figure makes.

    Args:
        counts: Counts computed from the concept matrix.

    Raises:
        ValueError: If an axis total differs from the number of methods or
            a cell that the figure presents as empty holds a method.
    """
    # Axis M is not checked: a method whose modality is not coded is
    # missing from its counts.
    for key in ("P", "G", "R", "W"):
        if sum(counts.marginals[key].values()) != N_EXPECTED:
            raise ValueError(f"axis {key} does not sum to {N_EXPECTED}")
    p_by_r = counts.p_by_r.counts
    g_by_r = counts.g_by_r.counts
    r_by_m = counts.r_by_m.counts
    if not all(
        p_by_r[(value, "0")] == 0 for value in P_VALS if value != "none"
    ):
        raise ValueError("P≠none & R=0 must be empty")
    if g_by_r[("none", "3")] != 0 or g_by_r[("none", "4")] != 0:
        raise ValueError("G=none with R=3 or R=4 must be empty")
    if not all(r_by_m[(value, "cross-domain")] == 0 for value in R_VALS):
        raise ValueError("the cross-domain column of R x M must be empty")


def create_canvas() -> Canvas:
    """Creates the figure, its full-size axes and the colour map.

    Returns:
        The drawing surface of the figure.
    """
    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, WIDTH_IN)
    ax.set_ylim(0, HEIGHT_IN)
    ax.set_aspect("equal")
    ax.axis("off")
    cmap = LinearSegmentedColormap.from_list("wb", COLORMAP_COLORS)
    return Canvas(fig, ax, cmap)


def put_text(
    ax: Axes,
    x: float,
    y: float,
    text: str,
    *,
    ha: str = "left",
    va: str = "center",
    fontsize: float = FONT_SIZE,
    fontweight: str | None = None,
    fontstyle: str | None = None,
    color: str | None = None,
    linespacing: float | None = None,
    zorder: float | None = None,
) -> None:
    """Places a label with the default text style of the figure.

    Only the options that are given are passed on, so every option left at
    None keeps its matplotlib default.

    Args:
        ax: Axes to draw on.
        x: X coordinate of the anchor point.
        y: Y coordinate of the anchor point.
        text: Label text.
        ha: Horizontal alignment relative to the anchor point.
        va: Vertical alignment relative to the anchor point.
        fontsize: Font size in points.
        fontweight: Font weight.
        fontstyle: Font style.
        color: Text colour.
        linespacing: Line spacing as a multiple of the font size.
        zorder: Drawing order of the label.
    """
    optional = {
        "fontweight": fontweight,
        "fontstyle": fontstyle,
        "color": color,
        "linespacing": linespacing,
        "zorder": zorder,
    }
    style: dict[str, Any] = {"fontsize": fontsize, "ha": ha, "va": va}
    style.update(
        {name: value for name, value in optional.items() if value is not None}
    )
    ax.text(x, y, text, **style)


def add_arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    head_scale: float,
    line_width: float,
    zorder: float,
    color: str = "black",
) -> None:
    """Adds a straight arrow with a filled head.

    Args:
        ax: Axes to draw on.
        start: Tail of the arrow.
        end: Tip of the arrow.
        head_scale: Size of the arrow head (matplotlib mutation scale).
        line_width: Line width in points.
        zorder: Drawing order of the arrow.
        color: Colour of the arrow.
    """
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=head_scale,
            lw=line_width,
            color=color,
            shrinkA=0,
            shrinkB=0,
            zorder=zorder,
        )
    )


def draw_axis_blocks(ax: Axes) -> dict[str, BoxSpan]:
    """Draws the block of every axis of the scheme.

    Args:
        ax: Axes to draw on.

    Returns:
        The horizontal extent of every block, keyed by axis.
    """
    spans = {}
    for key, (x_left, width) in AXIS_COLUMNS.items():
        box_width = min(width, 0.95)
        box_left = x_left + (width - box_width) / 2
        centre = box_left + box_width / 2
        spans[key] = BoxSpan(centre, box_left, box_left + box_width)
        ax.add_patch(
            FancyBboxPatch(
                (box_left, BOX_BOTTOM_Y),
                box_width,
                BOX_HEIGHT,
                boxstyle="round,pad=0,rounding_size=0.04",
                fc="#f2f2f2",
                ec="black",
                lw=0.8,
                zorder=2,
            )
        )
        put_text(
            ax,
            centre,
            BOX_TOP_Y - 0.10,
            key,
            fontsize=9,
            fontweight="bold",
            ha="center",
        )
        put_text(
            ax,
            centre,
            BOX_TOP_Y - 0.28,
            AXIS_TITLES[key],
            ha="center",
            linespacing=1.05,
        )
    return spans


def draw_order_arrows(ax: Axes, spans: Mapping[str, BoxSpan]) -> None:
    """Draws the arrows between neighbouring blocks.

    The coding order P, G, R is drawn in black; the arrows to W and M are
    grey because these are orthogonal dimensions.

    Args:
        ax: Axes to draw on.
        spans: Horizontal extent of every block, keyed by axis.
    """
    y = BOX_TOP_Y - BOX_HEIGHT / 2
    for tail, head, color in (
        ("P", "G", "black"),
        ("G", "R", "black"),
        ("R", "W", "#8c8c8c"),
        ("W", "M", "#8c8c8c"),
    ):
        add_arrow(
            ax,
            (spans[tail].right + 0.01, y),
            (spans[head].left - 0.01, y),
            head_scale=5,
            line_width=0.7,
            color=color,
            zorder=2,
        )


def draw_projection_route(
    ax: Axes,
    x_from: float,
    x_to: float,
    rise: float,
    label: str,
    label_x: float,
) -> None:
    """Draws a right-angled projection arrow above the blocks.

    Args:
        ax: Axes to draw on.
        x_from: X coordinate where the route leaves the top of a block.
        x_to: X coordinate where the route comes down onto a block.
        rise: Height of the horizontal part above the top of the blocks.
        label: Label above the horizontal part.
        label_x: X coordinate of the centre of the label.
    """
    y_start = BOX_TOP_Y + 0.015
    y_route = BOX_TOP_Y + rise
    ax.plot(
        [x_from, x_from, x_to],
        [y_start, y_route, y_route],
        color="black",
        lw=0.8,
        solid_capstyle="round",
        zorder=2,
    )
    add_arrow(
        ax,
        (x_to, y_route),
        (x_to, y_start),
        head_scale=6,
        line_width=0.8,
        zorder=2,
    )
    put_text(ax, label_x, y_route + 0.02, label, ha="center", va="bottom")


def draw_projection_routes(ax: Axes, spans: Mapping[str, BoxSpan]) -> None:
    """Draws the three projection arrows and the note on W and M.

    Args:
        ax: Axes to draw on.
        spans: Horizontal extent of every block, keyed by axis.
    """
    x_p, x_g, x_r, x_w, x_m = (spans[key].centre for key in "PGRWM")
    r_left = spans["R"].left
    r_right = spans["R"].right
    draw_projection_route(
        ax, x_p, r_left + 0.08, 0.42, "проєкція 1", (x_p + r_left) / 2
    )
    draw_projection_route(
        ax, x_g, x_r, 0.17, "проєкція 2", (x_g + x_r) / 2 - 0.05
    )
    draw_projection_route(
        ax, r_right - 0.08, x_m, 0.42, "проєкція 3", (r_right + x_m) / 2
    )
    put_text(
        ax,
        (x_w + x_m) / 2,
        BOX_TOP_Y + 0.06,
        "ортогональні виміри",
        ha="center",
        va="bottom",
        color="#555555",
        fontstyle="italic",
    )


def draw_value_lists(
    ax: Axes, marginals: Mapping[str, Mapping[str, int]]
) -> None:
    """Lists the values of every axis with their method counts.

    A light bar behind every value is proportional to its share of all
    methods.

    Args:
        ax: Axes to draw on.
        marginals: Number of methods per value for every axis.
    """
    pitch = 0.12
    for key, values in AXIS_VALUES.items():
        x_left, width = AXIS_COLUMNS[key]
        axis_counts = marginals[key]
        y = BOX_BOTTOM_Y - 0.10
        for value in values:
            count = axis_counts[value]
            ax.add_patch(
                Rectangle(
                    (x_left, y - pitch * 0.42),
                    width * count / N_EXPECTED,
                    pitch * 0.84,
                    fc=BAR_FILL,
                    ec="none",
                    zorder=1,
                )
            )
            label = f"R = {value}" if key == "R" else value
            put_text(ax, x_left + 0.02, y, label)
            put_text(ax, x_left + width - 0.02, y, str(count), ha="right")
            y -= pitch
        if key == "M":
            n_uncoded = N_EXPECTED - sum(axis_counts.values())
            put_text(
                ax,
                x_left + 0.02,
                y,
                "не закодовано",
                color="#666666",
                fontstyle="italic",
            )
            put_text(
                ax,
                x_left + width - 0.02,
                y,
                str(n_uncoded),
                ha="right",
                color="#666666",
            )


def draw_scheme_note(ax: Axes) -> None:
    """Draws the note on the size of the scheme to the right of the blocks.

    Args:
        ax: Axes to draw on.
    """
    n_p, n_g, n_r, n_w, n_m = (len(values) for values in AXIS_VALUES.values())
    n_product = n_p * n_g * n_r * n_w * n_m
    n_projected = n_p * n_r + n_g * n_r + n_r * n_m
    note = (
        f"{N_EXPECTED} методів (Табл. 6).\n"
        "Повний добуток осей:\n"
        f"{n_p}×{n_g}×{n_r}×{n_w}×{n_m} = {n_product}\n"
        "клітинок; три проєкції\n"
        f"аналізують лише {n_projected}\n"
        f"({n_p * n_r}+{n_g * n_r}+{n_r * n_m})."
    )
    put_text(ax, 5.68, BOX_TOP_Y - 0.02, note, va="top", linespacing=1.25)


def draw_top_tier(ax: Axes, marginals: Mapping[str, Mapping[str, int]]) -> None:
    """Draws the upper tier: the scheme with the distribution of methods.

    Args:
        ax: Axes to draw on.
        marginals: Number of methods per value for every axis.
    """
    spans = draw_axis_blocks(ax)
    draw_order_arrows(ax, spans)
    draw_projection_routes(ax, spans)
    draw_value_lists(ax, marginals)
    draw_scheme_note(ax)


def make_grid(
    projection: Projection, x_left: float, cell_width: float
) -> HeatmapGrid:
    """Returns the grid of a heat map for the given projection.

    Args:
        projection: Projection the heat map shows.
        x_left: X coordinate of the left edge of the grid.
        cell_width: Width of a cell.

    Returns:
        The grid, placed on the common top edge of the heat maps.
    """
    return HeatmapGrid(
        x_left,
        GRID_TOP_Y,
        cell_width,
        CELL_HEIGHT,
        len(projection.row_values),
        len(projection.col_values),
    )


def draw_empty_cell(
    ax: Axes, x: float, y: float, width: float, height: float
) -> None:
    """Draws a possible cell without methods: dashed outline and a zero.

    Args:
        ax: Axes to draw on.
        x: X coordinate of the left edge of the cell.
        y: Y coordinate of the bottom edge of the cell.
        width: Width of the cell.
        height: Height of the cell.
    """
    ax.add_patch(
        Rectangle((x, y), width, height, fc="white", ec="none", zorder=1)
    )
    pad = 0.025
    ax.add_patch(
        Rectangle(
            (x + pad, y + pad),
            width - 2 * pad,
            height - 2 * pad,
            fc="none",
            ec="black",
            lw=0.7,
            ls=EMPTY_CELL_DASHES,
            zorder=3,
        )
    )
    put_text(ax, x + width / 2, y + height / 2, "0", ha="center", zorder=4)


def draw_heatmap_cells(
    canvas: Canvas,
    grid: HeatmapGrid,
    projection: Projection,
    impossible: Collection[tuple[str, str]],
    norm: Normalize,
) -> None:
    """Draws the cells of a heat map.

    An impossible cell is grey and hatched, an empty cell has a dashed
    outline and a zero, any other cell is coloured by its count.

    Args:
        canvas: Drawing surface of the figure.
        grid: Grid of the heat map.
        projection: Counts to show.
        impossible: Logically impossible (row value, column value) pairs.
        norm: Mapping of counts to the range of the colour map.
    """
    ax = canvas.ax
    cell_w = grid.cell_width
    cell_h = grid.cell_height
    for i, row_value in enumerate(projection.row_values):
        for j, col_value in enumerate(projection.col_values):
            count = projection.counts[(row_value, col_value)]
            x = grid.x_left + j * cell_w
            y = grid.y_top - (i + 1) * cell_h
            if (row_value, col_value) in impossible:
                ax.add_patch(
                    Rectangle(
                        (x, y),
                        cell_w,
                        cell_h,
                        fc=GREY,
                        ec=GREY_EDGE,
                        lw=0,
                        hatch="////",
                        zorder=1,
                    )
                )
            elif count == 0:
                draw_empty_cell(ax, x, y, cell_w, cell_h)
            else:
                ax.add_patch(
                    Rectangle(
                        (x, y),
                        cell_w,
                        cell_h,
                        fc=canvas.cmap(norm(count)),
                        ec="none",
                        zorder=1,
                    )
                )
                put_text(
                    ax,
                    x + cell_w / 2,
                    y + cell_h / 2,
                    str(count),
                    ha="center",
                    color="white" if norm(count) > 0.55 else "black",
                    zorder=4,
                )


def draw_heatmap_frame(
    ax: Axes, grid: HeatmapGrid, thick_cols: Sequence[int]
) -> None:
    """Draws the cell separators and the frames of a heat map.

    Args:
        ax: Axes to draw on.
        grid: Grid of the heat map.
        thick_cols: Indices of the columns to emphasise with a thick frame.
    """
    for j in range(grid.n_cols + 1):
        ax.plot(
            [grid.x_left + j * grid.cell_width] * 2,
            [grid.y_bottom, grid.y_top],
            color="white",
            lw=0.6,
            zorder=2,
        )
    for i in range(grid.n_rows + 1):
        ax.plot(
            [grid.x_left, grid.x_right],
            [grid.y_top - i * grid.cell_height] * 2,
            color="white",
            lw=0.6,
            zorder=2,
        )
    ax.add_patch(
        Rectangle(
            (grid.x_left, grid.y_bottom),
            grid.width,
            grid.height,
            fc="none",
            ec="black",
            lw=0.6,
            zorder=3,
        )
    )
    for j in thick_cols:
        ax.add_patch(
            Rectangle(
                (grid.x_left + j * grid.cell_width, grid.y_bottom),
                grid.cell_width,
                grid.height,
                fc="none",
                ec="black",
                lw=1.8,
                zorder=5,
            )
        )


def draw_heatmap_labels(
    ax: Axes,
    grid: HeatmapGrid,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    corner: str,
) -> None:
    """Draws the row labels, the column labels and the corner mark.

    Args:
        ax: Axes to draw on.
        grid: Grid of the heat map.
        row_labels: Labels of the rows, right-aligned to the grid.
        col_labels: Labels of the columns, bottom-aligned above the grid.
        corner: Mark of the form "row axis ∖ column axis" in the corner.
    """
    for i, label in enumerate(row_labels):
        put_text(
            ax,
            grid.x_left - 0.04,
            grid.y_top - (i + 0.5) * grid.cell_height,
            label,
            ha="right",
        )
    for j, label in enumerate(col_labels):
        put_text(
            ax,
            grid.col_centre(j),
            grid.y_top + 0.04,
            label,
            ha="center",
            va="bottom",
            linespacing=1.0,
        )
    put_text(
        ax,
        grid.x_left - 0.04,
        grid.y_top + 0.04,
        corner,
        ha="right",
        va="bottom",
        fontweight="bold",
    )


def draw_colorbar(
    canvas: Canvas, grid: HeatmapGrid, norm: Normalize, max_count: int
) -> None:
    """Draws the vertical colour bar to the right of a heat map.

    The bar has no ticks; zero is written below it and the largest count of
    the map above it.

    Args:
        canvas: Drawing surface of the figure.
        grid: Grid of the heat map.
        norm: Mapping of counts to the range of the colour map.
        max_count: Largest count of the map.
    """
    bar_x = grid.colorbar_x
    bar_axes = canvas.fig.add_axes(
        (
            bar_x / WIDTH_IN,
            grid.y_bottom / HEIGHT_IN,
            COLORBAR_WIDTH / WIDTH_IN,
            grid.height / HEIGHT_IN,
        )
    )
    colorbar = canvas.fig.colorbar(
        ScalarMappable(norm=norm, cmap=canvas.cmap),
        cax=bar_axes,
        orientation="vertical",
    )
    colorbar.set_ticks([])
    colorbar.outline.set_linewidth(0.5)
    label_x = bar_x + COLORBAR_WIDTH / 2
    put_text(
        canvas.ax, label_x, grid.y_bottom - 0.03, "0", ha="center", va="top"
    )
    put_text(
        canvas.ax,
        label_x,
        grid.y_top + 0.03,
        str(max_count),
        ha="center",
        va="bottom",
    )


def draw_heatmap(
    canvas: Canvas,
    grid: HeatmapGrid,
    projection: Projection,
    impossible: Collection[tuple[str, str]],
    corner: str,
    col_labels: Sequence[str] | None = None,
    thick_cols: Sequence[int] = (),
) -> None:
    """Draws one heat map with its labels and colour bar.

    Args:
        canvas: Drawing surface of the figure.
        grid: Grid of the heat map.
        projection: Counts to show.
        impossible: Logically impossible (row value, column value) pairs.
        corner: Mark of the form "row axis ∖ column axis" in the corner.
        col_labels: Column labels; the column values when omitted.
        thick_cols: Indices of the columns to emphasise with a thick frame.
    """
    max_count = max(projection.counts.values())
    norm = Normalize(0, max_count)
    draw_heatmap_cells(canvas, grid, projection, impossible, norm)
    draw_heatmap_frame(canvas.ax, grid, thick_cols)
    draw_heatmap_labels(
        canvas.ax,
        grid,
        projection.row_values,
        projection.col_values if col_labels is None else col_labels,
        corner,
    )
    draw_colorbar(canvas, grid, norm, max_count)


def draw_heatmap_panels(canvas: Canvas, counts: MethodCounts) -> PanelGrids:
    """Draws the three heat maps of the lower tier with their titles.

    Args:
        canvas: Drawing surface of the figure.
        counts: Counts computed from the concept matrix.

    Returns:
        The grids of the three heat maps.
    """
    ax = canvas.ax
    grid_pr = make_grid(counts.p_by_r, LEFT_MARGIN + 0.72, CELL_WIDTH)
    draw_heatmap(canvas, grid_pr, counts.p_by_r, IMPOSSIBLE_PR, "P ∖ R")
    put_text(
        ax,
        LEFT_MARGIN,
        PANEL_TITLE_Y,
        "(а) проєкція 1: P × R",
        fontsize=8,
        fontweight="bold",
    )
    x_gr = grid_pr.colorbar_x + COLORBAR_WIDTH + PANEL_GAP + 0.83
    grid_gr = make_grid(counts.g_by_r, x_gr, CELL_WIDTH)
    draw_heatmap(canvas, grid_gr, counts.g_by_r, IMPOSSIBLE_GR, "G ∖ R")
    put_text(
        ax,
        grid_gr.x_left - 0.83,
        PANEL_TITLE_Y,
        "(б) проєкція 2: G × R",
        fontsize=8,
        fontweight="bold",
    )
    x_rm = grid_gr.colorbar_x + COLORBAR_WIDTH + PANEL_GAP + 0.30
    grid_rm = make_grid(counts.r_by_m, x_rm, WIDE_CELL_WIDTH)
    draw_heatmap(
        canvas,
        grid_rm,
        counts.r_by_m,
        IMPOSSIBLE_RM,
        "R ∖ M",
        col_labels=M_COLUMN_LABELS,
        thick_cols=(M_VALS.index("cross-domain"),),
    )
    put_text(
        ax,
        grid_rm.x_left - 0.30,
        PANEL_TITLE_Y,
        "(в) проєкція 3: R × M",
        fontsize=8,
        fontweight="bold",
    )
    return PanelGrids(grid_pr, grid_gr, grid_rm)


def draw_callout(
    ax: Axes,
    text: str,
    text_xy: tuple[float, float],
    arrow_start: tuple[float, float],
    arrow_end: tuple[float, float],
    *,
    ha: str,
    va: str,
) -> None:
    """Draws a note with a thin arrow that points at a cell.

    Args:
        ax: Axes to draw on.
        text: Text of the note.
        text_xy: Anchor point of the note.
        arrow_start: Tail of the arrow.
        arrow_end: Tip of the arrow.
        ha: Horizontal alignment of the note relative to its anchor point.
        va: Vertical alignment of the note relative to its anchor point.
    """
    put_text(ax, text_xy[0], text_xy[1], text, ha=ha, va=va, linespacing=1.15)
    add_arrow(
        ax, arrow_start, arrow_end, head_scale=5, line_width=0.6, zorder=6
    )


def draw_callouts(ax: Axes, counts: MethodCounts, grids: PanelGrids) -> None:
    """Draws the notes that point at the cells the article discusses.

    Args:
        ax: Axes to draw on.
        counts: Counts computed from the concept matrix.
        grids: Grids of the three heat maps.
    """
    grid_pr, grid_gr, grid_rm = grids
    # (a) none x 0 = 37, which is 100 % of the methods with R=0 (top left
    # corner of the map).
    n_flat = counts.p_by_r.counts[("none", "0")]
    n_r0 = counts.marginals["R"]["0"]
    draw_callout(
        ax,
        f"{n_flat} — {round(100 * n_flat / n_r0)} % методів з R=0",
        (grid_pr.x_left + 0.02, CALLOUT_ROW_Y),
        (grid_pr.x_left + 0.03, CALLOUT_ROW_Y - 0.06),
        (grid_pr.x_left + 0.03, grid_pr.y_top - 0.005),
        ha="left",
        va="center",
    )
    # (a) learned-index x 4 = 0: logically possible but not filled (bottom
    # right corner).
    col_x = grid_pr.col_centre(R_VALS.index("4"))
    draw_callout(
        ax,
        "0, логічно можливо — не заповнено",
        (grid_pr.x_right, grid_pr.y_bottom - 0.16),
        (col_x, grid_pr.y_bottom - 0.10),
        (col_x, grid_pr.y_bottom + 0.005),
        ha="right",
        va="center",
    )
    # (b) given-taxonomy x 4 = 8: checked, NOT empty (top right corner).
    col_x = grid_gr.col_centre(R_VALS.index("4"))
    draw_callout(
        ax,
        (
            f"{counts.g_by_r.counts[('given-taxonomy', '4')]} — перевірено: "
            "НЕ порожньо"
        ),
        (grid_gr.x_right, CALLOUT_ROW_Y),
        (grid_gr.x_right - 0.03, CALLOUT_ROW_Y - 0.06),
        (grid_gr.x_right - 0.03, grid_gr.y_top - 0.005),
        ha="right",
        va="center",
    )
    # (b) none x 4 = 0: logically impossible (bottom right corner).
    draw_callout(
        ax,
        "0, логічно неможливо",
        (grid_gr.x_right, grid_gr.y_bottom - 0.16),
        (col_x, grid_gr.y_bottom - 0.10),
        (col_x, grid_gr.y_bottom + 0.005),
        ha="right",
        va="center",
    )
    # (c) The cross-domain column holds 0 of 137 methods for every R.
    col_x = grid_rm.col_centre(M_VALS.index("cross-domain"))
    draw_callout(
        ax,
        (
            f"0/{N_EXPECTED} за жодного R — найпомітніша\n"
            "порожня клітинка проєкції;\n"
            "аргумент до §10 і проблеми 4 (§13)"
        ),
        (grid_rm.x_right, grid_rm.y_bottom - 0.16),
        (col_x, grid_rm.y_bottom - 0.10),
        (col_x, grid_rm.y_bottom + 0.005),
        ha="right",
        va="top",
    )


def draw_legend(canvas: Canvas, y_first: float) -> None:
    """Draws the legend: colour scale, empty cell and impossible cell.

    The legend sits under the heat maps (a) and (b), level with the callout
    of the heat map (c).

    Args:
        canvas: Drawing surface of the figure.
        y_first: Y coordinate of the centre of the first legend line.
    """
    ax = canvas.ax
    x = LEFT_MARGIN
    y = y_first
    swatch = 0.16
    for k in range(6):
        ax.add_patch(
            Rectangle(
                (x + k * swatch / 6, y - 0.05),
                swatch / 6,
                0.10,
                fc=canvas.cmap(k / 5),
                ec="none",
            )
        )
    ax.add_patch(
        Rectangle((x, y - 0.05), swatch, 0.10, fc="none", ec="black", lw=0.5)
    )
    put_text(
        ax,
        x + swatch + 0.05,
        y,
        (
            "колір — кількість методів у клітинці: від 0 (білий) до "
            "максимуму карти"
        ),
    )
    y -= 0.14
    ax.add_patch(
        Rectangle(
            (x + 0.02, y - 0.04),
            swatch - 0.04,
            0.08,
            fc="white",
            ec="black",
            lw=0.7,
            ls=EMPTY_CELL_DASHES,
        )
    )
    put_text(
        ax,
        x + swatch + 0.05,
        y,
        (
            "пунктир — «пусто»: логічно можлива, але не заповнена "
            "комбінація (§6.4)"
        ),
    )
    y -= 0.14
    ax.add_patch(
        Rectangle(
            (x, y - 0.05),
            swatch,
            0.10,
            fc=GREY,
            ec=GREY_EDGE,
            lw=0,
            hatch="////",
        )
    )
    put_text(
        ax,
        x + swatch + 0.05,
        y,
        (
            "сірий — логічно неможлива комбінація (не претендує на статус "
            "прогалини)"
        ),
    )


def save_outputs(fig: Figure, content_right_x: float) -> None:
    """Writes the figure, its width class and its caption.

    Args:
        fig: The finished figure.
        content_right_x: X coordinate of the right edge of the drawn
            content, in inches; it is only reported on the console.

    Raises:
        ValueError: If the caption is longer than the word limit.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / f"{FIG_NAME}.pdf"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(
        OUT_DIR / f"{FIG_NAME}.png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.02,
    )
    (OUT_DIR / f"{FIG_NAME}.width.txt").write_text("double\n", encoding="utf-8")
    n_words = len(CAPTION.split())
    if n_words > MAX_CAPTION_WORDS:
        raise ValueError(f"caption too long: {n_words} words")
    (OUT_DIR / f"{FIG_NAME}.caption.txt").write_text(
        CAPTION + "\n", encoding="utf-8"
    )
    print("caption words:", n_words)
    print("rightmost content x (in):", round(content_right_x, 2))
    print("written:", pdf_path)


def main() -> None:
    """Builds figure 6 from the concept matrix and writes its files."""
    configure_matplotlib()
    rows = load_rows()
    counts = count_methods(rows)
    report(rows, counts)
    validate_counts(counts)

    canvas = create_canvas()
    draw_top_tier(canvas.ax, counts.marginals)
    grids = draw_heatmap_panels(canvas, counts)
    draw_callouts(canvas.ax, counts, grids)
    draw_legend(canvas, grids.r_by_m.y_bottom - 0.16)
    save_outputs(canvas.fig, grids.r_by_m.colorbar_x + COLORBAR_WIDTH + 0.07)


if __name__ == "__main__":
    main()
