"""Draws Fig. 9: three modes of covering the label space (section 8.5).

Panels (a)-(c) are schematic node-link diagrams with fixed coordinates: a
disjoint cover, a cover with intersections and a learned index. They are not
plots; only the example lines under each diagram take L from Table 9. Panel
(d) compares the scale L of the methods with and without a given taxonomy
(column given_tax of Table 9). The figure itself labels the four panels with
the first four letters of the Ukrainian alphabet.

Input: article/tables/preview/T9_partition_schemes.csv (52 rows, wave B).
This file is not stored in the repository; scripts/build_tables.py writes
it.

Output files: article/figures/out/fig09.{pdf,png,caption.txt,width.txt}.

Usage:
    uv run python scripts/figures/fig09.py

All paths are resolved from the location of this file, so the script gives
the same result from any working directory.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
import csv
import dataclasses
import math
from pathlib import Path

import matplotlib
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator
from matplotlib.ticker import NullFormatter

# The project root is two levels above scripts/figures/.
ROOT = Path(__file__).resolve().parents[2]
T9_CSV = ROOT / "article" / "tables" / "preview" / "T9_partition_schemes.csv"
OUT_DIR = ROOT / "article" / "figures" / "out"
FIG_NAME = "fig09"

# Example methods of panels (a)-(c) by cover mode: the method name as in the
# figure specification and the key of its row in Table 9.
REPRESENTATIVES: Mapping[str, Sequence[tuple[str, str]]] = {
    "disjoint": (
        ("Parabel", "prabhu2018parabel"),
        ("PECOS", "yu2022pecos"),
    ),
    "overlapping": (
        ("Liu та ін. 2021, $\\lambda=2$", "liu2021label"),
        ("MACH, хешоване\nперекриття", "medini2019mach"),
    ),
    "learned-index": (
        ("ELIAS", "gupta2022elias"),
        ("Slice", "jain2019slice"),
        ("ASTRA", "mehta2024astra"),
    ),
}
# Rows of Table 9 with the largest L among the methods with and without a
# given taxonomy. Panel (d) names these methods in its annotations.
MAX_TAXONOMY_KEY = "xue2008deep"
MAX_NO_TAXONOMY_KEY = "mehta2024astra"
# CPV, L = 9454: row moiraghi2024zeroshot of Table 9, the same number as in
# lit/cards/moiraghi2024zeroshot.md, §4 (Sec. III, p. 3).
CPV_KEY = "moiraghi2024zeroshot"

THIN_SPACE = "\u2009"  # Separator of thousands in the figure.

# Okabe-Ito colours of the clusters C1 (blue), C2 (orange) and C3 (green).
# The palette was checked with validate_palette.js, a tool outside this
# repository.
CLUSTER_COLORS = ("#0072B2", "#E69F00", "#009E73")
INK = "#222222"
MUTED = "#555555"
GRID_COLOR = "#d9d9d9"

# Geometry of the figure in inches: 7.0 x 4.4, two tiers. The upper tier
# holds panels (a)-(c), the lower tier holds panel (d).
FIG_WIDTH_IN = 7.0
FIG_HEIGHT_IN = 4.4
PANEL_WIDTH_IN = 2.2
PANEL_HEIGHT_IN = 2.85
PANEL_GAP_IN = 0.2
PANELS_BOTTOM_IN = 1.45  # Bottom edge of panels (a)-(c).
# Panels (a)-(c) use square data units: 1 unit = 0.22 in = 15.84 pt.
PANEL_X_MAX = 10
PANEL_Y_MAX = PANEL_X_MAX * PANEL_HEIGHT_IN / PANEL_WIDTH_IN

# Coordinates of the diagrams, shared by panels (a)-(c): 9 labels in three
# groups and 3 clusters.
LABEL_XS = (0.8, 1.75, 2.7, 4.05, 5.0, 5.95, 7.3, 8.25, 9.2)
LABEL_Y = 6.2
CLUSTER_XS = (1.75, 5.0, 8.25)
CLUSTER_Y = 9.5
BOX_WIDTH = 1.9
BOX_HEIGHT = 1.0
CIRCLE_DIAMETER_PT = 12  # Diameter of a label circle.
REGION_Y = (5.4, 7.0)
LINE_STEP = 0.58  # Step between text lines, about 9.2 pt.

# Labels of each cluster and horizontal extent of its region in panel (a).
DISJOINT_MEMBERS = ((0, 1, 2), (3, 4, 5), (6, 7, 8))
DISJOINT_REGIONS = ((0.3, 3.2), (3.55, 6.45), (6.8, 9.7))
# The same for panel (b): label l4 belongs to C1 and C2, label l7 to C2 and
# C3, so each of them has two edges.
OVERLAP_MEMBERS = ((0, 1, 2, 3), (3, 4, 5, 6), (6, 7, 8))
OVERLAP_REGIONS = ((0.3, 4.5), (3.55, 7.75), (6.8, 9.7))
# Illustrative sparse adjacency matrix A of panel (c), 3 clusters x 9 labels;
# 0 means no edge.
ADJACENCY = (
    (0.90, 0.80, 0.60, 0.45, 0.15, 0.00, 0.12, 0.00, 0.00),
    (0.00, 0.20, 0.00, 0.50, 0.80, 0.85, 0.55, 0.15, 0.00),
    (0.00, 0.10, 0.00, 0.00, 0.00, 0.20, 0.40, 0.80, 0.90),
)
WEAK_WEIGHT = 0.3  # Edges with a smaller weight are dashed.

# Position of panel (d) in inches and of its two bands in data units.
SCALE_LEFT_IN = 1.38
SCALE_BOTTOM_IN = 0.36
SCALE_WIDTH_IN = 5.5
SCALE_HEIGHT_IN = 0.98
TAXONOMY_BAND_Y = 1.2  # Rows with given_tax = True.
NO_TAXONOMY_BAND_Y = 0.0  # Rows with given_tax = False.
BAND_HEIGHT = 0.36
ARROW_Y = 0.6

CAPTION = (
    "Три схеми покриття простору міток за Табл. 9: (а) диз'юнктне, "
    "(б) з перетинами (заштриховано), (в) навчений індекс (товщина ребра — "
    "вага); (г) масштаб $L$ за наявністю заданої таксономії: смуги — "
    "діапазони, риски — окремі рядки з відомим $L$, маркери — максимуми та "
    "CPV."
)


@dataclasses.dataclass(frozen=True)
class TableData:
    """Numbers of the figure, derived from Table 9.

    Attributes:
        n_rows: Number of rows of the table.
        mode_counts: Number of rows for each value of column P.
        taxonomy_counts: Number of rows for each value of column given_tax.
        max_labels: max_L by key for the rows where it is known.
        n_taxonomy: Number of rows with a given taxonomy.
        taxonomy_labels: Known max_L of the rows with a given taxonomy.
        max_taxonomy: Key and max_L of the largest of them.
        n_no_taxonomy: Number of rows without a given taxonomy.
        no_taxonomy_labels: Known max_L of the rows without a given
            taxonomy.
        max_no_taxonomy: Key and max_L of the largest of them.
        cpv_labels: Number of labels of the CPV.
        ratio: Ratio of the two largest max_L, without to with a taxonomy.
    """

    n_rows: int
    mode_counts: Counter[str]
    taxonomy_counts: Counter[str]
    max_labels: Mapping[str, int]
    n_taxonomy: int
    taxonomy_labels: Sequence[int]
    max_taxonomy: tuple[str, int]
    n_no_taxonomy: int
    no_taxonomy_labels: Sequence[int]
    max_no_taxonomy: tuple[str, int]
    cpv_labels: int
    ratio: float


def taxonomy_group(
    rows: Sequence[Mapping[str, str]], flag: str
) -> tuple[int, list[tuple[str, int]]]:
    """Selects the rows of Table 9 with one value of column given_tax.

    Args:
        rows: Rows of the table.
        flag: Value of given_tax, "True" or "False".

    Returns:
        The number of selected rows and the (key, max_L) pairs of those
        among them whose max_L is known.
    """
    group = [row for row in rows if row["given_tax"] == flag]
    known = [
        (row["key"], int(row["max_L"])) for row in group if row["max_L"].strip()
    ]
    return len(group), known


def check_representatives(rows_by_key: Mapping[str, Mapping[str, str]]) -> None:
    """Checks that Table 9 puts every example method in the mode of its panel.

    Args:
        rows_by_key: Rows of the table by key.

    Raises:
        ValueError: If column P of an example method differs from the cover
            mode of the panel that shows the method.
    """
    for mode, representatives in REPRESENTATIVES.items():
        for _, key in representatives:
            actual = rows_by_key[key]["P"]
            if actual != mode:
                raise ValueError(
                    f"Table 9: P of {key} is {actual}, expected {mode}."
                )


def load_data() -> TableData:
    """Loads Table 9 and derives the numbers of the figure.

    Returns:
        The derived numbers.

    Raises:
        ValueError: If the table contradicts the fixed texts of the figure:
            an example method is in another cover mode than its panel, or
            the largest label spaces belong to other methods than the
            annotations of panel (d) name.
    """
    with T9_CSV.open(encoding="utf-8") as table:
        rows: list[dict[str, str]] = list(csv.DictReader(table))
    rows_by_key = {row["key"]: row for row in rows}
    check_representatives(rows_by_key)

    # 10 rows, 9 of them with a known L.
    n_taxonomy, taxonomy_pairs = taxonomy_group(rows, "True")
    # 42 rows, 32 of them with a known L.
    n_no_taxonomy, no_taxonomy_pairs = taxonomy_group(rows, "False")
    # The maxima are xue2008deep with 130 000 labels and mehta2024astra with
    # 120 293 341 labels.
    max_taxonomy = max(taxonomy_pairs, key=lambda pair: pair[1])
    max_no_taxonomy = max(no_taxonomy_pairs, key=lambda pair: pair[1])
    if (max_taxonomy[0], max_no_taxonomy[0]) != (
        MAX_TAXONOMY_KEY,
        MAX_NO_TAXONOMY_KEY,
    ):
        raise ValueError(
            "Table 9: the largest label spaces belong to "
            f"{max_taxonomy[0]} and {max_no_taxonomy[0]}, expected "
            f"{MAX_TAXONOMY_KEY} and {MAX_NO_TAXONOMY_KEY}."
        )

    return TableData(
        # 52 rows.
        n_rows=len(rows),
        # disjoint 32, learned-index 10, overlapping 6, none 4.
        mode_counts=Counter(row["P"] for row in rows),
        # True 10, False 42.
        taxonomy_counts=Counter(row["given_tax"] for row in rows),
        max_labels={
            row["key"]: int(row["max_L"])
            for row in rows
            if row["max_L"].strip()
        },
        n_taxonomy=n_taxonomy,
        taxonomy_labels=[labels for _, labels in taxonomy_pairs],
        max_taxonomy=max_taxonomy,
        n_no_taxonomy=n_no_taxonomy,
        no_taxonomy_labels=[labels for _, labels in no_taxonomy_pairs],
        max_no_taxonomy=max_no_taxonomy,
        cpv_labels=int(rows_by_key[CPV_KEY]["max_L"]),
        # The factor of 925 in the figure is the author's own calculation,
        # 120293341 / 130000 (figure specification, 2026-09-15).
        ratio=max_no_taxonomy[1] / max_taxonomy[1],
    )


def format_int(number: int) -> str:
    """Formats an integer with thin spaces between the groups of thousands.

    Args:
        number: The integer to format.

    Returns:
        The formatted number, for example "6 969 674" with thin spaces.
    """
    return f"{number:,}".replace(",", THIN_SPACE)


def tint(hex_color: str, strength: float) -> tuple[float, float, float]:
    """Mixes a colour with white.

    Args:
        hex_color: The colour as "#RRGGBB".
        strength: Share of the colour in the mix, from 0 (white) to 1.

    Returns:
        The red, green and blue components of the tint, each from 0 to 1.
    """
    red, green, blue = (int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5))
    return (
        1 - (1 - red) * strength,
        1 - (1 - green) * strength,
        1 - (1 - blue) * strength,
    )


def add_axes_in(
    fig: Figure, left: float, bottom: float, width: float, height: float
) -> Axes:
    """Adds axes whose position is given in inches.

    Args:
        fig: The figure.
        left: Distance of the axes from the left edge of the figure.
        bottom: Distance of the axes from the bottom edge of the figure.
        width: Width of the axes.
        height: Height of the axes.

    Returns:
        The new axes.
    """
    return fig.add_axes(
        (
            left / FIG_WIDTH_IN,
            bottom / FIG_HEIGHT_IN,
            width / FIG_WIDTH_IN,
            height / FIG_HEIGHT_IN,
        )
    )


def draw_panel_header(ax: Axes, letter: str, title: str, subtitle: str) -> None:
    """Draws the title and the subtitle of a diagram panel.

    Args:
        ax: Axes of the panel.
        letter: Letter of the panel.
        title: Title of the panel.
        subtitle: Second line, the share of the cover mode in Table 9.
    """
    ax.text(
        0.05,
        12.45,
        f"({letter}) {title}",
        fontsize=8,
        fontweight="bold",
        ha="left",
        va="center",
        color=INK,
    )
    ax.text(
        0.05, 11.85, subtitle, fontsize=7, ha="left", va="center", color=MUTED
    )


def draw_cluster_box(ax: Axes, cluster: int) -> None:
    """Draws the box of a cluster node.

    Args:
        ax: Axes of the panel.
        cluster: Index of the cluster, from 0.
    """
    x, y = CLUSTER_XS[cluster], CLUSTER_Y
    color = CLUSTER_COLORS[cluster]
    ax.add_patch(
        FancyBboxPatch(
            (x - BOX_WIDTH / 2, y - BOX_HEIGHT / 2),
            BOX_WIDTH,
            BOX_HEIGHT,
            boxstyle="round,pad=0,rounding_size=0.3",
            fc=tint(color, 0.28),
            ec=color,
            lw=0.9,
            zorder=3,
        )
    )
    ax.text(
        x,
        y,
        f"$C_{cluster + 1}$",
        ha="center",
        va="center",
        fontsize=8,
        zorder=4,
        color=INK,
    )


def draw_label_circles(ax: Axes) -> None:
    """Draws the nine label nodes of a diagram.

    Args:
        ax: Axes of the panel.
    """
    ax.scatter(
        LABEL_XS,
        [LABEL_Y] * len(LABEL_XS),
        s=CIRCLE_DIAMETER_PT**2,
        fc="white",
        ec=INK,
        lw=0.7,
        zorder=3,
    )
    for index, x in enumerate(LABEL_XS):
        ax.text(
            x,
            LABEL_Y,
            f"$l_{index + 1}$",
            ha="center",
            va="center",
            fontsize=7,
            zorder=4,
            color=INK,
        )


def draw_edge(
    ax: Axes,
    cluster: int,
    label: int,
    linewidth: float = 0.9,
    linestyle: str | tuple[int, tuple[float, float]] = "-",
) -> None:
    """Draws the edge between a cluster and a label.

    Args:
        ax: Axes of the panel.
        cluster: Index of the cluster, from 0.
        label: Index of the label, from 0.
        linewidth: Width of the line in points.
        linestyle: Matplotlib line style.
    """
    ax.plot(
        [CLUSTER_XS[cluster], LABEL_XS[label]],
        [CLUSTER_Y, LABEL_Y],
        color=CLUSTER_COLORS[cluster],
        lw=linewidth,
        ls=linestyle,
        zorder=2,
        solid_capstyle="round",
    )


def draw_region(
    ax: Axes,
    cluster: int,
    x0: float,
    x1: float,
    y0: float = REGION_Y[0],
    y1: float = REGION_Y[1],
) -> None:
    """Draws the region of the labels that a cluster covers.

    Args:
        ax: Axes of the panel.
        cluster: Index of the cluster, from 0.
        x0: Left edge of the region.
        x1: Right edge of the region.
        y0: Bottom edge of the region.
        y1: Top edge of the region.
    """
    color = CLUSTER_COLORS[cluster]
    # The fill is translucent, so that intersecting regions blend their
    # hues, and the outline is drawn above all fills.
    ax.add_patch(
        Rectangle(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            fc=color,
            alpha=0.13,
            ec="none",
            zorder=1,
        )
    )
    ax.add_patch(
        Rectangle(
            (x0, y0), x1 - x0, y1 - y0, fc="none", ec=color, lw=0.8, zorder=1.6
        )
    )


def draw_hatching(ax: Axes, x0: float, x1: float, y0: float, y1: float) -> None:
    """Hatches the intersection of two regions.

    Args:
        ax: Axes of the panel.
        x0: Left edge of the intersection.
        x1: Right edge of the intersection.
        y0: Bottom edge of the intersection.
        y1: Top edge of the intersection.
    """
    ax.add_patch(
        Rectangle(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            fc="none",
            ec=MUTED,
            lw=0,
            hatch="////",
            zorder=1.5,
        )
    )


def draw_text_lines(ax: Axes, y0: float, lines: Sequence[str]) -> float:
    """Draws left-aligned lines of text, top to bottom.

    Args:
        ax: Axes of the panel.
        y0: Vertical position of the first line.
        lines: The lines.

    Returns:
        The vertical position of the line after the last one.
    """
    for index, line in enumerate(lines):
        ax.text(
            0.05,
            y0 - index * LINE_STEP,
            line,
            fontsize=7,
            ha="left",
            va="center",
            color=INK,
        )
    return y0 - len(lines) * LINE_STEP


def draw_examples(
    ax: Axes,
    y0: float,
    representatives: Sequence[tuple[str, str]],
    max_labels: Mapping[str, int],
) -> None:
    """Draws a small table of example methods with their L from Table 9.

    The name of a method is on the left and may take several lines; L is
    right-aligned in the first line of the name.

    Args:
        ax: Axes of the panel.
        y0: Vertical position of the first line.
        representatives: Name and key of each example method.
        max_labels: max_L by key.
    """
    y = y0
    for name, key in representatives:
        for index, part in enumerate(name.split("\n")):
            ax.text(
                0.05 + (0.35 if index else 0),
                y,
                part,
                fontsize=7,
                ha="left",
                va="center",
                color=INK,
            )
            if index == 0:
                ax.text(
                    9.95,
                    y,
                    f"$L$ = {format_int(max_labels[key])}",
                    fontsize=7,
                    ha="right",
                    va="center",
                    color=INK,
                )
            y -= LINE_STEP


def mode_subtitle(data: TableData, mode: str) -> str:
    """Returns the subtitle of a diagram panel.

    Args:
        data: Numbers derived from Table 9.
        mode: Cover mode of the panel, a value of column P.

    Returns:
        The cover mode with its number of rows in Table 9.
    """
    return f"$P$ = {mode}, {data.mode_counts[mode]} з {data.n_rows} рядків"


def draw_disjoint_panel(ax: Axes, data: TableData) -> None:
    """Draws panel (a): every label belongs to exactly one cluster.

    Args:
        ax: Axes of the panel.
        data: Numbers derived from Table 9.
    """
    draw_panel_header(
        ax,
        "а",
        "Диз'юнктне покриття",
        mode_subtitle(data, "disjoint"),
    )
    for cluster in range(3):
        draw_region(ax, cluster, *DISJOINT_REGIONS[cluster])
        for label in DISJOINT_MEMBERS[cluster]:
            draw_edge(ax, cluster, label)
        draw_cluster_box(ax, cluster)
    draw_label_circles(ax)
    y = draw_text_lines(
        ax, 4.5, [r"$m=1$, найдешевша навігація $\Theta(\log_b L)$"]
    )
    draw_examples(ax, y - 0.15, REPRESENTATIVES["disjoint"], data.max_labels)


def draw_overlapping_panel(ax: Axes, data: TableData) -> None:
    """Draws panel (b): clusters share labels, the intersections are hatched.

    Args:
        ax: Axes of the panel.
        data: Numbers derived from Table 9.
    """
    draw_panel_header(
        ax,
        "б",
        "Покриття з перетинами",
        mode_subtitle(data, "overlapping"),
    )
    draw_region(ax, 0, *OVERLAP_REGIONS[0])
    draw_region(ax, 2, *OVERLAP_REGIONS[2])
    # The region of C2 is slightly taller, so that the intersections remain
    # visible.
    draw_region(
        ax, 1, *OVERLAP_REGIONS[1], REGION_Y[0] - 0.15, REGION_Y[1] + 0.15
    )
    draw_hatching(ax, OVERLAP_REGIONS[1][0], OVERLAP_REGIONS[0][1], *REGION_Y)
    draw_hatching(ax, OVERLAP_REGIONS[2][0], OVERLAP_REGIONS[1][1], *REGION_Y)
    for cluster in range(3):
        for label in OVERLAP_MEMBERS[cluster]:
            draw_edge(ax, cluster, label)
        draw_cluster_box(ax, cluster)
    draw_label_circles(ax)
    y = draw_text_lines(
        ax,
        4.5,
        [
            "$m>1$, підвищена повнота,",
            r"вища вартість навігації $\Theta(m\log_b L)$",
        ],
    )
    draw_examples(ax, y - 0.15, REPRESENTATIVES["overlapping"], data.max_labels)


def draw_learned_index_panel(ax: Axes, data: TableData) -> None:
    """Draws panel (c): weighted edges of a learned index.

    Args:
        ax: Axes of the panel.
        data: Numbers derived from Table 9.
    """
    draw_panel_header(
        ax,
        "в",
        "Навчений індекс",
        mode_subtitle(data, "learned-index"),
    )
    ax.text(
        0.05,
        11.15,
        r"товщина $\propto a_{c,\ell}$; пунктир — низька вага",
        fontsize=7,
        ha="left",
        va="center",
        color=MUTED,
    )
    for cluster in range(3):
        for label, weight in enumerate(ADJACENCY[cluster]):
            if weight <= 0:
                continue
            if weight < WEAK_WEIGHT:
                draw_edge(
                    ax, cluster, label, linewidth=0.6, linestyle=(0, (2.0, 1.6))
                )
            else:
                draw_edge(ax, cluster, label, linewidth=0.4 + 2.2 * weight)
        draw_cluster_box(ax, cluster)
    draw_label_circles(ax)
    y = draw_text_lines(
        ax,
        4.5,
        [
            "межа дерево/ANN стирається;",
            "коли $A$ входить у функцію втрат —",
            "це вже роль $R=3$ (§8.3)",
        ],
    )
    draw_examples(
        ax, y - 0.15, REPRESENTATIVES["learned-index"], data.max_labels
    )


def set_up_scale_axes(ax: Axes, data: TableData) -> None:
    """Sets the logarithmic axis, the grid and the band labels of panel (d).

    Args:
        ax: Axes of the panel.
        data: Numbers derived from Table 9.
    """
    ax.set_xscale("log")
    ax.set_xlim(1e1, 1e9)
    ax.set_ylim(-0.85, 2.0)
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=10))
    ax.xaxis.set_minor_locator(
        LogLocator(base=10, subs=range(2, 10), numticks=20)
    )
    ax.xaxis.set_minor_formatter(NullFormatter())
    for exponent in range(1, 10):
        ax.axvline(10**exponent, color=GRID_COLOR, lw=0.4, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    no_taxonomy_label = (
        "без заданої таксономії\n"
        f"({data.n_no_taxonomy} з {data.n_rows} рядків)"
    )
    taxonomy_label = (
        f"задана таксономія\n({data.n_taxonomy} з {data.n_rows} рядків)"
    )
    ax.set_yticks([NO_TAXONOMY_BAND_Y, TAXONOMY_BAND_Y])
    ax.set_yticklabels([no_taxonomy_label, taxonomy_label])
    ax.set_xlabel(
        "$L$ — кількість міток (логарифмічна шкала)", fontsize=7, labelpad=1
    )


def draw_band(
    ax: Axes, y: float, labels: Sequence[int], color: str, hatch: str
) -> None:
    """Draws the range of L of a group of rows with a tick for every row.

    Args:
        ax: Axes of panel (d).
        y: Vertical position of the band.
        labels: Known max_L of the rows of the group.
        color: Colour of the band.
        hatch: Hatch pattern of the band.
    """
    low, high = min(labels), max(labels)
    ax.barh(
        y,
        high - low,
        left=low,
        height=BAND_HEIGHT,
        fc=tint(color, 0.30),
        ec=color,
        lw=0.7,
        hatch=hatch,
        zorder=1,
    )
    ax.plot(
        labels,
        [y] * len(labels),
        linestyle="none",
        marker="|",
        ms=7,
        mew=0.7,
        color=INK,
        alpha=0.5,
        zorder=3,
    )


def draw_scale_markers(ax: Axes, data: TableData) -> None:
    """Marks the largest L of both groups and the CPV in panel (d).

    Args:
        ax: Axes of the panel.
        data: Numbers derived from Table 9.
    """
    max_taxonomy = data.max_taxonomy[1]
    max_no_taxonomy = data.max_no_taxonomy[1]
    band_top = TAXONOMY_BAND_Y + BAND_HEIGHT / 2
    ax.plot(
        max_taxonomy,
        TAXONOMY_BAND_Y,
        marker="^",
        ms=6.5,
        mfc=CLUSTER_COLORS[0],
        mec="white",
        mew=0.6,
        ls="none",
        zorder=5,
    )
    ax.plot(
        max_no_taxonomy,
        NO_TAXONOMY_BAND_Y,
        marker="D",
        ms=5.5,
        mfc=CLUSTER_COLORS[1],
        mec="white",
        mew=0.6,
        ls="none",
        zorder=5,
    )
    ax.plot(
        data.cpv_labels,
        TAXONOMY_BAND_Y,
        marker="*",
        ms=8.5,
        mfc=CLUSTER_COLORS[2],
        mec="white",
        mew=0.5,
        ls="none",
        zorder=5,
    )
    ax.text(
        max_taxonomy * 1.35,
        band_top + 0.06,
        f"макс. $L$ = {format_int(max_taxonomy)}: Xue та ін. 2008 (ODP)",
        fontsize=7,
        ha="left",
        va="bottom",
        color=INK,
    )
    ax.text(
        max_no_taxonomy,
        NO_TAXONOMY_BAND_Y - BAND_HEIGHT / 2 - 0.08,
        f"макс. $L$ = {format_int(max_no_taxonomy)}: ASTRA",
        fontsize=7,
        ha="right",
        va="top",
        color=INK,
    )
    ax.annotate(
        f"CPV: $L$ = {format_int(data.cpv_labels)}",
        xy=(data.cpv_labels, band_top),
        xytext=(data.cpv_labels / 1.6, band_top + 0.06),
        fontsize=7,
        ha="right",
        va="bottom",
        color=INK,
        arrowprops={
            "arrowstyle": "-",
            "lw": 0.5,
            "color": MUTED,
            "shrinkA": 0,
            "shrinkB": 1,
        },
    )


def draw_ratio_arrow(ax: Axes, data: TableData) -> None:
    """Draws the arrow between the two largest L with their ratio.

    Args:
        ax: Axes of panel (d).
        data: Numbers derived from Table 9.
    """
    max_taxonomy = data.max_taxonomy[1]
    max_no_taxonomy = data.max_no_taxonomy[1]
    ax.plot(
        [max_taxonomy] * 2,
        [TAXONOMY_BAND_Y - BAND_HEIGHT / 2, ARROW_Y],
        color=MUTED,
        lw=0.5,
        ls=(0, (1, 1.5)),
        zorder=2,
    )
    ax.plot(
        [max_no_taxonomy] * 2,
        [NO_TAXONOMY_BAND_Y + BAND_HEIGHT / 2, ARROW_Y],
        color=MUTED,
        lw=0.5,
        ls=(0, (1, 1.5)),
        zorder=2,
    )
    ax.annotate(
        "",
        xy=(max_no_taxonomy, ARROW_Y),
        xytext=(max_taxonomy, ARROW_Y),
        arrowprops={
            "arrowstyle": "-|>",
            "lw": 0.8,
            "color": INK,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 7,
        },
        zorder=4,
    )
    ax.text(
        math.sqrt(max_taxonomy * max_no_taxonomy),
        ARROW_Y + 0.05,
        f"×{data.ratio:.0f}",
        fontsize=8,
        fontweight="bold",
        ha="center",
        va="bottom",
        color=INK,
    )


def draw_scale_panel(fig: Figure, data: TableData) -> None:
    """Draws panel (d): scale L with and without a given taxonomy.

    Args:
        fig: The figure.
        data: Numbers derived from Table 9.
    """
    ax = add_axes_in(
        fig, SCALE_LEFT_IN, SCALE_BOTTOM_IN, SCALE_WIDTH_IN, SCALE_HEIGHT_IN
    )
    set_up_scale_axes(ax, data)
    fig.text(
        0.05 / PANEL_X_MAX * PANEL_WIDTH_IN / FIG_WIDTH_IN,
        (SCALE_BOTTOM_IN + SCALE_HEIGHT_IN + 0.08) / FIG_HEIGHT_IN,
        "(г) Масштаб $L$: задана таксономія проти її відсутності",
        fontsize=8,
        fontweight="bold",
        ha="left",
        va="bottom",
        color=INK,
    )
    draw_band(
        ax, TAXONOMY_BAND_Y, data.taxonomy_labels, CLUSTER_COLORS[0], "///"
    )
    draw_band(
        ax,
        NO_TAXONOMY_BAND_Y,
        data.no_taxonomy_labels,
        CLUSTER_COLORS[1],
        "...",
    )
    draw_scale_markers(ax, data)
    draw_ratio_arrow(ax, data)


def build_figure(data: TableData) -> Figure:
    """Draws the whole figure.

    Args:
        data: Numbers derived from Table 9.

    Returns:
        The finished figure.
    """
    fig = plt.figure(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN))
    panels = [
        add_axes_in(
            fig,
            index * (PANEL_WIDTH_IN + PANEL_GAP_IN),
            PANELS_BOTTOM_IN,
            PANEL_WIDTH_IN,
            PANEL_HEIGHT_IN,
        )
        for index in range(3)
    ]
    for ax in panels:
        ax.set_xlim(0, PANEL_X_MAX)
        ax.set_ylim(0, PANEL_Y_MAX)
        ax.axis("off")
    draw_disjoint_panel(panels[0], data)
    draw_overlapping_panel(panels[1], data)
    draw_learned_index_panel(panels[2], data)
    draw_scale_panel(fig, data)
    return fig


def save_outputs(fig: Figure) -> None:
    """Writes the figure, its caption and its width class.

    Args:
        fig: The finished figure.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        OUT_DIR / f"{FIG_NAME}.pdf", bbox_inches="tight", pad_inches=0.0
    )
    fig.savefig(
        OUT_DIR / f"{FIG_NAME}.png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.0,
    )
    (OUT_DIR / f"{FIG_NAME}.caption.txt").write_text(
        CAPTION + "\n", encoding="utf-8"
    )
    (OUT_DIR / f"{FIG_NAME}.width.txt").write_text("double\n", encoding="utf-8")


def configure_matplotlib() -> None:
    """Selects the Agg backend and sets the fonts and line widths."""
    matplotlib.use("Agg")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "xtick.minor.width": 0.4,
            "xtick.major.size": 3,
            "xtick.minor.size": 1.5,
            "hatch.linewidth": 0.5,
        }
    )


def main() -> None:
    """Draws the figure, writes the output files and prints a summary."""
    configure_matplotlib()
    data = load_data()
    fig = build_figure(data)
    save_outputs(fig)
    print(
        f"rows={data.n_rows} P={dict(data.mode_counts)} "
        f"given_tax={dict(data.taxonomy_counts)} "
        f"max_true={data.max_taxonomy} max_false={data.max_no_taxonomy} "
        f"cpv={data.cpv_labels} ratio={data.ratio:.2f}"
    )
    print("caption words:", len(CAPTION.split()))


if __name__ == "__main__":
    main()
