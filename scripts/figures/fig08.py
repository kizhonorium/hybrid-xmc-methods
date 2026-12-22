"""Draws Fig. 8: the map of the largest label count against the structure role.

Every method of Table 8 with a known max L is one marker. The encoding follows
the figure specification of the full article, which is not part of this
repository:

  * X: role of the structure R in {1, 2, 3, 4}, categorical, with a
    deterministic horizontal jitter (beeswarm) so that markers with the same
    L do not overlap;
  * Y: max L, logarithmic scale;
  * marker fill: tree_dist (the penalty implements d_T), filled = True,
    hollow = False;
  * marker shape: partition_pipeline, square = True, circle = False;
  * edge colour: modality M.

Input: article/tables/preview/T8_hierarchy_losses.csv (52 rows, wave B). The
file is not stored in the repository; scripts/build_tables.py generates it.

Output: article/figures/out/fig08.{pdf,png,caption.txt,width.txt}.

With the environment variable FIG_VARIANT=bmj the script draws the variant
for the journal version, which has no references to sections of the full
article. That variant writes only article/bmj/fig-map.pdf and leaves the main
output files untouched.

Run from any directory; the paths are resolved from the repository root:

    uv run python scripts/figures/fig08.py
    FIG_VARIANT=bmj uv run python scripts/figures/fig08.py
"""

from collections.abc import Mapping, Sequence
import csv
import dataclasses
import itertools
import math
import os
from pathlib import Path
import sys
from typing import Literal, NamedTuple

import matplotlib
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "article" / "tables" / "preview" / "T8_hierarchy_losses.csv"
OUT_DIR = ROOT / "article" / "figures" / "out"
JOURNAL_PDF = ROOT / "article" / "bmj" / "fig-map.pdf"
FIG_NAME = "fig08"
VARIANT_ENV = "FIG_VARIANT"
JOURNAL_VARIANT = "bmj"
EXPECTED_ROWS = 52

# Palette of the modality M: Paul Tol's "high-contrast" scheme, which stays
# distinguishable for every type of colour blindness and in greyscale
# (L* is about 29 / 50 / 72). The specification asks for a palette shared
# with Fig. 4 and Fig. 6 without fixing colours, so they are defined here.
MODALITY_COLORS = {
    "text": "#004488",
    "image": "#BB5566",
    "cross-modal-in-domain": "#DDAA33",
    "": "#8C8C8C",  # Modality not stated (one row: tian2025hybrid).
}
MODALITY_LABELS = {
    "text": "текст",
    "image": "зображення",
    "cross-modal-in-domain": "крос-модальний",
    "": "не вказано",
}
MODALITY_ORDER = ("text", "image", "cross-modal-in-domain", "")

GREY = "#444444"
MARKER_PT = 5.2  # Marker diameter in points.
EDGE_WIDTH = 1.0
ANNOTATION_PT = 7  # Every label inside the plot is at least 7 pt.
DOTTED = (0, (1, 2))
# A dotted edge marks an unstated modality, so that the marker differs from
# "image" in greyscale as well.
UNSTATED_EDGE = (0, (1.2, 1.0))

# Geometry in inches. It is fixed so that the width of a category is known.
FIG_WIDTH_IN = 3.33
FIG_HEIGHT_IN = 3.6
AX_LEFT_IN = 0.40
AX_BOTTOM_IN = 0.50
AX_WIDTH_IN = 2.90
AX_HEIGHT_IN = 3.05
X_MIN = 0.4
X_MAX = 4.9
# The axis spans 10^1.5 to 10^7: the table has L = 40 and L = 89, below 10^2.
Y_MIN_LOG = 1.5
Y_MAX_LOG = 7.0
INCH_PER_ROLE = AX_WIDTH_IN / (X_MAX - X_MIN)
INCH_PER_DECADE = AX_HEIGHT_IN / (Y_MAX_LOG - Y_MIN_LOG)
MARKER_RADIUS_IN = MARKER_PT / 72 / 2
MIN_SEP_IN = 2 * MARKER_RADIUS_IN + 0.012
# Line step of the labels inside the plot, in decades.
LINE_STEP_DEC = (ANNOTATION_PT / 72 * 1.2) / INCH_PER_DECADE
BEESWARM_STEP_IN = 0.01

ROLES = (1, 2, 3, 4)
# The threshold of extremeness, L = 10^5, and its decimal logarithm.
EXTREME_THRESHOLD = 10**5
EXTREME_THRESHOLD_LOG = 5.0
# The dashed region covers the roles R = 2 and R = 3 above the threshold.
REGION_X0 = 1.5
REGION_X1 = 3.5
# The largest max L of the table, which four methods share (the top cluster).
TOP_CLUSTER_L = 2812281
# FEAST counts as a method with d_T by the author's decision: d_T drives its
# choice of negative examples (R = 1). It meets every condition of the dashed
# region except the scale (d_T + multi-label + pipeline, L = 28 675).
NEAREST_KEY = "molfetta2025feast"
# Two markers of the column R = 3 keep a fixed offset: peng on the left, and
# schwalbe on the far right of its row. They were pinned for labels that the
# figure no longer has; the offsets stay so that no marker moves.
PINNED_OFFSETS_IN = {
    "peng2021hierarchical": -1.0 * MIN_SEP_IN,
    "schwalbe2026vlmhierarchy": 3.0 * MIN_SEP_IN,
}

CAPTION = (
    "Карта «$L_{\\max}$ × роль $R$» за Табл. 8 (46 із 52 рядків з відомим "
    "$L_{\\max}$, логарифмічна шкала). Заливка — залежність штрафу від "
    "$d_T$; форма — наявність конвеєра з покриттям; колір — модальність. "
    "Пунктир: поріг $L=10^5$ (§3.5), область «0 методів» (§8.4), діагональ "
    "розриву (§8.2, §8.4)."
)


@dataclasses.dataclass(frozen=True)
class Method:
    """A row of Table 8: one method with a hierarchy-aware loss.

    The three flags are None when the table cell is neither True nor False.

    Attributes:
        key: Citation key of the method.
        role: Role of the structure R, from 1 to 4.
        modality: Modality M; empty when the table does not state it.
        tree_dist: Whether the penalty implements the tree distance d_T.
        multilabel: Whether the method is multi-label.
        partition_pipeline: Whether the method has a partition pipeline.
    """

    key: str
    role: int
    modality: str
    tree_dist: bool | None
    multilabel: bool | None
    partition_pipeline: bool | None


@dataclasses.dataclass(frozen=True)
class SizedMethod(Method):
    """A method with a known max L, which is one marker of the map.

    Attributes:
        max_labels: The largest label count L the method was evaluated on.
    """

    max_labels: int


class Landmarks(NamedTuple):
    """Methods that anchor the background and the labels of the map.

    Attributes:
        top_cluster: The methods at the largest label count, TOP_CLUSTER_L.
        first_tree_dist: The method with the largest L among those whose
            penalty implements d_T.
        nearest: The method closest to the empty region, NEAREST_KEY.
    """

    top_cluster: tuple[SizedMethod, ...]
    first_tree_dist: SizedMethod
    nearest: SizedMethod


def parse_bool(text: str | None) -> bool | None:
    """Parses a boolean cell of the table.

    Args:
        text: Cell text; None for a cell that the row lacks.

    Returns:
        True or False for the matching word, None for anything else.
    """
    text = (text or "").strip()
    if text == "True":
        return True
    if text == "False":
        return False
    return None


def load_methods() -> list[Method]:
    """Loads the rows of Table 8 in file order.

    Returns:
        One entry per row; a SizedMethod where the row states max L.

    Raises:
        ValueError: If the table does not have the expected number of rows.
    """
    methods: list[Method] = []
    with CSV_PATH.open(encoding="utf-8", newline="") as csv_file:
        for row in csv.DictReader(csv_file):
            max_labels = row["max_L"].strip()
            common = (
                row["key"],
                int(row["R"]),
                row["M"].strip(),
                parse_bool(row["tree_dist"]),
                parse_bool(row["multilabel"]),
                parse_bool(row["partition_pipeline"]),
            )
            if max_labels.isdigit():
                methods.append(SizedMethod(*common, max_labels=int(max_labels)))
            else:
                methods.append(Method(*common))
    if len(methods) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS} rows in {CSV_PATH.name}, "
            f"got {len(methods)}."
        )
    return methods


def find_landmarks(plotted: Sequence[SizedMethod]) -> Landmarks:
    """Finds the methods that the background and the labels refer to.

    Args:
        plotted: The methods with a known max L.

    Returns:
        The landmark methods.
    """
    by_key = {method.key: method for method in plotted}
    return Landmarks(
        top_cluster=tuple(
            method for method in plotted if method.max_labels == TOP_CLUSTER_L
        ),
        first_tree_dist=max(
            (method for method in plotted if method.tree_dist),
            key=lambda method: method.max_labels,
        ),
        nearest=by_key[NEAREST_KEY],
    )


def report_checks(
    methods: Sequence[Method],
    plotted: Sequence[SizedMethod],
    landmarks: Landmarks,
) -> None:
    """Prints the counts behind the labels and verifies the empty region.

    Args:
        methods: All rows of the table.
        plotted: The methods with a known max L.
        landmarks: The landmark methods.

    Raises:
        ValueError: If a method falls into the region labelled as empty.
    """
    by_role = {
        role: sum(1 for method in methods if method.role == role)
        for role in ROLES
    }
    missing = [
        method for method in methods if not isinstance(method, SizedMethod)
    ]
    # The self-refutation criterion of the specification.
    spec_matches = [
        method
        for method in plotted
        if method.tree_dist
        and method.multilabel
        and method.partition_pipeline
        and method.max_labels >= EXTREME_THRESHOLD
    ]
    # The condition of the dashed region on the plot.
    region_matches = [
        method
        for method in plotted
        if method.role in (2, 3)
        and method.tree_dist
        and method.partition_pipeline
        and method.max_labels >= EXTREME_THRESHOLD
    ]
    first = landmarks.first_tree_dist
    print("R distribution:", by_role)
    print("rows with missing max_L:", [method.key for method in missing])
    print("filter tree_dist∧multilabel∧pipeline∧L>=1e5 →", len(spec_matches))
    print("box filter R∈{2,3}∧tree_dist∧pipeline∧L>=1e5 →", len(region_matches))
    print(
        "top cluster (L=2 812 281):",
        [
            (method.key, method.role, method.partition_pipeline)
            for method in landmarks.top_cluster
        ],
    )
    print("first tree_dist=True row by L:", first.key, first.max_labels)
    if spec_matches or region_matches:
        keys = sorted({method.key for method in spec_matches + region_matches})
        raise ValueError(
            f"The region labelled as empty contains methods: {keys}."
        )


def configure_matplotlib() -> None:
    """Selects the Agg backend and applies the typography of the figure."""
    matplotlib.use("Agg")
    matplotlib.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "mathtext.fontset": "dejavusans",
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "ytick.minor.width": 0.4,
        }
    )


def inches_to_roles(inches: float) -> float:
    """Converts a horizontal length in inches to units of the X axis.

    Args:
        inches: Length in inches.

    Returns:
        The same length in units of the role axis.
    """
    return inches / INCH_PER_ROLE


def find_free_offset(
    y: float,
    placed: Sequence[tuple[float, float]],
    min_sep: float,
    prefer: Literal["left", "right"],
) -> float:
    """Finds the offset closest to zero that clears the placed points.

    Args:
        y: Vertical coordinate of the new point, in inches.
        placed: Pairs (offset, y) of the points placed so far, in inches.
        min_sep: Minimal distance between marker centres, in inches.
        prefer: Side that is tried first at every distance from the centre.

    Returns:
        The horizontal offset of the new point, in inches.
    """
    step = 0
    while True:
        if step == 0:
            candidates = [0.0]
        else:
            candidates = [step * BEESWARM_STEP_IN, -step * BEESWARM_STEP_IN]
        if prefer == "left" and step:
            candidates = candidates[::-1]
        for candidate in candidates:
            if all(
                abs(y - placed_y) >= min_sep
                or abs(candidate - placed_offset) >= min_sep
                for placed_offset, placed_y in placed
            ):
                return candidate
        step += 1


def beeswarm(
    points: Sequence[tuple[str, float]],
    min_sep: float,
    prefer: Literal["left", "right"] = "right",
    fixed: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Computes a deterministic horizontal jitter within one category.

    Pinned points are placed first and the others follow from top to bottom.
    A point is clear of another one when they are at least min_sep apart
    horizontally or vertically.

    Args:
        points: Pairs (key, y) with the vertical coordinate in inches.
        min_sep: Minimal distance between marker centres, in inches.
        prefer: Side that is tried first when a point leaves the centre.
        fixed: Forced offsets of pinned points, in inches, by key.

    Returns:
        The horizontal offset of every point, in inches, by key.
    """
    fixed = fixed or {}
    placed: list[tuple[float, float]] = []
    offsets: dict[str, float] = {}
    order = sorted(points, key=lambda point: (point[0] not in fixed, -point[1]))
    for key, y in order:
        if key in fixed:
            offset = fixed[key]
        else:
            offset = find_free_offset(y, placed, min_sep, prefer)
        placed.append((offset, y))
        offsets[key] = offset
    return offsets


def compute_x_positions(plotted: Sequence[SizedMethod]) -> dict[str, float]:
    """Places the markers of every role with a beeswarm jitter.

    Args:
        plotted: The methods with a known max L.

    Returns:
        The x coordinate of every method, in units of the X axis, by key.
    """
    x_by_key: dict[str, float] = {}
    for role in ROLES:
        points = [
            (method.key, math.log10(method.max_labels) * INCH_PER_DECADE)
            for method in plotted
            if method.role == role
        ]
        offsets = beeswarm(
            points,
            MIN_SEP_IN,
            prefer="right",
            fixed=PINNED_OFFSETS_IN if role == 3 else None,
        )
        for key, offset in offsets.items():
            x_by_key[key] = role + inches_to_roles(offset)
    return x_by_key


def create_axes(journal: bool) -> tuple[Figure, Axes]:
    """Creates the figure and its axes with scales, ticks and axis labels.

    Args:
        journal: Whether the variant for the journal version is drawn.

    Returns:
        The figure and its only axes.
    """
    fig = plt.figure(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN))
    ax = fig.add_axes(
        (
            AX_LEFT_IN / FIG_WIDTH_IN,
            AX_BOTTOM_IN / FIG_HEIGHT_IN,
            AX_WIDTH_IN / FIG_WIDTH_IN,
            AX_HEIGHT_IN / FIG_HEIGHT_IN,
        )
    )
    ax.set_xlim(X_MIN, X_MAX)
    ax.set_yscale("log")
    ax.set_ylim(10**Y_MIN_LOG, 10**Y_MAX_LOG)
    ax.set_xticks(list(ROLES))
    ax.set_xticklabels([str(role) for role in ROLES])
    ax.set_yticks([10**k for k in range(2, 8)])
    ax.tick_params(axis="both", which="major", length=2.5, pad=2)
    ax.tick_params(axis="y", which="minor", length=1.5)
    ax.set_xlabel("роль структури $R$", labelpad=2)
    # The journal version uses the notation of its caption.
    ax.set_ylabel("$L_{\\max}$" if journal else "max $L$", labelpad=2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return fig, ax


def draw_background(
    ax: Axes, x_by_key: Mapping[str, float], landmarks: Landmarks
) -> None:
    """Draws the threshold line, the empty region and the gap diagonal.

    Args:
        ax: Axes of the map.
        x_by_key: The x coordinate of every plotted method by key.
        landmarks: The landmark methods.
    """
    ax.axhline(
        EXTREME_THRESHOLD, color=GREY, lw=0.8, ls=(0, (4, 2.5)), zorder=1
    )
    region = Rectangle(
        (REGION_X0, EXTREME_THRESHOLD),
        REGION_X1 - REGION_X0,
        10**Y_MAX_LOG - EXTREME_THRESHOLD,
        fill=False,
        ec=GREY,
        lw=0.8,
        ls=(0, (2.2, 1.6)),
        zorder=1,
    )
    ax.add_patch(region)

    # The falling dotted diagonal runs from the top cluster (the pair with
    # R = 2 at L = 2 812 281) to the largest method with tree_dist = True
    # (ramzi2022hierarchical).
    top_r2 = [
        method.key for method in landmarks.top_cluster if method.role == 2
    ]
    x_top = sum(x_by_key[key] for key in top_r2) / len(top_r2)
    first = landmarks.first_tree_dist
    ax.plot(
        [x_top, x_by_key[first.key]],
        [TOP_CLUSTER_L, first.max_labels],
        color=GREY,
        lw=0.8,
        ls=DOTTED,
        zorder=1,
    )


def draw_markers(
    ax: Axes, plotted: Sequence[SizedMethod], x_by_key: Mapping[str, float]
) -> None:
    """Draws one marker per method.

    Args:
        ax: Axes of the map.
        plotted: The methods with a known max L.
        x_by_key: The x coordinate of every plotted method by key.
    """
    for method in plotted:
        color = MODALITY_COLORS[method.modality]
        ax.scatter(
            [x_by_key[method.key]],
            [method.max_labels],
            marker="s" if method.partition_pipeline else "o",
            s=MARKER_PT**2,
            facecolors=color if method.tree_dist else "white",
            edgecolors=color,
            linewidths=EDGE_WIDTH,
            zorder=3,
            linestyles=UNSTATED_EDGE if method.modality == "" else "solid",
        )


def draw_text_line(
    ax: Axes, x: float, y_log: float, text: str, ha: str = "left"
) -> None:
    """Writes one line of a label inside the plot.

    Args:
        ax: Axes of the map.
        x: Horizontal anchor in units of the X axis.
        y_log: Vertical centre of the line as a decimal logarithm of L.
        text: The line.
        ha: Horizontal alignment of the line at the anchor.
    """
    ax.text(
        x, 10**y_log, text, fontsize=ANNOTATION_PT, ha=ha, va="center", zorder=5
    )


def draw_threshold_label(ax: Axes, journal: bool) -> None:
    """Labels the extremeness threshold.

    The label sits on the right above the line, where the column R = 4 is
    empty.

    Args:
        ax: Axes of the map.
        journal: Whether the variant for the journal version is drawn.
    """
    lines = ["поріг", "екстремальності"] + ([] if journal else ["(§3.5)"])
    x = X_MAX - inches_to_roles(0.02)
    for i, line in enumerate(lines):
        steps_above = 0.65 + (len(lines) - 1 - i)
        y_log = EXTREME_THRESHOLD_LOG + LINE_STEP_DEC * steps_above
        draw_text_line(ax, x, y_log, line, ha="right")


def draw_region_label(ax: Axes, journal: bool) -> None:
    """Labels the empty region in its upper left corner.

    Args:
        ax: Axes of the map.
        journal: Whether the variant for the journal version is drawn.
    """
    x = REGION_X0 + inches_to_roles(0.04)
    draw_text_line(ax, x, Y_MAX_LOG - LINE_STEP_DEC * 0.7, "$d_T$ + конвеєр:")
    draw_text_line(
        ax,
        x,
        Y_MAX_LOG - LINE_STEP_DEC * 1.7,
        "0 методів" if journal else "0 методів (§8.4)",
    )


def draw_cluster_label(
    ax: Axes, x_by_key: Mapping[str, float], landmarks: Landmarks
) -> None:
    """Labels the top cluster.

    The label stands in the column R = 4 and a leader line connects it to the
    pair of markers with R = 3.

    Args:
        ax: Axes of the map.
        x_by_key: The x coordinate of every plotted method by key.
        landmarks: The landmark methods.
    """
    lines = ["PLT-гібриди", "з покриттям —", "$d_T$ не", "використано"]
    y_top = Y_MAX_LOG - LINE_STEP_DEC * 0.7
    x = REGION_X1 + inches_to_roles(0.05)
    for i, line in enumerate(lines):
        draw_text_line(ax, x, y_top - LINE_STEP_DEC * i, line)
    x_r3 = max(
        x_by_key[method.key]
        for method in landmarks.top_cluster
        if method.role == 3
    )
    ax.plot(
        [
            REGION_X1 + inches_to_roles(0.03),
            x_r3 + inches_to_roles(MARKER_RADIUS_IN + 0.01),
        ],
        [10 ** (y_top - LINE_STEP_DEC * 1.5), TOP_CLUSTER_L],
        color=GREY,
        lw=0.6,
        zorder=2,
    )


def draw_nearest_label(
    ax: Axes, x_by_key: Mapping[str, float], landmarks: Landmarks
) -> None:
    """Draws the arrow from the empty region to the nearest method.

    The arrow starts in the lower left corner of the region. The label goes
    to the right of and below the marker: the pocket between the columns
    R = 1 and R = 2 under the threshold 10^5 is empty.

    Args:
        ax: Axes of the map.
        x_by_key: The x coordinate of every plotted method by key.
        landmarks: The landmark methods.
    """
    nearest = landmarks.nearest
    x_marker = x_by_key[nearest.key]
    arrow = FancyArrowPatch(
        (REGION_X0 + inches_to_roles(0.03), 10**EXTREME_THRESHOLD_LOG),
        (x_marker, nearest.max_labels),
        arrowstyle="-|>",
        mutation_scale=6,
        color=GREY,
        lw=0.7,
        shrinkA=0,
        shrinkB=MARKER_PT / 2 + 1.5,
        zorder=2,
    )
    ax.add_patch(arrow)

    lines = ["найближче: $d_T$", "+ мультимітка", "+ конвеєр"]
    x_label = x_marker + inches_to_roles(MARKER_RADIUS_IN + 0.05)
    y_marker = math.log10(nearest.max_labels)
    for i, line in enumerate(lines):
        draw_text_line(ax, x_label, y_marker - LINE_STEP_DEC * (1.0 + i), line)


def legend_marker(marker: str, face: str, label: str) -> Line2D:
    """Creates a black marker handle for the legend of fill and shape.

    Args:
        marker: Marker symbol.
        face: Face colour of the marker.
        label: Legend text.

    Returns:
        The legend handle.
    """
    return Line2D(
        [],
        [],
        marker=marker,
        mfc=face,
        label=label,
        ls="none",
        ms=MARKER_PT,
        mec="black",
        mew=EDGE_WIDTH,
    )


def draw_legends(fig: Figure, ax: Axes, journal: bool) -> None:
    """Draws the legend of fill and shape and the colour key.

    Args:
        fig: The figure, which carries the colour key under the axes.
        ax: Axes of the map, which carry the legend of fill and shape.
        journal: Whether the variant for the journal version is drawn.
    """
    marker_handles = [
        legend_marker("o", "black", "$d_T$: так"),
        legend_marker("o", "white", "$d_T$: ні"),
        legend_marker("s", "white", "конвеєр: так"),
        legend_marker("o", "white", "конвеєр: ні"),
        Line2D(
            [],
            [],
            color=GREY,
            lw=0.8,
            ls=DOTTED,
            label="розрив" if journal else "розрив\n(§8.2, §8.4)",
        ),
    ]
    marker_legend = ax.legend(
        handles=marker_handles,
        loc="lower left",
        bbox_to_anchor=(0.005, 0.012),
        frameon=False,
        handlelength=1.0,
        handletextpad=0.4,
        labelspacing=0.35,
        borderpad=0.2,
        borderaxespad=0.0,
    )
    ax.add_artist(marker_legend)

    # The colour key shows hollow circles with an edge in the colour of the
    # modality, because the colour encodes the edge only.
    color_handles = [
        ax.scatter(
            [],
            [],
            marker="o",
            s=MARKER_PT**2,
            facecolors="white",
            edgecolors=MODALITY_COLORS[modality],
            linewidths=1.3,
            label=MODALITY_LABELS[modality],
            linestyles=UNSTATED_EDGE if modality == "" else "solid",
        )
        for modality in MODALITY_ORDER
    ]
    fig.legend(
        handles=color_handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.0),
        handlelength=0.9,
        handletextpad=0.35,
        columnspacing=0.9,
        borderpad=0.1,
        borderaxespad=0.1,
    )


def report_canvas_fit(fig: Figure) -> None:
    """Reports the tight bounding box and warns when content is clipped.

    Args:
        fig: The drawn figure.
    """
    bbox = fig.get_tightbbox()
    print(
        f"tight bbox (in): x {bbox.x0:.3f}..{bbox.x1:.3f}, "
        f"y {bbox.y0:.3f}..{bbox.y1:.3f}"
        f"  (canvas {FIG_WIDTH_IN} × {FIG_HEIGHT_IN})"
    )
    if (
        bbox.x0 < -0.005
        or bbox.y0 < -0.005
        or bbox.x1 > FIG_WIDTH_IN + 0.005
        or bbox.y1 > FIG_HEIGHT_IN + 0.005
    ):
        print(
            "WARNING: content exceeds the canvas — clipped text!",
            file=sys.stderr,
        )


def find_overlaps(
    fig: Figure,
    ax: Axes,
    plotted: Sequence[SizedMethod],
    x_by_key: Mapping[str, float],
) -> list[tuple[str, str]]:
    """Finds labels that overlap each other or a marker.

    Args:
        fig: The drawn figure.
        ax: Axes of the map.
        plotted: The methods with a known max L.
        x_by_key: The x coordinate of every plotted method by key.

    Returns:
        Pairs of overlapping items: two label texts, or a method key and a
        label text.
    """
    labels = [(text, text.get_window_extent()) for text in ax.texts]
    overlaps = [
        (text_a.get_text(), text_b.get_text())
        for (text_a, box_a), (text_b, box_b) in itertools.combinations(
            labels, 2
        )
        if box_a.overlaps(box_b)
    ]
    radius_px = MARKER_RADIUS_IN * fig.dpi
    for method in plotted:
        px, py = ax.transData.transform(
            (x_by_key[method.key], method.max_labels)
        )
        for text, box in labels:
            near_x = box.x0 - radius_px <= px <= box.x1 + radius_px
            near_y = box.y0 - radius_px <= py <= box.y1 + radius_px
            if near_x and near_y:
                overlaps.append((method.key, text.get_text()))
    return overlaps


def save_outputs(fig: Figure, journal: bool) -> None:
    """Writes the figure and, for the main variant, its caption and width.

    Args:
        fig: The drawn figure.
        journal: Whether the variant for the journal version is saved.
    """
    if journal:
        JOURNAL_PDF.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(JOURNAL_PDF)
        print("written:", JOURNAL_PDF)
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{FIG_NAME}.pdf")
    fig.savefig(OUT_DIR / f"{FIG_NAME}.png", dpi=300)
    (OUT_DIR / f"{FIG_NAME}.width.txt").write_text("single\n", encoding="utf-8")
    (OUT_DIR / f"{FIG_NAME}.caption.txt").write_text(
        CAPTION + "\n", encoding="utf-8"
    )
    print("caption words:", len(CAPTION.split()))
    print("written:", OUT_DIR / f"{FIG_NAME}.pdf")


def main() -> None:
    """Draws Fig. 8 and writes its output files."""
    journal = os.environ.get(VARIANT_ENV) == JOURNAL_VARIANT
    configure_matplotlib()

    methods = load_methods()
    plotted = [method for method in methods if isinstance(method, SizedMethod)]
    landmarks = find_landmarks(plotted)
    report_checks(methods, plotted, landmarks)

    fig, ax = create_axes(journal)
    x_by_key = compute_x_positions(plotted)
    draw_background(ax, x_by_key, landmarks)
    draw_markers(ax, plotted, x_by_key)
    draw_threshold_label(ax, journal)
    draw_region_label(ax, journal)
    draw_cluster_label(ax, x_by_key, landmarks)
    draw_nearest_label(ax, x_by_key, landmarks)
    draw_legends(fig, ax, journal)

    # The layout checks need a drawn figure: nothing may be clipped by the
    # canvas, and no label may overlap another label or a marker.
    fig.canvas.draw()
    report_canvas_fit(fig)
    overlaps = find_overlaps(fig, ax, plotted, x_by_key)
    print("overlaps:", overlaps if overlaps else "none")

    save_outputs(fig, journal)


if __name__ == "__main__":
    main()
