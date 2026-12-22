"""Draws figure 7: the unified XMC pipeline and where structure intervenes.

The upper tier is a block diagram of the four stages that XMC methods share:
encoder, index (a covering tree or an ANN graph), candidate shortlist and
ranking. The lower tier has one lane for each of the seven method families
of article sections 7.1-7.7: a marker and a bracket show at which stages the
family brings in the structure of the label space, and a second line gives
the <P, G, R> values and the representative methods of the family. A footer
contrasts the inference cost of a tree index with that of an ANN graph. The
diagram is drawn with matplotlib patches only, without a graph layout
engine.

Input:
    article/tables/preview/T6_concept_matrix.csv (columns P, G, R, W and
    hybrid for every method key). The file is not stored in the repository;
    scripts/build_tables.py generates it.

The inference formulas in the footer are literals: they are the ones that
the figure specification of the unpublished full article quotes with the
addresses of the method cards (see the comment next to them). The same
formulas are listed in T7_complexity.csv, which this script does not read.

Outputs, written to article/figures/out/ (created when missing):
    fig07.pdf, fig07.png, fig07.caption.txt, fig07.width.txt

Before saving, the script checks the layout for clipped, overlapping and
overflowing text and prints the result.

Run from the repository root (input and output paths are resolved from the
project root, not from the working directory):
    uv run python scripts/figures/fig07.py
"""

from collections.abc import Iterable, Mapping, Sequence
import csv
import itertools
import os
from pathlib import Path
import sys
from typing import NamedTuple, TypeAlias

import matplotlib
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.transforms import Bbox

LineStyle: TypeAlias = str | tuple[int, tuple[int, int]]

# The root is derived with os.path.abspath rather than Path.resolve, because
# abspath keeps symbolic links: the output folder is then printed exactly as
# the script was reached.
ROOT = Path(os.path.abspath(__file__)).parents[2]
T6_PATH = ROOT / "article" / "tables" / "preview" / "T6_concept_matrix.csv"
OUT_DIR = ROOT / "article" / "figures" / "out"
FIG_NAME = "fig07"

FONT_SIZE = 7  # Smallest text of the figure, in points.
TITLE_FONT_SIZE = 7.5  # Stage titles (bold), in points.
DASHES: LineStyle = (0, (3, 2))

# Representative methods of the families: bibliography key and the method
# name as the figure specification words it.
METHOD_NAMES = {
    "babbar2017dismec": "DiSMEC",
    "yen2016pdsparse": "PD-Sparse",
    "qaraei2021convex": "ProXML",
    "yu2014leml": "LEML",
    "guo2019glas": "GLaS",
    "prabhu2018parabel": "Parabel",
    "yu2022pecos": "PECOS",
    "zhang2021xrtransformer": "XR-Transformer",
    "gupta2022elias": "ELIAS",
    "you2019attentionxml": "AttentionXML",
    "kharbanda2022cascadexml": "CascadeXML",
    "mittal2021decaf": "DECAF",
    "mittal2021eclare": "ECLARE",
    "saini2021galaxc": "GalaXC",
    "jain2019slice": "Slice",
    "dahiya2023ngame": "NGAME",
    "dahiya2021siamesexml": "SiameseXML",
    "mehta2024astra": "ASTRA",
    "jung2023xlgen": "XLGen-MCG",
    "ostapuk2024hector": "HECTOR",
    "chen2025hmg": "HMG",
}

# Canonical display order of the categorical values of P and G.
P_ORDER = ("none", "disjoint", "overlapping", "learned-index")
G_ORDER = ("none", "given-taxonomy", "learned")

# All lengths and coordinates below are in inches; the axes use inches as
# data units and y grows upward.
WIDTH_IN = 7.0
HEIGHT_IN = 4.45
LANE_LABEL_WIDTH = 1.34  # Width of the column of lane labels.
RIGHT_EDGE_X = WIDTH_IN - 0.03
STAGE_COLUMN_WIDTH = (RIGHT_EDGE_X - LANE_LABEL_WIDTH) / 4.0
# Centres of the columns of stages 1 to 4.
STAGE_X = tuple(
    LANE_LABEL_WIDTH + STAGE_COLUMN_WIDTH * (i + 0.5) for i in range(4)
)
BOX_WIDTH = 1.36  # Width of every stage box.
PAIR_TOP_Y = HEIGHT_IN - 0.27  # Top of the pair of stage 2 boxes.
PAIR_BOX_HEIGHT = 0.40  # Height of each stage 2 box.
PAIR_GAP = 0.10
PAIR_HEIGHT = 2 * PAIR_BOX_HEIGHT + PAIR_GAP
STAGE_MID_Y = PAIR_TOP_Y - PAIR_HEIGHT / 2.0
BOX_HEIGHT = 0.56  # Height of the boxes of stages 1, 3 and 4.
TREE_BOX_Y = PAIR_TOP_Y - PAIR_BOX_HEIGHT / 2.0
ANN_BOX_Y = PAIR_TOP_Y - PAIR_BOX_HEIGHT - PAIR_GAP - PAIR_BOX_HEIGHT / 2.0
BYPASS_ROUTE_Y = PAIR_TOP_Y - PAIR_HEIGHT - 0.11
LANE_HEADER_Y = BYPASS_ROUTE_Y - 0.23
LANE_PITCH = 0.32

# Sources of the formulas: lit/cards/prabhu2018parabel.md, section 3.5, p. 7;
# lit/cards/yu2022pecos.md, section 3.1, p. 15; docs/spec-oglyad-article.md,
# section 2 (the observation labelled P2 there, in Cyrillic letters);
# lit/cards/jain2019slice.md, section 3; lit/cards/dahiya2023ngame.md,
# Appendix D; lit/cards/dahiya2021siamesexml.md, section 4, p. 6. All of
# them are also listed in T7_complexity.csv (column `inference`).
FOOTER_LINES = (
    (
        "Вивід (Табл. 7). Дерево-індекс: Parabel "
        "$O(TP\\hat{D}k\\log L + TP\\hat{D}M)$, "
        "PECOS/XR-Linear $O(\\log L \\times b \\times T_h)$; загальна форма "
        "$\\mathrm{cost}_{\\mathrm{nav}}=\\Theta(m\\log_b L)$,"
    ),
    (
        "де перекриття $m$ і розгалуження $b$ входять явно. "
        "ANN-граф: Slice $O(D\\log L)$, NGAME $O(b + D\\log L)$, "
        "SiameseXML $O(D^2 + D\\log L)$ —"
    ),
    (
        "аналога $m$ немає: сублінійність походить від геометрії наближеного "
        "графа сусідів, а не від перекриття частин (§7.8)."
    ),
)

CAPTION = (
    "Уніфікований конвеєр XMC (кодувальник $g$ → індекс $\\mathcal{I}$: "
    "дерево або ANN-граф → список кандидатів $S(x)$ → ранжування $s(x,l)$) "
    "і точки, де кожне з семи сімейств §7.1–7.7 залучає структуру "
    "$\\langle P,G,R\\rangle$ (представники — за Табл. 6); "
    "порівняння вартості виводу дерева й ANN — за Табл. 7."
)


class Bracket(NamedTuple):
    """Span of stages that the structure of a family covers.

    Attributes:
        first_stage: Number of the first stage under the bracket (1 to 4).
        last_stage: Number of the last stage under the bracket (1 to 4).
        style: "solid" when the index is part of the loss function, "dashed"
            when the index stays outside of it.
    """

    first_stage: int
    last_stage: int
    style: str


class Family(NamedTuple):
    """A family of methods and the way its lane shows it.

    Attributes:
        section: Number of the article section on the family.
        name: Short name of the family.
        keys: Bibliography keys of the representative methods.
        intervention: Text on the lane that says where the structure enters.
        marker_stage: Number of the stage (1 to 4) that carries the marker.
        bracket: Stages spanned by the structure, or None for no bracket.
        marker: Glyph of the marker.
        color: Colour of the marker, the bracket and the section number.
        summary_mode: Kind of the summary line, see structure_summary().
    """

    section: str
    name: str
    keys: tuple[str, ...]
    intervention: str
    marker_stage: int
    bracket: Bracket | None
    marker: str
    color: str
    summary_mode: str


# The colours are the colour-blind-safe Okabe-Ito palette without yellow;
# the markers differ so that the lanes stay distinct in greyscale.
FAMILIES = (
    Family(
        section="7.1",
        name="розріджений OvA",
        keys=("babbar2017dismec", "yen2016pdsparse", "qaraei2021convex"),
        intervention="ніде: стадія 2 порожня, стадія 4 оцінює всі $\\ell$",
        marker_stage=2,
        bracket=None,
        marker="x",
        color="#4d4d4d",
        summary_mode="pgr",
    ),
    Family(
        section="7.2",
        name="вбудовування",
        keys=("yu2014leml", "guo2019glas"),
        intervention=(
            "у представлення: стадія 1 $\\to$ 4 напряму, без явного індексу"
        ),
        marker_stage=1,
        bracket=None,
        marker="o",
        color="#E69F00",
        summary_mode="pgr",
    ),
    Family(
        section="7.3",
        name="дерева/покриття",
        keys=(
            "prabhu2018parabel",
            "yu2022pecos",
            "zhang2021xrtransformer",
            "gupta2022elias",
        ),
        intervention="у ціль матчера стадії 4 — індекс і функція втрат злиті",
        marker_stage=4,
        bracket=Bracket(2, 4, "solid"),
        marker="s",
        color="#0072B2",
        summary_mode="pgr",
    ),
    Family(
        section="7.4",
        name="глибокі з увагою",
        keys=("you2019attentionxml", "kharbanda2022cascadexml"),
        intervention=(
            "у сам шар кодувальника: рівень дерева $\\equiv$ шар/модель"
        ),
        marker_stage=1,
        bracket=Bracket(2, 4, "solid"),
        marker="D",
        color="#56B4E9",
        summary_mode="pgr",
    ),
    Family(
        section="7.5",
        name="ознаки міток",
        keys=("mittal2021decaf", "mittal2021eclare", "saini2021galaxc"),
        intervention=(
            "у вхід ранжувальника стадії 4: текст мітки як ознака, "
            "не структура"
        ),
        marker_stage=4,
        bracket=None,
        marker="^",
        color="#009E73",
        summary_mode="w",
    ),
    Family(
        section="7.6",
        name="щільний пошук/ANN",
        keys=(
            "jain2019slice",
            "dahiya2023ngame",
            "dahiya2021siamesexml",
            "mehta2024astra",
        ),
        intervention=(
            "лише в індекс і кандидати стадій 2–3, поза функцією втрат"
        ),
        marker_stage=2,
        bracket=Bracket(2, 3, "dashed"),
        marker="v",
        color="#D55E00",
        summary_mode="pgr",
    ),
    Family(
        section="7.7",
        name="генеративні/LLM",
        keys=("jung2023xlgen", "ostapuk2024hector", "chen2025hmg"),
        intervention=(
            "у декодувальник: один прохід замість стадій 2–4, "
            "структура = вихід або маска"
        ),
        marker_stage=4,
        bracket=Bracket(2, 4, "solid"),
        marker="P",
        color="#CC79A7",
        summary_mode="r77",
    ),
)


class StageBox(NamedTuple):
    """A stage box and its texts, kept for the layout check.

    Attributes:
        x_centre: X coordinate of the centre of the box.
        y_centre: Y coordinate of the centre of the box.
        width: Width of the box.
        height: Height of the box.
        texts: Title and text lines inside the box.
    """

    x_centre: float
    y_centre: float
    width: float
    height: float
    texts: list[Text]


def configure_matplotlib() -> None:
    """Selects the non-interactive backend and sets the typography."""
    matplotlib.use("Agg")
    # The typography is a hard constraint of the figure brief.
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "dejavusans",
        }
    )


def load_concept_matrix() -> dict[str, dict[str, str]]:
    """Loads the concept matrix.

    Returns:
        The rows of the table, keyed by the bibliography key of the method.
    """
    with T6_PATH.open(newline="", encoding="utf-8") as csv_file:
        return {row["key"]: row for row in csv.DictReader(csv_file)}


def require_rows(rows: Mapping[str, Mapping[str, str]]) -> None:
    """Exits with a message if a representative method is not in the table.

    Args:
        rows: Rows of the concept matrix, keyed by method.

    Raises:
        SystemExit: If the table has no row for a representative method.
    """
    for family in FAMILIES:
        for key in family.keys:
            if key not in rows:
                sys.exit(f"missing T6 row: {key}")


def report_hybrid_flags(rows: Mapping[str, Mapping[str, str]]) -> None:
    """Prints the hybrid flag of every representative method.

    Item 2 of the checklist in the figure specification asks for the flags;
    they go to the console, not onto the figure.

    Args:
        rows: Rows of the concept matrix, keyed by method.
    """
    for family in FAMILIES:
        flags = ", ".join(
            f"{METHOD_NAMES[key]}={rows[key]['hybrid']}" for key in family.keys
        )
        print(f"§{family.section} hybrid: {flags}")


def joined(values: Iterable[str], order: Sequence[str]) -> str:
    """Joins the distinct values with slashes in the canonical order.

    Args:
        values: Values to join; duplicates are dropped.
        order: Canonical order; values that are not listed in it come last.

    Returns:
        The distinct values, separated by slashes.
    """
    distinct = sorted(
        set(values),
        key=lambda value: order.index(value) if value in order else 99,
    )
    return "/".join(distinct)


def structure_summary(
    rows: Mapping[str, Mapping[str, str]], keys: Sequence[str], mode: str
) -> str:
    """Builds the summary of a family strictly from rows of the table.

    Args:
        rows: Rows of the concept matrix, keyed by method.
        keys: Keys of the representative methods of the family.
        mode: "pgr" for the triple <P, G, R>; "w" for the values of W
            (section 7.5, where the axis W is the point and P is arbitrary);
            "r77" for the values of R with the reading that the figure
            specification gives to each of them (section 7.7).

    Returns:
        The summary as matplotlib mathtext.

    Raises:
        ValueError: If the mode is unknown.
    """
    p_values = [rows[key]["P"] for key in keys]
    g_values = [rows[key]["G"] for key in keys]
    r_values = sorted({int(rows[key]["R"]) for key in keys})
    w_values = sorted({rows[key]["W"] for key in keys})
    if mode == "pgr":
        r_text = "/".join(str(value) for value in r_values)
        return (
            f"$\\langle${joined(p_values, P_ORDER)}, "
            f"{joined(g_values, G_ORDER)}, {r_text}$\\rangle$"
        )
    if mode == "w":
        return (
            f"$W$ = {'/'.join(w_values)}, "
            f"$P$ довільне ({joined(p_values, P_ORDER)})"
        )
    if mode == "r77":
        readings = {2: "маска рівня", 4: "шлях/кластер-префікс"}
        return " або ".join(
            f"$R={value}$ ({readings.get(value, '')})" for value in r_values
        )
    raise ValueError(mode)


def create_canvas() -> tuple[Figure, Axes]:
    """Creates the figure and axes that use inches as data units.

    Returns:
        The figure and its only axes.
    """
    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, WIDTH_IN)
    ax.set_ylim(0, HEIGHT_IN)
    ax.axis("off")
    return fig, ax


def draw_stage_box(
    ax: Axes,
    x_centre: float,
    y_centre: float,
    height: float,
    title: str,
    lines: Sequence[str],
) -> StageBox:
    """Draws a stage box with a bold title and centred text lines.

    Args:
        ax: Axes to draw on.
        x_centre: X coordinate of the centre of the box.
        y_centre: Y coordinate of the centre of the box.
        height: Height of the box.
        title: Title of the stage.
        lines: Text lines under the title.

    Returns:
        The geometry and the texts of the box.
    """
    ax.add_patch(
        FancyBboxPatch(
            (x_centre - BOX_WIDTH / 2, y_centre - height / 2),
            BOX_WIDTH,
            height,
            boxstyle="round,pad=0,rounding_size=0.06",
            lw=0.9,
            ec="black",
            fc="#f4f4f4",
            zorder=2,
        )
    )
    step = 0.13
    y_title = y_centre + (len(lines) * step) / 2.0
    texts = [
        ax.text(
            x_centre,
            y_title,
            title,
            ha="center",
            va="center",
            fontsize=TITLE_FONT_SIZE,
            fontweight="bold",
            zorder=3,
        )
    ]
    for i, line in enumerate(lines):
        texts.append(
            ax.text(
                x_centre,
                y_title - step * (i + 1),
                line,
                ha="center",
                va="center",
                fontsize=FONT_SIZE,
                zorder=3,
            )
        )
    return StageBox(x_centre, y_centre, BOX_WIDTH, height, texts)


def draw_stage_boxes(ax: Axes) -> list[StageBox]:
    """Draws the boxes of the four stages; stage 2 is a pair of boxes.

    Args:
        ax: Axes to draw on.

    Returns:
        The boxes in drawing order.
    """
    return [
        draw_stage_box(
            ax,
            STAGE_X[0],
            STAGE_MID_Y,
            BOX_HEIGHT,
            "1. Кодувальник $g$",
            (
                "$\\mathcal{X}\\to\\mathbb{R}^{D}$ (TF-IDF) або",
                "$\\mathbb{R}^{D_{\\mathrm{e}}}$ (трансформер, LLM)",
            ),
        ),
        draw_stage_box(
            ax,
            STAGE_X[1],
            TREE_BOX_Y,
            PAIR_BOX_HEIGHT,
            "2[а] Дерево покриття",
            ("$\\mathcal{I}$: $K$ частин $C_j$; $b$, $d$",),
        ),
        draw_stage_box(
            ax,
            STAGE_X[1],
            ANN_BOX_Y,
            PAIR_BOX_HEIGHT,
            "2[б] ANN-граф",
            ("$\\mathcal{I}$: HNSW/MIPS серед міток",),
        ),
        draw_stage_box(
            ax,
            STAGE_X[2],
            STAGE_MID_Y,
            BOX_HEIGHT,
            "3. Кандидати $S(x)$",
            ("$|S(x)| = k' \\ll L$", "навігація [а] / пошук [б]"),
        ),
        draw_stage_box(
            ax,
            STAGE_X[3],
            STAGE_MID_Y,
            BOX_HEIGHT,
            "4. Ранжування $s(x,\\ell)$",
            ("фінальний бал", "лише для $\\ell \\in S(x)$"),
        ),
    ]


def add_arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    rad: float = 0.0,
    linestyle: LineStyle = "-",
    line_width: float = 0.9,
    color: str = "black",
) -> None:
    """Adds an arrow with a filled head.

    Args:
        ax: Axes to draw on.
        start: Tail of the arrow.
        end: Tip of the arrow.
        rad: Curvature of the arrow (the rad of the arc3 connection style).
        linestyle: Line style of the shaft.
        line_width: Line width in points.
        color: Colour of the arrow.
    """
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=7,
            lw=line_width,
            color=color,
            ls=linestyle,
            connectionstyle=f"arc3,rad={rad:.3f}",
            shrinkA=0,
            shrinkB=0,
            zorder=4,
        )
    )


def draw_stage_arrows(ax: Axes) -> None:
    """Draws the arrows between the stages.

    The flow forks into the two boxes of stage 2 and merges again into the
    shortlist.

    Args:
        ax: Axes to draw on.
    """
    half = BOX_WIDTH / 2
    add_arrow(
        ax,
        (STAGE_X[0] + half, STAGE_MID_Y),
        (STAGE_X[1] - half, TREE_BOX_Y),
        rad=-0.18,
    )
    add_arrow(
        ax,
        (STAGE_X[0] + half, STAGE_MID_Y),
        (STAGE_X[1] - half, ANN_BOX_Y),
        rad=0.18,
    )
    add_arrow(
        ax,
        (STAGE_X[1] + half, TREE_BOX_Y),
        (STAGE_X[2] - half, STAGE_MID_Y),
        rad=0.18,
    )
    add_arrow(
        ax,
        (STAGE_X[1] + half, ANN_BOX_Y),
        (STAGE_X[2] - half, STAGE_MID_Y),
        rad=-0.18,
    )
    add_arrow(
        ax, (STAGE_X[2] + half, STAGE_MID_Y), (STAGE_X[3] - half, STAGE_MID_Y)
    )


def draw_loss_loop(ax: Axes) -> None:
    """Draws the closed loop between the index and the loss function.

    The loop stands for sections 7.3-7.4: it leaves stage 4, runs above the
    boxes and comes back into the tree box of stage 2.

    Args:
        ax: Axes to draw on.
    """
    color = "#0072B2"
    box_top = STAGE_MID_Y + BOX_HEIGHT / 2
    route_y = PAIR_TOP_Y + 0.11
    # The route spans the full distance between the centres of stages 4 and
    # 2, so that the label cannot hide the whole route.
    x_ranking = STAGE_X[3]
    x_index = STAGE_X[1]
    ax.plot(
        [x_ranking, x_ranking, x_index],
        [box_top, route_y, route_y],
        color=color,
        lw=1.1,
        zorder=4,
    )
    add_arrow(
        ax,
        (x_index, route_y),
        (x_index, PAIR_TOP_Y),
        color=color,
        line_width=1.1,
    )
    ax.text(
        (x_index + x_ranking) / 2,
        route_y,
        "індекс $\\rightleftarrows$ функція втрат ($R=2/3$, §7.3–7.4)",
        ha="center",
        va="center",
        fontsize=FONT_SIZE,
        color=color,
        bbox={"fc": "white", "ec": "none", "pad": 0.8},
        zorder=5,
    )


def draw_bypass(ax: Axes) -> None:
    """Draws the dashed bypass from stage 1 to stage 4 below the boxes.

    The bypass stands for sections 7.1-7.2, where stage 2 is empty.

    Args:
        ax: Axes to draw on.
    """
    color = "#4d4d4d"
    box_bottom = STAGE_MID_Y - BOX_HEIGHT / 2
    x_from = STAGE_X[0] + 0.30
    x_to = STAGE_X[3] - 0.30
    ax.plot(
        [x_from, x_from, x_to],
        [box_bottom, BYPASS_ROUTE_Y, BYPASS_ROUTE_Y],
        color=color,
        lw=0.9,
        ls=DASHES,
        zorder=4,
    )
    add_arrow(
        ax,
        (x_to, BYPASS_ROUTE_Y),
        (x_to, box_bottom),
        color=color,
        linestyle=DASHES,
    )
    ax.text(
        (x_from + x_to) / 2,
        BYPASS_ROUTE_Y,
        "стадія 2 порожня (§7.1–7.2): стадія 4 оцінює всі $\\ell$",
        ha="center",
        va="center",
        fontsize=FONT_SIZE,
        color=color,
        bbox={"fc": "white", "ec": "none", "pad": 0.8},
        zorder=5,
    )


def text_extent(ax: Axes, text: Text) -> Bbox:
    """Returns the bounding box of a text in data units.

    Args:
        ax: Axes that hold the text.
        text: Text to measure.

    Returns:
        The bounding box in inches.
    """
    return text.get_window_extent().transformed(ax.transData.inverted())


def draw_lane_header(fig: Figure, ax: Axes) -> None:
    """Draws the column headers of the lanes and the bracket legend.

    Args:
        fig: The figure; it is rendered once so that text can be measured.
        ax: Axes to draw on.
    """
    ax.text(
        0.03,
        LANE_HEADER_Y,
        "Сімейство",
        ha="left",
        va="center",
        fontsize=FONT_SIZE,
        fontstyle="italic",
    )
    ax.text(
        LANE_LABEL_WIDTH + 0.05,
        LANE_HEADER_Y,
        "точка втручання структури $\\langle P,G,R\\rangle$ (Табл. 6)",
        ha="left",
        va="center",
        fontsize=FONT_SIZE,
        fontstyle="italic",
    )
    # The legend of the bracket styles has two stacked rows that are
    # right-anchored as a block, because a single row no longer fits beside
    # the column header. The sample lines are placed from the measured
    # extents of the texts.
    fig.canvas.draw()
    entries: tuple[tuple[str, LineStyle, float], ...] = (
        ("індекс у функції втрат ($R\\geq2$)", "-", LANE_HEADER_Y + 0.075),
        ("індекс зовнішній ($R\\leq1$)", DASHES, LANE_HEADER_Y - 0.075),
    )
    labels = [
        ax.text(0, y, text, ha="left", va="center", fontsize=FONT_SIZE)
        for text, _, y in entries
    ]
    max_width = max(text_extent(ax, label).width for label in labels)
    text_x = RIGHT_EDGE_X - 0.02 - max_width
    for label, (_, linestyle, y) in zip(labels, entries, strict=True):
        label.set_x(text_x)
        ax.plot(
            [text_x - 0.30, text_x - 0.05],
            [y, y],
            color="black",
            lw=1.0,
            ls=linestyle,
        )


def draw_lifeline(ax: Axes, y: float) -> None:
    """Draws the faint line of a lane with ticks at the stage columns.

    Args:
        ax: Axes to draw on.
        y: Y coordinate of the lane.
    """
    ax.plot(
        [LANE_LABEL_WIDTH + 0.05, RIGHT_EDGE_X - 0.02],
        [y, y],
        color="#c8c8c8",
        lw=0.6,
        zorder=1,
    )
    for stage_x in STAGE_X:
        ax.plot(
            [stage_x, stage_x],
            [y - 0.035, y + 0.035],
            color="#c8c8c8",
            lw=0.6,
            zorder=1,
        )


def draw_bracket(ax: Axes, bracket: Bracket, color: str, lane_y: float) -> None:
    """Draws a bracket over the stages that the structure of a family spans.

    Args:
        ax: Axes to draw on.
        bracket: Stages to span and the line style.
        color: Colour of the bracket.
        lane_y: Y coordinate of the lane.
    """
    x_left = STAGE_X[bracket.first_stage - 1] - BOX_WIDTH / 2 + 0.05
    x_right = STAGE_X[bracket.last_stage - 1] + BOX_WIDTH / 2 - 0.05
    y = lane_y + 0.095
    ax.plot(
        [x_left, x_left, x_right, x_right],
        [y - 0.04, y, y, y - 0.04],
        color=color,
        lw=1.0,
        ls="-" if bracket.style == "solid" else DASHES,
        zorder=3,
    )


def draw_lane(
    ax: Axes, family: Family, rows: Mapping[str, Mapping[str, str]], y: float
) -> None:
    """Draws the lane of one family.

    Args:
        ax: Axes to draw on.
        family: Family to show.
        rows: Rows of the concept matrix, keyed by method.
        y: Y coordinate of the lane.
    """
    ax.text(
        0.03,
        y,
        f"§{family.section}",
        ha="left",
        va="center",
        fontsize=FONT_SIZE,
        fontweight="bold",
        color=family.color,
    )
    ax.text(0.36, y, family.name, ha="left", va="center", fontsize=FONT_SIZE)
    draw_lifeline(ax, y)
    if family.bracket is not None:
        draw_bracket(ax, family.bracket, family.color, y)
    marker_x = STAGE_X[family.marker_stage - 1]
    ax.plot(
        marker_x,
        y,
        marker=family.marker,
        ms=6.5 if family.marker != "x" else 6,
        color=family.color,
        mec="black",
        mew=0.5,
        ls="none",
        zorder=5,
    )
    # The intervention text stands next to the marker: to the left of it
    # when the marker is in stage 4, to the right otherwise.
    text_on_left = family.marker_stage == 4
    ax.text(
        marker_x - 0.12 if text_on_left else marker_x + 0.12,
        y,
        family.intervention,
        ha="right" if text_on_left else "left",
        va="center",
        fontsize=FONT_SIZE,
        zorder=6,
        bbox={"fc": "white", "ec": "none", "pad": 0.6},
    )
    # Second line: the structure summary from the table and the
    # representatives. For section 7.2 the figure specification gives R next
    # to each name: LEML (R=0), GLaS (R=3).
    if family.section == "7.2":
        representatives = ", ".join(
            f"{METHOD_NAMES[key]} ($R={rows[key]['R']}$)" for key in family.keys
        )
    else:
        representatives = ", ".join(METHOD_NAMES[key] for key in family.keys)
    summary = structure_summary(rows, family.keys, family.summary_mode)
    ax.text(
        LANE_LABEL_WIDTH + 0.05,
        y - 0.135,
        f"{summary} · {representatives}",
        ha="left",
        va="center",
        fontsize=FONT_SIZE,
        color="#222222",
    )


def draw_lanes(ax: Axes, rows: Mapping[str, Mapping[str, str]]) -> float:
    """Draws one lane per family, top to bottom.

    Args:
        ax: Axes to draw on.
        rows: Rows of the concept matrix, keyed by method.

    Returns:
        The y coordinate one lane pitch below the last lane.
    """
    y = LANE_HEADER_Y - 0.27
    for family in FAMILIES:
        draw_lane(ax, family, rows, y)
        y -= LANE_PITCH
    return y


def draw_footer(ax: Axes, y_first: float) -> None:
    """Draws the footer that contrasts the inference cost of tree and ANN.

    The y coordinate of the bottom of the content is printed.

    Args:
        ax: Axes to draw on.
        y_first: Y coordinate of the first footer line.
    """
    for i, line in enumerate(FOOTER_LINES):
        ax.text(
            0.03,
            y_first - 0.14 * i,
            line,
            ha="left",
            va="center",
            fontsize=FONT_SIZE,
            color="#222222",
        )
    bottom = y_first - 0.14 * (len(FOOTER_LINES) - 1) - 0.06
    print(f"bottom of content at y={bottom:.2f} in (H={HEIGHT_IN:.2f})")


def check_bounds(extents: Sequence[tuple[Text, Bbox]]) -> int:
    """Reports the texts that cross the edges of the figure.

    The measured widths of the footer lines are printed as well, so that the
    lines can be balanced.

    Args:
        extents: Texts of the figure with their bounding boxes in inches.

    Returns:
        The number of clipped texts.
    """
    issues = 0
    for text, extent in extents:
        # Only the footer lines end this low.
        if extent.y1 < 0.6:
            print(
                f"footer width {extent.x1 - extent.x0:.2f} in "
                f"|{text.get_text()[:30]}...|"
            )
        if (
            extent.x0 < -0.005
            or extent.x1 > WIDTH_IN + 0.005
            or extent.y0 < -0.005
            or extent.y1 > HEIGHT_IN + 0.005
        ):
            print(
                f"CLIP  {text.get_text()[:60]:<60} "
                f"x=[{extent.x0:.2f},{extent.x1:.2f}] "
                f"y=[{extent.y0:.2f},{extent.y1:.2f}]"
            )
            issues += 1
    return issues


def check_overlaps(extents: Sequence[tuple[Text, Bbox]]) -> int:
    """Reports the pairs of texts that overlap.

    Args:
        extents: Texts of the figure with their bounding boxes in inches.

    Returns:
        The number of overlapping pairs.
    """
    issues = 0
    for (text_a, extent_a), (text_b, extent_b) in itertools.combinations(
        extents, 2
    ):
        if extent_a.overlaps(extent_b):
            overlap_x = min(extent_a.x1, extent_b.x1) - max(
                extent_a.x0, extent_b.x0
            )
            overlap_y = min(extent_a.y1, extent_b.y1) - max(
                extent_a.y0, extent_b.y0
            )
            if overlap_x > 0.01 and overlap_y > 0.01:
                print(
                    f"OVERLAP {overlap_x:.2f}x{overlap_y:.2f} in  "
                    f"|{text_a.get_text()[:40]}|  ~  "
                    f"|{text_b.get_text()[:40]}|"
                )
                issues += 1
    return issues


def check_stage_boxes(ax: Axes, boxes: Sequence[StageBox]) -> int:
    """Reports the texts that stick out of their stage box.

    Args:
        ax: Axes that hold the boxes.
        boxes: Stage boxes with their texts.

    Returns:
        The number of overflowing texts.
    """
    issues = 0
    for box in boxes:
        left = box.x_centre - box.width / 2
        right = box.x_centre + box.width / 2
        bottom = box.y_centre - box.height / 2
        top = box.y_centre + box.height / 2
        for text in box.texts:
            extent = text_extent(ax, text)
            if (
                extent.x0 < left
                or extent.x1 > right
                or extent.y0 < bottom
                or extent.y1 > top
            ):
                overflow = max(
                    left - extent.x0,
                    extent.x1 - box.x_centre - box.width / 2,
                    bottom - extent.y0,
                    extent.y1 - box.y_centre - box.height / 2,
                )
                print(
                    f"BOX-OVERFLOW |{text.get_text()[:40]}| "
                    f"by {overflow:.2f} in"
                )
                issues += 1
    return issues


def check_layout(fig: Figure, ax: Axes, boxes: Sequence[StageBox]) -> None:
    """Checks the layout objectively and prints the number of issues.

    Three things are checked: texts against the edges of the figure, texts
    against each other, and the texts of a stage box against the box.

    Args:
        fig: The figure; it is rendered so that text can be measured.
        ax: Axes that hold the texts.
        boxes: Stage boxes with their texts.
    """
    fig.canvas.draw()
    extents = [
        (text, text_extent(ax, text)) for text in ax.texts if text.get_text()
    ]
    issues = (
        check_bounds(extents)
        + check_overlaps(extents)
        + check_stage_boxes(ax, boxes)
    )
    print(f"layout check: {issues} issue(s)")


def save_outputs(fig: Figure) -> None:
    """Writes the figure, its width class and its caption.

    Args:
        fig: The finished figure.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        OUT_DIR / f"{FIG_NAME}.pdf", bbox_inches="tight", pad_inches=0.02
    )
    fig.savefig(
        OUT_DIR / f"{FIG_NAME}.png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.02,
    )
    (OUT_DIR / f"{FIG_NAME}.width.txt").write_text("double\n", encoding="utf-8")
    (OUT_DIR / f"{FIG_NAME}.caption.txt").write_text(
        CAPTION + "\n", encoding="utf-8"
    )
    print("wrote", OUT_DIR)


def main() -> None:
    """Builds figure 7 from the concept matrix and writes its files."""
    configure_matplotlib()
    rows = load_concept_matrix()
    require_rows(rows)
    report_hybrid_flags(rows)

    fig, ax = create_canvas()
    boxes = draw_stage_boxes(ax)
    draw_stage_arrows(ax)
    draw_loss_loop(ax)
    draw_bypass(ax)
    draw_lane_header(fig, ax)
    lanes_end_y = draw_lanes(ax, rows)
    draw_footer(ax, lanes_end_y + LANE_PITCH - 0.30)
    check_layout(fig, ax, boxes)
    save_outputs(fig)


if __name__ == "__main__":
    main()
