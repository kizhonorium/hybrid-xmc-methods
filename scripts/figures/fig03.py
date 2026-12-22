"""Draws Figure 3: the flow of source selection.

The figure is a black-and-white block diagram in the style of the PRISMA
2020 flow diagram, adapted to a structured narrative review and built from
matplotlib patches only. The main row follows the records from the raw
search results to the coded sources and the generated tables; the dashed
boxes under it show the records that were merged, confirmed only manually
or left without a full text.

The counts follow the last paragraph of section 2.8 of the article:
386 -> 314 -> 261 (257 + 4) + 53 -> 115 core -> 164 -> 144 + 20 -> cards ->
tables. Every number is read from the input files and then compared with
that paragraph. When a number differs, the script reports the mismatch on
stderr and exits with status 1 without writing the figure, so that drifting
data cannot silently change it.

Input:
    lit/search/*.json: raw records of every search file (13 files of
        phase 1 and 5 files of round 2).
    lit/index.json: unique records with their _status and relevance.
    lit/text/_manifest.json: full-text requests with status and error.
    lit/cards/*.md: source cards of waves A and B.

Output, in article/figures/out/ (created when missing):
    fig03.pdf, fig03.png, fig03.caption.txt, fig03.width.txt.

A few values exist only in the decision log of the author; they are
constants of this module, and a comment names the row of the log for each
of them. The decision log, the specification of the figure and the text of
the unpublished full article are not part of this repository.

Usage:
    uv run python scripts/figures/fig03.py

The script can be run from any working directory: all paths are resolved
from the repository root.
"""

import collections
from collections.abc import Sequence
import dataclasses
import glob
import itertools
import json
from pathlib import Path
import sys
from typing import Any, NamedTuple

import matplotlib
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
INDEX_PATH = ROOT / "lit" / "index.json"
MANIFEST_PATH = ROOT / "lit" / "text" / "_manifest.json"
# The patterns are expanded with glob.glob, which skips hidden files;
# Path.glob would include them.
SEARCH_GLOB = str(ROOT / "lit" / "search" / "*.json")
CARDS_GLOB = str(ROOT / "lit" / "cards" / "*.md")
OUT_DIR = ROOT / "article" / "figures" / "out"
FIG_NAME = "fig03"

FONT_SIZE = 7  # Smallest text of the figure, in points.
HEADLINE_SIZE = 11  # Headline count of a stage box.

# Values that exist only in the decision log of the author, which is not part
# of this repository. Each comment names the row of the log.
N_GATE1_UNIQUE = 236  # Row "Gate 1": 307 -> 236 unique records.
N_WAVE_A = 56  # Rows "Phase 2 organisation" and "Wave A completed".
N_WAVE_B = 108  # Row "Wave B + start of writing (hybrid)".
N_ADJUDICATED = 9  # Row "Codebook adjudication of axis R".

# Counts stated in section 2.8 of the article.
EXPECTED_COUNTS = {
    "raw": 386,
    "unique": 314,
    "confirmed": 261,
    "verified": 257,
    "doi-year": 4,
    "agent-only": 53,
    "core": 115,
    "supporting": 147,
    "positioning": 52,
    "fulltext": 164,
    "ft core": 115,
    "ft supporting": 48,
    "ft positioning": 1,
    "obtained": 144,
    "ok": 141,
    "cached": 3,
    "unavailable": 20,
    "unavail core": 17,
    "unavail supporting": 3,
    "no-open-pdf": 9,
    "http-403": 6,
    "html-not-pdf": 4,
    "host-unreachable": 1,
    "cards": N_WAVE_A + N_WAVE_B,
    "merged": 72,
}

# Brackets above the main row: first stage, last stage and label.
STAGE_GROUPS = (
    (0, 1, "Пошук і дедуплікація"),
    (2, 3, "Верифікація і релевантність"),
    (4, 5, "Повні тексти"),
    (6, 7, "Кодування і вихід"),
)
CARDS_STAGE = 6  # Index of the stage with the coded sources.
UNAVAILABLE_TO_CARDS = (
    "кодування з анотації,\nтаблиць і фактів;\nкодування inferred"
)

# The layout is in inches.
WIDTH_IN = 7.0
HEIGHT_IN = 2.6
PAD = 0.035  # Horizontal padding inside a box.
MARGIN = 0.02
GAP_MIN = 0.08  # Smallest space between stage boxes, the arrow length.
GROUP_LABEL_TOP = HEIGHT_IN - 0.06
BRACKET_Y = HEIGHT_IN - 0.20
SPINE_TOP = HEIGHT_IN - 0.28
# A stage box holds a two-line title, the headline and up to three lines of
# details.
SPINE_HEIGHT = 0.94
SPINE_BOTTOM = SPINE_TOP - SPINE_HEIGHT
SPINE_MID = SPINE_TOP - 0.40  # Centre of the headline and connector height.
SIDE_TOP = SPINE_BOTTOM - 0.30
LINE_HEIGHT = FONT_SIZE * 1.2 / 72  # Line pitch at the smallest font size.

LINE_WIDTH = 0.8
DASHES = (0, (3, 2))
ARROW_PROPS: dict[str, Any] = {
    "arrowstyle": "-|>",
    "lw": LINE_WIDTH,
    "color": "black",
    "shrinkA": 0,
    "shrinkB": 0,
    "mutation_scale": 6,
}


@dataclasses.dataclass(frozen=True)
class FlowCounts:
    """Counts of the selection flow, as read from the input files.

    Attributes:
        raw_phase1: Raw records of the search files of phase 1.
        raw_round2: Raw records of the search files of round 2.
        n_unique: Unique records of the index.
        n_verified: Records with the status "verified".
        n_verified_doi_year: Records confirmed by DOI with a differing year.
        n_agent_only: Records confirmed only manually.
        relevance: Unique records by relevance class; None stands for a
            record without a class.
        n_fulltext: Full-text requests.
        fulltext_relevance: Full-text requests by relevance class.
        n_ok: Full texts that were downloaded.
        n_cached: Full texts that were taken from the cache.
        n_unavailable: Full-text requests that failed.
        unavailable_relevance: Failed requests by relevance class.
        error_classes: Failed requests by class of the error.
        n_cards: Source cards on disk.
    """

    raw_phase1: int
    raw_round2: int
    n_unique: int
    n_verified: int
    n_verified_doi_year: int
    n_agent_only: int
    relevance: collections.Counter[str | None]
    n_fulltext: int
    fulltext_relevance: collections.Counter[str | None]
    n_ok: int
    n_cached: int
    n_unavailable: int
    unavailable_relevance: collections.Counter[str | None]
    error_classes: collections.Counter[str]
    n_cards: int

    @property
    def raw_total(self) -> int:
        """Raw records of both search phases."""
        return self.raw_phase1 + self.raw_round2

    @property
    def n_confirmed(self) -> int:
        """Records that were confirmed automatically."""
        return self.n_verified + self.n_verified_doi_year

    @property
    def n_obtained(self) -> int:
        """Full texts that were obtained, downloaded or cached."""
        return self.n_ok + self.n_cached

    @property
    def n_merged_total(self) -> int:
        """Records merged as duplicates in both phases (386 - 314 = 72)."""
        return self.raw_total - self.n_unique

    @property
    def n_merged_gate1(self) -> int:
        """Records merged as duplicates in phase 1 (307 - 236 = 71)."""
        return self.raw_phase1 - N_GATE1_UNIQUE

    @property
    def n_merged_round2(self) -> int:
        """Records merged as duplicates in round 2.

        Section 2.3 of the article states that one record was merged.
        """
        return self.n_merged_total - self.n_merged_gate1


class Stage(NamedTuple):
    """One box of the main row.

    Attributes:
        title: Title above the headline.
        headline: Count shown in bold.
        details: Lines under the headline.
        headline_size: Font size of the headline in points.
    """

    title: str
    headline: str
    details: str
    headline_size: float


class SideNote(NamedTuple):
    """Dashed box that hangs from a connector of the main row.

    Attributes:
        gap: Index of the stage after which the connector starts.
        head: Bold first line.
        body: Remaining lines.
    """

    gap: int
    head: str
    body: str


class Rect(NamedTuple):
    """Rectangle in inches.

    Attributes:
        x: Left edge.
        y: Bottom edge.
        width: Width.
        height: Height.
    """

    x: float
    y: float
    width: float
    height: float


class TextBox(NamedTuple):
    """Extent of a drawn text in inches.

    Attributes:
        name: First line of the text.
        x0: Left edge.
        y0: Bottom edge.
        x1: Right edge.
        y1: Top edge.
    """

    name: str
    x0: float
    y0: float
    x1: float
    y1: float


@dataclasses.dataclass(frozen=True)
class SpineLayout:
    """Horizontal layout of the stage boxes.

    Attributes:
        widths: Width of every box.
        gap: Space between neighbouring boxes.
        left: Left edge of every box.
        center: Centre of every box.
        right: Right edge of every box.
    """

    widths: Sequence[float]
    gap: float
    left: Sequence[float]
    center: Sequence[float]
    right: Sequence[float]

    def connector_x(self, gap: int) -> float:
        """Returns the middle of the connector that follows a stage.

        Args:
            gap: Index of the stage on the left of the connector.
        """
        return (self.right[gap] + self.left[gap + 1]) / 2


@dataclasses.dataclass(frozen=True)
class Canvas:
    """Figure with a single axes whose data units are inches.

    Attributes:
        fig: The figure.
        ax: Axes that cover the whole figure.
    """

    fig: Figure
    ax: Axes


def configure_matplotlib() -> None:
    """Selects the Agg backend and applies the typography of the article."""
    matplotlib.use("Agg")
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


def count_raw_records() -> tuple[int, int]:
    """Counts the raw records of the search files.

    Returns:
        The number of records of phase 1 and of round 2. The files of
        round 2 have the prefix "r2-".
    """
    raw_phase1 = 0
    raw_round2 = 0
    for name in sorted(glob.glob(SEARCH_GLOB)):
        path = Path(name)
        n_records = len(json.loads(path.read_text(encoding="utf-8")))
        if path.name.startswith("r2-"):
            raw_round2 += n_records
        else:
            raw_phase1 += n_records
    return raw_phase1, raw_round2


def classify_error(error: str) -> str:
    """Maps an error of the manifest to a class named in section 2.8.

    Args:
        error: Error text of a failed full-text request.

    Returns:
        One of "no-open-pdf", "http-403", "html-not-pdf" and
        "host-unreachable".
    """
    if not error:
        # An empty error means that there is no open PDF: the venue is
        # paywalled.
        return "no-open-pdf"
    if "403" in error:
        return "http-403"
    if "not a PDF" in error:
        return "html-not-pdf"
    # What remains are connection errors, such as an unknown host name.
    return "host-unreachable"


def load_counts() -> FlowCounts:
    """Reads the input files and counts the records of every stage.

    Returns:
        The counts of the selection flow.
    """
    index: list[dict[str, Any]] = json.loads(
        INDEX_PATH.read_text(encoding="utf-8")
    )
    manifest: dict[str, dict[str, Any]] = json.loads(
        MANIFEST_PATH.read_text(encoding="utf-8")
    )
    raw_phase1, raw_round2 = count_raw_records()

    status = collections.Counter(record.get("_status") for record in index)
    relevance_of = {record["key"]: record.get("relevance") for record in index}
    request_status = collections.Counter(
        request.get("status") for request in manifest.values()
    )
    unavailable = {
        key: request
        for key, request in manifest.items()
        if request.get("status") == "unavailable"
    }
    # Names with a leading underscore, such as _TEMPLATE.md, are not cards.
    cards = [
        name
        for name in glob.glob(CARDS_GLOB)
        if not Path(name).name.startswith("_")
    ]
    return FlowCounts(
        raw_phase1=raw_phase1,
        raw_round2=raw_round2,
        n_unique=len(index),
        n_verified=status["verified"],
        n_verified_doi_year=status["verified-doi-year"],
        n_agent_only=status["agent-only"],
        relevance=collections.Counter(
            record.get("relevance") for record in index
        ),
        n_fulltext=len(manifest),
        fulltext_relevance=collections.Counter(
            relevance_of.get(key) for key in manifest
        ),
        n_ok=request_status["ok"],
        n_cached=request_status["cached"],
        n_unavailable=len(unavailable),
        unavailable_relevance=collections.Counter(
            relevance_of.get(key) for key in unavailable
        ),
        error_classes=collections.Counter(
            classify_error(request.get("error", ""))
            for request in unavailable.values()
        ),
        n_cards=len(cards),
    )


def find_mismatches(counts: FlowCounts) -> dict[str, tuple[int, int]]:
    """Compares the counts with the numbers stated in the article.

    Args:
        counts: Counts read from the input files.

    Returns:
        The actual and the expected value of every count that differs,
        keyed by the name of the count.
    """
    actual = {
        "raw": counts.raw_total,
        "unique": counts.n_unique,
        "confirmed": counts.n_confirmed,
        "verified": counts.n_verified,
        "doi-year": counts.n_verified_doi_year,
        "agent-only": counts.n_agent_only,
        "core": counts.relevance["core"],
        "supporting": counts.relevance["supporting"],
        "positioning": counts.relevance["positioning"],
        "fulltext": counts.n_fulltext,
        "ft core": counts.fulltext_relevance["core"],
        "ft supporting": counts.fulltext_relevance["supporting"],
        "ft positioning": counts.fulltext_relevance["positioning"],
        "obtained": counts.n_obtained,
        "ok": counts.n_ok,
        "cached": counts.n_cached,
        "unavailable": counts.n_unavailable,
        "unavail core": counts.unavailable_relevance["core"],
        "unavail supporting": counts.unavailable_relevance["supporting"],
        "no-open-pdf": counts.error_classes["no-open-pdf"],
        "http-403": counts.error_classes["http-403"],
        "html-not-pdf": counts.error_classes["html-not-pdf"],
        "host-unreachable": counts.error_classes["host-unreachable"],
        "cards": counts.n_cards,
        "merged": counts.n_merged_total,
    }
    return {
        name: (actual[name], expected)
        for name, expected in EXPECTED_COUNTS.items()
        if actual[name] != expected
    }


def build_stages(counts: FlowCounts) -> list[Stage]:
    """Builds the texts of the boxes of the main row.

    Args:
        counts: Counts read from the input files.

    Returns:
        The stages, left to right.
    """
    relevance = counts.relevance
    fulltext = counts.fulltext_relevance
    return [
        Stage(
            "Первинні\nзаписи",
            f"{counts.raw_total}",
            f"перший пошук: {counts.raw_phase1}\n"
            f"додатковий пошук: {counts.raw_round2}",
            HEADLINE_SIZE,
        ),
        Stage(
            "Унікальні\nзаписи",
            f"{counts.n_unique}",
            "індекс\nджерел",
            HEADLINE_SIZE,
        ),
        Stage(
            "Підтверджено\nавтоматично",
            f"{counts.n_confirmed}",
            f"{counts.n_verified} + {counts.n_verified_doi_year} (DOI,\n"
            "розбіжний рік)",
            HEADLINE_SIZE,
        ),
        Stage(
            "Релевантність\ncore",
            f"{relevance['core']}",
            f"supporting {relevance['supporting']}\n"
            f"positioning {relevance['positioning']}",
            HEADLINE_SIZE,
        ),
        Stage(
            "Повнотекстове\nоброблення",
            f"{counts.n_fulltext}",
            f"{fulltext['core']} core +\n"
            f"{fulltext['supporting']} supporting +\n"
            f"{fulltext['positioning']} positioning",
            HEADLINE_SIZE,
        ),
        Stage(
            "Тексти\nотримано",
            f"{counts.n_obtained}",
            f"{counts.n_ok} +\n{counts.n_cached} з кешу",
            HEADLINE_SIZE,
        ),
        Stage(
            "Опрацьовані\nджерела",
            f"{counts.n_cards}",
            f"1-ша хвиля {N_WAVE_A} +\n"
            f"2-га хвиля {N_WAVE_B};\n"
            f"узгодження кодів R: {N_ADJUDICATED}",
            HEADLINE_SIZE,
        ),
        Stage("Таблиці", "6, 8, 9, 10", "зібрано\nавтоматично", 8),
    ]


def build_side_notes(
    counts: FlowCounts,
) -> tuple[SideNote, SideNote, SideNote]:
    """Builds the texts of the boxes under the main row.

    Args:
        counts: Counts read from the input files.

    Returns:
        The notes on the merged duplicates, on the records confirmed only
        manually and on the unavailable full texts.
    """
    unavailable = counts.unavailable_relevance
    errors = counts.error_classes
    merged = SideNote(
        0,
        f"Злито як дублікати: {counts.n_merged_total}",
        f"{counts.n_merged_gate1} у фазі 1"
        f" ({counts.raw_phase1} → {N_GATE1_UNIQUE})\n"
        f"+ {counts.n_merged_round2} у додатковому пошуку",
    )
    manual = SideNote(
        1,
        f"Підтверджено лише вручну: {counts.n_agent_only}",
        "нормативні акти, вебресурси,\nPMLR без DOI — цитуються",
    )
    no_text = SideNote(
        4,
        f"Недоступні тексти: {counts.n_unavailable}",
        f"({unavailable['core']} core,"
        f" {unavailable['supporting']} supporting)\n"
        f"{errors['no-open-pdf']} без відкритого PDF\n"
        f"{errors['http-403']} відмова у доступі\n"
        f"{errors['html-not-pdf']} HTML замість PDF\n"
        f"{errors['host-unreachable']} недоступний хост",
    )
    return merged, manual, no_text


def build_caption(counts: FlowCounts) -> str:
    """Builds the caption of the figure.

    The caption is plain text because the build of the article splices it
    into LaTeX verbatim: it has neither citations nor underscores.

    Args:
        counts: Counts read from the input files.

    Returns:
        The caption without a trailing newline.
    """
    return (
        "Потік відбору джерел у форматі PRISMA 2020: "
        f"від {counts.raw_total} первинних записів пошуку через "
        f"дедуплікацію ({counts.n_unique}) і скринінг "
        f"до {counts.n_fulltext} праць на етапі повнотекстового оцінювання "
        f"та {counts.n_cards} опрацьованих джерел, "
        "на яких побудовано Табл. 6, 8, 9, 10; бічні блоки — відсів і його "
        "причини (станом на 2026 рік)."
    )


def create_canvas() -> Canvas:
    """Creates the figure and the axes that cover it.

    Returns:
        The canvas at its initial size; trim_canvas cuts it off later.
    """
    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, WIDTH_IN)
    ax.set_ylim(0, HEIGHT_IN)
    ax.set_aspect("equal")
    ax.axis("off")
    return Canvas(fig, ax)


def text_width(
    canvas: Canvas, text: str, size: float, weight: str = "normal"
) -> float:
    """Returns the width of the widest line of a text.

    Args:
        canvas: Canvas used to measure the text.
        text: Text of one or several lines.
        size: Font size in points.
        weight: Font weight.

    Returns:
        The width in inches.
    """
    widest = 0.0
    for line in text.split("\n"):
        probe = canvas.ax.text(0, 0, line, fontsize=size, fontweight=weight)
        extent = probe.get_window_extent()
        probe.remove()
        widest = max(widest, extent.width / canvas.fig.dpi)
    return widest


def compute_spine_layout(
    canvas: Canvas, stages: Sequence[Stage]
) -> SpineLayout:
    """Computes the widths and the positions of the stage boxes.

    The width of a box follows from its measured texts. The function prints
    the measurements and warns on stderr when the row is wider than the
    figure.

    Args:
        canvas: Canvas used to measure the texts.
        stages: Stages of the main row.

    Returns:
        The horizontal layout of the main row.
    """
    widths = []
    for stage in stages:
        parts = (
            text_width(canvas, stage.title, FONT_SIZE),
            text_width(canvas, stage.headline, stage.headline_size, "bold"),
            text_width(canvas, stage.details, FONT_SIZE),
        )
        widths.append(max(parts) + 2 * PAD)
        first_line = stage.title.split("\n", maxsplit=1)[0]
        print(
            f"  {first_line:<14} title={parts[0]:.2f} num={parts[1]:.2f}"
            f" sub={parts[2]:.2f}"
        )
    n_gaps = len(stages) - 1
    slack = WIDTH_IN - 2 * MARGIN - sum(widths) - n_gaps * GAP_MIN
    if slack < 0:
        print(
            f"WARNING: spine too wide by {-slack:.2f} in — shorten labels",
            file=sys.stderr,
        )
    gap = GAP_MIN + max(slack, 0) / n_gaps
    left = []
    x = MARGIN
    for width in widths:
        left.append(x)
        x += width + gap
    center = [left[i] + widths[i] / 2 for i in range(len(stages))]
    right = [left[i] + widths[i] for i in range(len(stages))]
    return SpineLayout(widths, gap, left, center, right)


def draw_groups(ax: Axes, layout: SpineLayout) -> None:
    """Draws the labelled brackets that group the stages.

    Args:
        ax: Axes to draw on.
        layout: Horizontal layout of the main row.
    """
    for first, last, label in STAGE_GROUPS:
        x_start = layout.left[first]
        x_end = layout.right[last]
        ax.plot(
            [x_start, x_start, x_end, x_end],
            [BRACKET_Y - 0.04, BRACKET_Y, BRACKET_Y, BRACKET_Y - 0.04],
            color="black",
            lw=0.6,
            solid_capstyle="butt",
        )
        ax.text(
            (x_start + x_end) / 2,
            GROUP_LABEL_TOP,
            label,
            fontsize=FONT_SIZE,
            fontstyle="italic",
            ha="center",
            va="top",
        )


def draw_spine(ax: Axes, stages: Sequence[Stage], layout: SpineLayout) -> None:
    """Draws the stage boxes and the arrows between them.

    Args:
        ax: Axes to draw on.
        stages: Stages of the main row.
        layout: Horizontal layout of the main row.
    """
    for i, stage in enumerate(stages):
        ax.add_patch(
            Rectangle(
                (layout.left[i], SPINE_BOTTOM),
                layout.widths[i],
                SPINE_HEIGHT,
                facecolor="white",
                edgecolor="black",
                lw=LINE_WIDTH,
                zorder=2,
            )
        )
        ax.text(
            layout.center[i],
            SPINE_TOP - 0.05,
            stage.title,
            fontsize=FONT_SIZE,
            ha="center",
            va="top",
            linespacing=1.15,
            zorder=3,
        )
        ax.text(
            layout.center[i],
            SPINE_MID,
            stage.headline,
            fontsize=stage.headline_size,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=3,
        )
        ax.text(
            layout.center[i],
            SPINE_MID - 0.12,
            stage.details,
            fontsize=FONT_SIZE,
            ha="center",
            va="top",
            linespacing=1.15,
            zorder=3,
        )
        if i < len(stages) - 1:
            ax.annotate(
                "",
                xy=(layout.left[i + 1], SPINE_MID),
                xytext=(layout.right[i], SPINE_MID),
                arrowprops=ARROW_PROPS,
                zorder=1,
            )


def draw_side_note(
    canvas: Canvas,
    layout: SpineLayout,
    note: SideNote,
    x_min: float | None = None,
) -> Rect:
    """Draws a dashed box that hangs from a connector of the main row.

    The box is centred under the connector unless that would put its left
    edge left of x_min.

    Args:
        canvas: Canvas to draw on.
        layout: Horizontal layout of the main row.
        note: Texts of the box and the connector it hangs from.
        x_min: Smallest allowed left edge of the box, if any.

    Returns:
        The rectangle of the box.
    """
    ax = canvas.ax
    anchor_x = layout.connector_x(note.gap)
    width = (
        max(
            text_width(canvas, note.head, FONT_SIZE, "bold"),
            text_width(canvas, note.body, FONT_SIZE),
        )
        + 2 * PAD
    )
    n_lines = 1 + note.body.count("\n") + 1
    height = n_lines * LINE_HEIGHT + 0.12
    x = anchor_x - width / 2
    if x_min is not None and x < x_min:
        x = x_min
    y = SIDE_TOP - height
    ax.add_patch(
        Rectangle(
            (x, y),
            width,
            height,
            facecolor="0.95",
            edgecolor="black",
            lw=0.7,
            ls=DASHES,
            zorder=2,
        )
    )
    ax.text(
        x + width / 2,
        SIDE_TOP - 0.05,
        note.head,
        fontsize=FONT_SIZE,
        fontweight="bold",
        ha="center",
        va="top",
        zorder=3,
    )
    ax.text(
        x + width / 2,
        SIDE_TOP - 0.05 - LINE_HEIGHT,
        note.body,
        fontsize=FONT_SIZE,
        ha="center",
        va="top",
        linespacing=1.15,
        zorder=3,
    )
    ax.annotate(
        "",
        xy=(anchor_x, SIDE_TOP),
        xytext=(anchor_x, SPINE_MID),
        arrowprops=ARROW_PROPS,
        zorder=1,
    )
    return Rect(x, y, width, height)


def draw_cards_link(ax: Axes, layout: SpineLayout, no_text: Rect) -> None:
    """Links the box of the unavailable texts to the stage of the cards.

    A source without a full text still gets a card, coded from the abstract,
    the tables and the facts. The link is a dashed elbow with its label on
    the right.

    Args:
        ax: Axes to draw on.
        layout: Horizontal layout of the main row.
        no_text: Rectangle of the box of the unavailable texts.
    """
    x_cards = layout.center[CARDS_STAGE]
    y_elbow = no_text.y + no_text.height / 2
    x_out = no_text.x + no_text.width
    ax.plot(
        [x_out, x_cards],
        [y_elbow, y_elbow],
        color="black",
        lw=0.7,
        ls=DASHES,
        zorder=1,
    )
    ax.annotate(
        "",
        xy=(x_cards, SPINE_BOTTOM),
        xytext=(x_cards, y_elbow),
        arrowprops={**ARROW_PROPS, "linestyle": DASHES},
        zorder=1,
    )
    ax.text(
        x_cards + 0.06,
        y_elbow,
        UNAVAILABLE_TO_CARDS,
        fontsize=FONT_SIZE,
        ha="left",
        va="center",
        linespacing=1.15,
        zorder=3,
    )


def draw_side_notes(
    canvas: Canvas, layout: SpineLayout, counts: FlowCounts
) -> float:
    """Draws the boxes under the main row.

    Args:
        canvas: Canvas to draw on.
        layout: Horizontal layout of the main row.
        counts: Counts read from the input files.

    Returns:
        The bottom edge of the lowest box.
    """
    merged_note, manual_note, no_text_note = build_side_notes(counts)
    merged = draw_side_note(canvas, layout, merged_note, x_min=MARGIN)
    manual = draw_side_note(
        canvas, layout, manual_note, x_min=merged.x + merged.width + 0.08
    )
    no_text = draw_side_note(canvas, layout, no_text_note)
    draw_cards_link(canvas.ax, layout, no_text)
    return min(rect.y for rect in (merged, manual, no_text))


def trim_canvas(canvas: Canvas, content_bottom: float) -> None:
    """Cuts the canvas off under the lowest box.

    The final crop is left to bbox_inches="tight" when the figure is saved.

    Args:
        canvas: Canvas to trim.
        content_bottom: Bottom edge of the lowest box.
    """
    y_bottom = content_bottom - 0.04
    canvas.ax.set_ylim(y_bottom, HEIGHT_IN)
    canvas.fig.set_size_inches(WIDTH_IN, HEIGHT_IN - y_bottom)
    canvas.ax.set_position((0, 0, 1, 1))


def count_text_problems(canvas: Canvas) -> int:
    """Checks that every text is inside the canvas and overlaps no other.

    Every problem is reported on stderr.

    Args:
        canvas: The finished canvas.

    Returns:
        The number of clipped texts and overlapping pairs.
    """
    fig = canvas.fig
    fig.canvas.draw()
    boxes = []
    for text in canvas.ax.texts:
        if not text.get_text():
            # The arrows are annotations with an empty text.
            continue
        extent = text.get_window_extent()
        boxes.append(
            TextBox(
                text.get_text().split("\n", maxsplit=1)[0],
                extent.x0 / fig.dpi,
                extent.y0 / fig.dpi,
                extent.x1 / fig.dpi,
                extent.y1 / fig.dpi,
            )
        )
    problems = 0
    fig_width, fig_height = fig.get_size_inches()
    for box in boxes:
        if (
            box.x0 < -0.005
            or box.y0 < -0.005
            or box.x1 > fig_width + 0.005
            or box.y1 > fig_height + 0.005
        ):
            print(
                f"CLIPPED: {box.name!r} [{box.x0:.2f},{box.y0:.2f},"
                f"{box.x1:.2f},{box.y1:.2f}]",
                file=sys.stderr,
            )
            problems += 1
    for first, second in itertools.combinations(boxes, 2):
        if (
            first.x0 < second.x1
            and second.x0 < first.x1
            and first.y0 < second.y1
            and second.y0 < first.y1
        ):
            print(f"OVERLAP: {first.name!r} × {second.name!r}", file=sys.stderr)
            problems += 1
    return problems


def report_layout(canvas: Canvas, layout: SpineLayout) -> None:
    """Prints the layout of the main row and the result of the text check.

    Args:
        canvas: The finished canvas.
        layout: Horizontal layout of the main row.
    """
    problems = count_text_problems(canvas)
    fig_width, fig_height = canvas.fig.get_size_inches()
    widths = [round(width, 2) for width in layout.widths]
    print(
        f"spine widths (in): {widths}  gap={layout.gap:.3f}  "
        f"figure={fig_width:.2f}x{fig_height:.2f} in  "
        f"text problems={problems}"
    )


def save_outputs(fig: Figure, counts: FlowCounts) -> None:
    """Writes the figure, its width class and its caption.

    Args:
        fig: The finished figure.
        counts: Counts read from the input files.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        OUT_DIR / f"{FIG_NAME}.pdf", bbox_inches="tight", pad_inches=0.01
    )
    fig.savefig(
        OUT_DIR / f"{FIG_NAME}.png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.01,
    )
    (OUT_DIR / f"{FIG_NAME}.width.txt").write_text("double\n", encoding="utf-8")
    caption = build_caption(counts)
    (OUT_DIR / f"{FIG_NAME}.caption.txt").write_text(
        caption + "\n", encoding="utf-8"
    )
    print("caption words:", len(caption.split()))


def main() -> None:
    """Draws the figure and writes its output files."""
    configure_matplotlib()
    counts = load_counts()
    # The flow of section 2.8 is checked here so that drifting data fails
    # loudly instead of silently changing the figure.
    mismatches = find_mismatches(counts)
    if mismatches:
        print(
            "DATA MISMATCH vs §2.8 — figure NOT written:",
            mismatches,
            file=sys.stderr,
        )
        sys.exit(1)

    stages = build_stages(counts)
    canvas = create_canvas()
    layout = compute_spine_layout(canvas, stages)
    draw_groups(canvas.ax, layout)
    draw_spine(canvas.ax, stages, layout)
    content_bottom = draw_side_notes(canvas, layout, counts)
    trim_canvas(canvas, content_bottom)
    report_layout(canvas, layout)
    save_outputs(canvas.fig, counts)


if __name__ == "__main__":
    main()
