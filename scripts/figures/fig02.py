"""Draws Fig. 2: pairwise interactions of the four challenges S, H, T and M.

The figure is the upper triangle of a 4 x 4 matrix over the axes scale (S),
hierarchy (H), long tail (T) and modality (M). A diagonal cell names an axis
and what breaks on it (section 1.2 of the article). Each of the six
off-diagonal cells shows the sign of the interaction (conflict, synergy or
unexplored), one large quantitative hook, a short context, representative
works and the sections that discuss the pair. The empty lower triangle holds
the legend and a footnote about the fifth axis, multilinguality.

Where the numbers come from:
    * article/tables/preview/T8_hierarchy_losses.csv (column max_L). This
      file is not stored in the repository; scripts/build_tables.py writes
      it.
    * lit/facts/r2-longtail-hierarchy.json (log of the round-2 search) and
      lit/facts/r2-applied-cpv.json (languages of the CPV).
    * lit/index.json (languages of the TED corpus).
    * lit/cards/*.md: literals quoted from the source cards are hard-coded
      with their address, and the script checks that each of them is still
      present in its card, so that an edited card cannot leave stale numbers
      in the figure unnoticed.

Output files: article/figures/out/fig02.{pdf,png,caption.txt,width.txt}.

Usage:
    uv run python scripts/figures/fig02.py [--selftest]

With --selftest the script first runs a positive control of its layout
verifier (a deliberately overlong text must be reported) and then draws the
figure as usual.
"""

from collections.abc import Mapping
import csv
import dataclasses
import itertools
import json
from pathlib import Path
import re
import sys
from typing import Any, TypeAlias

import matplotlib
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
from matplotlib.text import Text

# Bounds of a rectangle in inches: (x0, y0, x1, y1), y pointing down.
Rect: TypeAlias = tuple[float, float, float, float]

# The project root is two levels above scripts/figures/.
ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "article" / "figures" / "out"
FIG_NAME = "fig02"
T8_CSV = ROOT / "article" / "tables" / "preview" / "T8_hierarchy_losses.csv"
TAIL_FACTS_JSON = ROOT / "lit" / "facts" / "r2-longtail-hierarchy.json"
CPV_FACTS_JSON = ROOT / "lit" / "facts" / "r2-applied-cpv.json"
INDEX_JSON = ROOT / "lit" / "index.json"
CARDS_DIR = ROOT / "lit" / "cards"

# Keys of record 2 of the round-2 search log: the group of works found at
# XMC scale, which is empty, and the largest label space among all groups.
XMC_TAIL_TAXONOMY_GROUP = (
    "XMC scale (L >= 10^5) with a given taxonomy as tail mechanism"
)
TAIL_TAXONOMY_MAX_LABELS_KEY = "largest_L_with_given_taxonomy_and_tail_claim"

# Literals quoted from the source cards lit/cards/<key>.md. Each comment
# gives the card key, the card section and, in parentheses, the place in the
# paper. CARD_QUOTES below lists the card fragments that back them.
BONSAI_PSP5_GAIN = "+6,7 %"  # khandagale2020bonsai, §5 (§4.2, p. 9).
BONSAI_TREE_DEPTH = 16  # khandagale2020bonsai, §1 (§2.4, p. 7).
BONSAI_PATH_PROBABILITY = "0,46"  # khandagale2020bonsai, §1 (§2.4, p. 7).
MUFIN_SHORTLIST_SIZE = 100  # mittal2022mufin, §2 (Module II).
MUFIN_MAX_LABELS = 4_528_191  # mittal2022mufin, §4 (Table 1, p. 6).
MUFIN_POPULARITY_BINS = 5  # mittal2022mufin, §3 (Fig. 4).
VIXML_HOURS_DISTILBERT = "4,3"  # ortego2026vixml, §5 (appendix A).
VIXML_HOURS_QWEN = 178  # ortego2026vixml, §5 (appendix A).
VIXML_HIERARCHY_MENTIONS = 0  # ortego2026vixml, §3 (grep).
OVA_TRAINING_MONTHS = 29  # yu2022pecos, §1 (§1, p. 4).
OVA_MODEL_SIZE_TB = 5  # yu2022pecos, §1 (§1, p. 4).
TAIL_LABELS_PERCENT = "2,1"  # yu2022pecos, §1 (Fig. 1, p. 2).
TAIL_EXAMPLES_THRESHOLD = 100  # yu2022pecos, §1 (Fig. 1, p. 2).
SEVERITY_YEARS = "2012–2017"  # bertinetto2020making, §1 (Fig. 1, p. 1).

# Positive control of the literals above and of the qualitative statements
# in the cells: (card key, fragment that must occur in the card).
CARD_QUOTES = (
    ("khandagale2020bonsai", "+6.7 %"),
    ("khandagale2020bonsai", "0.95¹⁶ ≈ 0.46"),
    ("khandagale2020bonsai", "глибину 16"),
    ("mittal2022mufin", "≤100"),
    ("mittal2022mufin", "4,528,191"),
    ("mittal2022mufin", "5 бінами популярності"),
    # Card §3 (appendix C).
    ("mittal2022mufin", "does not provide a label graph natively"),
    ("ortego2026vixml", "4.3 год проти 178 год"),
    ("ortego2026vixml", "0 входжень «hierarch», «taxonom»"),
    # Card §3 (appendix E).
    ("ortego2026vixml", "bias towards head labels"),
    ("yu2022pecos", "29 місяців на 1 CPU і ≈ 5 TB"),
    ("yu2022pecos", "2.1% міток мають >100"),
    # Card §3 (§3, p. 14).
    ("yu2022pecos", "this hierarchy can be directly used within XR-LINEAR"),
    ("bertinetto2020making", "2012–2017"),
    # Card §7 (§6.2).
    ("jain2016extreme", "disproportionately reduce the support of tail labels"),
    # Card §5 (Table VI, p. 8): accuracy falls with depth.
    ("moiraghi2024zeroshot", "Table VI"),
)

# Letter and name of each challenge axis, in matrix order.
AXES = (
    ("S", "масштаб"),
    ("H", "ієрархія"),
    ("T", "довгий хвіст"),
    ("M", "модальність"),
)

# Fill colour, sign colour and dashed frame of each kind of interaction.
CELL_STYLES: Mapping[str, tuple[str, str, bool]] = {
    # Conflict: a tint of Okabe-Ito vermillion.
    "conflict": ("#F0BFA8", "#9E3400", False),
    # Synergy: a tint of Okabe-Ito bluish green.
    "synergy": ("#D5EDE3", "#00694C", False),
    # Unexplored: grey with a dashed frame.
    "unknown": ("#F0F0F0", "#444444", True),
    # Conflict or unexplored: the conflict tint with a dashed frame.
    "mixed": ("#F0BFA8", "#9E3400", True),
}
# Kind, sign and label of the legend entries.
LEGEND_ENTRIES = (
    ("conflict", "⊖", "конфлікт"),
    ("synergy", "⊕", "синергія"),
    ("unknown", "∅", "не досліджено"),
)
DIAGONAL_FACE = "#3A3A3A"
DIAGONAL_TEXT_COLOR = "white"
DIAGONAL_SECTIONS_COLOR = "#DDDDDD"
EDGE_COLOR = "#6E6E6E"
KEYS_COLOR = "#3E3E3E"
DASHED_FRAME = (0, (2.2, 1.4))

THIN_SPACE = "\u2009"  # Separator of thousands in the figure.

FIG_WIDTH_IN = 7.0  # Double-column width.
FIG_HEIGHT_IN = 3.6
LEFT_MARGIN_IN = 0.16  # Strip for the row letters.
TOP_MARGIN_IN = 0.18  # Strip for the column headers.
CELL_GAP_IN = 0.03
CELL_PAD_IN = 0.04  # Inner padding of a cell.
LINE_SPACING = 1.1  # Line spacing of multi-line text.
LINE_STEP_IN = 7 * LINE_SPACING / 72  # Line step of 7 pt text.
CELL_WIDTH_IN = (FIG_WIDTH_IN - LEFT_MARGIN_IN - 0.02 - 3 * CELL_GAP_IN) / 4
CELL_HEIGHT_IN = (FIG_HEIGHT_IN - TOP_MARGIN_IN - 0.02 - 3 * CELL_GAP_IN) / 4
USABLE_WIDTH_IN = CELL_WIDTH_IN - 2 * CELL_PAD_IN
FIGURE_RECT: Rect = (0.0, 0.0, FIG_WIDTH_IN, FIG_HEIGHT_IN)

CAPTION = (
    "Попарні взаємодії викликів масштабу, ієрархії, довгого хвоста і "
    "модальності (у позначеннях рисунка: S, H, T, M): "
    "знак (⊖ конфлікт, ⊕ синергія, ∅ не досліджено), кількісний показник, "
    "репрезентативні роботи, розділи з розбором; діагональ — ключове "
    "обмеження на кожній осі (§1.2). "
    "За даними джерел, Табл. 8 і протоколу пошуку (§2.6)."
)


@dataclasses.dataclass(frozen=True)
class SourceData:
    """Numbers that the figure reads from the data files.

    Attributes:
        hmcn_max_labels: Largest label space of HMCN in Table 8.
        maple_max_labels: Largest label space of MAPLE in Table 8.
        search_date: Date of the round-2 search, in ISO format.
        n_controls: Number of control works of that search.
        n_xmc_tail_taxonomy: Number of works found at XMC scale that use a
            given taxonomy as the tail mechanism.
        max_labels_tail_taxonomy: Largest label space among the works with a
            given taxonomy and a claim about the tail.
        cpv_languages: Number of languages of the CPV.
        ted_languages: Number of languages of the TED corpus.
    """

    hmcn_max_labels: int
    maple_max_labels: int
    search_date: str
    n_controls: int
    n_xmc_tail_taxonomy: int
    max_labels_tail_taxonomy: int
    cpv_languages: int
    ted_languages: int


@dataclasses.dataclass(frozen=True)
class DiagonalCell:
    """Content of a diagonal cell, which describes one challenge axis.

    Attributes:
        name: Letter and name of the axis.
        hook: What breaks on the axis.
        sections: Article section that covers the axis.
    """

    name: str
    hook: str
    sections: str


@dataclasses.dataclass(frozen=True)
class InteractionCell:
    """Content of an off-diagonal cell, the interaction of two axes.

    Attributes:
        kind: Kind of the interaction, a key of CELL_STYLES.
        glyph: Sign of the interaction.
        headline: The large quantitative hook.
        hook: Short context of the headline.
        keys: Representative works.
        sections: Article sections that discuss the pair.
    """

    kind: str
    glyph: str
    headline: str
    hook: str
    keys: str
    sections: str


@dataclasses.dataclass(frozen=True)
class PlacedText:
    """A text of the figure together with the cell it must stay inside.

    Attributes:
        artist: The matplotlib text.
        rect: Bounds of the enclosing cell, or None for a text outside the
            cells.
        tag: Name of the text in the messages of the layout verifier.
    """

    artist: Text
    rect: Rect | None
    tag: str


def load_t8_max_labels(key: str) -> int:
    """Reads max_L of one work from the preview of Table 8.

    Args:
        key: Bibliographic key of the work.

    Returns:
        The largest label space reported for the work.

    Raises:
        KeyError: If the table has no row for the key.
    """
    with open(T8_CSV, newline="", encoding="utf-8") as table:
        for row in csv.DictReader(table):
            if row["key"] == key:
                return int(row["max_L"])
    raise KeyError(f"T8: рядок {key} не знайдено")


def load_data() -> SourceData:
    """Loads the numbers of the figure from the data files.

    Returns:
        The loaded numbers.

    Raises:
        ValueError: If the search log or the index record of the TED corpus
            does not have the expected content.
    """
    # Table 8, rows wehrmann2018hmcn and koloski2026maple: 4130 and 561.
    hmcn_max_labels = load_t8_max_labels("wehrmann2018hmcn")
    maple_max_labels = load_t8_max_labels("koloski2026maple")

    facts: list[Any] = json.loads(TAIL_FACTS_JSON.read_text(encoding="utf-8"))
    # Records 0 and 2 of the search log: 2026-09-07.
    search_date = facts[2]["date_accessed"]
    window = facts[0]["value"]["window"]
    if search_date not in window:
        raise ValueError(
            f"Search date {search_date} is not in the search window: {window}"
        )
    outcome = facts[2]["value"]
    found = outcome["given_taxonomy_as_tail_mechanism_found"]

    cpv: list[Any] = json.loads(CPV_FACTS_JSON.read_text(encoding="utf-8"))
    index: list[Any] = json.loads(INDEX_JSON.read_text(encoding="utf-8"))
    ted = next(
        record for record in index if record["key"] == "ahmia2018tedcorpora"
    )
    match = re.search(r"(\d+) languages", ted["abstract"])
    if match is None:
        raise ValueError(
            "The abstract of ahmia2018tedcorpora in lit/index.json does not "
            "state the number of languages."
        )

    return SourceData(
        hmcn_max_labels=hmcn_max_labels,
        maple_max_labels=maple_max_labels,
        search_date=search_date,
        # Record 1 of the search log: 3 works.
        n_controls=len(facts[1]["value"]),
        # Record 2 of the search log: 0 works and L = 15761.
        n_xmc_tail_taxonomy=len(found[XMC_TAIL_TAXONOMY_GROUP]),
        max_labels_tail_taxonomy=outcome[TAIL_TAXONOMY_MAX_LABELS_KEY],
        # Record 19 of lit/facts/r2-applied-cpv.json: 23.
        cpv_languages=cpv[19]["value"]["languages_in_xml"],
        # Abstract of ahmia2018tedcorpora in lit/index.json: 24.
        ted_languages=int(match.group(1)),
    )


def verify_card_quotes() -> None:
    """Checks that every fragment of CARD_QUOTES occurs in its source card.

    Raises:
        ValueError: If a card no longer contains a quoted fragment.
    """
    for key, fragment in CARD_QUOTES:
        text = (CARDS_DIR / f"{key}.md").read_text(encoding="utf-8")
        if fragment not in text:
            raise ValueError(
                f"cards/{key}.md не містить «{fragment}» — "
                "перевірте число у скрипті"
            )


def format_int(number: int) -> str:
    """Formats an integer with thin spaces between the groups of thousands.

    Args:
        number: The integer to format.

    Returns:
        The formatted number, for example "4 528 191" with thin spaces.
    """
    return f"{number:,}".replace(",", THIN_SPACE)


def diagonal_cells() -> list[DiagonalCell]:
    """Builds the content of the four diagonal cells.

    Returns:
        The cells in the order of AXES.
    """
    return [
        DiagonalCell(
            name="S — масштаб",
            hook=(
                f"OvA на Wiki-500K: ≈ {OVA_TRAINING_MONTHS} міс. на 1 CPU "
                f"і ≈ {OVA_MODEL_SIZE_TB} ТБ моделі"
            ),
            sections="§7",
        ),
        DiagonalCell(
            name="H — ієрархія",
            hook=(
                "тяжкість помилки (висота LCA) незмінна "
                f"{SEVERITY_YEARS} при падінні top-1"
            ),
            sections="§8",
        ),
        DiagonalCell(
            name="T — довгий хвіст",
            hook=(
                f"лише {TAIL_LABELS_PERCENT} % міток Wiki-500K мають > "
                f"{TAIL_EXAMPLES_THRESHOLD} прикладів; PSP@k змішує хвіст "
                "і пропуски"
            ),
            sections="§9",
        ),
        DiagonalCell(
            name="M — модальність",
            hook=(
                "крос-модальність у домені — є; міждоменне перенесення "
                "структури — ні"
            ),
            sections="§10",
        ),
    ]


def interaction_cells(
    data: SourceData,
) -> dict[tuple[int, int], InteractionCell]:
    """Builds the content of the six off-diagonal cells.

    Args:
        data: Numbers read from the data files.

    Returns:
        The cells by (row, column) of the matrix, in drawing order.
    """
    tail_max_labels = format_int(data.max_labels_tail_taxonomy)
    return {
        # Scale and hierarchy. Bonsai §2.4 prints "(0.95)^16 ≈ 0.46", while
        # arithmetically 0.95^16 = 0.44. The exponent is therefore not shown,
        # and the number 0.46 is the one used in §1.2 of the article.
        (0, 1): InteractionCell(
            kind="conflict",
            glyph="⊖",
            headline=(
                f"≈ {BONSAI_PATH_PROBABILITY} за {BONSAI_TREE_DEPTH} рівнів"
            ),
            hook=(
                f"глибина {BONSAI_TREE_DEPTH} (Amazon-3M); HMC-мережі ≤ "
                f"{format_int(data.hmcn_max_labels)} вузлів"
            ),
            keys="Bonsai, HMCN, C-HMCNN, PECOS",
            sections="§8.2, 8.3",
        ),
        # Scale and long tail.
        (0, 2): InteractionCell(
            kind="conflict",
            glyph="⊖",
            headline=f"{BONSAI_PSP5_GAIN} PSP@5",
            hook=(
                "зняття балансу покриття; OvA на PSP усе ще кращі; "
                "помилки вузлів ріжуть хвіст"
            ),
            keys="Bonsai, Parabel, PfastreXML",
            sections="§7.3, 8.5, 9",
        ),
        # Scale and modality.
        (0, 3): InteractionCell(
            kind="synergy",
            glyph="⊕",
            headline=f"$L$ = {format_int(MUFIN_MAX_LABELS)}",
            hook=(
                f"MUFIN: список кандидатів ≤ {MUFIN_SHORTLIST_SIZE} міток; "
                f"ViXML: {VIXML_HOURS_DISTILBERT} год (DistilBERT) проти "
                f"{VIXML_HOURS_QWEN} год (Qwen2.5-3B)"
            ),
            keys="MUFIN, ViXML",
            sections="§7.6, 10",
        ),
        # Hierarchy and long tail.
        (1, 2): InteractionCell(
            kind="mixed",
            glyph="⊖/∅",
            headline=f"$L_{{\\max}}$ = {tail_max_labels}",
            hook=(
                "таксономія як механізм хвоста: "
                f"{data.n_xmc_tail_taxonomy} праць при $L \\geq 10^5$ "
                f"({data.search_date}), контроль — {data.n_controls}"
            ),
            keys="Xu 2026, Kim 2024, Singh 2026",
            sections="§8.4, 9, 13 (проблема 5)",
        ),
        # Hierarchy and modality.
        (1, 3): InteractionCell(
            kind="unknown",
            glyph="∅",
            headline=f"{VIXML_HIERARCHY_MENTIONS} входжень",
            hook=(
                "«hierarch»/«taxonom» у ViXML; VLM з урахуванням ієрархії: "
                f"$L \\leq {data.maple_max_labels}$"
            ),
            keys="MUFIN, ViXML, MAPLE, Li 2025",
            sections="§10",
        ),
        # Long tail and modality.
        (2, 3): InteractionCell(
            kind="conflict",
            glyph="⊖",
            headline=f"{MUFIN_POPULARITY_BINS} інтервалів",
            hook=(
                "MUFIN: виграш без втрати на хвості; ViXML: пошукове "
                "доповнення — зсув до голови"
            ),
            keys="ViXML, MUFIN",
            sections="§9, 10",
        ),
    }


def column_x(col: int) -> float:
    """Returns the x coordinate of the left edge of a matrix column.

    Args:
        col: Index of the column, from 0.

    Returns:
        The coordinate in inches.
    """
    return LEFT_MARGIN_IN + col * (CELL_WIDTH_IN + CELL_GAP_IN)


def row_y(row: int) -> float:
    """Returns the y coordinate of the top edge of a matrix row.

    Args:
        row: Index of the row, from 0.

    Returns:
        The coordinate in inches, measured from the top of the figure.
    """
    return TOP_MARGIN_IN + row * (CELL_HEIGHT_IN + CELL_GAP_IN)


def split_tokens(content: str) -> list[str]:
    """Splits a text at spaces, keeping every $...$ formula in one token.

    Args:
        content: The text to split.

    Returns:
        The tokens of the text, without empty ones.
    """
    tokens = []
    token = ""
    in_math = False
    for char in content:
        if char == "$":
            in_math = not in_math
        if char == " " and not in_math:
            if token:
                tokens.append(token)
            token = ""
        else:
            token += char
    if token:
        tokens.append(token)
    return tokens


def sticks_out(inner: Rect, outer: Rect, tolerance: float) -> bool:
    """Tells whether a rectangle leaves another one by more than a tolerance.

    Args:
        inner: The rectangle that should stay inside.
        outer: The enclosing rectangle.
        tolerance: Allowed overshoot in inches.

    Returns:
        True if any side of inner lies outside outer.
    """
    return (
        inner[0] < outer[0] - tolerance
        or inner[1] < outer[1] - tolerance
        or inner[2] > outer[2] + tolerance
        or inner[3] > outer[3] + tolerance
    )


def overlap(first: Rect, second: Rect, tolerance: float) -> bool:
    """Tells whether two rectangles overlap by more than a tolerance.

    Args:
        first: One rectangle.
        second: The other rectangle.
        tolerance: Overlap in inches that is still ignored.

    Returns:
        True if the rectangles overlap.
    """
    return (
        first[0] < second[2] - tolerance
        and second[0] < first[2] - tolerance
        and first[1] < second[3] - tolerance
        and second[1] < first[3] - tolerance
    )


class Canvas:
    """A figure addressed in inches, y pointing down, that measures its texts.

    Every text placed with text() is remembered together with its cell, so
    that check() can verify the finished layout.

    Attributes:
        fig: The matplotlib figure.
        ax: The invisible axes that cover the whole figure.
        texts: The texts placed so far.
    """

    def __init__(self) -> None:
        """Creates the figure and its axes in inch coordinates."""
        self.fig = plt.figure(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN))
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, FIG_WIDTH_IN)
        self.ax.set_ylim(FIG_HEIGHT_IN, 0)
        self.ax.axis("off")
        self.texts: list[PlacedText] = []

    def _add_text(
        self, x: float, y: float, content: str, props: Mapping[str, float | str]
    ) -> Text:
        """Adds a text to the axes.

        Args:
            x: Horizontal position in inches.
            y: Vertical position in inches.
            content: The text.
            props: Text properties for Axes.text.

        Returns:
            The created text.
        """
        # Naming fontdict makes the type checker match props with the free
        # keyword arguments of Axes.text only.
        return self.ax.text(x, y, content, fontdict=None, **props)

    def measure(
        self, content: str, **props: float | str
    ) -> tuple[float, float]:
        """Measures a text as the renderer of the figure draws it.

        Args:
            content: The text.
            **props: Text properties for Axes.text, such as fontsize.

        Returns:
            The width and the height of the text in inches.
        """
        probe = self._add_text(0, 0, content, props)
        bbox = probe.get_window_extent()
        probe.remove()
        return bbox.width / self.fig.dpi, bbox.height / self.fig.dpi

    def wrap(
        self, content: str, max_width: float, **props: float | str
    ) -> list[str]:
        """Breaks a text into lines that fit a width.

        Args:
            content: The text.
            max_width: Available width in inches.
            **props: Text properties for Axes.text, such as fontsize.

        Returns:
            The lines of the text, top to bottom.
        """
        lines = []
        line = ""
        for token in split_tokens(content):
            candidate = f"{line} {token}" if line else token
            if self.measure(candidate, **props)[0] <= max_width:
                line = candidate
            else:
                if line:
                    lines.append(line)
                line = token
        if line:
            lines.append(line)
        return lines

    def text(
        self,
        x: float,
        y: float,
        content: str,
        rect: Rect | None,
        tag: str,
        **props: float | str,
    ) -> Text:
        """Places a text and registers it for the layout check.

        Args:
            x: Horizontal position in inches.
            y: Vertical position in inches, measured from the top.
            content: The text.
            rect: Bounds of the cell that must contain the text, or None.
            tag: Name of the text in the messages of the layout verifier.
            **props: Text properties for Axes.text.

        Returns:
            The created text.
        """
        artist = self._add_text(x, y, content, props)
        self.texts.append(PlacedText(artist, rect, tag))
        return artist

    def extent(self, artist: Text) -> Rect:
        """Returns the bounds of a text in canvas coordinates.

        Args:
            artist: A text of this canvas.

        Returns:
            The bounds (x0, y0, x1, y1) in inches, y pointing down.
        """
        bbox = artist.get_window_extent()
        dpi = self.fig.dpi
        # The y axis of the renderer points up, the y axis of the canvas
        # points down.
        return (
            bbox.x0 / dpi,
            FIG_HEIGHT_IN - bbox.y1 / dpi,
            bbox.x1 / dpi,
            FIG_HEIGHT_IN - bbox.y0 / dpi,
        )

    def _clipping_problems(self, tolerance: float) -> list[str]:
        """Lists the texts that leave the figure or their cell.

        Args:
            tolerance: Allowed overshoot in inches.

        Returns:
            One message for each violation.
        """
        problems = []
        for placed in self.texts:
            bounds = self.extent(placed.artist)
            x0, y0, x1, y1 = bounds
            span = f"({x0:.2f},{y0:.2f})–({x1:.2f},{y1:.2f})"
            if sticks_out(bounds, FIGURE_RECT, tolerance):
                problems.append(f"{placed.tag}: за межами фігури {span}")
            if placed.rect is not None and sticks_out(
                bounds, placed.rect, tolerance
            ):
                problems.append(
                    f"{placed.tag}: виходить за клітинку {span} ⊄ "
                    f"{placed.rect}"
                )
        return problems

    def _overlap_problems(self, tolerance: float) -> list[str]:
        """Lists the pairs of overlapping texts that share a cell.

        Args:
            tolerance: Overlap in inches that is still ignored.

        Returns:
            One message for each overlapping pair.
        """
        by_rect: dict[Rect | None, list[PlacedText]] = {}
        for placed in self.texts:
            by_rect.setdefault(placed.rect, []).append(placed)
        problems = []
        for group in by_rect.values():
            for first, second in itertools.combinations(group, 2):
                if overlap(
                    self.extent(first.artist),
                    self.extent(second.artist),
                    tolerance,
                ):
                    problems.append(
                        f"перекриття: «{first.tag}» × «{second.tag}»"
                    )
        return problems

    def check(self, tolerance: float = 0.006) -> list[str]:
        """Looks for clipped and overlapping texts in the finished layout.

        A text must stay inside the figure and inside its cell, the texts of
        one cell must not overlap, and the tight bounding box of the figure
        must not exceed the figure.

        Args:
            tolerance: Allowed overshoot in inches.

        Returns:
            The problems found; empty if the layout is clean.
        """
        problems = self._clipping_problems(tolerance)
        problems += self._overlap_problems(tolerance)
        tight = self.fig.get_tightbbox()
        if sticks_out(
            (tight.x0, tight.y0, tight.x1, tight.y1), FIGURE_RECT, tolerance
        ):
            problems.append(f"tight bbox виходить за фігуру: {tight}")
        return problems


def frame_linestyle(dashed: bool) -> str | tuple[int, tuple[float, float]]:
    """Returns the matplotlib line style of a cell frame.

    Args:
        dashed: Whether the frame is dashed.

    Returns:
        The line style for a Rectangle.
    """
    return DASHED_FRAME if dashed else "solid"


def draw_cell_frame(
    canvas: Canvas, row: int, col: int, face: str, dashed: bool
) -> Rect:
    """Draws the filled frame of a matrix cell.

    Args:
        canvas: The canvas to draw on.
        row: Row of the cell.
        col: Column of the cell.
        face: Fill colour.
        dashed: Whether the frame is dashed.

    Returns:
        The bounds of the cell.
    """
    x, y = column_x(col), row_y(row)
    canvas.ax.add_patch(
        Rectangle(
            (x, y),
            CELL_WIDTH_IN,
            CELL_HEIGHT_IN,
            facecolor=face,
            edgecolor=EDGE_COLOR,
            linewidth=0.6,
            linestyle=frame_linestyle(dashed),
            zorder=1,
        )
    )
    return (x, y, x + CELL_WIDTH_IN, y + CELL_HEIGHT_IN)


def draw_diagonal_cell(canvas: Canvas, index: int, cell: DiagonalCell) -> None:
    """Draws a diagonal cell: axis name, what breaks, section.

    Args:
        canvas: The canvas to draw on.
        index: Row and column of the cell.
        cell: Content of the cell.
    """
    rect = draw_cell_frame(canvas, index, index, DIAGONAL_FACE, False)
    x, y = rect[0] + CELL_PAD_IN, rect[1] + CELL_PAD_IN
    tag = f"diag {cell.name}"
    canvas.text(
        x,
        y,
        cell.name,
        rect,
        f"{tag} name",
        fontsize=8,
        fontweight="bold",
        color=DIAGONAL_TEXT_COLOR,
        ha="left",
        va="top",
        zorder=3,
    )
    lines = canvas.wrap(cell.hook, USABLE_WIDTH_IN, fontsize=7)
    canvas.text(
        x,
        y + 0.16,
        "\n".join(lines),
        rect,
        f"{tag} hook",
        fontsize=7,
        color=DIAGONAL_TEXT_COLOR,
        ha="left",
        va="top",
        linespacing=LINE_SPACING,
        zorder=3,
    )
    canvas.text(
        rect[2] - CELL_PAD_IN,
        rect[3] - CELL_PAD_IN,
        cell.sections,
        rect,
        f"{tag} sec",
        fontsize=7,
        color=DIAGONAL_SECTIONS_COLOR,
        ha="right",
        va="bottom",
        zorder=3,
    )


def draw_headline(
    canvas: Canvas, rect: Rect, tag: str, cell: InteractionCell
) -> None:
    """Draws the sign of an interaction and the large number next to it.

    Args:
        canvas: The canvas to draw on.
        rect: Bounds of the cell.
        tag: Name of the cell in the messages of the layout verifier.
        cell: Content of the cell.
    """
    x = rect[0] + CELL_PAD_IN
    baseline = rect[1] + CELL_PAD_IN + 0.12
    glyph = canvas.text(
        x,
        baseline,
        cell.glyph,
        rect,
        f"{tag} glyph",
        fontsize=11,
        color=CELL_STYLES[cell.kind][1],
        ha="left",
        va="baseline",
        zorder=3,
    )
    glyph_x0, _, glyph_x1, _ = canvas.extent(glyph)
    glyph_width = glyph_x1 - glyph_x0
    # A long headline (cell S×H) gets a smaller font, but not below 8 pt.
    fontsize: float = 10
    while fontsize > 8:
        headline_width = canvas.measure(
            cell.headline, fontsize=fontsize, fontweight="bold"
        )[0]
        if glyph_width + 0.05 + headline_width <= USABLE_WIDTH_IN:
            break
        fontsize -= 0.5
    canvas.text(
        x + glyph_width + 0.05,
        baseline,
        cell.headline,
        rect,
        f"{tag} big",
        fontsize=fontsize,
        fontweight="bold",
        ha="left",
        va="baseline",
        zorder=3,
    )


def draw_cell_footer(
    canvas: Canvas, rect: Rect, tag: str, cell: InteractionCell
) -> Text:
    """Draws the sections and the representative works of a cell.

    The sections go to the right end of the bottom line. The works start at
    the left of the same line if both fit, otherwise they are wrapped and
    placed one line higher.

    Args:
        canvas: The canvas to draw on.
        rect: Bounds of the cell.
        tag: Name of the cell in the messages of the layout verifier.
        cell: Content of the cell.

    Returns:
        The text of the representative works.
    """
    x = rect[0] + CELL_PAD_IN
    bottom = rect[3] - CELL_PAD_IN
    keys_font: dict[str, float | str] = {
        "fontsize": 7,
        "fontstyle": "italic",
        "color": KEYS_COLOR,
    }
    sections_width = canvas.measure(cell.sections, fontsize=7)[0]
    canvas.text(
        rect[2] - CELL_PAD_IN,
        bottom,
        cell.sections,
        rect,
        f"{tag} sec",
        ha="right",
        va="bottom",
        zorder=3,
        fontsize=7,
    )
    keys_width = canvas.measure(cell.keys, **keys_font)[0]
    if keys_width + sections_width + 0.08 <= USABLE_WIDTH_IN:
        return canvas.text(
            x,
            bottom,
            cell.keys,
            rect,
            f"{tag} keys",
            ha="left",
            va="bottom",
            zorder=3,
            **keys_font,
        )
    lines = canvas.wrap(cell.keys, USABLE_WIDTH_IN, **keys_font)
    return canvas.text(
        x,
        bottom - LINE_STEP_IN,
        "\n".join(lines),
        rect,
        f"{tag} keys",
        ha="left",
        va="bottom",
        linespacing=LINE_SPACING,
        zorder=3,
        **keys_font,
    )


def draw_interaction_cell(
    canvas: Canvas, row: int, col: int, cell: InteractionCell
) -> None:
    """Draws an off-diagonal cell and reports its vertical slack.

    Prints the number of context lines and the gap between the context and
    the representative works, and warns on stderr if they collide.

    Args:
        canvas: The canvas to draw on.
        row: Row of the cell.
        col: Column of the cell.
        cell: Content of the cell.
    """
    face, _, dashed = CELL_STYLES[cell.kind]
    rect = draw_cell_frame(canvas, row, col, face, dashed)
    x, y = rect[0] + CELL_PAD_IN, rect[1] + CELL_PAD_IN
    tag = f"cell {AXES[row][0]}×{AXES[col][0]}"
    draw_headline(canvas, rect, tag, cell)
    lines = canvas.wrap(cell.hook, USABLE_WIDTH_IN, fontsize=7)
    hook = canvas.text(
        x,
        y + 0.175,
        "\n".join(lines),
        rect,
        f"{tag} hook",
        fontsize=7,
        ha="left",
        va="top",
        linespacing=LINE_SPACING,
        zorder=3,
    )
    hook_bottom = canvas.extent(hook)[3]
    keys = draw_cell_footer(canvas, rect, tag, cell)
    keys_top = canvas.extent(keys)[1]
    slack = keys_top - hook_bottom
    print(f"  {tag}: контекст {len(lines)} ряд., запас {slack * 72:+.1f} pt")
    if slack < 0.0:
        print(f"WARNING {tag}: контекст налізає на ключі", file=sys.stderr)


def draw_headers(canvas: Canvas) -> None:
    """Draws the column headers and the row letters of the matrix.

    Args:
        canvas: The canvas to draw on.
    """
    for col, (letter, name) in enumerate(AXES):
        canvas.text(
            column_x(col) + CELL_WIDTH_IN / 2,
            TOP_MARGIN_IN - 0.05,
            f"{letter} — {name}",
            None,
            f"head col {letter}",
            fontsize=8,
            fontweight="bold",
            ha="center",
            va="bottom",
        )
    for row, (letter, _) in enumerate(AXES):
        canvas.text(
            LEFT_MARGIN_IN / 2 - 0.01,
            row_y(row) + CELL_HEIGHT_IN / 2,
            letter,
            None,
            f"head row {letter}",
            fontsize=8,
            fontweight="bold",
            ha="center",
            va="center",
        )


def draw_legend(canvas: Canvas) -> None:
    """Draws the legend of the signs in the empty cell (H, S).

    Args:
        canvas: The canvas to draw on.
    """
    x0, y0 = column_x(0) + 0.02, row_y(1) + 0.02
    canvas.text(
        x0,
        y0,
        "Знак взаємодії",
        None,
        "legend title",
        fontsize=7,
        fontweight="bold",
        ha="left",
        va="top",
    )
    step = 0.185
    for index, (kind, glyph, label) in enumerate(LEGEND_ENTRIES):
        face, glyph_color, dashed = CELL_STYLES[kind]
        y = y0 + 0.17 + index * step
        canvas.ax.add_patch(
            Rectangle(
                (x0, y),
                0.3,
                0.14,
                facecolor=face,
                edgecolor=EDGE_COLOR,
                linewidth=0.6,
                linestyle=frame_linestyle(dashed),
            )
        )
        canvas.text(
            x0 + 0.15,
            y + 0.07,
            glyph,
            None,
            f"legend glyph {glyph}",
            fontsize=9,
            color=glyph_color,
            ha="center",
            va="center",
        )
        canvas.text(
            x0 + 0.37,
            y + 0.07,
            label,
            None,
            f"legend label {label}",
            fontsize=7,
            ha="left",
            va="center",
        )
    note = canvas.wrap(
        "⊖/∅ — конфлікт за наявними даними, при $L \\geq 10^5$ не досліджено",
        CELL_WIDTH_IN - 0.04,
        fontsize=7,
    )
    canvas.text(
        x0,
        y0 + 0.17 + 3 * step + 0.02,
        "\n".join(note),
        None,
        "legend note",
        fontsize=7,
        ha="left",
        va="top",
        linespacing=LINE_SPACING,
    )


def draw_footnote(canvas: Canvas, data: SourceData) -> None:
    """Draws the footnote on the fifth axis in the cells (M, S) and (M, H).

    Args:
        canvas: The canvas to draw on.
        data: Numbers read from the data files.
    """
    footnote = (
        f"П'ята вісь — багатомовність ({data.cpv_languages} мови CPV; "
        f"{data.ted_languages} мови TED) — "
        "поза межами огляду, проблема 9 (§13)."
    )
    width = 2 * CELL_WIDTH_IN + CELL_GAP_IN - 0.04
    lines = canvas.wrap(footnote, width, fontsize=7)
    canvas.text(
        column_x(0) + 0.02,
        row_y(3) + CELL_HEIGHT_IN - 0.02,
        "\n".join(lines),
        None,
        "footnote",
        fontsize=7,
        ha="left",
        va="bottom",
        linespacing=LINE_SPACING,
        color="#222222",
    )


def build_figure(data: SourceData) -> Canvas:
    """Draws the whole figure on a new canvas.

    Args:
        data: Numbers read from the data files.

    Returns:
        The canvas with the finished figure.
    """
    canvas = Canvas()
    for index, diagonal_cell in enumerate(diagonal_cells()):
        draw_diagonal_cell(canvas, index, diagonal_cell)
    for (row, col), cell in interaction_cells(data).items():
        draw_interaction_cell(canvas, row, col, cell)
    draw_headers(canvas)
    draw_legend(canvas)
    draw_footnote(canvas, data)
    return canvas


def save_outputs(canvas: Canvas) -> None:
    """Writes the figure, its caption and its width class.

    Args:
        canvas: The canvas with the finished figure.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    canvas.fig.savefig(OUT_DIR / f"{FIG_NAME}.pdf", format="pdf")
    canvas.fig.savefig(OUT_DIR / f"{FIG_NAME}.png", format="png", dpi=300)
    (OUT_DIR / f"{FIG_NAME}.caption.txt").write_text(
        CAPTION + "\n", encoding="utf-8"
    )
    (OUT_DIR / f"{FIG_NAME}.width.txt").write_text("double\n", encoding="utf-8")


def run_selftest() -> None:
    """Checks that the layout verifier reports planted defects.

    Places a deliberately overlong text and a second text over it in one
    cell. The verifier must report both the overflow and the overlap.

    Raises:
        RuntimeError: If the verifier misses one of the planted defects.
    """
    canvas = Canvas()
    rect = draw_cell_frame(canvas, 0, 0, "#FFFFFF", False)
    x, y = rect[0] + CELL_PAD_IN, rect[1] + CELL_PAD_IN
    canvas.text(
        x,
        y,
        "x" * 80,
        rect,
        "selftest overflow",
        fontsize=7,
        ha="left",
        va="top",
    )
    canvas.text(
        x, y, "y" * 5, rect, "selftest overlap", fontsize=7, ha="left", va="top"
    )
    problems = canvas.check()
    for expected in ("виходить за клітинку", "перекриття"):
        if not any(expected in problem for problem in problems):
            raise RuntimeError(
                f"The layout verifier did not report «{expected}»: {problems}"
            )
    plt.close(canvas.fig)
    print(
        "selftest OK:",
        len(problems),
        "проблем(и) помічено, як і очікувалось",
    )


def configure_matplotlib() -> None:
    """Selects the Agg backend and sets the fonts of the figure."""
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


def main() -> None:
    """Draws the figure, verifies its layout and writes the output files.

    The exit status is 1 if the layout verifier reports a problem.
    """
    configure_matplotlib()
    if "--selftest" in sys.argv:
        run_selftest()
    data = load_data()
    verify_card_quotes()
    canvas = build_figure(data)
    problems = canvas.check()
    for problem in problems:
        print("PROBLEM:", problem, file=sys.stderr)
    save_outputs(canvas)
    print(
        f"OK: {OUT_DIR / FIG_NAME}.pdf/.png  "
        f"({FIG_WIDTH_IN} × {FIG_HEIGHT_IN} in), "
        f"caption {len(CAPTION.split())} слів, "
        f"{len(problems)} проблем(и) верифікатора"
    )
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
