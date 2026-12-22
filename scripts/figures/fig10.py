"""Draws Fig. 10: the map from empirical cells to open problems to directions.

The left column lists eleven empirical cells of the survey, each a gap or a
finding of Sections 1-12. An arrow leads from every cell to one of the ten
open problems of Section 13, and from every problem to one of three research
directions. A diamond marks the synthesis direction at the intersection of
problems 3, 5 and 6.

The content follows the figure specification and Section 13 of the
unpublished full article, neither of which is stored in this repository.
Subsection 13.3 is authoritative for the grouping of problems into directions
and for the synthesis node. Deviations from the specification, following the
section text:

  * 11 cells (the specification table plus Section 13), not the "eight" of
    the specification prose;
  * the dashed frame surrounds problems 3, 5 and 6 only (the synthesis node
    has exactly three incoming arrows, subsection 13.3); the specification
    prose also lists problem 1 there;
  * the cell of problem 7 is worded after subsection 13.2 (ECE@k is the one
    calibration metric of the seven in Table 12; Table 8 has no calibration
    column).

Layout: fixed coordinates in inches, no layout algorithm. The rows are
ordered by direction (problems 1-3 | 5-8, 10 | 4, 9) so that the arrows from
cells to problems to directions never cross and the group of problems 3, 5
and 6 is contiguous.

Every number on the figure is read from the data or checked against it:

  * article/tables/preview/T6_concept_matrix.csv, T8_hierarchy_losses.csv
    and T9_partition_schemes.csv, which are not stored in the repository
    because scripts/build_tables.py generates them;
  * lit/facts/r2-longtail-hierarchy.json;
  * lit/cards/*.md;
  * docs/spec-oglyad-article.md;
  * article/tables/T1_notation.md and
    article/tables/T12_metrics_assumptions.md, two tables of the unpublished
    full article that are not in this repository.

Output: article/figures/out/fig10.{pdf,png,caption.txt,width.txt}.

Run from any directory; the paths are resolved from the repository root:

    uv run python scripts/figures/fig10.py
"""

from collections.abc import Mapping, Sequence
import csv
import dataclasses
import glob
import itertools
import json
from pathlib import Path
import re
from typing import NamedTuple

import matplotlib
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch
from matplotlib.patches import FancyBboxPatch
from matplotlib.patches import Polygon
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "article" / "figures" / "out"
FIG_NAME = "fig10"

TABLES_DIR = ROOT / "article" / "tables"
T1_PATH = TABLES_DIR / "T1_notation.md"
T12_PATH = TABLES_DIR / "T12_metrics_assumptions.md"
T6_PATH = TABLES_DIR / "preview" / "T6_concept_matrix.csv"
T8_PATH = TABLES_DIR / "preview" / "T8_hierarchy_losses.csv"
T9_PATH = TABLES_DIR / "preview" / "T9_partition_schemes.csv"
FACTS_PATH = ROOT / "lit" / "facts" / "r2-longtail-hierarchy.json"
CARDS_DIR = ROOT / "lit" / "cards"
SPEC_PATH = ROOT / "docs" / "spec-oglyad-article.md"

FONT_PT = 7.0  # Body text of the cells.
NODE_FONT_PT = 7.5  # Problem nodes, direction labels and the diamond (bold).
LINE_SPACING = 1.10
LINE_HEIGHT_IN = FONT_PT * LINE_SPACING / 72.0

# Palette of the source sections: Okabe-Ito without yellow. Section 1 is a
# neutral grey because it lies outside the empirical Sections 3-12.
SECTION_COLORS = {
    "§1": "#8C8C8C",
    "§3": "#0072B2",  # Blue.
    "§6": "#D55E00",  # Vermillion.
    "§7": "#009E73",  # Bluish green.
    "§9": "#CC79A7",  # Reddish purple.
    "§10": "#E69F00",  # Orange.
    "§12": "#56B4E9",  # Sky blue.
}
INK = "#222222"
INK_SOFT = "#555555"
BOX_EDGE = "#9A9A9A"
DIRECTION_FILL = "#EFEFEF"

NBSP = "\u00a0"

# Membership in subsections 7.3 and 7.6 is not a column of Table 6, so these
# counts are the tallies of Section 7 of the full article itself: 23 of the
# 44 methods of subsection 7.3 are coded as R = 2, and (15 + 12) of the 33
# methods of subsection 7.6 have R = 0 or R = 1, which is 82 %. They fill
# row 4 of the specification table.
TREE_R23 = (23, 44)
ANN_R01 = (27, 33)
ANN_PCT = round(100 * ANN_R01[0] / ANN_R01[1])
# Subsection 13.2, problem 6: only schultheis2022missing and
# schultheis2023generalized explicitly separate the tail from missing labels.
# This is a reading judgement, not the result of a search.
N_SEPARATING_SOURCES = 2
# P@1 of Parabel on Wiki-500K as three sources report it. The values come
# from section 5 of the source cards:
#   prabhu2018parabel.md (Table 2, p. 8): 68.52;
#   jain2019slice.md (Table 2): 59.34;
#   chang2020xtransformer.md (Table 3, p. 7): 68.70.
PARABEL_P1 = ("68.52", "59.34", "68.70")
# The text of each card that confirms its value.
PARABEL_P1_EVIDENCE = (
    ("prabhu2018parabel.md", "68.52 / 38.55"),
    ("jain2019slice.md", "59.34"),
    ("chang2020xtransformer.md", "Parabel 68.70"),
)
# Section 1 of the survey specification names multilinguality as the fifth
# axis, which is deliberately out of scope.
SCOPE_STATEMENT = "Багатомовність — п'ята вісь"
TAIL_MECHANISM_KEY = (
    "XMC scale (L >= 10^5) with a given taxonomy as tail mechanism"
)
EXPECTED_METRICS = 7
N_CELLS = 11

# Geometry in inches; y grows downward.
FIG_WIDTH_IN = 7.0
MAX_HEIGHT_IN = 3.6
# Left and right edges of the cell boxes.
X_CELL0 = 0.02
X_CELL1 = 3.88
BAR_W = 0.055  # Coloured bar at the left edge of a cell.
PAD_X = 0.045
PAD_Y = 0.022
# Left and right edges of the problem nodes.
X_NODE0 = 4.15
X_NODE1 = 4.45
NODE_H = 0.17
# Left and right edges of the direction boxes.
X_DIR0 = 4.73
X_DIR1 = 5.61
# Left and right edges of the column with the diamond and its caption.
X_SYN0 = 5.71
X_SYN1 = 6.98
ROW_GAP = 0.03
TOP_MARGIN = 0.03
BOTTOM_MARGIN = 0.03
MIN_ROW_H = 0.19
TEXT_X0 = X_CELL0 + BAR_W + PAD_X
TEXT_WIDTH = X_CELL1 - PAD_X - TEXT_X0
TAG_GAP = 0.08
FRAME_PAD = 0.045
SYN_CX = (X_SYN0 + X_SYN1) / 2
SYN_W = X_SYN1 - X_SYN0 - 0.10
SYN_H = 0.44

PROBLEM_PREFIX = "П"
# The synthesis node of subsection 13.3 is the intersection of these problems.
SYNTHESIS_PROBLEMS = ("П3", "П5", "П6")
SYNTHESIS_LABEL = "гібридні архітектури\nз явною роллю ієрархії"

CAPTION = (
    "Карта «емпірична клітинка → проблема → напрям досліджень»: "
    "одинадцять клітинок §§1–12 і Табл. 1, 6–9, 12 (колір — "
    "розділ-джерело), десять проблем §13, напрями «архітектура й "
    "покриття», «хвіст і оцінювання», «межа обсягу»; ромб — зведений "
    "напрям проблем 3, 5, 6 («гібридні архітектури з явною роллю "
    "ієрархії»)."
)
MAX_CAPTION_WORDS = 45


class Direction(NamedTuple):
    """A research direction with the open problems that belong to it.

    Attributes:
        label: Text of the direction box.
        problems: Labels of the problems, from top to bottom.
    """

    label: str
    problems: tuple[str, ...]


# The grouping of subsection 13.3, which is authoritative.
DIRECTIONS = (
    Direction("Архітектура\nй покриття", ("П1", "П2", "П3")),
    Direction("Хвіст\nі оцінювання", ("П5", "П6", "П7", "П8", "П10")),
    Direction("Межа обсягу\nогляду", ("П4", "П9")),
)
PROBLEM_ORDER = tuple(
    problem for direction in DIRECTIONS for problem in direction.problems
)


@dataclasses.dataclass(frozen=True)
class SurveyNumbers:
    """Numbers that the cells quote, read from the data of the survey.

    The values in parentheses are those of the current data.

    Attributes:
        max_labels_given: Largest max L of a method with a given taxonomy in
            Table 9 (130 000).
        max_labels_any: Largest max L of any method in Table 9
            (120 293 341).
        scale_ratio: Rounded ratio of the two; own computation that
            subsection 13.1 quotes as the gap (925).
        n_methods: Number of methods in Table 6 (137).
        n_cross_domain: Number of them with the cross-domain modality (0).
        n_learned_index: Number of learned-index methods in Table 6 (10).
        n_learned_index_r4: Number of them with R = 4 (0).
        n_table8_rows: Number of rows of Table 8 (52).
        n_metrics: Number of metrics in Table 12 (7).
        largest_tail_labels: Largest L with a given taxonomy and a claim
            about the tail (15 761).
        n_psp_cards: Number of source cards that mention PSP@k (43).
    """

    max_labels_given: int
    max_labels_any: int
    scale_ratio: int
    n_methods: int
    n_cross_domain: int
    n_learned_index: int
    n_learned_index_r4: int
    n_table8_rows: int
    n_metrics: int
    largest_tail_labels: int
    n_psp_cards: int


@dataclasses.dataclass(frozen=True)
class Cell:
    """An empirical cell, one row of the left column.

    Attributes:
        number: Number of the cell in the specification table.
        section: Source section, a key of SECTION_COLORS.
        tag: Source reference printed in bold after the description.
        description: Text of the cell.
        problem: Label of the open problem that the cell leads to.
    """

    number: int
    section: str
    tag: str
    description: str
    problem: str


@dataclasses.dataclass(frozen=True)
class CellRow:
    """A cell with its wrapped text and its place in the left column.

    Attributes:
        cell: The cell.
        lines: Lines of the description. A trailing empty line is the line
            of the source tag when the tag does not fit after the text.
        tag_x: Left edge of the source tag, in inches.
        height: Height of the cell box, in inches.
        top: Top edge of the cell box, in inches from the top of the figure.
        center_y: Vertical centre of the cell box, in the same coordinates.
    """

    cell: Cell
    lines: tuple[str, ...]
    tag_x: float
    height: float
    top: float
    center_y: float


@dataclasses.dataclass(frozen=True)
class DirectionBox:
    """A direction with the place of its box.

    Attributes:
        direction: The direction.
        center_y: Vertical centre of the box, in inches from the top.
        height: Height of the box, in inches.
    """

    direction: Direction
    center_y: float
    height: float


@dataclasses.dataclass(frozen=True)
class Layout:
    """Vertical layout of the figure; all values are in inches.

    Attributes:
        rows: The cells from top to bottom.
        height: Height of the figure.
        node_y: Vertical centre of every problem node by problem label.
        directions: The direction boxes from top to bottom.
        synthesis_y: Vertical centre of the synthesis diamond.
    """

    rows: tuple[CellRow, ...]
    height: float
    node_y: Mapping[str, float]
    directions: tuple[DirectionBox, ...]
    synthesis_y: float


def format_count(count: int) -> str:
    """Formats an integer with non-breaking spaces between digit groups.

    Args:
        count: The number; it is not rounded.

    Returns:
        The number as text, for example "130 000" for 130000.
    """
    return f"{count:,}".replace(",", NBSP)


def parse_count(text: str | None) -> int | None:
    """Parses a table cell that holds a non-negative integer.

    Args:
        text: Cell text; None for a cell that the row lacks.

    Returns:
        The number, or None when the cell is not a plain integer.
    """
    if text is None or not re.fullmatch(r"\d+", text):
        return None
    return int(text)


def read_csv(path: Path) -> list[dict[str, str]]:
    """Reads a CSV table with a header row.

    Args:
        path: The file to read.

    Returns:
        The rows as dictionaries keyed by column name.
    """
    with path.open(newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def load_scale_gap() -> tuple[int, int]:
    """Reads the largest label counts with and without a given taxonomy.

    Returns:
        The max L of xue2008deep, the largest among the methods of Table 9
        with a given taxonomy, and the max L of mehta2024astra, the largest
        of all.

    Raises:
        ValueError: If one of the two methods no longer holds its maximum.
    """
    rows: dict[str, dict[str, str]] = {}
    for row in read_csv(T9_PATH):
        # The CSV repeats the row of xue2008deep; the first one is kept.
        rows.setdefault(row["key"], row)
    max_given = int(rows["xue2008deep"]["max_L"])
    max_any = int(rows["mehta2024astra"]["max_L"])
    counts = [
        (row["given_tax"] == "True", parse_count(row["max_L"]))
        for row in rows.values()
    ]
    if max_given != max(count for given, count in counts if given and count):
        raise ValueError(
            "xue2008deep no longer has the largest max L among the methods "
            f"with a given taxonomy in {T9_PATH.name}."
        )
    if max_any != max(count for _, count in counts if count):
        raise ValueError(
            f"mehta2024astra no longer has the largest max L in {T9_PATH.name}."
        )
    return max_given, max_any


def count_table8_rows() -> int:
    """Counts the rows of Table 8 and checks that it has no calibration.

    Returns:
        The number of rows.

    Raises:
        ValueError: If the table has a calibration column, which the cell of
            problem 7 denies.
    """
    rows = read_csv(T8_PATH)
    if any("calib" in column.lower() for column in rows[0]):
        raise ValueError(f"{T8_PATH.name} has a calibration column.")
    return len(rows)


def count_metrics() -> int:
    """Counts the metrics of Table 12 and checks that ECE@k is among them.

    Returns:
        The number of metrics.

    Raises:
        ValueError: If Table 12 does not list seven metrics with ECE@k among
            them, as the cell of problem 7 says.
    """
    metrics = re.findall(
        r"^\|\s*\*\*([^*]+)\*\*",
        T12_PATH.read_text(encoding="utf-8"),
        flags=re.MULTILINE,
    )
    has_ece = any(metric.startswith("ECE@k") for metric in metrics)
    if len(metrics) != EXPECTED_METRICS or not has_ece:
        raise ValueError(
            f"{T12_PATH.name} must list {EXPECTED_METRICS} metrics "
            f"including ECE@k, found {metrics}."
        )
    return len(metrics)


def check_notation_table() -> None:
    """Checks that Table 1 has the navigation cost quoted by cell 3.

    Raises:
        ValueError: If the row of the navigation cost is missing or reads
            differently.
    """
    pattern = r"cost\}_\{\\mathrm\{nav\}\}.*\\Theta\(m \\log_b L\)"
    if not re.search(pattern, T1_PATH.read_text(encoding="utf-8")):
        raise ValueError(
            f"{T1_PATH.name} has no navigation cost of Theta(m log_b L)."
        )


def load_largest_tail_precedent() -> int:
    """Reads the largest L with a given taxonomy and a claim about the tail.

    The number comes from record 2 of the facts file, which also states that
    no source uses a given taxonomy as a tail mechanism at the XMC scale.

    Returns:
        The label count of the largest precedent.

    Raises:
        ValueError: If the record lists a source at the XMC scale.
    """
    record = json.loads(FACTS_PATH.read_text(encoding="utf-8"))[2]["value"]
    largest = int(record["largest_L_with_given_taxonomy_and_tail_claim"])
    found = record["given_taxonomy_as_tail_mechanism_found"]
    if found[TAIL_MECHANISM_KEY] != []:
        raise ValueError(
            f"{FACTS_PATH.name} lists a given taxonomy as a tail mechanism "
            "at the XMC scale."
        )
    return largest


def count_psp_cards() -> int:
    """Counts the source cards that mention the PSP@k metric.

    Returns:
        The number of cards.
    """
    return sum(
        "PSP@" in Path(card).read_text(encoding="utf-8")
        for card in glob.glob(str(CARDS_DIR / "*.md"))
    )


def check_quotes() -> None:
    """Checks the texts that cells 10 and 11 rely on.

    Raises:
        ValueError: If a card lacks its P@1 value of Parabel or the survey
            specification lacks the statement on multilinguality.
    """
    for card_name, quote in PARABEL_P1_EVIDENCE:
        if quote not in (CARDS_DIR / card_name).read_text(encoding="utf-8"):
            raise ValueError(f"{card_name} does not contain {quote!r}.")
    if SCOPE_STATEMENT not in SPEC_PATH.read_text(encoding="utf-8"):
        raise ValueError(
            f"{SPEC_PATH.name} does not contain {SCOPE_STATEMENT!r}."
        )


def load_numbers() -> SurveyNumbers:
    """Loads every number of the figure and checks the fixed claims.

    Returns:
        The numbers that the cells quote.

    Raises:
        ValueError: If the data contradicts a claim that a cell makes.
    """
    max_given, max_any = load_scale_gap()

    methods = read_csv(T6_PATH)
    learned_index = [row for row in methods if row["P"] == "learned-index"]

    n_table8_rows = count_table8_rows()
    n_metrics = count_metrics()
    check_notation_table()
    largest_tail_labels = load_largest_tail_precedent()
    n_psp_cards = count_psp_cards()
    check_quotes()

    return SurveyNumbers(
        max_labels_given=max_given,
        max_labels_any=max_any,
        scale_ratio=round(max_any / max_given),
        n_methods=len(methods),
        n_cross_domain=sum(row["M"] == "cross-domain" for row in methods),
        n_learned_index=len(learned_index),
        n_learned_index_r4=sum(row["R"] == "4" for row in learned_index),
        n_table8_rows=n_table8_rows,
        n_metrics=n_metrics,
        largest_tail_labels=largest_tail_labels,
        n_psp_cards=n_psp_cards,
    )


def build_cells(numbers: SurveyNumbers) -> list[Cell]:
    """Builds the cells in the order of the specification table.

    The wording follows the specification, adjusted to Section 13.

    Args:
        numbers: The numbers that the cells quote.

    Returns:
        The eleven cells.
    """
    return [
        Cell(
            number=1,
            section="§6",
            tag="§6.3–6.4, §7.3, §8.4–8.5; Табл. 6, 8, 9",
            description=(
                r"$\langle P\in\{$disjoint, learned-index$\},\;G=$given, "
                r"$R\in\{2,3\},\;L\geq10^5\rangle$ — жодного методу з "
                "перевіреним кодуванням; "
                f"max $L$: {format_count(numbers.max_labels_given)} проти "
                f"{format_count(numbers.max_labels_any)} "
                f"(×{numbers.scale_ratio})"
            ),
            problem="П1",
        ),
        Cell(
            number=2,
            section="§6",
            tag="§6.4; Табл. 6",
            description=(
                f"learned-index × $R=4$ — {numbers.n_learned_index_r4} з "
                f"{numbers.n_learned_index} методів"
            ),
            problem="П1",
        ),
        Cell(
            number=3,
            section="§3",
            tag="§3.6; Табл. 1",
            description=(
                r"$\mathrm{cost}_{\mathrm{nav}}=\Theta(m\,\log_{b}L)$ — $m$ "
                "не оптимізується явно жодним методом"
            ),
            problem="П2",
        ),
        Cell(
            number=4,
            section="§7",
            tag="§7.6, §7.8; Табл. 6, 7",
            description=(
                f"$R=2/3$ (дерево, {TREE_R23[0]}/{TREE_R23[1]} у §7.3) проти "
                f"$R=0/1$ (ANN, {ANN_R01[0]}/{ANN_R01[1]} = {ANN_PCT}{NBSP}% "
                "у §7.6) — дві різні формули вартості, жодного об'єднаного "
                "аналізу в Табл. 7"
            ),
            problem="П3",
        ),
        Cell(
            number=5,
            section="§10",
            tag="§10.3; Табл. 6",
            description=(
                f"$M=$cross-domain — {numbers.n_cross_domain} із "
                f"{numbers.n_methods} методів"
            ),
            problem="П4",
        ),
        Cell(
            number=6,
            section="§9",
            tag="§9.1",
            description=(
                r"Задана таксономія як механізм хвоста при $L\geq10^5$ — "
                "не виявлено; найбільший прецедент $L$ = "
                f"{format_count(numbers.largest_tail_labels)} "
                "(клінічний масштаб)"
            ),
            problem="П5",
        ),
        Cell(
            number=7,
            section="§9",
            tag="§9.2, §12.2",
            description=(
                f"{numbers.n_psp_cards} джерела згадують PSP@k, лише "
                f"{N_SEPARATING_SOURCES} явно розділяють хвіст і пропуски"
            ),
            problem="П6",
        ),
        Cell(
            number=8,
            section="§12",
            tag="§12.4; Табл. 8, 12",
            description=(
                f"Із {numbers.n_metrics} метрик Табл. 12 калібрування оцінює "
                "лише ECE@k; у стовпцях Табл. 8 "
                f"({numbers.n_table8_rows} рядки) калібрування немає"
            ),
            problem="П7",
        ),
        Cell(
            number=9,
            section="§12",
            tag="§12.3; Табл. 12",
            description=(
                "hP/hR/hF і H-loss оцінюють декомпозицію, на якій навчено "
                "метод; лише ICM уникає цього ціною зіставності"
            ),
            problem="П8",
        ),
        Cell(
            number=10,
            section="§1",
            tag="§1",
            description=(
                "Багатомовність — 5-та вісь, свідомо винесена за межі огляду"
            ),
            problem="П9",
        ),
        Cell(
            number=11,
            section="§12",
            tag="§12.5",
            description=(
                "Табл. 13 не побудована; P@1 Parabel на Wiki-500K: "
                f"{PARABEL_P1[0]} / {PARABEL_P1[1]} / {PARABEL_P1[2]} "
                "у трьох джерелах"
            ),
            problem="П10",
        ),
    ]


def order_cells(cells: Sequence[Cell]) -> list[Cell]:
    """Orders the cells by their problem, direction after direction.

    Args:
        cells: The cells in the order of the specification table.

    Returns:
        The cells in the order of the rows, from top to bottom.

    Raises:
        ValueError: If the rows are not exactly the cells 1 to 11.
    """
    by_problem: dict[str, list[Cell]] = {}
    for cell in cells:
        by_problem.setdefault(cell.problem, []).append(cell)
    ordered = [
        cell for problem in PROBLEM_ORDER for cell in by_problem[problem]
    ]
    numbers = {cell.number for cell in ordered}
    if len(ordered) != N_CELLS or numbers != set(range(1, N_CELLS + 1)):
        raise ValueError(
            f"Expected the cells 1 to {N_CELLS}, got {sorted(numbers)}."
        )
    return ordered


def configure_matplotlib() -> None:
    """Selects the Agg backend and applies the typography of the figure."""
    matplotlib.use("Agg")
    matplotlib.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "mathtext.fontset": "dejavusans",
        }
    )


def create_canvas() -> tuple[Figure, Axes]:
    """Creates the figure with one invisible axes that covers it.

    The figure starts at the maximal height, because the text is measured
    before the final height is known.

    Returns:
        The figure and its axes, whose x coordinates are in inches.
    """
    fig = plt.figure(figsize=(FIG_WIDTH_IN, MAX_HEIGHT_IN))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, FIG_WIDTH_IN)
    ax.set_axis_off()
    return fig, ax


def text_width(
    fig: Figure, ax: Axes, text: str, fontweight: str = "normal"
) -> float:
    """Measures the rendered width of a string of body text.

    The measurement uses the real font metrics, including those of mathtext.

    Args:
        fig: The figure.
        ax: The axes of the figure.
        text: The string.
        fontweight: Font weight of the string.

    Returns:
        The width in inches.
    """
    probe = ax.text(0, 0, text, fontsize=FONT_PT, fontweight=fontweight)
    width = probe.get_window_extent().width / fig.dpi
    probe.remove()
    return width


def wrap_text(fig: Figure, ax: Axes, text: str, width: float) -> list[str]:
    """Wraps body text greedily by words to the measured width.

    A mathtext token contains no spaces, so it is never split.

    Args:
        fig: The figure.
        ax: The axes of the figure.
        text: The text.
        width: Available width in inches.

    Returns:
        The lines from top to bottom.
    """
    lines: list[str] = []
    current = ""
    for word in text.split(" "):
        trial = f"{current} {word}" if current else word
        if text_width(fig, ax, trial) <= width:
            current = trial
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def layout_rows(
    fig: Figure, ax: Axes, cells: Sequence[Cell]
) -> tuple[tuple[CellRow, ...], float]:
    """Wraps the text of every cell and stacks the cells.

    Args:
        fig: The figure.
        ax: The axes of the figure.
        cells: The cells from top to bottom.

    Returns:
        The rows and the bottom edge of the last row, in inches.
    """
    rows: list[CellRow] = []
    top = TOP_MARGIN
    for cell in cells:
        tag_width = text_width(fig, ax, cell.tag, fontweight="bold")
        lines = wrap_text(fig, ax, cell.description, TEXT_WIDTH)
        last_width = text_width(fig, ax, lines[-1])
        if last_width + TAG_GAP + tag_width <= TEXT_WIDTH:
            # The source tag rides on the last line.
            tag_x = TEXT_X0 + last_width + TAG_GAP
        else:
            # The source tag gets a line of its own.
            lines.append("")
            tag_x = TEXT_X0
        height = max(MIN_ROW_H, len(lines) * LINE_HEIGHT_IN + 2 * PAD_Y)
        rows.append(
            CellRow(
                cell=cell,
                lines=tuple(lines),
                tag_x=tag_x,
                height=height,
                top=top,
                center_y=top + height / 2,
            )
        )
        top += height + ROW_GAP
    return tuple(rows), top - ROW_GAP


def report_rows(rows: Sequence[CellRow]) -> None:
    """Prints the line count and the height of every row.

    Args:
        rows: The rows from top to bottom.
    """
    for row in rows:
        print(
            f"  cell {row.cell.number:>2} -> {row.cell.problem:<4} "
            f"lines={len(row.lines)}  h={row.height:.3f}"
        )


def compute_layout(rows: Sequence[CellRow], rows_bottom: float) -> Layout:
    """Places the problem nodes and the direction boxes beside the rows.

    Args:
        rows: The rows from top to bottom.
        rows_bottom: Bottom edge of the last row, in inches.

    Returns:
        The layout of the figure.

    Raises:
        ValueError: If the figure is too tall or two problem nodes overlap.
    """
    height = rows_bottom + BOTTOM_MARGIN
    if height > MAX_HEIGHT_IN:
        raise ValueError(f"The figure is too tall: {height:.2f} in.")

    # A problem node sits at the mean height of its source cells.
    node_y: dict[str, float] = {}
    for problem in PROBLEM_ORDER:
        centers = [row.center_y for row in rows if row.cell.problem == problem]
        node_y[problem] = sum(centers) / len(centers)
    for upper, lower in itertools.pairwise(PROBLEM_ORDER):
        if node_y[lower] - node_y[upper] < NODE_H + 0.02:
            raise ValueError(
                f"The nodes of the problems {upper} and {lower} overlap."
            )

    # A direction box is centred on the vertical span of its problems. It is
    # 0.30 in high for two problems and grows by 0.04 in with every further
    # one.
    directions = []
    for direction in DIRECTIONS:
        ys = [node_y[problem] for problem in direction.problems]
        directions.append(
            DirectionBox(
                direction=direction,
                center_y=(min(ys) + max(ys)) / 2,
                height=0.30 + 0.04 * (len(direction.problems) - 2),
            )
        )
    return Layout(
        rows=tuple(rows),
        height=height,
        node_y=node_y,
        directions=tuple(directions),
        # The diamond is level with the first problem of the synthesis
        # group: right of the first direction and above the second one.
        synthesis_y=node_y[SYNTHESIS_PROBLEMS[0]],
    )


def resize_canvas(fig: Figure, ax: Axes, height: float) -> None:
    """Shrinks the figure to its final height and fixes the y axis.

    Args:
        fig: The figure.
        ax: The axes of the figure.
        height: Final height of the figure, in inches.
    """
    fig.set_size_inches(FIG_WIDTH_IN, height)
    ax.set_ylim(height, 0)
    ax.set_aspect("equal")


def draw_rounded_box(
    ax: Axes,
    x0: float,
    y0: float,
    width: float,
    height: float,
    *,
    rounding: float,
    fill: str,
    edge: str,
    line_width: float,
    zorder: int,
) -> None:
    """Draws a box with rounded corners.

    Args:
        ax: The axes of the figure.
        x0: Left edge.
        y0: Top edge.
        width: Width of the box.
        height: Height of the box.
        rounding: Radius of the corners.
        fill: Fill colour.
        edge: Edge colour.
        line_width: Width of the edge, in points.
        zorder: Drawing order.
    """
    ax.add_patch(
        FancyBboxPatch(
            (x0, y0),
            width,
            height,
            boxstyle=f"round,pad=0,rounding_size={rounding}",
            fc=fill,
            ec=edge,
            lw=line_width,
            zorder=zorder,
        )
    )


def draw_arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str,
    head: float,
    line_width: float,
    shrink_start: float,
    shrink_end: float,
) -> None:
    """Draws an arrow with a filled head.

    Args:
        ax: The axes of the figure.
        start: Tail of the arrow.
        end: Tip of the arrow.
        color: Colour of the arrow.
        head: Scale of the arrow head.
        line_width: Width of the shaft, in points.
        shrink_start: Gap between the start point and the tail, in points.
        shrink_end: Gap between the tip and the end point, in points.
    """
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=head,
            lw=line_width,
            color=color,
            shrinkA=shrink_start,
            shrinkB=shrink_end,
            zorder=5,
        )
    )


def draw_cell(ax: Axes, row: CellRow, node_y: float) -> None:
    """Draws one cell and the arrow to its problem node.

    Args:
        ax: The axes of the figure.
        row: The cell with its place.
        node_y: Vertical centre of the problem node of the cell.
    """
    color = SECTION_COLORS[row.cell.section]
    draw_rounded_box(
        ax,
        X_CELL0,
        row.top,
        X_CELL1 - X_CELL0,
        row.height,
        rounding=0.03,
        fill="white",
        edge=BOX_EDGE,
        line_width=0.6,
        zorder=2,
    )
    ax.add_patch(
        Rectangle(
            (X_CELL0 + 0.012, row.top + 0.012),
            BAR_W - 0.012,
            row.height - 0.024,
            fc=color,
            ec="none",
            zorder=3,
        )
    )
    n_lines = len(row.lines)
    y_first = row.center_y - (n_lines - 1) * LINE_HEIGHT_IN / 2
    for i, line in enumerate(row.lines):
        if line:
            ax.text(
                TEXT_X0,
                y_first + i * LINE_HEIGHT_IN,
                line,
                fontsize=FONT_PT,
                color=INK,
                va="center",
                ha="left",
                zorder=4,
            )
    ax.text(
        row.tag_x,
        y_first + (n_lines - 1) * LINE_HEIGHT_IN,
        row.cell.tag,
        fontsize=FONT_PT,
        fontweight="bold",
        color=INK,
        va="center",
        ha="left",
        zorder=4,
    )
    # The arrow has the colour of the source section and a constant width.
    draw_arrow(
        ax,
        (X_CELL1, row.center_y),
        (X_NODE0, node_y),
        color=color,
        head=6,
        line_width=0.9,
        shrink_start=0,
        shrink_end=0.6,
    )


def draw_problem_nodes(ax: Axes, layout: Layout) -> None:
    """Draws the problem nodes and the frame of the synthesis group.

    Args:
        ax: The axes of the figure.
        layout: The layout of the figure.
    """
    for problem in PROBLEM_ORDER:
        center_y = layout.node_y[problem]
        draw_rounded_box(
            ax,
            X_NODE0,
            center_y - NODE_H / 2,
            X_NODE1 - X_NODE0,
            NODE_H,
            rounding=0.05,
            fill="white",
            edge=INK,
            line_width=0.7,
            zorder=6,
        )
        ax.text(
            (X_NODE0 + X_NODE1) / 2,
            center_y,
            problem.removeprefix(PROBLEM_PREFIX),
            fontsize=NODE_FONT_PT,
            fontweight="bold",
            color=INK,
            ha="center",
            va="center",
            zorder=7,
        )

    # The dashed frame surrounds the synthesis group, whose nodes are
    # contiguous by construction.
    ys = [layout.node_y[problem] for problem in SYNTHESIS_PROBLEMS]
    ax.add_patch(
        FancyBboxPatch(
            (X_NODE0 - FRAME_PAD, min(ys) - NODE_H / 2 - FRAME_PAD),
            X_NODE1 - X_NODE0 + 2 * FRAME_PAD,
            max(ys) - min(ys) + NODE_H + 2 * FRAME_PAD,
            boxstyle="round,pad=0,rounding_size=0.06",
            fc="none",
            ec=INK_SOFT,
            lw=0.7,
            ls=(0, (2.2, 1.6)),
            zorder=5,
        )
    )


def draw_directions(ax: Axes, layout: Layout) -> None:
    """Draws the direction boxes and the arrows from the problem nodes.

    Args:
        ax: The axes of the figure.
        layout: The layout of the figure.
    """
    for box in layout.directions:
        draw_rounded_box(
            ax,
            X_DIR0,
            box.center_y - box.height / 2,
            X_DIR1 - X_DIR0,
            box.height,
            rounding=0.05,
            fill=DIRECTION_FILL,
            edge=INK,
            line_width=0.7,
            zorder=6,
        )
        ax.text(
            (X_DIR0 + X_DIR1) / 2,
            box.center_y,
            box.direction.label,
            fontsize=NODE_FONT_PT,
            fontweight="bold",
            color=INK,
            ha="center",
            va="center",
            linespacing=LINE_SPACING,
            zorder=7,
        )
        # The arrow tips are spread evenly over the left edge of the box.
        n_problems = len(box.direction.problems)
        span = box.height - 0.12
        for i, problem in enumerate(box.direction.problems):
            offset = span * i / (n_problems - 1) if n_problems > 1 else span / 2
            draw_arrow(
                ax,
                (X_NODE1, layout.node_y[problem]),
                (X_DIR0, box.center_y - span / 2 + offset),
                color=INK_SOFT,
                head=5,
                line_width=0.7,
                shrink_start=0.6,
                shrink_end=0.4,
            )


def draw_synthesis(ax: Axes, layout: Layout) -> None:
    """Draws the synthesis diamond, its caption and its connections.

    Args:
        ax: The axes of the figure.
        layout: The layout of the figure.
    """
    center_y = layout.synthesis_y
    ax.add_patch(
        Polygon(
            [
                (SYN_CX - SYN_W / 2, center_y),
                (SYN_CX, center_y - SYN_H / 2),
                (SYN_CX + SYN_W / 2, center_y),
                (SYN_CX, center_y + SYN_H / 2),
            ],
            closed=True,
            fc="white",
            ec=INK,
            lw=0.9,
            zorder=6,
        )
    )
    ax.text(
        SYN_CX,
        center_y,
        "3 × 5 × 6",
        fontsize=NODE_FONT_PT,
        fontweight="bold",
        color=INK,
        ha="center",
        va="center",
        zorder=7,
    )
    ax.text(
        SYN_CX,
        center_y + SYN_H / 2 + 0.04,
        SYNTHESIS_LABEL,
        fontsize=FONT_PT,
        fontstyle="italic",
        color=INK,
        ha="center",
        va="top",
        linespacing=LINE_SPACING,
        zorder=7,
    )
    # The three incoming arrows pass between the first two direction boxes.
    for problem in SYNTHESIS_PROBLEMS:
        draw_arrow(
            ax,
            (X_NODE1 + FRAME_PAD, layout.node_y[problem]),
            (SYN_CX - SYN_W / 2, center_y),
            color=INK_SOFT,
            head=5,
            line_width=0.7,
            shrink_start=0.6,
            shrink_end=0.6,
        )
    # A dotted line without an arrow head ties the node to the first
    # direction, of which it is a member.
    ax.plot(
        [X_DIR1, SYN_CX],
        [layout.directions[0].center_y, center_y - SYN_H / 2],
        color=INK_SOFT,
        lw=0.6,
        ls=(0, (1, 1.6)),
        zorder=4,
        solid_capstyle="round",
    )


def draw_legend(ax: Axes, layout: Layout) -> None:
    """Draws the legend of the section colours.

    The legend is vertical and fills the otherwise empty right column under
    the caption of the diamond.

    Args:
        ax: The axes of the figure.
        layout: The layout of the figure.

    Raises:
        ValueError: If the legend does not fit into the figure.
    """
    x = X_SYN0 + 0.02
    y = layout.synthesis_y + SYN_H / 2 + 0.04 + 2 * LINE_HEIGHT_IN + 0.12
    ax.text(
        x,
        y,
        "Колір — секція-джерело\nклітинки:",
        fontsize=FONT_PT,
        color=INK,
        va="top",
        ha="left",
        linespacing=LINE_SPACING,
    )
    y += 2 * LINE_HEIGHT_IN + 0.05
    for section, color in SECTION_COLORS.items():
        ax.add_patch(Rectangle((x, y - 0.045), 0.16, 0.09, fc=color, ec="none"))
        ax.text(
            x + 0.22,
            y,
            section,
            fontsize=FONT_PT,
            color=INK,
            va="center",
            ha="left",
        )
        y += 0.125
    if y - 0.06 > layout.height:
        raise ValueError("The legend overflows the figure.")


def save_outputs(fig: Figure) -> None:
    """Writes the figure, its caption and its width class.

    Args:
        fig: The drawn figure.

    Raises:
        ValueError: If the caption is longer than the journal allows.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{FIG_NAME}.pdf", bbox_inches="tight", pad_inches=0)
    fig.savefig(
        OUT_DIR / f"{FIG_NAME}.png", dpi=300, bbox_inches="tight", pad_inches=0
    )
    n_words = len(CAPTION.split())
    if n_words > MAX_CAPTION_WORDS:
        raise ValueError(
            f"The caption has {n_words} words, "
            f"the limit is {MAX_CAPTION_WORDS}."
        )
    (OUT_DIR / f"{FIG_NAME}.caption.txt").write_text(
        CAPTION + "\n", encoding="utf-8"
    )
    (OUT_DIR / f"{FIG_NAME}.width.txt").write_text("double\n", encoding="utf-8")


def main() -> None:
    """Draws Fig. 10 and writes its output files."""
    configure_matplotlib()
    cells = order_cells(build_cells(load_numbers()))

    fig, ax = create_canvas()
    rows, rows_bottom = layout_rows(fig, ax, cells)
    report_rows(rows)
    layout = compute_layout(rows, rows_bottom)
    resize_canvas(fig, ax, layout.height)

    for row in layout.rows:
        draw_cell(ax, row, layout.node_y[row.cell.problem])
    draw_problem_nodes(ax, layout)
    draw_directions(ax, layout)
    draw_synthesis(ax, layout)
    draw_legend(ax, layout)

    save_outputs(fig)
    bbox = fig.get_tightbbox()
    print(
        f"figure {FIG_WIDTH_IN:.2f} x {layout.height:.2f} in; "
        f"tight bbox {bbox.width:.2f} x {bbox.height:.2f} in"
    )


if __name__ == "__main__":
    main()
