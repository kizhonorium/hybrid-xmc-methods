"""Draws Figure 1: two CPV errors of equal binary cost at unequal distance.

The figure shows a fragment of the CPV tree (Ukrainian classifier
DK 021:2015) with a true code and two wrong predictions. Both errors have
the same 0-1 loss and the same P@1, but their taxonomic distances to the
true code differ. A key with the names of the three codes and a table with
LCA, d_T and hP@1 / hR@1 of both errors are placed under the tree.

Input:
    lit/facts/r2-applied-cpv.json (records 0, 1, 2, 7 and 20).

Output, in article/figures/out/ (created when missing):
    fig01.pdf, fig01.png, fig01.caption.txt, fig01.width.txt.

The notation and the formulas (depth, LCA, d_T, H(T), hP / hR) follow
Table 1 of the article. That table and the specification of the figure
belong to the unpublished full article and are not part of this repository.
The script checks the records of the fact file and the computed values
against the numbers of the article and raises ValueError when they differ.

Usage:
    uv run python scripts/figures/fig01.py
    FIG_VARIANT=bmj uv run python scripts/figures/fig01.py

FIG_VARIANT=bmj selects the variant for the journal version of the article:
only the tree with the two errors, without the key and the table, which the
journal article gives as the text of the example. This variant writes only
article/bmj/fig-cpv.pdf and leaves the main output files unchanged.

The script can be run from any working directory: all paths are resolved
from the repository root, two levels above this file.
"""

from collections.abc import Mapping, Sequence
import dataclasses
import json
import os
from pathlib import Path
import re
from typing import Any, NamedTuple

import matplotlib
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch
from matplotlib.patches import FancyBboxPatch
from matplotlib.path import Path as MplPath
import matplotlib.pyplot as plt
from matplotlib.typing import LineStyleType
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FACTS_PATH = ROOT / "lit" / "facts" / "r2-applied-cpv.json"
OUT_DIR = ROOT / "article" / "figures" / "out"
JOURNAL_PDF_PATH = ROOT / "article" / "bmj" / "fig-cpv.pdf"
FIG_NAME = "fig01"

# Every label of the figure is 7 pt, the smallest size allowed in print.
FONT_SIZE = 7

WIDTH_IN = 3.33  # Single column.
MAX_HEIGHT_IN = 3.6
# Okabe-Ito orange marks the LCA; its tint stays visibly grey in greyscale.
ACCENT = "#E69F00"
ACCENT_TINT = "#F9D98C"
GREY = "#555555"

# The true code and error A are national additions of DK 021:2015; they are
# the keys "60173000-1" and "60184000-1" of value.national_additions in
# record 2 of the fact file. The same record names their parents.
TRUTH = "60173000-1"
TRUTH_PARENT = "60170000-0"
ERROR_A = "60184000-1"
ERROR_A_PARENT = "60180000-3"
# Error B is items[0].classification of a Prozorro tender, quoted in
# value.tender_call_old of record 7.
ERROR_B = "14410000-8"
TENDER_ID = "UA-2015-02-16-000001"

# A stem is a code without its check digit.
STEM_DIGITS = 8
TRUTH_STEM = TRUTH[:STEM_DIGITS]
ERROR_A_STEM = ERROR_A[:STEM_DIGITS]
ERROR_B_STEM = ERROR_B[:STEM_DIGITS]
# The three codes of the example, which the figure highlights.
HIGHLIGHTED = (TRUTH_STEM, ERROR_A_STEM, ERROR_B_STEM)
# The virtual root (depth 0) stands above the 45 divisions of CPV, as in
# Table 1 of the article; record 1 of the fact file gives their number.
VIRTUAL_ROOT = "r"

PARENT_PATTERN = re.compile(r"parent (\d{8}-\d)")
TENDER_PATTERN = re.compile(
    r'tenderID (UA-[\d-]+),.*?"id":"(\d{8}-\d)","description":"([^"]+)"'
)
# Names of the digit levels 1-4 of DK 021:2015 (division, group, class,
# category), as record 20 of the fact file lists them.
EXPECTED_TIERS = {1: "розділ", 2: "група", 3: "клас", 4: "категорія"}

# The layout is in inches; vertical positions are measured down from the top
# edge of the figure.
MARGIN_X = 0.02
PAD_X = 0.05
COLUMN_GAP = 0.10
N_COLUMNS = 5  # The virtual root, division, group, class and category.
ROOT_BOX_WIDTH = 0.16
BOX_HEIGHT = 0.17  # One-line box with a stem.
BOX_HEIGHT_TALL = 0.27  # Two-line highlighted box.
ROW_PITCH = 0.42
HEADER_TIER_Y = 0.09
HEADER_DEPTH_Y = 0.20
HEADER_RULE_Y = 0.27
TRUTH_ROW_Y = HEADER_RULE_Y + 0.03 + BOX_HEIGHT_TALL / 2
# Rows are counted upwards from the row of error B: error A is in row 1 and
# the true code in row 2. A node shared by several branches lies between
# their rows.
NODE_ROW: Mapping[str, float] = {
    TRUTH_STEM: 2,
    "60170000": 2,
    ERROR_A_STEM: 1,
    "60180000": 1,
    "60100000": 1.5,
    "60000000": 1.5,
    ERROR_B_STEM: 0,
    "14400000": 0,
    "14000000": 0,
    VIRTUAL_ROOT: 0.9,
}
KEY_LINE_PITCH = 0.115
TABLE_ROW_HEIGHT = 0.135
TABLE_HEADER_HEIGHT = 2 * TABLE_ROW_HEIGHT - 0.02
TABLE_LABEL_WIDTH = 0.98
ARROW_STYLE = "-|>,head_length=3,head_width=1.8"

MAX_CAPTION_WORDS = 45
CAPTION = (
    "Дві помилки з однаковим значенням функції втрат 0–1 та $P@1=0$, але "
    "$d_T=4$ проти $d_T=7=H(T)$: помилка A лишає предмет у групі 601 "
    "(транспортні послуги), B переносить його до розділу 14 (гірнича "
    "продукція); стандартні метрики XMC їх не розрізняють, hP і $d_T$ "
    "розрізняють. Обчислено за Табл. 1."
)


@dataclasses.dataclass(frozen=True)
class CpvFacts:
    """Values of the fact file that the figure uses.

    Attributes:
        max_depth: Height H(T) of the CPV tree.
        n_roots: Number of divisions, the children of the virtual root.
        truth_name: Ukrainian name of the true code.
        error_a_name: Ukrainian name of the code of error A.
        error_b_name: Ukrainian name of the code of error B.
        tiers: Ukrainian names of the digit levels 1-4.
    """

    max_depth: int
    n_roots: int
    truth_name: str
    error_a_name: str
    error_b_name: str
    tiers: Mapping[int, str]


@dataclasses.dataclass(frozen=True)
class CodeTree:
    """Fragment of the CPV tree under the virtual root.

    The parent of a node is its longest existing proper prefix; a node
    without such a prefix is a child of the virtual root.

    Attributes:
        nodes: Stems of the nodes and the virtual root, in drawing order.
    """

    nodes: tuple[str, ...]

    def parent(self, node: str) -> str | None:
        """Returns the parent of a node, or None for the virtual root.

        Args:
            node: Stem of the node, or the virtual root.
        """
        if node == VIRTUAL_ROOT:
            return None
        candidates = [
            other
            for other in self.nodes
            if other != VIRTUAL_ROOT
            and other != node
            and node.startswith(other.rstrip("0"))
            and len(other.rstrip("0")) < len(node.rstrip("0"))
        ]
        if not candidates:
            return VIRTUAL_ROOT
        return max(candidates, key=lambda other: len(other.rstrip("0")))

    def ancestors(self, node: str) -> list[str]:
        """Returns a node and its ancestors, from the node upwards.

        The virtual root is left out: hP and hR are defined on the ancestor
        closure without the root.

        Args:
            node: Stem of the node.

        Returns:
            The node followed by its ancestors up to a division.
        """
        chain = []
        current: str | None = node
        while current is not None and current != VIRTUAL_ROOT:
            chain.append(current)
            current = self.parent(current)
        return chain

    def depth(self, node: str) -> int:
        """Returns the number of edges between a node and the virtual root.

        Args:
            node: Stem of the node, or the virtual root.
        """
        parent = self.parent(node)
        return 0 if parent is None else 1 + self.depth(parent)

    def lca(self, first: str, second: str) -> str:
        """Returns the lowest common ancestor of two nodes.

        Args:
            first: Stem of one node.
            second: Stem of the other node.
        """
        first_ancestors = set(self.ancestors(first))
        for node in self.ancestors(second):
            if node in first_ancestors:
                return node
        return VIRTUAL_ROOT

    def distance(self, first: str, second: str) -> int:
        """Returns the tree distance d_T between two nodes, in edges.

        Args:
            first: Stem of one node.
            second: Stem of the other node.
        """
        lca_depth = self.depth(self.lca(first, second))
        return self.depth(first) + self.depth(second) - 2 * lca_depth


@dataclasses.dataclass(frozen=True)
class ErrorMetrics:
    """Tree metrics of one wrong prediction against the true code.

    Attributes:
        lca: Lowest common ancestor of the prediction and the true code.
        lca_depth: Depth of that ancestor.
        pred_depth: Depth of the predicted code.
        true_depth: Depth of the true code.
        distance: Tree distance d_T between the two codes.
        h_precision: Hierarchical precision hP@1.
        h_recall: Hierarchical recall hR@1.
        n_common: Number of ancestors that the two codes share.
        n_pred: Number of ancestors of the prediction, itself included.
        n_true: Number of ancestors of the true code, itself included.
    """

    lca: str
    lca_depth: int
    pred_depth: int
    true_depth: int
    distance: int
    h_precision: float
    h_recall: float
    n_common: int
    n_pred: int
    n_true: int


@dataclasses.dataclass(frozen=True)
class Columns:
    """Horizontal layout of the depth columns.

    Column 0 holds the virtual root; columns 1-4 hold the divisions, groups,
    classes and categories.

    Attributes:
        left: Left edge of every column.
        center: Centre of every column.
        elbow_x: Position of the vertical edge segment between a column and
            the next one.
        stem_width: Width of a box that shows a stem.
        code_width: Width of a box that shows a full code and its role.
    """

    left: Mapping[int, float]
    center: Mapping[int, float]
    elbow_x: Mapping[int, float]
    stem_width: float
    code_width: float


class Box(NamedTuple):
    """Geometry of the box of a node.

    Attributes:
        left: Left edge.
        right: Right edge.
        y_center: Vertical centre, measured down from the top of the figure.
        height: Height of the box.
    """

    left: float
    right: float
    y_center: float
    height: float


class BoxStyle(NamedTuple):
    """Outline and fill of the box of a node.

    Attributes:
        face: Fill colour.
        edge: Outline colour.
        linestyle: Outline style.
        linewidth: Outline width in points.
    """

    face: str
    edge: str
    linestyle: LineStyleType
    linewidth: float


class TableRow(NamedTuple):
    """One row of the table under the tree.

    Attributes:
        label: Name of the quantity.
        cell_a: Value for error A.
        cell_b: Value for error B.
        height: Height of the row.
    """

    label: str
    cell_a: str
    cell_b: str
    height: float


@dataclasses.dataclass(frozen=True)
class KeyTableLayout:
    """Vertical layout of the key and the table under the tree.

    Attributes:
        key_lines: Wrapped lines of the key.
        key_top: Centre of the first key line.
        rows: Rows of the table body.
        row_spans: Top and bottom of every row of the table body.
        table_top: Top rule of the table.
        header_rule: Rule between the table header and the body.
        table_bottom: Bottom rule of the table.
    """

    key_lines: Sequence[str]
    key_top: float
    rows: Sequence[TableRow]
    row_spans: Sequence[tuple[float, float]]
    table_top: float
    header_rule: float
    table_bottom: float


@dataclasses.dataclass(frozen=True)
class Canvas:
    """Axes that cover the whole figure, with inches as data units.

    Attributes:
        ax: The axes.
        height: Height of the figure in inches.
    """

    ax: Axes
    height: float

    def y(self, y_down: float) -> float:
        """Converts a distance from the top edge to an axes coordinate.

        Args:
            y_down: Distance from the top edge of the figure in inches.

        Returns:
            The y coordinate in the axes, which grows upwards.
        """
        return self.height - y_down

    def text(
        self,
        x: float,
        y_down: float,
        text: str,
        ha: str = "center",
        **kwargs: Any,
    ) -> None:
        """Draws a vertically centred label at the font size of the figure.

        Args:
            x: Horizontal anchor of the label.
            y_down: Vertical centre, measured down from the top.
            text: Label text.
            ha: Horizontal alignment of the label at the anchor.
            **kwargs: Further text properties, passed on to Axes.text.
        """
        self.ax.text(
            x,
            self.y(y_down),
            text,
            ha=ha,
            va="center",
            fontsize=FONT_SIZE,
            **kwargs,
        )

    def rule(self, y_down: float, color: str, linewidth: float) -> None:
        """Draws a horizontal rule between the side margins.

        Args:
            y_down: Position of the rule, measured down from the top.
            color: Colour of the rule.
            linewidth: Width of the rule in points.
        """
        y = self.y(y_down)
        self.ax.plot(
            [MARGIN_X, WIDTH_IN - MARGIN_X], [y, y], color=color, lw=linewidth
        )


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
            "text.usetex": False,
        }
    )


def parse_addition(entry: str) -> tuple[str, str]:
    """Extracts the Ukrainian name and the parent of a national addition.

    Args:
        entry: Description of the addition in record 2 of the fact file:
            the Ukrainian name, " / ", the English name and a note that
            names the parent code.

    Returns:
        The Ukrainian name and the parent code.

    Raises:
        ValueError: If the entry does not name a parent code.
    """
    match = PARENT_PATTERN.search(entry)
    if match is None:
        raise ValueError(f"No parent code in the addition {entry!r}.")
    name = entry.split(" / ", maxsplit=1)[0].strip()
    return name, match.group(1)


def parse_tender(call: str) -> str:
    """Extracts the name of the code of error B from the quoted API call.

    Args:
        call: Text of value.tender_call_old in record 7 of the fact file.

    Returns:
        The Ukrainian description of the classification of the first item.

    Raises:
        ValueError: If the text does not quote the expected tender and code.
    """
    match = TENDER_PATTERN.search(call)
    if match is None:
        raise ValueError("Record 7 does not quote a tender classification.")
    if match.group(2) != ERROR_B or match.group(1) != TENDER_ID:
        raise ValueError(
            f"Record 7 quotes tender {match.group(1)} with code"
            f" {match.group(2)}, expected {TENDER_ID} with {ERROR_B}."
        )
    return match.group(3).strip()


def load_facts(path: Path) -> CpvFacts:
    """Loads the fact file and checks the statements the figure relies on.

    Args:
        path: Path of the fact file.

    Returns:
        The values that the figure uses.

    Raises:
        ValueError: If a record no longer says what the figure assumes.
    """
    records: list[Any] = json.loads(path.read_text(encoding="utf-8"))

    # Record 0: the level of a code is the position of the last non-zero
    # digit of its stem.
    if "last non-zero digit" not in records[0]["fact"]:
        raise ValueError("Record 0 does not define the digit level.")
    # Record 1: the tree rule (the parent is the longest existing proper
    # prefix), H(T) and the codes whose depth differs from their level.
    tree_fact = records[1]
    if "longest existing proper prefix" not in tree_fact["fact"]:
        raise ValueError("Record 1 does not state the parent rule.")
    mismatches = tree_fact["value"]["level_vs_depth_mismatches"]
    # Only categories (depth 3) and sub-categories (depth 4) ever sit above
    # their digit level, so every group and every class of CPV 2008 exists
    # at its digit level (group at depth 2, class at depth 3). This licenses
    # the intermediate stems of the figure (60100000, 60170000, 60180000,
    # 14000000, 14400000) and their depths, because cpv_2008.xml itself is
    # not part of the project tree.
    if set(mismatches) != {"category_at_depth_3", "subcategory_at_depth_4"}:
        raise ValueError(f"Unexpected level/depth mismatches: {mismatches}.")

    # Record 2: national additions of DK 021:2015 with their Ukrainian names
    # and parents.
    additions = records[2]["value"]["national_additions"]
    truth_name, truth_parent = parse_addition(additions[TRUTH])
    error_a_name, error_a_parent = parse_addition(additions[ERROR_A])
    if truth_parent != TRUTH_PARENT or error_a_parent != ERROR_A_PARENT:
        raise ValueError(
            f"Record 2 names the parents {truth_parent} and"
            f" {error_a_parent}, expected {TRUTH_PARENT} and"
            f" {ERROR_A_PARENT}."
        )

    # Record 7: the classification of the first item of the Prozorro tender.
    error_b_name = parse_tender(records[7]["value"]["tender_call_old"])

    # Record 20: names of the digit levels, taken from the preface of the
    # official text of DK 021:2015.
    levels = records[20]["value"]["levels"]
    if "ПЕРЕДМОВА" not in records[20]["evidence"]:
        raise ValueError("Record 20 does not cite the preface.")
    tiers = {i + 1: levels[i].split(maxsplit=1)[0] for i in range(4)}
    if tiers != EXPECTED_TIERS:
        raise ValueError(f"Unexpected names of the digit levels: {tiers}.")

    return CpvFacts(
        max_depth=tree_fact["value"]["max_depth"],
        n_roots=tree_fact["value"]["roots"],
        truth_name=truth_name,
        error_a_name=error_a_name,
        error_b_name=error_b_name,
        tiers=tiers,
    )


def digit_level(stem: str) -> int:
    """Returns the digit level of a stem.

    Args:
        stem: Eight-digit stem of a code.

    Returns:
        The position of the last non-zero digit, from 1 to 8: for example,
        2 for the division 14000000 and 5 for the category 60173000.
    """
    return max(i + 1 for i, digit in enumerate(stem) if digit != "0")


def prefix_stems(stem: str) -> list[str]:
    """Returns the stems of all digit levels from the division to the stem.

    For example, 60173000 gives 60000000, 60100000, 60170000 and 60173000.

    Args:
        stem: Eight-digit stem of a code.

    Returns:
        The stems, from the division down to the given stem.
    """
    level = digit_level(stem)
    if level <= 1:
        return [stem]
    return [
        stem[:digits] + "0" * (STEM_DIGITS - digits)
        for digits in range(2, level + 1)
    ]


def build_tree() -> CodeTree:
    """Builds the tree fragment spanned by the three codes of the example.

    Returns:
        The tree that holds the three codes, all their prefixes and the
        virtual root.
    """
    nodes = {VIRTUAL_ROOT}
    for stem in HIGHLIGHTED:
        nodes.update(prefix_stems(stem))
    # The nodes are drawn in the iteration order of this set. The order does
    # not change the picture, only the order of the objects in the PDF, which
    # therefore depends on PYTHONHASHSEED.
    return CodeTree(tuple(nodes))


def compute_metrics(tree: CodeTree, pred: str) -> ErrorMetrics:
    """Computes the tree metrics of a prediction against the true code.

    Args:
        tree: Tree that contains the prediction and the true code.
        pred: Stem of the predicted code.

    Returns:
        The metrics of the prediction.
    """
    lca = tree.lca(pred, TRUTH_STEM)
    pred_ancestors = set(tree.ancestors(pred))
    true_ancestors = set(tree.ancestors(TRUTH_STEM))
    n_common = len(pred_ancestors & true_ancestors)
    return ErrorMetrics(
        lca=lca,
        lca_depth=tree.depth(lca),
        pred_depth=tree.depth(pred),
        true_depth=tree.depth(TRUTH_STEM),
        distance=tree.distance(pred, TRUTH_STEM),
        h_precision=n_common / len(pred_ancestors),
        h_recall=n_common / len(true_ancestors),
        n_common=n_common,
        n_pred=len(pred_ancestors),
        n_true=len(true_ancestors),
    )


def validate_example(
    tree: CodeTree,
    facts: CpvFacts,
    error_a: ErrorMetrics,
    error_b: ErrorMetrics,
) -> None:
    """Checks the tree and the metrics against the values of the article.

    Args:
        tree: Tree of the example.
        facts: Values of the fact file.
        error_a: Metrics of error A.
        error_b: Metrics of error B.

    Raises:
        ValueError: If a value differs from the one stated in the article.
    """
    parents = (tree.parent(TRUTH_STEM), tree.parent(ERROR_A_STEM))
    if parents != (TRUTH_PARENT[:STEM_DIGITS], ERROR_A_PARENT[:STEM_DIGITS]):
        raise ValueError(f"Unexpected parents in the tree: {parents}.")
    depths = (error_a.true_depth, error_a.pred_depth, error_b.pred_depth)
    if depths != (4, 4, 3):
        raise ValueError(f"Unexpected depths of the three codes: {depths}.")

    # The remaining checks keep the figure consistent with the table of its
    # specification, where every value is computed by the definitions of
    # Table 1 of the article.
    lcas = (error_a.lca, error_a.lca_depth, error_b.lca, error_b.lca_depth)
    if lcas != ("60100000", 2, VIRTUAL_ROOT, 0):
        raise ValueError(f"Unexpected lowest common ancestors: {lcas}.")
    distances = (error_a.distance, error_b.distance)
    if distances != (4, 7) or error_b.distance != facts.max_depth:
        raise ValueError(
            f"Unexpected distances {distances} for H(T) = {facts.max_depth}."
        )
    ratios = (
        error_a.h_precision,
        error_a.h_recall,
        error_b.h_precision,
        error_b.h_recall,
    )
    counts = (
        error_a.n_common,
        error_a.n_pred,
        error_a.n_true,
        error_b.n_common,
        error_b.n_pred,
    )
    if ratios != (0.5, 0.5, 0.0, 0.0) or counts != (2, 4, 4, 0, 3):
        raise ValueError(f"Unexpected hP / hR: {ratios}, counts {counts}.")


def format_decimal(value: float) -> str:
    """Formats a number with a decimal comma and at most two decimals.

    Args:
        value: Number to format.

    Returns:
        The number without trailing zeros, for example "0,5" for 0.5 and
        "0" for 0.0.
    """
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return text.replace(".", ",")


def text_width(fig: Figure, text: str) -> float:
    """Returns the rendered width of a label in inches.

    Args:
        fig: Figure whose renderer and resolution are used.
        text: Label text.

    Returns:
        The width of the label at the font size of the figure.
    """
    probe = fig.text(0, 0, text, fontsize=FONT_SIZE)
    width = probe.get_window_extent().width / fig.dpi
    probe.remove()
    return width


def wrap_text(fig: Figure, text: str, max_width: float) -> list[str]:
    """Splits a text into lines that fit the given width.

    Args:
        fig: Figure used to measure the text.
        text: Text to wrap; it is split at single spaces only.
        max_width: Available width in inches.

    Returns:
        The lines of the text, top to bottom.
    """
    lines = []
    current = ""
    for word in text.split(" "):
        candidate = (current + " " + word).strip()
        if current and text_width(fig, candidate) > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def compute_columns(fig: Figure) -> Columns:
    """Computes the horizontal layout of the depth columns.

    Args:
        fig: Figure used to measure the labels.

    Returns:
        The positions and widths of the columns.
    """
    stem_width = text_width(fig, "60000000") + 2 * PAD_X
    labels = (TRUTH, ERROR_A, ERROR_B, "істина", "помилка A", "помилка B")
    code_width = max(text_width(fig, label) for label in labels) + 2 * PAD_X
    # Column 3 is as wide as column 4 because it holds the full code of
    # error B.
    widths = {
        0: ROOT_BOX_WIDTH,
        1: stem_width,
        2: stem_width,
        3: code_width,
        4: code_width,
    }
    left = {}
    x = MARGIN_X
    for column in range(N_COLUMNS):
        left[column] = x
        x += widths[column] + COLUMN_GAP
    center = {column: left[column] + widths[column] / 2 for column in left}
    right = {column: left[column] + widths[column] for column in left}
    elbow_x = {
        column: (right[column] + left[column + 1]) / 2
        for column in range(N_COLUMNS - 1)
    }
    return Columns(left, center, elbow_x, stem_width, code_width)


def node_y(node: str) -> float:
    """Returns the vertical centre of a node, measured down from the top.

    Args:
        node: Stem of the node, or the virtual root.
    """
    return TRUTH_ROW_Y + (2 - NODE_ROW[node]) * ROW_PITCH


def compute_boxes(tree: CodeTree, columns: Columns) -> dict[str, Box]:
    """Computes the box of every node.

    Args:
        tree: Tree of the example.
        columns: Horizontal layout of the depth columns.

    Returns:
        The box of every node, keyed by the stem.
    """
    boxes = {}
    for node in tree.nodes:
        if node in HIGHLIGHTED:
            width = columns.code_width
            height = BOX_HEIGHT_TALL
        elif node == VIRTUAL_ROOT:
            width = ROOT_BOX_WIDTH
            height = BOX_HEIGHT
        else:
            width = columns.stem_width
            height = BOX_HEIGHT
        center = columns.center[tree.depth(node)]
        boxes[node] = Box(
            center - width / 2, center + width / 2, node_y(node), height
        )
    return boxes


def build_key_lines(fig: Figure, facts: CpvFacts) -> list[str]:
    """Builds the key with the names of the three highlighted codes.

    Args:
        fig: Figure used to measure the text.
        facts: Values of the fact file.

    Returns:
        The lines of the key, wrapped to the width of the figure.
    """
    entries = (
        ("$l$", TRUTH, facts.truth_name, ""),
        (r"$\hat{l}_A$", ERROR_A, facts.error_a_name, ""),
        (
            r"$\hat{l}_B$",
            ERROR_B,
            facts.error_b_name,
            f" (Prozorro, тендер {TENDER_ID})",
        ),
    )
    lines = []
    for symbol, code, name, extra in entries:
        entry = f"{symbol} — {code} «{name}»{extra}"
        lines.extend(wrap_text(fig, entry, WIDTH_IN - 2 * MARGIN_X))
    return lines


def build_table_rows(
    error_a: ErrorMetrics, error_b: ErrorMetrics, tiers: Mapping[int, str]
) -> list[TableRow]:
    """Builds the rows of the table that compares the two errors.

    Args:
        error_a: Metrics of error A.
        error_b: Metrics of error B.
        tiers: Names of the digit levels.

    Returns:
        The rows of the table body, top to bottom.
    """
    return [
        TableRow("Бінарна вартість", "1", "1", TABLE_ROW_HEIGHT),
        TableRow("P@1", "0", "0", TABLE_ROW_HEIGHT),
        TableRow(
            r"$\mathrm{LCA}(\hat{l},l)$",
            f"{error_a.lca}\n({tiers[error_a.lca_depth]},"
            f" глибина {error_a.lca_depth})",
            f"$r$ (глибина {error_b.lca_depth})",
            2 * TABLE_ROW_HEIGHT - 0.03,
        ),
        TableRow(
            r"$d_T(\hat{l},l)$",
            f"${error_a.pred_depth}+{error_a.true_depth}"
            f"-2\\cdot{error_a.lca_depth}={error_a.distance}$",
            f"${error_b.pred_depth}+{error_b.true_depth}"
            f"-0={error_b.distance}=H(T)$",
            TABLE_ROW_HEIGHT,
        ),
        TableRow(
            "hP@1 / hR@1",
            f"{format_decimal(error_a.h_precision)}"
            f" / {format_decimal(error_a.h_recall)}",
            f"{format_decimal(error_b.h_precision)}"
            f" / {format_decimal(error_b.h_recall)}",
            TABLE_ROW_HEIGHT,
        ),
    ]


def layout_key_and_table(
    key_lines: Sequence[str], rows: Sequence[TableRow], tree_bottom: float
) -> KeyTableLayout:
    """Computes the vertical layout of the key and the table.

    Args:
        key_lines: Wrapped lines of the key.
        rows: Rows of the table body.
        tree_bottom: Bottom of the lowest box of the tree.

    Returns:
        The layout of the part of the figure under the tree.
    """
    key_top = tree_bottom + 0.10 + 0.05
    key_bottom = key_top + (len(key_lines) - 1) * KEY_LINE_PITCH + 0.05
    table_top = key_bottom + 0.08
    header_rule = table_top + TABLE_HEADER_HEIGHT
    row_spans = []
    y = header_rule
    for row in rows:
        row_spans.append((y, y + row.height))
        y += row.height
    return KeyTableLayout(
        key_lines=key_lines,
        key_top=key_top,
        rows=rows,
        row_spans=row_spans,
        table_top=table_top,
        header_rule=header_rule,
        table_bottom=y,
    )


def create_canvas(fig: Figure, height: float) -> Canvas:
    """Resizes the figure and covers it with axes measured in inches.

    Args:
        fig: Figure to resize.
        height: Final height of the figure in inches.

    Returns:
        The canvas to draw on.

    Raises:
        ValueError: If the figure would be higher than the allowed maximum.
    """
    if height > MAX_HEIGHT_IN:
        raise ValueError(
            f"The figure is {height:.2f} in high, the maximum is"
            f" {MAX_HEIGHT_IN} in."
        )
    fig.set_size_inches(WIDTH_IN, height)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, WIDTH_IN)
    ax.set_ylim(0, height)
    ax.set_aspect("equal")
    ax.axis("off")
    return Canvas(ax, height)


def draw_header(
    canvas: Canvas, columns: Columns, tiers: Mapping[int, str]
) -> None:
    """Draws the names of the digit levels and the depths above the tree.

    Args:
        canvas: Canvas to draw on.
        columns: Horizontal layout of the depth columns.
        tiers: Names of the digit levels.
    """
    headers = {0: "$r$", 1: tiers[1], 2: tiers[2], 3: tiers[3], 4: tiers[4]}
    for column in range(N_COLUMNS):
        canvas.text(columns.center[column], HEADER_TIER_Y, headers[column])
    canvas.text(MARGIN_X, HEADER_DEPTH_Y, r"$\mathrm{depth}$ 0", ha="left")
    for column in range(1, N_COLUMNS):
        canvas.text(columns.center[column], HEADER_DEPTH_Y, str(column))
    canvas.rule(HEADER_RULE_Y, GREY, 0.5)


def draw_edges(
    canvas: Canvas,
    tree: CodeTree,
    boxes: Mapping[str, Box],
    columns: Columns,
) -> None:
    """Draws the elbow edges between the nodes and their parents.

    The edges lie under the boxes.

    Args:
        canvas: Canvas to draw on.
        tree: Tree of the example.
        boxes: Box of every node.
        columns: Horizontal layout of the depth columns.
    """
    for node in tree.nodes:
        parent = tree.parent(node)
        if parent is None:
            continue
        parent_box = boxes[parent]
        box = boxes[node]
        parent_y = canvas.y(parent_box.y_center)
        y = canvas.y(box.y_center)
        if abs(parent_box.y_center - box.y_center) < 1e-9:
            canvas.ax.plot(
                [parent_box.right, box.left],
                [parent_y, y],
                color=GREY,
                lw=0.8,
                solid_capstyle="round",
                zorder=1,
            )
        else:
            elbow_x = columns.elbow_x[tree.depth(parent)]
            canvas.ax.plot(
                [parent_box.right, elbow_x, elbow_x, box.left],
                [parent_y, parent_y, y, y],
                color=GREY,
                lw=0.8,
                solid_joinstyle="round",
                solid_capstyle="round",
                zorder=1,
            )


def box_style(node: str, lca_nodes: Sequence[str]) -> BoxStyle:
    """Chooses the outline and the fill of the box of a node.

    Args:
        node: Stem of the node.
        lca_nodes: Lowest common ancestors of the errors and the true code.

    Returns:
        A solid black outline for the true code, a dashed one for the
        errors, the accent colour for the common ancestors and a thin grey
        outline for the other nodes.
    """
    face = ACCENT_TINT if node in lca_nodes else "white"
    if node == TRUTH_STEM:
        return BoxStyle(face, "black", "-", 1.0)
    if node in (ERROR_A_STEM, ERROR_B_STEM):
        return BoxStyle(face, "black", (0, (2.2, 1.6)), 1.0)
    if node in lca_nodes:
        return BoxStyle(face, ACCENT, "-", 1.1)
    return BoxStyle(face, GREY, "-", 0.6)


def node_label(node: str) -> str:
    """Returns the text shown in the box of a node.

    Args:
        node: Stem of the node, or the virtual root.
    """
    if node == VIRTUAL_ROOT:
        return "$r$"
    if node == TRUTH_STEM:
        return f"{TRUTH}\nістина"
    if node == ERROR_A_STEM:
        return f"{ERROR_A}\nпомилка A"
    if node == ERROR_B_STEM:
        return f"{ERROR_B}\nпомилка B"
    return node


def draw_nodes(
    canvas: Canvas,
    tree: CodeTree,
    boxes: Mapping[str, Box],
    lca_nodes: Sequence[str],
) -> None:
    """Draws the box and the label of every node.

    Args:
        canvas: Canvas to draw on.
        tree: Tree of the example.
        boxes: Box of every node.
        lca_nodes: Lowest common ancestors of the errors and the true code.
    """
    for node in tree.nodes:
        box = boxes[node]
        style = box_style(node, lca_nodes)
        canvas.ax.add_patch(
            FancyBboxPatch(
                (box.left, canvas.y(box.y_center) - box.height / 2),
                box.right - box.left,
                box.height,
                boxstyle="round,pad=0,rounding_size=0.03",
                facecolor=style.face,
                edgecolor=style.edge,
                linestyle=style.linestyle,
                linewidth=style.linewidth,
                zorder=2,
            )
        )
        canvas.text(
            (box.left + box.right) / 2,
            box.y_center,
            node_label(node),
            linespacing=1.15,
            zorder=3,
        )


def draw_lca_tags(
    canvas: Canvas, boxes: Mapping[str, Box], columns: Columns, lca_a: str
) -> None:
    """Labels the lowest common ancestors of the two errors.

    Args:
        canvas: Canvas to draw on.
        boxes: Box of every node.
        columns: Horizontal layout of the depth columns.
        lca_a: Lowest common ancestor of error A and the true code; the
            ancestor of error B is the virtual root.
    """
    box = boxes[lca_a]
    canvas.text(
        (box.left + box.right) / 2,
        box.y_center - box.height / 2 - 0.07,
        r"$\mathrm{LCA}(l,\hat{l}_A)$",
        color=ACCENT,
        zorder=3,
    )
    canvas.text(
        columns.left[1] - 0.02,
        boxes[VIRTUAL_ROOT].y_center,
        r"$\mathrm{LCA}(l,\hat{l}_B)$",
        ha="left",
        color=ACCENT,
        zorder=3,
    )


def check_curve_in_canvas(
    control_points: Sequence[tuple[float, float]],
) -> None:
    """Checks that a cubic Bézier curve stays left of the right margin.

    Args:
        control_points: The four control points of the curve.

    Raises:
        ValueError: If the curve comes closer than 0.015 in to the right
            edge of the figure.
    """
    t = np.linspace(0, 1, 200)[:, None]
    points = np.array(control_points)
    curve = (
        ((1 - t) ** 3) * points[0]
        + 3 * ((1 - t) ** 2) * t * points[1]
        + 3 * (1 - t) * t**2 * points[2]
        + t**3 * points[3]
    )
    x_max = curve[:, 0].max()
    if x_max > WIDTH_IN - 0.015:
        raise ValueError(f"The curve reaches x = {x_max:.3f} in.")


def draw_distance_arrows(
    canvas: Canvas,
    boxes: Mapping[str, Box],
    distance_a: int,
    distance_b: int,
) -> None:
    """Draws the arrows from the true code to the errors with their d_T.

    Args:
        canvas: Canvas to draw on.
        boxes: Box of every node.
        distance_a: Tree distance between error A and the true code.
        distance_b: Tree distance between error B and the true code.

    Raises:
        ValueError: If the arrow of error B leaves the canvas.
    """
    truth = boxes[TRUTH_STEM]
    error_a = boxes[ERROR_A_STEM]
    error_b = boxes[ERROR_B_STEM]
    truth_y = canvas.y(truth.y_center)
    error_b_y = canvas.y(error_b.y_center)

    # Error A: a short arc on the right; the label sits in the gap between
    # the box of the true code and the box of error A.
    canvas.ax.add_patch(
        FancyArrowPatch(
            (truth.right, truth_y),
            (error_a.right, canvas.y(error_a.y_center)),
            connectionstyle="arc3,rad=-0.55",
            arrowstyle=ARROW_STYLE,
            color="black",
            lw=0.8,
            shrinkA=1,
            shrinkB=1,
            zorder=4,
        )
    )
    gap_top = truth.y_center + truth.height / 2
    canvas.text(
        (truth.left + truth.right) / 2,
        (gap_top + error_a.y_center - error_a.height / 2) / 2,
        f"$d_T={distance_a}$",
        zorder=4,
    )

    # Error B: a cubic Bézier curve along the right margin that arrives
    # horizontally at the right edge of the box of error B. The control
    # points may lie outside the canvas; the curve itself must stay inside.
    x_out = WIDTH_IN + 0.08
    control_points = [
        (truth.right + 0.01, truth_y - 0.02),
        (x_out, truth_y - 0.02),
        (x_out, error_b_y + 0.02),
        (error_b.right + 0.03, error_b_y),
    ]
    codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]
    canvas.ax.add_patch(
        FancyArrowPatch(
            path=MplPath(control_points, codes),
            arrowstyle=ARROW_STYLE,
            color="black",
            lw=0.8,
            zorder=4,
        )
    )
    canvas.text(
        error_b.right + 0.47,
        error_b.y_center + 0.095,
        f"$d_T={distance_b}$",
        zorder=4,
    )
    check_curve_in_canvas(control_points)


def draw_key(canvas: Canvas, layout: KeyTableLayout) -> None:
    """Draws the key with the names of the three highlighted codes.

    Args:
        canvas: Canvas to draw on.
        layout: Layout of the key and the table.
    """
    for i, line in enumerate(layout.key_lines):
        y_down = layout.key_top + i * KEY_LINE_PITCH
        canvas.text(MARGIN_X, y_down, line, ha="left")


def draw_table_row(canvas: Canvas, y_down: float, row: TableRow) -> None:
    """Draws the three cells of a table row.

    Args:
        canvas: Canvas to draw on.
        y_down: Vertical centre of the row, measured down from the top.
        row: Texts of the row.
    """
    x_left = MARGIN_X
    x_right = WIDTH_IN - MARGIN_X
    a_left = x_left + TABLE_LABEL_WIDTH
    b_left = (
        x_left + TABLE_LABEL_WIDTH + (x_right - x_left - TABLE_LABEL_WIDTH) / 2
    )
    canvas.text(x_left, y_down, row.label, ha="left")
    canvas.text((a_left + b_left) / 2, y_down, row.cell_a, linespacing=1.15)
    canvas.text((b_left + x_right) / 2, y_down, row.cell_b, linespacing=1.15)


def draw_table(canvas: Canvas, layout: KeyTableLayout) -> None:
    """Draws the table that compares the two errors.

    Args:
        canvas: Canvas to draw on.
        layout: Layout of the key and the table.
    """
    canvas.rule(layout.table_top, "black", 0.8)
    header = TableRow(
        "Величина",
        "Помилка A ($\\hat{l}_A$)\n" + ERROR_A,
        "Помилка B ($\\hat{l}_B$)\n" + ERROR_B,
        TABLE_HEADER_HEIGHT,
    )
    draw_table_row(canvas, (layout.table_top + layout.header_rule) / 2, header)
    canvas.rule(layout.header_rule, "black", 0.5)
    for row, (top, bottom) in zip(layout.rows, layout.row_spans, strict=True):
        draw_table_row(canvas, (top + bottom) / 2, row)
    canvas.rule(layout.table_bottom, "black", 0.8)


def check_canvas(fig: Figure, height: float) -> None:
    """Renders the figure, checks that nothing is clipped and prints its size.

    Args:
        fig: The finished figure.
        height: Height of the figure in inches.

    Raises:
        ValueError: If a drawn element extends beyond the canvas.
    """
    fig.canvas.draw()
    bbox = fig.get_tightbbox()  # In inches.
    if (
        bbox.x0 < -0.005
        or bbox.y0 < -0.005
        or bbox.x1 > WIDTH_IN + 0.005
        or bbox.y1 > height + 0.005
    ):
        raise ValueError(f"The drawing extends beyond the canvas: {bbox}.")
    print(
        f"canvas {WIDTH_IN:.2f} x {height:.2f} in; tight bbox"
        f" {bbox.x0:.3f},{bbox.y0:.3f} - {bbox.x1:.3f},{bbox.y1:.3f}"
    )


def save_journal_variant(fig: Figure) -> None:
    """Writes the journal variant of the figure.

    Args:
        fig: The finished figure.
    """
    JOURNAL_PDF_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(JOURNAL_PDF_PATH, bbox_inches="tight", pad_inches=0)
    print("written:", JOURNAL_PDF_PATH)


def save_outputs(fig: Figure) -> None:
    """Writes the figure, its caption and its width class.

    Args:
        fig: The finished figure.

    Raises:
        ValueError: If the caption is longer than the article allows.
    """
    pdf_path = OUT_DIR / f"{FIG_NAME}.pdf"
    png_path = OUT_DIR / f"{FIG_NAME}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0)

    n_words = len(CAPTION.split())
    if n_words > MAX_CAPTION_WORDS:
        raise ValueError(
            f"The caption has {n_words} words, at most"
            f" {MAX_CAPTION_WORDS} are allowed."
        )
    (OUT_DIR / f"{FIG_NAME}.caption.txt").write_text(
        CAPTION + "\n", encoding="utf-8"
    )
    (OUT_DIR / f"{FIG_NAME}.width.txt").write_text("single\n", encoding="utf-8")
    print("wrote", pdf_path, png_path)


def main() -> None:
    """Draws the figure and writes its output files."""
    journal = os.environ.get("FIG_VARIANT") == "bmj"
    configure_matplotlib()

    facts = load_facts(FACTS_PATH)
    tree = build_tree()
    error_a = compute_metrics(tree, ERROR_A_STEM)
    error_b = compute_metrics(tree, ERROR_B_STEM)
    validate_example(tree, facts, error_a, error_b)
    print(
        f"depths: l={error_a.true_depth} lA={error_a.pred_depth}"
        f" lB={error_b.pred_depth}; LCA A={error_a.lca} B={error_b.lca};"
        f" d_T A={error_a.distance} B={error_b.distance};"
        f" hP/hR A={error_a.h_precision}/{error_a.h_recall}"
        f" B={error_b.h_precision}/{error_b.h_recall};"
        f" H(T)={facts.max_depth}; roots={facts.n_roots}"
    )

    fig = plt.figure(figsize=(WIDTH_IN, MAX_HEIGHT_IN))
    columns = compute_columns(fig)
    boxes = compute_boxes(tree, columns)
    tree_bottom = node_y(ERROR_B_STEM) + BOX_HEIGHT_TALL / 2
    # The journal variant ends under the tree; the full figure continues
    # with the key and the table.
    layout = None
    if not journal:
        layout = layout_key_and_table(
            build_key_lines(fig, facts),
            build_table_rows(error_a, error_b, facts.tiers),
            tree_bottom,
        )
    bottom = tree_bottom if layout is None else layout.table_bottom
    height = bottom + 0.03

    canvas = create_canvas(fig, height)
    draw_header(canvas, columns, facts.tiers)
    draw_edges(canvas, tree, boxes, columns)
    draw_nodes(canvas, tree, boxes, (error_a.lca, error_b.lca))
    draw_lca_tags(canvas, boxes, columns, error_a.lca)
    draw_distance_arrows(canvas, boxes, error_a.distance, error_b.distance)
    if layout is not None:
        draw_key(canvas, layout)
        draw_table(canvas, layout)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    check_canvas(fig, height)
    if journal:
        save_journal_variant(fig)
    else:
        save_outputs(fig)


if __name__ == "__main__":
    main()
