"""Draws figure 5: the genealogy of XMC methods, 2013-2026, with typed edges.

The figure is a layered directed graph laid out by hand, deterministically:
x is the year (2013 to 2026, uniform pitch) and y is the mechanism lane (four
bands, bottom to top) with two or three sub-rows per lane, so that the boxes
of neighbouring years do not overlap. networkx is deliberately not used for
the layout: spring layouts are neither deterministic nor readable here.

Every number printed in a node (year, L_max) is read at run time from the
source cards lit/cards/<key>.json, which also hold the notes and quotes that
support the edges. SLEEC is drawn without a card (bhatia2015sleec is a
forbidden key): its year is the literal from the node table of the figure
specification and it carries no L_max. The figure specification and
section 5 of the article (the SLEEC note, the live and the historical
baselines) belong to the unpublished full article, which is not part of this
repository.

The script writes article/figures/out/fig05.pdf, fig05.png, fig05.caption.txt
and fig05.width.txt. It can be run from any working directory:

    uv run python scripts/figures/fig05.py
"""

from collections.abc import Mapping, Sequence
import dataclasses
import glob
import itertools
import json
import math
import os
import re
import sys
from typing import Any, NamedTuple

import matplotlib
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from matplotlib.patches import FancyBboxPatch
from matplotlib.patches import Polygon
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt

Point = tuple[float, float]

# Paths are resolved from the project root, so the working directory does not
# matter.
ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)
CARDS_DIR = os.path.join(ROOT, "lit", "cards")
OUT_DIR = os.path.join(ROOT, "article", "figures", "out")

# Smallest text on the figure, in points.
FONT_SIZE = 7
# Line pitch inside a node box, in inches (7.8 pt).
LINE_PITCH = 0.108
# Okabe-Ito blue for the hybrid edges; they are also double lines, so they
# remain distinguishable in greyscale.
BLUE = "#0072B2"
# Colour of the historical nodes.
GREY = "#7A7A7A"
LANE_FILL = ("#F3F3F3", "#FFFFFF", "#F3F3F3", "#FFFFFF")

# The geometry is in inches. The width is that of a double column.
FIG_WIDTH = 7.0
# Left strip for the rotated lane labels and the right margin.
LEFT_MARGIN = 0.30
RIGHT_MARGIN = 0.04
# Limits of the x axis in years; the boxes are about two years wide.
YEAR_MIN = 2012.0
YEAR_MAX = 2027.0
LANES_WIDTH = FIG_WIDTH - LEFT_MARGIN - RIGHT_MARGIN
# The pitch of the years is uniform.
INCHES_PER_YEAR = LANES_WIDTH / (YEAR_MAX - YEAR_MIN)
# Size of a node box; a few nodes are wider (see NODE_SPECS).
BOX_WIDTH = 0.94
BOX_HEIGHT = 0.35
# Gap between the sub-rows of a lane and the padding of a lane.
ROW_GAP = 0.03
LANE_PADDING = 0.03
# Bottom strip for the year labels.
YEAR_STRIP_HEIGHT = 0.15
# Number of sub-rows per lane, bottom to top.
LANE_ROWS = (3, 2, 3, 3)
LANE_LABELS = (
    "1 · дерево /\nпокриття",
    "2 · OvA /\nвбудовування",
    "3 · два кодувальники /\nознаки міток, ANN",
    "4 · генеративні, LLM /\nграфові доданки",
)
LANE_HEIGHTS = tuple(
    2 * LANE_PADDING + rows * BOX_HEIGHT + (rows - 1) * ROW_GAP
    for rows in LANE_ROWS
)
# Bottom edge of each lane, followed by the top edge of the last lane.
LANE_EDGES = tuple(
    itertools.accumulate(LANE_HEIGHTS, initial=YEAR_STRIP_HEIGHT)
)
LANE_BOTTOMS = LANE_EDGES[:-1]
LANES_TOP = LANE_EDGES[-1]
FIG_HEIGHT = LANES_TOP + 0.02

CAPTION = (
    "Родовід методів XMC 2013–2026: вісь X — рік, смуги — групи методів за "
    "механізмом; "
    "у вузлі — назва, рік, $L_{\\max}$ (за першоджерелами) і механізм. "
    "Ребра: розширює (тонке), замінює (товсте), "
    "гібридизує (подвійне, з ≥2 компонентів). Потовщене обведення — чинна "
    "базова лінія, "
    "пунктирне — історична (§5.2); * SLEEC — лише за вторинними джерелами."
)


class EdgeStyle(NamedTuple):
    """Appearance of one type of edge.

    Attributes:
        linewidth: Width of the line, in points.
        color: Colour of the line and of the arrowhead.
        head_length: Length of the arrowhead, in inches.
        head_width: Width of the arrowhead, in inches.
    """

    linewidth: float
    color: str
    head_length: float
    head_width: float


class FrameStyle(NamedTuple):
    """Appearance of the frame of a node box.

    Attributes:
        facecolor: Fill colour of the box.
        edgecolor: Colour of the frame and of the text.
        linewidth: Width of the frame, in points.
        linestyle: Line style of the frame.
    """

    facecolor: str
    edgecolor: str
    linewidth: float
    linestyle: str | tuple[float, tuple[float, float]]


@dataclasses.dataclass(frozen=True)
class NodeSpec:
    """A node as listed in the node table of the figure specification.

    Attributes:
        node_id: Identifier used to refer to the node when drawing edges.
        key: Citation key of the source card, or None for a node without a
            card.
        name: Name of the method, the first (bold) line of the box.
        lane: Index of the mechanism lane, bottom to top.
        row: Index of the sub-row within the lane, bottom to top.
        x: Horizontal position as a year; it may be shifted by up to 0.3
            years to make room for arrows, while the year printed in the box
            is that of the card.
        style: Frame style, a key of FRAME_STYLES.
        text: Lines printed below the year: the mechanism of a method, or
            the leading methods in the benchmark node.
        subtitle: Optional second line of the name.
        width: Width of the box, in inches.
        grows_down: Whether a box with more than three lines extends below
            its sub-row instead of above it.
        year: Publication year of a node without a card.
        is_benchmark: Whether the node is the benchmark context node, which
            prints the size of its label space instead of a year.
    """

    node_id: str
    key: str | None
    name: str
    lane: int
    row: int
    x: float
    style: str
    text: tuple[str, ...]
    subtitle: str | None = None
    width: float = BOX_WIDTH
    grows_down: bool = False
    year: int | None = None
    is_benchmark: bool = False


class EdgeEvidence(NamedTuple):
    """A phrase in a card that supports an edge of the figure.

    Attributes:
        edge: Description of the edge.
        key: Citation key of the card.
        field: Field of the card that must contain the phrase.
        phrase: Phrase to look for.
    """

    edge: str
    key: str
    field: str
    phrase: str


@dataclasses.dataclass(frozen=True)
class Node:
    """A node with the data of its card and the geometry of its box.

    Attributes:
        spec: Entry of the node table.
        max_labels: Largest label space reported by the source (max_L of
            the card), or None if unknown.
        lines: Text lines of the box, top to bottom.
        x0: Left edge of the box, in inches.
        x1: Right edge of the box, in inches.
        y0: Bottom edge of the box, in inches.
        y1: Top edge of the box, in inches.
        xc: Horizontal centre of the box, in inches.
        yc: Vertical centre of the box, in inches.
    """

    spec: NodeSpec
    max_labels: int | None
    lines: tuple[str, ...]
    x0: float
    x1: float
    y0: float
    y1: float
    xc: float
    yc: float

    def left(self, offset: float = 0.0) -> Point:
        """Returns a point on the left edge of the box.

        Args:
            offset: Vertical offset from the centre of the box, in inches.

        Returns:
            The point in figure coordinates.
        """
        return (self.x0, self.yc + offset)

    def right(self, offset: float = 0.0) -> Point:
        """Returns a point on the right edge of the box.

        Args:
            offset: Vertical offset from the centre of the box, in inches.

        Returns:
            The point in figure coordinates.
        """
        return (self.x1, self.yc + offset)

    def top(self, year: float) -> Point:
        """Returns a point on the top edge of the box.

        Args:
            year: Horizontal position of the point, as a year.

        Returns:
            The point in figure coordinates.
        """
        return (year_x(year), self.y1)

    def bottom(self, year: float) -> Point:
        """Returns a point on the bottom edge of the box.

        Args:
            year: Horizontal position of the point, as a year.

        Returns:
            The point in figure coordinates.
        """
        return (year_x(year), self.y0)


EDGE_STYLES = {
    "thin": EdgeStyle(0.7, "black", 0.065, 0.05),
    "thick": EdgeStyle(2.0, "black", 0.09, 0.075),
    "double": EdgeStyle(2.7, BLUE, 0.095, 0.085),
}


# "live" is a thick frame: a baseline in a work of 2023 or later (section 5.2
# of the article and the cards it cites). "hist" is a dashed grey frame: no
# citation as a baseline after 2021 (section 5.2; for PD-Sparse see
# check_baseline_claims). "plain" is the default frame of a node that
# section 5.2 does not classify. "context" marks the benchmark node.
FRAME_STYLES = {
    "live": FrameStyle("white", "black", 1.6, "solid"),
    "hist": FrameStyle("white", GREY, 0.6, (0, (2.2, 1.4))),
    "plain": FrameStyle("white", "black", 0.6, "solid"),
    "context": FrameStyle("#E6E6E6", "black", 0.6, "solid"),
}


NODE_SPECS = (
    # Lane 1: trees and partitioning.
    #
    # Section 5.2 treats MLRF as a historical reference point.
    NodeSpec(
        "mlrf",
        "agrawal2013mlrf",
        "MLRF",
        lane=0,
        row=0,
        x=2013.1,
        style="hist",
        text=("ліс ознак, Gini",),
    ),
    # Section 5.2 treats FastXML as a historical reference point.
    NodeSpec(
        "fastxml",
        "prabhu2014fastxml",
        "FastXML",
        lane=0,
        row=2,
        x=2014,
        style="hist",
        text=("ліс ознак, nDCG",),
    ),
    # Section 5.2: Omikuji is a PLT of the Parabel/Bonsai family in the 2026
    # benchmark (lit/cards/kahler2026generative.json).
    NodeSpec(
        "parabel",
        "prabhu2018parabel",
        "Parabel",
        lane=0,
        row=2,
        x=2018,
        style="live",
        text=("дерево міток",),
    ),
    # Bonsai is a baseline of NGAME: lit/cards/dahiya2023ngame.json, notes,
    # "Baselines: ... Bonsai".
    NodeSpec(
        "bonsai",
        "khandagale2020bonsai",
        "Bonsai",
        lane=0,
        row=0,
        x=2020,
        style="live",
        text=("неглиб. дерево",),
    ),
    NodeSpec(
        "xtrans",
        "chang2020xtransformer",
        "X-Transformer",
        lane=0,
        row=1,
        x=2020.25,
        style="plain",
        text=("дерево·BERT·OvA",),
        width=0.98,
    ),
    # LightXML is a baseline of NGAME: lit/cards/dahiya2023ngame.json, notes,
    # "Baselines: ... LightXML".
    NodeSpec(
        "lightxml",
        "jiang2021lightxml",
        "LightXML",
        lane=0,
        row=2,
        x=2021,
        style="live",
        text=("Transformer+PLT",),
    ),
    # XR-Transformer is a baseline of NGAME: lit/cards/dahiya2023ngame.json,
    # notes, "XR-Transformer".
    NodeSpec(
        "pecos",
        "yu2022pecos",
        "PECOS",
        lane=0,
        row=1,
        x=2022.75,
        style="live",
        text=("індекс→матчер→", "ранжувальник"),
        subtitle="(XR-Transformer)",
        width=0.98,
        grows_down=True,
    ),
    # Lane 2: embeddings and one-vs-all.
    #
    # The year of SLEEC comes from the node table of the figure
    # specification; bhatia2015sleec is a forbidden key, so the node uses no
    # card.
    NodeSpec(
        "sleec",
        None,
        "SLEEC*",
        lane=1,
        row=0,
        x=2014.85,
        style="plain",
        text=("локальні вбуд.",),
        year=2015,
    ),
    # PD-Sparse is not mentioned as a baseline in any card dated 2022 or
    # later, which check_baseline_claims verifies.
    NodeSpec(
        "pdsparse",
        "yen2016pdsparse",
        "PD-Sparse",
        lane=1,
        row=1,
        x=2016,
        style="hist",
        text=("розрідж. OvA, $\\ell_1$",),
    ),
    # Section 5.2 cites the metrics of lit/cards/ullah2024labels.json;
    # DiSMEC++ appears in lit/cards/kahler2026generative.json.
    NodeSpec(
        "dismec",
        "babbar2017dismec",
        "DiSMEC",
        lane=1,
        row=0,
        x=2017.15,
        style="live",
        text=("розрідж. OvA",),
    ),
    # The context node shows the three leaders on binary metrics
    # (lit/cards/kahler2026generative.json, notes) and the size of the label
    # space of GND-204K (max_L).
    NodeSpec(
        "bench",
        "kahler2026generative",
        "Бенчмарк 2026",
        lane=1,
        row=0,
        x=2025.75,
        style="context",
        text=("DiSMEC++, Omikuji,", "XR-Transformer"),
        width=1.1,
        is_benchmark=True,
    ),
    # Lane 3: dual encoders, label features and ANN.
    #
    # Section 5.2 treats AnnexML as a historical reference point.
    NodeSpec(
        "annexml",
        "tagami2017annexml",
        "AnnexML",
        lane=2,
        row=2,
        x=2017,
        style="hist",
        text=("k-NN-граф, ANN",),
    ),
    # Section 5.2 treats XML-CNN as a historical reference point.
    NodeSpec(
        "xmlcnn",
        "liu2017xmlcnn",
        "XML-CNN",
        lane=2,
        row=0,
        x=2017,
        style="hist",
        text=("згортковий", "кодувальник"),
    ),
    # DECAF is a baseline of NGAME: lit/cards/dahiya2023ngame.json, notes,
    # "Baselines: ... DECAF".
    NodeSpec(
        "decaf",
        "mittal2021decaf",
        "DECAF",
        lane=2,
        row=0,
        x=2021,
        style="live",
        text=("текст мітки",),
    ),
    # ECLARE is a baseline of NGAME: lit/cards/dahiya2023ngame.json, notes,
    # "Baselines: ... ECLARE".
    NodeSpec(
        "eclare",
        "mittal2021eclare",
        "ECLARE",
        lane=2,
        row=1,
        x=2021,
        style="live",
        text=("навчений граф",),
    ),
    # SiameseXML is a baseline of NGAME: lit/cards/dahiya2023ngame.json,
    # notes, "Baselines: SiameseXML".
    NodeSpec(
        "siamese",
        "dahiya2021siamesexml",
        "SiameseXML",
        lane=2,
        row=2,
        x=2021,
        style="live",
        text=("ANN-індекс, OvA",),
    ),
    # NGAME is a host method in lit/cards/kharbanda2024gandalf.json, notes
    # (NGAME+Renee), and appears in the notes of
    # lit/cards/kahler2026generative.json.
    NodeSpec(
        "ngame",
        "dahiya2023ngame",
        "NGAME",
        lane=2,
        row=1,
        x=2023.4,
        style="live",
        text=("негативні мітки:", "кластери точок"),
    ),
    # Lane 4: generative and LLM-based methods and graph-based add-ons.
    NodeSpec(
        "xlgen",
        "jung2023xlgen",
        "XLGen",
        lane=3,
        row=0,
        x=2022.8,
        style="plain",
        text=("seq2seq міток",),
    ),
    NodeSpec(
        "icxml",
        "zhu2024icxml",
        "ICXML",
        lane=3,
        row=2,
        x=2024,
        style="plain",
        text=("LLM·пошук·LLM",),
    ),
    NodeSpec(
        "lmtx",
        "zhang2025lmtx",
        "LMTX",
        lane=3,
        row=0,
        x=2025.2,
        style="plain",
        text=("дистиляція LLM",),
    ),
    NodeSpec(
        "gandalf",
        "kharbanda2024gandalf",
        "Gandalf",
        lane=3,
        row=1,
        x=2024,
        style="plain",
        text=("графові цілі",),
    ),
)


# Every edge in the table of the figure specification cites a field of a
# card; warn_missing_edge_evidence verifies that the cited phrase is really
# there.
EDGE_EVIDENCE = (
    EdgeEvidence("MLRF → FastXML", "prabhu2014fastxml", "notes", "MLRF"),
    EdgeEvidence(
        "FastXML → Parabel",
        "prabhu2018parabel",
        "quotes",
        "hierarchy over labels rather than data points",
    ),
    EdgeEvidence(
        "Parabel → Bonsai",
        "khandagale2020bonsai",
        "notes",
        "Direct Parabel successor",
    ),
    EdgeEvidence(
        "Parabel + Transformer → X-Transformer (hybrid)",
        "chang2020xtransformer",
        "hybrid_components",
        "tree",
    ),
    EdgeEvidence(
        "X-Transformer → PECOS", "yu2022pecos", "notes", "замінний модуль"
    ),
    EdgeEvidence(
        "Parabel-like + Transformer → LightXML (hybrid)",
        "jiang2021lightxml",
        "notes",
        "generator",
    ),
    EdgeEvidence(
        "AnnexML → SiameseXML (ANN lane)",
        "tagami2017annexml",
        "notes",
        "direct precursor of Slice / dual-encoder+ANN",
    ),
    EdgeEvidence(
        "XML-CNN → LightXML",
        "jiang2021lightxml",
        "notes",
        "inherited from XML-CNN",
    ),
    EdgeEvidence(
        "Parabel tree → DECAF (hybrid, break)",
        "mittal2021decaf",
        "quotes",
        "The hierarchy itself is discarded",
    ),
    EdgeEvidence(
        "DECAF/SiameseXML/ECLARE → NGAME",
        "dahiya2023ngame",
        "notes",
        "Baselines: SiameseXML, DECAF, ECLARE",
    ),
    EdgeEvidence(
        "Parabel-like clusters + LLM → XLGen (hybrid)",
        "jung2023xlgen",
        "quotes",
        "label cluster information",
    ),
    EdgeEvidence(
        "dual-encoder (TAS-B) + LLM → ICXML (hybrid)",
        "zhu2024icxml",
        "notes",
        "TAS-B",
    ),
    EdgeEvidence(
        "LLM judge + dual-encoder → LMTX (hybrid)",
        "zhang2025lmtx",
        "quotes",
        "eliminates the need for LLMs at inference time",
    ),
    EdgeEvidence(
        "graph soft targets + NGAME → Gandalf (hybrid)",
        "kharbanda2024gandalf",
        "notes",
        "NGAME+Renee",
    ),
    EdgeEvidence(
        "DiSMEC/PD-Sparse → DiSMEC++ (2026 benchmark)",
        "kahler2026generative",
        "notes",
        "DiSMEC++ lead",
    ),
)


def year_x(year: float) -> float:
    """Returns the x coordinate of a year, in inches.

    Args:
        year: Year, possibly fractional.

    Returns:
        The horizontal position in figure coordinates.
    """
    return LEFT_MARGIN + (year - YEAR_MIN) * INCHES_PER_YEAR


def row_bottom(lane: int, row: int) -> float:
    """Returns the y coordinate of the bottom of a sub-row, in inches.

    Args:
        lane: Index of the lane, bottom to top.
        row: Index of the sub-row within the lane, bottom to top.

    Returns:
        The vertical position in figure coordinates.
    """
    return LANE_BOTTOMS[lane] + LANE_PADDING + row * (BOX_HEIGHT + ROW_GAP)


def row_middle(lane: int, row: int) -> float:
    """Returns the y coordinate of the middle of a sub-row, in inches.

    Args:
        lane: Index of the lane, bottom to top.
        row: Index of the sub-row within the lane, bottom to top.

    Returns:
        The vertical position in figure coordinates.
    """
    return row_bottom(lane, row) + BOX_HEIGHT / 2


def load_card(key: str) -> Any:
    """Loads the JSON card of a source.

    Args:
        key: Citation key of the source.

    Returns:
        The parsed card.
    """
    with open(os.path.join(CARDS_DIR, key + ".json"), encoding="utf-8") as fh:
        return json.load(fh)


def format_label_count(count: int | None) -> str:
    """Renders max_L exactly, without rounding.

    A multiple of 100 000 is printed in millions with a decimal comma and
    the Ukrainian abbreviation for million (9 700 000 gives "9,7" followed
    by the abbreviation); any other number is printed in full, with thin
    spaces between the groups of thousands.

    Args:
        count: Number of labels, or None if unknown.

    Returns:
        The text printed in a node.
    """
    if count is None:
        return "—"
    if count % 1_000_000 == 0:
        return f"{count // 1_000_000} млн"
    if count % 100_000 == 0:
        return f"{count / 1_000_000:.1f}".replace(".", ",") + " млн"
    return f"{count:,}".replace(",", "\u2009")


def build_node(spec: NodeSpec) -> Node:
    """Reads the card of a node and computes the geometry of its box.

    Args:
        spec: Entry of the node table.

    Returns:
        The node, ready to be drawn.
    """
    year = spec.year
    max_labels = None
    if spec.key:
        card = load_card(spec.key)
        year = card["year"]
        max_labels = card["max_L"]
    if spec.is_benchmark:
        lines = (
            spec.name,
            *spec.text,
            f"{format_label_count(max_labels)} міток",
        )
    else:
        subtitle = (spec.subtitle,) if spec.subtitle else ()
        lines = (
            spec.name,
            *subtitle,
            f"{year}\u2009·\u2009{format_label_count(max_labels)}",
            *spec.text,
        )

    # A box holds three lines; every further line makes it taller.
    row_y = row_bottom(spec.lane, spec.row)
    extra = (len(lines) - 3) * LINE_PITCH
    if spec.grows_down:
        y0, y1 = row_y - extra, row_y + BOX_HEIGHT
    else:
        y0, y1 = row_y, row_y + BOX_HEIGHT + extra
    xc = year_x(spec.x)
    return Node(
        spec=spec,
        max_labels=max_labels,
        lines=lines,
        x0=xc - spec.width / 2,
        x1=xc + spec.width / 2,
        y0=y0,
        y1=y1,
        xc=xc,
        yc=(y0 + y1) / 2,
    )


def build_nodes() -> dict[str, Node]:
    """Builds all the nodes of the figure.

    Returns:
        The nodes by identifier, in the order of the node table.
    """
    return {spec.node_id: build_node(spec) for spec in NODE_SPECS}


def warn_missing_edge_evidence() -> None:
    """Warns about every edge whose supporting phrase is not in its card.

    An edge without evidence is still drawn, but not silently.
    """
    for evidence in EDGE_EVIDENCE:
        value = load_card(evidence.key).get(evidence.field)
        if isinstance(value, str):
            blob = value
        else:
            blob = json.dumps(value, ensure_ascii=False)
        if evidence.phrase not in blob:
            print(
                f"WARN edge evidence missing: {evidence.edge}: "
                f"'{evidence.phrase}' not in "
                f"cards/{evidence.key}.json:{evidence.field}",
                file=sys.stderr,
            )


def check_ngame_baselines() -> None:
    """Checks the baselines of NGAME (2023) that mark nodes as live.

    Section 5.2 of the article relies on this list of baselines.

    Raises:
        ValueError: If the card of NGAME does not list an expected baseline.
    """
    notes = load_card("dahiya2023ngame")["notes"]
    match = re.search(r"Baselines:\s*([^.]*)\.", notes)
    if not match:
        raise ValueError("No baseline list in the notes of dahiya2023ngame.")
    baselines = match.group(1)
    for method in (
        "SiameseXML",
        "DECAF",
        "ECLARE",
        "XR-Transformer",
        "LightXML",
        "Bonsai",
    ):
        if method not in baselines:
            raise ValueError(
                f"{method} not in NGAME baseline list: {baselines}"
            )


def cards_mentioning_after_2021(pattern: str) -> list[str]:
    """Finds the cards dated 2022 or later that mention a method.

    Only the fields metrics, notes, quotes and tables are searched. The
    function serves the audit of the node styles only.

    Args:
        pattern: Regular expression that matches the name of the method.

    Returns:
        The citation keys of the matching cards, sorted.
    """
    keys = []
    for path in sorted(glob.glob(os.path.join(CARDS_DIR, "*.json"))):
        with open(path, encoding="utf-8") as fh:
            card = json.load(fh)
        if not (isinstance(card.get("year"), int) and card["year"] >= 2022):
            continue
        blob = json.dumps(
            {
                field: card.get(field)
                for field in ("metrics", "notes", "quotes", "tables")
            },
            ensure_ascii=False,
        )
        if re.search(pattern, blob):
            keys.append(os.path.splitext(os.path.basename(path))[0])
    return keys


def check_baseline_claims() -> None:
    """Audits the claim that PD-Sparse is no longer used as a baseline.

    Raises:
        ValueError: If the scan of the cards misses a mention that is known
            to exist.
    """
    # Positive control: the scan must find DiSMEC in ullah2024labels,
    # otherwise the absence of PD-Sparse would prove nothing.
    dismec_keys = cards_mentioning_after_2021(r"\bDiSMEC\b")
    if "ullah2024labels" not in dismec_keys:
        raise ValueError(
            "The scan of the cards dated 2022 or later does not find DiSMEC "
            f"in ullah2024labels: {dismec_keys}"
        )
    pd_sparse_keys = cards_mentioning_after_2021(r"\bP?PD-?Sparse\b")
    if pd_sparse_keys:
        print(
            f"WARN PD-Sparse is mentioned in 2022+ cards {pd_sparse_keys}: "
            "'hist' style may be wrong",
            file=sys.stderr,
        )


def configure_matplotlib() -> None:
    """Selects the Agg backend and applies the typography of the article."""
    matplotlib.use("Agg")
    # The typography is a hard requirement of the figure brief.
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


def create_figure() -> tuple[Figure, Axes]:
    """Creates the figure with a single axes in inch coordinates.

    Returns:
        The figure and its axes, which covers the whole figure.
    """
    fig = plt.figure(figsize=(FIG_WIDTH, FIG_HEIGHT))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, FIG_WIDTH)
    ax.set_ylim(0, FIG_HEIGHT)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def draw_arrow_head(
    ax: Axes, start: Point, tip: Point, style: EdgeStyle
) -> Point:
    """Draws the arrowhead of an edge.

    Args:
        ax: Axes to draw in.
        start: Point from which the last segment of the edge comes.
        tip: Point at which the arrowhead ends.
        style: Appearance of the edge.

    Returns:
        The middle of the base of the arrowhead, where the line must end.
    """
    dx, dy = tip[0] - start[0], tip[1] - start[1]
    norm = math.hypot(dx, dy)
    ux, uy = dx / norm, dy / norm
    length, width = style.head_length, style.head_width
    base = (tip[0] - ux * length, tip[1] - uy * length)
    left = (base[0] - uy * width / 2, base[1] + ux * width / 2)
    right = (base[0] + uy * width / 2, base[1] - ux * width / 2)
    ax.add_patch(
        Polygon(
            [tip, left, right],
            closed=True,
            fc=style.color,
            ec=style.color,
            lw=0,
            zorder=6,
        )
    )
    return base


def draw_edge(
    ax: Axes, points: Sequence[Point], kind: str, head: bool = True
) -> None:
    """Draws an edge as a polyline, by default with an arrowhead.

    Args:
        ax: Axes to draw in.
        points: Vertices of the polyline, from the source to the target.
        kind: Type of the edge, a key of EDGE_STYLES.
        head: Whether the edge ends with an arrowhead.
    """
    style = EDGE_STYLES[kind]
    vertices = list(points)
    if head:
        base = draw_arrow_head(ax, vertices[-2], vertices[-1], style)
        vertices = [*vertices[:-1], base]
    xs = [point[0] for point in vertices]
    ys = [point[1] for point in vertices]
    ax.plot(
        xs,
        ys,
        color=style.color,
        lw=style.linewidth,
        solid_joinstyle="miter",
        solid_capstyle="butt",
        zorder=4,
    )
    if kind == "double":
        # A white line on top turns the thick line into a double one.
        ax.plot(
            xs,
            ys,
            color="white",
            lw=1.1,
            solid_joinstyle="miter",
            solid_capstyle="butt",
            zorder=5,
        )


def bezier(p0: Point, p1: Point, p2: Point, steps: int = 40) -> list[Point]:
    """Samples a quadratic Bezier curve.

    Args:
        p0: Start point.
        p1: Control point.
        p2: End point.
        steps: Number of segments of the resulting polyline.

    Returns:
        The points of the curve, from the start to the end.
    """
    return [
        (
            (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t**2 * p2[0],
            (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t**2 * p2[1],
        )
        for t in [i / steps for i in range(steps + 1)]
    ]


def draw_junction(ax: Axes, point: Point, color: str) -> None:
    """Draws a dot where two edges join.

    Args:
        ax: Axes to draw in.
        point: Centre of the dot.
        color: Colour of the dot.
    """
    ax.add_patch(Circle(point, 0.02, fc=color, ec=color, lw=0, zorder=7))


def draw_stub_source(ax: Axes, point: Point) -> None:
    """Draws the marker of a hybrid component that has no node of its own.

    Args:
        ax: Axes to draw in.
        point: Centre of the marker.
    """
    ax.add_patch(Circle(point, 0.03, fc="white", ec=BLUE, lw=0.9, zorder=7))


def draw_break_glyph(ax: Axes, point: Point, color: str) -> None:
    """Draws a visible break in a horizontal double line.

    The glyph marks an edge of the type "hybridises, with a break".

    Args:
        ax: Axes to draw in.
        point: Centre of the break.
        color: Colour of the two strokes.
    """
    x, y = point
    ax.add_patch(
        Rectangle(
            (x - 0.035, y - 0.045),
            0.07,
            0.09,
            fc="white",
            ec="none",
            zorder=5.5,
        )
    )
    for dx in (-0.018, 0.018):
        ax.plot(
            [x + dx - 0.02, x + dx + 0.02],
            [y - 0.045, y + 0.045],
            color=color,
            lw=0.8,
            zorder=6,
        )


def draw_edge_note(
    ax: Axes,
    point: Point,
    text: str,
    *,
    ha: str,
    va: str = "center",
    linespacing: float | None = None,
) -> None:
    """Draws an italic blue note next to a hybrid edge.

    Args:
        ax: Axes to draw in.
        point: Anchor of the text.
        text: Text of the note.
        ha: Horizontal alignment of the text.
        va: Vertical alignment of the text.
        linespacing: Line spacing; None keeps the default of matplotlib.
    """
    ax.text(
        point[0],
        point[1],
        text,
        ha=ha,
        va=va,
        fontsize=FONT_SIZE,
        style="italic",
        color=BLUE,
        linespacing=linespacing,
    )


def draw_lanes(ax: Axes) -> None:
    """Draws the bands of the mechanism lanes with their labels.

    Args:
        ax: Axes to draw in.
    """
    right = FIG_WIDTH - RIGHT_MARGIN
    for bottom, height, fill, label in zip(
        LANE_BOTTOMS, LANE_HEIGHTS, LANE_FILL, LANE_LABELS, strict=True
    ):
        ax.add_patch(
            Rectangle(
                (LEFT_MARGIN, bottom),
                LANES_WIDTH,
                height,
                fc=fill,
                ec="none",
                zorder=0,
            )
        )
        ax.plot(
            [LEFT_MARGIN, right],
            [bottom, bottom],
            color="#B0B0B0",
            lw=0.5,
            zorder=1,
        )
        ax.text(
            LEFT_MARGIN / 2 - 0.01,
            bottom + height / 2,
            label,
            rotation=90,
            ha="center",
            va="center",
            fontsize=FONT_SIZE,
            linespacing=1.05,
        )
    ax.plot(
        [LEFT_MARGIN, right],
        [LANES_TOP, LANES_TOP],
        color="#B0B0B0",
        lw=0.5,
        zorder=1,
    )


def draw_year_grid(ax: Axes) -> None:
    """Draws the vertical grid lines of the years and the year labels.

    Args:
        ax: Axes to draw in.
    """
    for year in range(2013, 2027):
        x = year_x(year)
        ax.plot(
            [x, x],
            [YEAR_STRIP_HEIGHT, LANES_TOP],
            color="#CACACA",
            lw=0.4,
            ls=(0, (1, 2.5)),
            zorder=1,
        )
        ax.text(
            x,
            YEAR_STRIP_HEIGHT - 0.035,
            str(year),
            ha="center",
            va="top",
            fontsize=FONT_SIZE,
        )


def draw_classic_edges(ax: Axes, nodes: Mapping[str, Node]) -> None:
    """Draws edges 1-4: the tree-based and one-vs-all methods up to Bonsai.

    Args:
        ax: Axes to draw in.
        nodes: Nodes by identifier.
    """
    fastxml = nodes["fastxml"]
    parabel = nodes["parabel"]
    # Edge 1, extends: MLRF → FastXML.
    draw_edge(ax, [nodes["mlrf"].right(), fastxml.bottom(2014.55)], "thin")
    # Edge 2, replaces: FastXML → Parabel (partitioning of the instances →
    # partitioning of the labels).
    draw_edge(ax, [fastxml.right(-0.06), parabel.left(-0.06)], "thick")
    # Edge 3, replaces: FastXML → PD-Sparse / DiSMEC (tree ensemble → sparse
    # one-vs-all).
    draw_edge(
        ax,
        [
            fastxml.top(2013.35),
            (year_x(2013.35), row_middle(1, 1)),
            nodes["pdsparse"].left(),
        ],
        "thick",
    )
    start = fastxml.right(0.09)
    end = nodes["dismec"].bottom(2016.55)
    draw_edge(ax, bezier(start, (end[0], start[1]), end), "thick")
    # Edge 4, extends: Parabel → Bonsai.
    draw_edge(
        ax,
        [
            parabel.bottom(2017.25),
            (year_x(2017.25), row_middle(0, 0)),
            nodes["bonsai"].left(),
        ],
        "thin",
    )


def draw_transformer_edges(ax: Axes, nodes: Mapping[str, Node]) -> None:
    """Draws edges 5-7 and 9: X-Transformer, PECOS and LightXML.

    Args:
        ax: Axes to draw in.
        nodes: Nodes by identifier.
    """
    parabel = nodes["parabel"]
    xtrans = nodes["xtrans"]
    lightxml = nodes["lightxml"]
    # Edge 5, hybridises: the Parabel/Bonsai indexer (plus a Transformer
    # encoder, drawn as a stub) → X-Transformer.
    draw_edge(ax, [parabel.right(-0.12), xtrans.top(2019.62)], "double")
    stub_y = row_middle(0, 1) + 0.02
    stub_x = year_x(2018.75)
    draw_stub_source(ax, (stub_x, stub_y))
    draw_edge(
        ax,
        [(stub_x + 0.03, stub_y), xtrans.left(stub_y - xtrans.yc)],
        "double",
    )
    draw_edge_note(
        ax, (xtrans.x0 - 0.03, stub_y - 0.115), "Transformer", ha="right"
    )
    # Edge 6, extends: X-Transformer → PECOS / XR-Transformer.
    pecos = nodes["pecos"]
    draw_edge(ax, [xtrans.right(), pecos.left(xtrans.yc - pecos.yc)], "thin")
    # Edge 7, hybridises: Parabel-like clustering + a Transformer encoder →
    # LightXML.
    draw_edge(ax, [parabel.right(0.08), lightxml.left(0.08)], "double")
    # Edge 9, extends: XML-CNN → LightXML ("hidden bottleneck inherited from
    # XML-CNN").
    draw_edge(ax, [nodes["xmlcnn"].right(), lightxml.top(2020.55)], "thin")


def draw_label_feature_edges(ax: Axes, nodes: Mapping[str, Node]) -> None:
    """Draws edges 8, 10-12 and 15: DECAF, XLGen, NGAME and Gandalf.

    Args:
        ax: Axes to draw in.
        nodes: Nodes by identifier.
    """
    # Edges 10 and 12: the Parabel tree → DECAF (hybridises, with a break)
    # and Parabel-like conditioning → XLGen share a vertical trunk.
    trunk_x = year_x(2018.4)
    fork = (trunk_x, row_middle(2, 0))
    draw_edge(
        ax,
        [
            nodes["parabel"].top(2018.4),
            (trunk_x, row_middle(3, 0)),
            nodes["xlgen"].left(),
        ],
        "double",
    )
    draw_edge(ax, [fork, nodes["decaf"].left()], "double")
    draw_junction(ax, fork, BLUE)
    draw_break_glyph(ax, (year_x(2019.25), fork[1]), BLUE)
    draw_edge_note(
        ax,
        (year_x(2019.15), fork[1] + 0.07),
        "структуру\nвідкинуто",
        ha="center",
        va="bottom",
        linespacing=0.95,
    )
    # Edge 8, extends: AnnexML → SiameseXML (the lane of the ANN index; NGAME
    # is reached through SiameseXML → NGAME).
    draw_edge(ax, [nodes["annexml"].right(), nodes["siamese"].left()], "thin")
    # Edge 11, extends: DECAF / SiameseXML / ECLARE → NGAME.
    ngame = nodes["ngame"]
    middle = row_middle(2, 1)
    draw_edge(
        ax,
        [nodes["decaf"].right(), ngame.left(middle - 0.09 - ngame.yc)],
        "thin",
    )
    draw_edge(
        ax, [nodes["eclare"].right(), ngame.left(middle - ngame.yc)], "thin"
    )
    draw_edge(
        ax,
        [nodes["siamese"].right(), ngame.left(middle + 0.09 - ngame.yc)],
        "thin",
    )
    # Edge 15, hybridises: graph soft targets + the hosts of generation 5
    # (NGAME+Renée) → Gandalf.
    draw_edge(
        ax, [ngame.top(2024.0), nodes["gandalf"].bottom(2024.0)], "double"
    )


def draw_llm_and_benchmark_edges(ax: Axes, nodes: Mapping[str, Node]) -> None:
    """Draws edges 13, 14 and 16: ICXML, LMTX and the 2026 benchmark.

    Args:
        ax: Axes to draw in.
        nodes: Nodes by identifier.
    """
    # Edge 13, hybridises: a dual encoder (TAS-B, drawn as a stub) + LLM
    # generation → ICXML.
    icxml = nodes["icxml"]
    stub_x = year_x(2022.2)
    stub_y = icxml.yc
    draw_stub_source(ax, (stub_x, stub_y))
    draw_edge(ax, [(stub_x + 0.03, stub_y), icxml.left()], "double")
    draw_edge_note(
        ax, (stub_x - 0.06, stub_y), "два кодувальники (TAS-B)", ha="right"
    )
    # Edge 14, hybridises: an LLM judge + a dual encoder (drawn as a stub) →
    # LMTX.
    stub_x = year_x(2025.15)
    stub_y = row_middle(2, 2)
    draw_stub_source(ax, (stub_x, stub_y))
    draw_edge(
        ax, [(stub_x, stub_y + 0.03), nodes["lmtx"].bottom(2025.15)], "double"
    )
    draw_edge_note(
        ax,
        (stub_x + 0.06, stub_y),
        "два\nкодувальники",
        ha="left",
        linespacing=0.95,
    )
    # Edge 16, extends (a live line): DiSMEC / PD-Sparse → DiSMEC++ (the 2026
    # benchmark).
    bench = nodes["bench"]
    middle = row_middle(1, 0)
    join_x = year_x(2018.9)
    draw_edge(
        ax, [nodes["dismec"].right(), bench.left(middle - bench.yc)], "thin"
    )
    draw_edge(
        ax,
        [
            nodes["pdsparse"].right(),
            (join_x, row_middle(1, 1)),
            (join_x, middle),
        ],
        "thin",
        head=False,
    )
    draw_junction(ax, (join_x, middle), "black")


def draw_edges(ax: Axes, nodes: Mapping[str, Node]) -> None:
    """Draws all the edges of the genealogy.

    The edges are drawn before the boxes, which have a white fill and a
    higher z-order.

    Args:
        ax: Axes to draw in.
        nodes: Nodes by identifier.
    """
    draw_classic_edges(ax, nodes)
    draw_transformer_edges(ax, nodes)
    draw_label_feature_edges(ax, nodes)
    draw_llm_and_benchmark_edges(ax, nodes)


def draw_node(ax: Axes, node: Node) -> None:
    """Draws the box of a node with its text lines.

    Args:
        ax: Axes to draw in.
        node: Node to draw.
    """
    frame = FRAME_STYLES[node.spec.style]
    ax.add_patch(
        FancyBboxPatch(
            (node.x0, node.y0),
            node.spec.width,
            node.y1 - node.y0,
            boxstyle="round,pad=0,rounding_size=0.025",
            fc=frame.facecolor,
            ec=frame.edgecolor,
            lw=frame.linewidth,
            ls=frame.linestyle,
            zorder=8,
        )
    )
    pad_top = (BOX_HEIGHT - 3 * LINE_PITCH) / 2
    for i, line in enumerate(node.lines):
        ax.text(
            node.xc,
            node.y1 - pad_top - LINE_PITCH / 2 - i * LINE_PITCH,
            line,
            ha="center",
            va="center",
            fontsize=FONT_SIZE,
            fontweight="bold" if i == 0 else "normal",
            color=frame.edgecolor,
            zorder=9,
        )


def draw_legend(ax: Axes) -> None:
    """Draws the legend: three rows by two columns.

    The legend occupies the empty 2013-2018 region of lane 4.

    Args:
        ax: Axes to draw in.
    """
    left = LEFT_MARGIN + 0.10
    rows = [row_middle(3, 2), row_middle(3, 1), row_middle(3, 0)]
    ax.add_patch(
        FancyBboxPatch(
            (left - 0.07, rows[2] - 0.15),
            2.62,
            (rows[0] - rows[2]) + 0.30,
            boxstyle="round,pad=0,rounding_size=0.03",
            fc="white",
            ec="#B0B0B0",
            lw=0.5,
            zorder=2,
        )
    )
    for y, kind, label in zip(
        rows,
        ("thin", "thick", "double"),
        ("розширює", "замінює", "гібридизує"),
        strict=True,
    ):
        draw_edge(ax, [(left, y), (left + 0.34, y)], kind)
        ax.text(
            left + 0.42, y, label, ha="left", va="center", fontsize=FONT_SIZE
        )
    column = left + 1.15
    for y, style, label in (
        (rows[0], "live", "жива базова лінія"),
        (rows[1], "hist", "історичний"),
    ):
        frame = FRAME_STYLES[style]
        ax.add_patch(
            FancyBboxPatch(
                (column, y - 0.07),
                0.3,
                0.14,
                boxstyle="round,pad=0,rounding_size=0.02",
                fc="white",
                ec=frame.edgecolor,
                lw=frame.linewidth,
                ls=frame.linestyle,
                zorder=3,
            )
        )
        ax.text(
            column + 0.38, y, label, ha="left", va="center", fontsize=FONT_SIZE
        )
    draw_stub_source(ax, (column + 0.03, rows[2]))
    draw_edge(
        ax, [(column + 0.06, rows[2]), (column + 0.34, rows[2])], "double"
    )
    ax.text(
        column + 0.38,
        rows[2],
        "компонент\nбез вузла",
        ha="left",
        va="center",
        fontsize=FONT_SIZE,
        linespacing=0.95,
    )


def draw_sleec_footnote(ax: Axes) -> None:
    """Draws the footnote on SLEEC in the empty 2023-2026 region of lane 1.

    Args:
        ax: Axes to draw in.
    """
    ax.text(
        year_x(2024.05),
        (row_bottom(0, 0) + row_bottom(0, 1) + BOX_HEIGHT) / 2,
        "* SLEEC: повний текст\nне цитується; дані —\nлише за вторинними\n"
        "джерелами: Dasgupta\net al. (2023), Babbar &\nSchölkopf (2019); §5.1.",
        ha="left",
        va="center",
        fontsize=FONT_SIZE,
        linespacing=1.02,
        color="#333333",
    )


def warn_overflowing_text(
    fig: Figure, ax: Axes, nodes: Mapping[str, Node]
) -> None:
    """Warns about every text line of a node that is wider than its box.

    Args:
        fig: Figure, which is rendered to measure the text.
        ax: Axes that holds the text.
        nodes: Nodes by identifier.
    """
    fig.canvas.draw()
    for text in ax.texts:
        width = text.get_window_extent().width / fig.dpi
        for node in nodes.values():
            if (
                text.get_text() in node.lines
                and abs(text.get_position()[0] - node.xc) < 1e-6
            ):
                inner = node.spec.width - 0.06
                if width > inner:
                    print(
                        f"WARN text too wide for box {node.spec.node_id}: "
                        f"'{text.get_text()}' {width:.2f} in > "
                        f"{inner:.2f} in",
                        file=sys.stderr,
                    )


def save_outputs(fig: Figure) -> None:
    """Writes the figure, its width class and its caption.

    Args:
        fig: Finished figure.
    """
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(
        os.path.join(OUT_DIR, "fig05.pdf"),
        bbox_inches="tight",
        pad_inches=0.02,
    )
    fig.savefig(
        os.path.join(OUT_DIR, "fig05.png"),
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.02,
    )
    width_path = os.path.join(OUT_DIR, "fig05.width.txt")
    with open(width_path, "w", encoding="utf-8") as fh:
        fh.write("double\n")
    caption_path = os.path.join(OUT_DIR, "fig05.caption.txt")
    with open(caption_path, "w", encoding="utf-8") as fh:
        fh.write(CAPTION + "\n")


def print_report(nodes: Mapping[str, Node]) -> None:
    """Prints the geometry of the figure and the label counts of the cards.

    Args:
        nodes: Nodes by identifier.
    """
    label_counts = ", ".join(
        f"{node.spec.name}={node.max_labels}"
        for node in nodes.values()
        if node.spec.key
    )
    print(
        f"fig05: {FIG_WIDTH:.2f} x {FIG_HEIGHT:.2f} in, "
        f"pitch {INCHES_PER_YEAR:.3f} in/yr, "
        f"box {BOX_WIDTH}x{BOX_HEIGHT} in; "
        f"nodes={len(nodes)}; L_max from cards: " + label_counts
    )


def main() -> None:
    """Draws figure 5 and writes its files."""
    configure_matplotlib()
    nodes = build_nodes()
    warn_missing_edge_evidence()
    check_ngame_baselines()
    check_baseline_claims()

    fig, ax = create_figure()
    draw_lanes(ax)
    draw_year_grid(ax)
    draw_edges(ax, nodes)
    for node in nodes.values():
        draw_node(ax, node)
    draw_legend(ax)
    draw_sleec_footnote(ax)
    warn_overflowing_text(fig, ax, nodes)
    save_outputs(fig)
    print_report(nodes)


if __name__ == "__main__":
    main()
