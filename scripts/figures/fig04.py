"""Draws figure 4: label-frequency tails and the ladder of scale regimes.

Left panel. The project holds no raw label frequencies n_l, only published
points, so the panel is a bar chart of the share of labels with n_l below a
threshold tau, per dataset, grouped by the threshold of the source
(5 / 10 / 100). Colour and hatching encode the scale regime; within a group
the bars are ordered by increasing number of labels L.

Right panel. A horizontal logarithmic axis of L (10^2 to 10^9) with the four
scale regimes drawn as a staircase of bands at the bottom. Datasets are
markers on the axis: the shape encodes the regime, the fill encodes the given
taxonomy (filled, hollow or half-filled). CPV / DK 021:2015 is a star. The
arrow at the top marks the largest L for which a given taxonomy serves as the
tail mechanism (15 761).

Every number is read at run time from lit/facts/r2-longtail-hierarchy.json,
lit/facts/r2-applied-cpv.json and the source cards lit/cards/<key>.json and
lit/cards/<key>.md. The figure follows the figure specification of the
unpublished full article, which is not part of this repository.

The script writes article/figures/out/fig04.pdf, fig04.png, fig04.caption.txt
and fig04.width.txt. It can be run from any working directory:

    uv run python scripts/figures/fig04.py
"""

from collections.abc import Mapping, Sequence
import dataclasses
import json
import math
import os
import re
from typing import Any, NamedTuple

import matplotlib
from matplotlib import patheffects
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt

# Paths are resolved from the project root, so the working directory does not
# matter.
ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)
FACTS_DIR = os.path.join(ROOT, "lit", "facts")
CARDS_DIR = os.path.join(ROOT, "lit", "cards")
OUT_DIR = os.path.join(ROOT, "article", "figures", "out")
FIGURE_NAME = "fig04"

# Base font size of the labels inside the panels, in points.
FONT_SIZE = 7

# Scale regimes in the order of increasing L. The colours are the Okabe-Ito
# palette (safe for colour-blind readers); in greyscale the regime is carried
# by the marker shape and the hatching.
STEPS = ("HTC", "великий", "екстремальний", "промисловий")
STEP_COLOR = {
    "HTC": "#0072B2",
    "великий": "#E69F00",
    "екстремальний": "#009E73",
    "промисловий": "#D55E00",
}
STEP_HATCH = {
    "HTC": "////",
    "великий": "....",
    "екстремальний": "xxxx",
    "промисловий": "\\\\\\\\",
}
STEP_MARKER = {
    "HTC": "s",
    "великий": "o",
    "екстремальний": "^",
    "промисловий": "D",
}
STEP_LEGEND_LABEL = {
    "HTC": "HTC",
    "великий": "великий",
    "екстремальний": "екстремальний",
    "промисловий": "промисловий / пропрієтарний",
}
# Narrow no-break space, the thousands separator.
THOUSANDS_SEPARATOR = "\u202f"

# The geometry of the figure is explicit, in inches.
FIG_WIDTH = 7.0
FIG_HEIGHT = 3.6
# Slant of the dataset labels, in degrees.
LABEL_ROTATION = 55
ROTATION_SIN = math.sin(math.radians(LABEL_ROTATION))
ROTATION_TAN = math.tan(math.radians(LABEL_ROTATION))
# Length of the leader lines between a marker and its label, in inches.
LEADER_LENGTH = 0.12
# Height reserved at the bottom for the shared legend, in inches.
LEGEND_HEIGHT = 0.32
# Height reserved for the tick labels and the axis title, in inches.
X_LABEL_HEIGHT = 0.30
AXES_BOTTOM = (LEGEND_HEIGHT + X_LABEL_HEIGHT) / FIG_HEIGHT
# Horizontal extents of the two panels, in figure fractions.
LEFT_PANEL_LEFT = 0.13
LEFT_PANEL_RIGHT = 0.345
RIGHT_PANEL_LEFT = 0.415
RIGHT_PANEL_RIGHT = 0.995
# Limits of the L axis of the right panel.
X_MIN = 10**1.88
X_MAX = 10**9.12
RIGHT_PANEL_WIDTH_IN = (RIGHT_PANEL_RIGHT - RIGHT_PANEL_LEFT) * FIG_WIDTH
DECADES_PER_INCH = (
    math.log10(X_MAX) - math.log10(X_MIN)
) / RIGHT_PANEL_WIDTH_IN
# Minimal gap between neighbouring dataset labels: 2 pt, in decades.
LABEL_GAP = 2.0 / 72.0 * DECADES_PER_INCH

CAPTION = (
    "Ліворуч: частка міток із менш ніж $\\tau$ навчальними прикладами за "
    "опублікованими оцінками "
    "($\\tau = 5, 10, 100$); форма хвоста не є функцією $L$. "
    "Праворуч: шкала режимів на логарифмічній осі $L$; заповнений маркер — "
    "задана таксономія є, "
    "порожній — немає, напівзаповнений — є, але не задіяна; "
    "стрілка — найбільший $L$ із таксономією як механізмом хвоста."
)


class RegimeBand(NamedTuple):
    """A scale regime drawn as one step of the staircase in the right panel.

    Attributes:
        step: Name of the regime, a key of STEP_COLOR.
        low: Lower bound of the band on the L axis.
        high: Upper bound of the band on the L axis.
        label: Text printed inside the band.
        height: Height of the step, in inches.
    """

    step: str
    low: float
    high: float
    label: str
    height: float


@dataclasses.dataclass(frozen=True)
class CpvFacts:
    """Facts about the CPV and DK 021:2015 nomenclatures.

    Attributes:
        codes: Number of CPV codes.
        leaves: Number of leaf codes of the CPV tree.
        max_depth: Depth of the CPV tree.
        dk_codes: Number of codes of DK 021:2015.
        never_observed: Number of CPV codes without a single record in the
            contrattipubblici.org database.
        under_100_records: Number of CPV codes with fewer than 100 records
            in the same database.
    """

    codes: int
    leaves: int
    max_depth: int
    dk_codes: int
    never_observed: int
    under_100_records: int


class SharedLabelCounts(NamedTuple):
    """Label counts of the datasets that appear in both panels.

    Attributes:
        wikilshtc_325k: Number of labels of WikiLSHTC-325K.
        wiki_500k: Number of labels of Wiki-500K.
        amazon_670k: Number of labels of Amazon-670K.
    """

    wikilshtc_325k: int
    wiki_500k: int
    amazon_670k: int


@dataclasses.dataclass(frozen=True)
class TailShare:
    """A published share of rare labels, one bar of the left panel.

    Attributes:
        name: Name of the dataset.
        label_count: Number of labels L of the dataset.
        share_pct: Share of the labels below the threshold, in percent.
        step: Scale regime of the dataset, a key of STEP_COLOR.
        approximate: Whether the source gives only a rounded estimate.
        zero_record_pct: Share of the labels without a single record, in
            percent, drawn as a sub-segment of the bar; None if unknown.
    """

    name: str
    label_count: int
    share_pct: float
    step: str
    approximate: bool = False
    zero_record_pct: float | None = None


@dataclasses.dataclass(frozen=True)
class ThresholdGroup:
    """Bars of the left panel that share the threshold of their sources.

    Attributes:
        header: Heading of the group.
        bars: Bars of the group, by increasing number of labels.
    """

    header: str
    bars: tuple[TailShare, ...]


@dataclasses.dataclass(frozen=True)
class DatasetSpec:
    """A row of the "Right panel" table of the figure specification.

    Attributes:
        name: Label of the marker.
        step: Scale regime, a key of STEP_COLOR.
        taxonomy: "given" if the dataset has a given taxonomy, "none" if it
            has none, "unused" if a given taxonomy exists but the methods do
            not use it.
        key: Citation key of the card that lists the dataset, or None for
            the applied case, whose number of labels is the number of CPV
            codes.
        index: Index of the dataset in the "datasets" list of the card.
        expected_name: Substring that the name of the dataset in the card
            must contain.
    """

    name: str
    step: str
    taxonomy: str
    key: str | None = None
    index: int = 0
    expected_name: str = ""


@dataclasses.dataclass(frozen=True)
class Dataset:
    """A dataset drawn as a marker on the L axis of the right panel.

    Attributes:
        name: Label of the marker.
        label_count: Number of labels L.
        step: Scale regime, a key of STEP_COLOR.
        taxonomy: "given" if the dataset has a given taxonomy, "none" if
            it has none, "unused" if a given taxonomy exists but the methods
            do not use it.
        is_cpv: Whether the marker is the applied case (CPV / DK 021:2015).
    """

    name: str
    label_count: int
    step: str
    taxonomy: str
    is_cpv: bool = False


@dataclasses.dataclass(frozen=True)
class FigureData:
    """Everything the figure reads from the facts and the source cards.

    Attributes:
        tail_groups: Groups of bars of the left panel.
        datasets: Datasets of the right panel, by increasing L.
        largest_given_taxonomy: Largest L for which a given taxonomy is the
            tail mechanism.
        cpv: Facts about the CPV and DK 021:2015 nomenclatures.
    """

    tail_groups: tuple[ThresholdGroup, ...]
    datasets: tuple[Dataset, ...]
    largest_given_taxonomy: int
    cpv: CpvFacts


@dataclasses.dataclass(frozen=True)
class RightPanelLayout:
    """Vertical layout of the right panel, measured from the rendered text.

    The y coordinate of the right panel is in inches and y = 0 is the L axis,
    on which the markers of the datasets sit.

    Attributes:
        annotation: Text of the annotation at the end of the arrow.
        annotation_width: Width of the annotation, in inches.
        annotation_height: Height of the annotation, in inches.
        top_tier: Datasets labelled above the axis, by increasing L.
        bottom_tier: Datasets labelled below the axis, by increasing L.
        label_thickness: Thickness of each dataset label, measured across
            its text lines, in inches, by dataset name.
        line_thickness: Thickness of a one-line label, in inches.
        top_label_height: Largest vertical extent of a slanted label of the
            top tier, in inches.
        bottom_label_height: Largest vertical extent of a slanted label of
            the bottom tier, in inches.
        y_top: Upper limit of the y axis.
        y_bottom: Lower limit of the y axis.
    """

    annotation: str
    annotation_width: float
    annotation_height: float
    top_tier: tuple[Dataset, ...]
    bottom_tier: tuple[Dataset, ...]
    label_thickness: Mapping[str, float]
    line_thickness: float
    top_label_height: float
    bottom_label_height: float
    y_top: float
    y_bottom: float

    @property
    def panel_height(self) -> float:
        """The height of the panel, in inches."""
        return self.y_top - self.y_bottom


class LabelSlot(NamedTuple):
    """A slot for a slanted label above or below the L axis.

    Attributes:
        target: Position the slot should stay close to, as log10 of L.
        half_width: Horizontal half-width of the slot, in decades.
    """

    target: float
    half_width: float


# The regime bands come from docs/spec-oglyad-article.md, section 2, the row
# of section 3 (through the specification of figure 4).
REGIME_BANDS = (
    RegimeBand("HTC", 1e2, 1e3, "HTC $10^2$–$10^3$", 0.16),
    RegimeBand("великий", 1e3, 1e4, "великий\n$10^3$–$10^4$", 0.22),
    RegimeBand("екстремальний", 1e5, 1e6, "екстремальний\n$10^5$–$10^6$", 0.28),
    RegimeBand(
        "промисловий",
        1e6,
        1e9,
        "промисловий / пропрієтарний\n$>10^6$",
        0.34,
    ),
)


# The locations of the numbers in the cards are listed in the "Right panel"
# table of the figure specification.
DATASET_SPECS = (
    DatasetSpec("RCV1-v2", "HTC", "given", "bertalis2024xmc", 2, "RCV1-v2"),
    DatasetSpec("WoS", "HTC", "given", "bertalis2024xmc", 0, "WoS"),
    DatasetSpec("NYT", "HTC", "given", "bertalis2024xmc", 1, "NYT"),
    DatasetSpec(
        "FunCat Cellcycle\n(вузли)",
        "HTC",
        "given",
        "giunchiglia2020coherent",
        0,
        "FunCat Cellcycle",
    ),
    DatasetSpec(
        "GO Seq (вузли)", "HTC", "given", "giunchiglia2020coherent", 9, "GO Seq"
    ),
    DatasetSpec(
        "EURLex-4K", "великий", "unused", "prabhu2018parabel", 0, "EURLex-4K"
    ),
    # L counts the 9 454 codes; the 6 531 leaves are discussed in section 3
    # of the article.
    DatasetSpec("CPV / ДК 021:2015", "великий", "given"),
    DatasetSpec(
        "AmazonCat-13K",
        "великий",
        "none",
        "jain2016extreme",
        1,
        "AmazonCat-13K",
    ),
    DatasetSpec(
        "MIMIC-IV ICD-10-CM",
        "великий",
        "given",
        "singh2026graphconstrained",
        0,
        "MIMIC-IV ICD-10-CM (All)",
    ),
    DatasetSpec(
        "Wiki10-31K", "великий", "none", "yu2022pecos", 1, "Wiki10-31K"
    ),
    DatasetSpec(
        "LF-AmazonTitles-131K",
        "екстремальний",
        "none",
        "dahiya2023ngame",
        0,
        "LF-AmazonTitles-131K",
    ),
    DatasetSpec(
        "GND-204K",
        "екстремальний",
        "unused",
        "kahler2026generative",
        0,
        "GND-204K",
    ),
    DatasetSpec(
        "WikiLSHTC-325K /\nDBpedia Large",
        "екстремальний",
        "unused",
        "partalas2015lshtc",
        4,
        "Large DBpedia",
    ),
    DatasetSpec(
        "Wiki-500K",
        "екстремальний",
        "none",
        "prabhu2018parabel",
        2,
        "Wiki-500K",
    ),
    DatasetSpec(
        "Amazon-670K",
        "екстремальний",
        "none",
        "prabhu2018parabel",
        3,
        "Amazon-670K",
    ),
    DatasetSpec(
        "LF-AmazonTitles-1.3M",
        "екстремальний",
        "none",
        "dahiya2023ngame",
        1,
        "LF-AmazonTitles-1.3M",
    ),
    DatasetSpec(
        "Amazon-3M",
        "екстремальний",
        "none",
        "prabhu2018parabel",
        4,
        "Amazon-3M",
    ),
    DatasetSpec(
        "A2Q-4M", "екстремальний", "none", "mittal2022mufin", 1, "A2Q-4M"
    ),
    DatasetSpec(
        "Ads-9M", "промисловий", "none", "jain2016extreme", 5, "Ads-9M"
    ),
    DatasetSpec(
        "RS-101M", "промисловий", "none", "jain2019slice", 6, "RS-101M"
    ),
    DatasetSpec(
        "Query2Bid-450M",
        "промисловий",
        "none",
        "kharbanda2025unidec",
        6,
        "Query2Bid-450M",
    ),
)


def format_int(value: int) -> str:
    """Formats an integer with narrow no-break spaces between thousands.

    Args:
        value: Number to format.

    Returns:
        The formatted number.
    """
    return f"{value:,}".replace(",", THOUSANDS_SEPARATOR)


def load_json(path: str) -> Any:
    """Loads a JSON file.

    Args:
        path: Path of the file.

    Returns:
        The parsed content of the file.
    """
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_card(key: str) -> Any:
    """Loads the JSON card of a source.

    Args:
        key: Citation key of the source.

    Returns:
        The parsed card.
    """
    return load_json(os.path.join(CARDS_DIR, key + ".json"))


def read_card_text(key: str) -> str:
    """Reads the Markdown card of a source.

    Args:
        key: Citation key of the source.

    Returns:
        The text of the card.
    """
    with open(os.path.join(CARDS_DIR, key + ".md"), encoding="utf-8") as fh:
        return fh.read()


def dataset_label_count(key: str, index: int, expected_name: str) -> int:
    """Returns the number of labels of a dataset listed in a JSON card.

    The name of the dataset is checked so that a reordering of the datasets
    in the card cannot silently shift the index.

    Args:
        key: Citation key of the source.
        index: Index of the dataset in the "datasets" list of the card.
        expected_name: Substring that the name of the dataset must contain.

    Returns:
        The value of the field L of the dataset.

    Raises:
        ValueError: If the dataset at the index has a different name.
    """
    dataset = load_card(key)["datasets"][index]
    if expected_name not in dataset["name"]:
        raise ValueError(
            f"{key}:datasets[{index}] = {dataset['name']!r}, "
            f"очікували {expected_name!r}"
        )
    return int(dataset["L"])


def card_text_number(key: str, pattern: str, group: int = 1) -> float:
    """Returns a number found in a Markdown card by a regular expression.

    The location of the quotation in the card is cited at the call site.

    Args:
        key: Citation key of the source.
        pattern: Regular expression with a group that captures the number.
        group: Index of the capturing group.

    Returns:
        The captured number.

    Raises:
        ValueError: If the pattern is not found in the card.
    """
    match = re.search(pattern, read_card_text(key))
    if not match:
        raise ValueError(f"У cards/{key}.md не знайдено {pattern!r}")
    return float(match.group(group).replace(",", "").replace(" ", ""))


def parse_share(text: str) -> tuple[float, int]:
    """Parses a share such as "88.6% of 30,938 labels" into (88.6, 30938).

    Args:
        text: Share of rare labels as written in the facts file.

    Returns:
        The share in percent and the number of labels.

    Raises:
        ValueError: If the text does not have the expected form.
    """
    match = re.match(r"\s*([\d.]+)\s*%\s*of\s*([\d,]+)", text)
    if not match:
        raise ValueError(text)
    return float(match.group(1)), int(match.group(2).replace(",", ""))


def load_cpv_facts() -> CpvFacts:
    """Loads the facts about CPV from lit/facts/r2-applied-cpv.json.

    Returns:
        The numbers of codes and leaves, the depth of the tree and the
        record counts of the contrattipubblici.org database.
    """
    records = load_json(os.path.join(FACTS_DIR, "r2-applied-cpv.json"))
    # Record 17, value.database, describes contrattipubblici.org (6.7e7
    # contracts): 492 codes were never observed and 5366 codes have fewer
    # than 100 records.
    database = records[17]["value"]["database"]
    # Record 0, value.codes: 9454. Record 1, value.leaves: 6531, and
    # value.max_depth: 7. Record 2, value.codes: 9458 (DK 021:2015).
    return CpvFacts(
        codes=int(records[0]["value"]["codes"]),
        leaves=int(records[1]["value"]["leaves"]),
        max_depth=int(records[1]["value"]["max_depth"]),
        dk_codes=int(records[2]["value"]["codes"]),
        never_observed=int(database["never_observed_labels"]),
        under_100_records=int(database["labels_under_100_records"]),
    )


def load_shared_label_counts() -> SharedLabelCounts:
    """Loads the label counts of the datasets used in both panels.

    Returns:
        The label counts read from lit/cards/prabhu2018parabel.json.
    """
    # The card gives 325 056, 501 070 and 670 091 labels.
    return SharedLabelCounts(
        wikilshtc_325k=dataset_label_count(
            "prabhu2018parabel", 1, "WikiLSHTC-325K"
        ),
        wiki_500k=dataset_label_count("prabhu2018parabel", 2, "Wiki-500K"),
        amazon_670k=dataset_label_count("prabhu2018parabel", 3, "Amazon-670K"),
    )


def sorted_group(header: str, bars: Sequence[TailShare]) -> ThresholdGroup:
    """Builds a group of bars ordered by increasing number of labels.

    Args:
        header: Heading of the group.
        bars: Bars of the group, in any order.

    Returns:
        The group with its bars sorted.
    """
    return ThresholdGroup(
        header, tuple(sorted(bars, key=lambda bar: bar.label_count))
    )


def load_tail_groups(
    rare_share: Mapping[str, str],
    cpv: CpvFacts,
    label_counts: SharedLabelCounts,
) -> tuple[ThresholdGroup, ...]:
    """Loads the published shares of rare labels shown in the left panel.

    Args:
        rare_share: Shares of the labels with fewer than 10 positives, by
            dataset name, as written in the facts file.
        cpv: Facts about the CPV nomenclature.
        label_counts: Label counts of the datasets used in both panels.

    Returns:
        The groups of bars, one per threshold, top to bottom.
    """
    # Amazon-670K: "Out of 670,000 labels in the Amazon-670K, only 100,000
    # have more than 5 training instances", lit/cards/babbar2017dismec.md,
    # section 7 (Fig. 1 caption); the same statement is in
    # lit/cards/babbar2019data.md, section 4 (section 1.1, p. 1330).
    amazon_above_5 = card_text_number(
        "babbar2017dismec",
        r"only ([\d,]+) have more than 5 training instances",
    )
    amazon_total = card_text_number(
        "babbar2017dismec", r"Out of ([\d,]+) labels in the Amazon-670K"
    )
    # WikiLSHTC-325K: "only ∼150,000 out of 325,000 labels have more than 5
    # training instances", lit/cards/khandagale2020bonsai.md, section 6
    # (section 1, p. 1).
    pattern = r"only ∼([\d,]+) out of ([\d,]+) labels have more than 5"
    wikilshtc_above_5 = card_text_number("khandagale2020bonsai", pattern, 1)
    wikilshtc_total = card_text_number("khandagale2020bonsai", pattern, 2)
    # Wiki-500K: the card says, in Ukrainian, that only 2.1% of the labels
    # have more than 100 training examples, lit/cards/yu2022pecos.md,
    # section 1 (Fig. 1, p. 2).
    wiki_500k_above_100_pct = card_text_number(
        "yu2022pecos", r"лише ([\d.]+)% міток мають >100"
    )
    # Published values: 88.6 % of 30 938 labels, 63.5 % of 3 956 labels and
    # 4.95 % of 101 labels.
    wiki10_pct, wiki10_labels = parse_share(rare_share["Wiki10-31K"])
    eurlex_pct, eurlex_labels = parse_share(rare_share["EUR-Lex"])
    rcv1_pct, rcv1_labels = parse_share(rare_share["RCV1-topics"])

    return (
        sorted_group(
            "$\\tau$ = 5  ($n_l \\leq 5$)",
            (
                TailShare(
                    "WikiLSHTC-325K",
                    label_counts.wikilshtc_325k,
                    100.0 * (1 - wikilshtc_above_5 / wikilshtc_total),
                    "екстремальний",
                    approximate=True,
                ),
                TailShare(
                    "Amazon-670K",
                    label_counts.amazon_670k,
                    100.0 * (1 - amazon_above_5 / amazon_total),
                    "екстремальний",
                    approximate=True,
                ),
            ),
        ),
        sorted_group(
            "$\\tau$ = 10  ($n_l < 10$)",
            (
                TailShare("RCV1-topics", rcv1_labels, rcv1_pct, "HTC"),
                TailShare("EUR-Lex", eurlex_labels, eurlex_pct, "великий"),
                TailShare("Wiki10-31K", wiki10_labels, wiki10_pct, "великий"),
            ),
        ),
        sorted_group(
            "$\\tau$ = 100  ($n_l \\leq 100$; CPV: $< 100$)",
            (
                # The sub-segment shows the codes without a single record
                # (n_l = 0).
                TailShare(
                    "CPV (contratti-\npubblici.org)",
                    cpv.codes,
                    100.0 * cpv.under_100_records / cpv.codes,
                    "великий",
                    zero_record_pct=100.0 * cpv.never_observed / cpv.codes,
                ),
                TailShare(
                    "Wiki-500K",
                    label_counts.wiki_500k,
                    100.0 - wiki_500k_above_100_pct,
                    "екстремальний",
                ),
            ),
        ),
    )


def load_datasets(cpv_codes: int) -> tuple[Dataset, ...]:
    """Loads the datasets shown on the L axis of the right panel.

    Args:
        cpv_codes: Number of CPV codes.

    Returns:
        The datasets, by increasing number of labels.
    """
    datasets = []
    for spec in DATASET_SPECS:
        if spec.key is None:
            label_count = cpv_codes
        else:
            label_count = dataset_label_count(
                spec.key, spec.index, spec.expected_name
            )
        datasets.append(
            Dataset(
                spec.name,
                label_count,
                spec.step,
                spec.taxonomy,
                is_cpv=spec.key is None,
            )
        )
    return tuple(sorted(datasets, key=lambda dataset: dataset.label_count))


def check_cross_references(
    largest_given_taxonomy: int, label_counts: SharedLabelCounts
) -> None:
    """Checks that numbers taken from different sources agree.

    Args:
        largest_given_taxonomy: Largest L for which a given taxonomy is the
            tail mechanism, from the facts file.
        label_counts: Label counts of the datasets used in both panels.

    Raises:
        ValueError: If two sources disagree on a number that the figure
            shows only once.
    """
    # WikiLSHTC-325K and Large DBpedia share one marker in the right panel.
    dbpedia_labels = dataset_label_count(
        "partalas2015lshtc", 4, "Large DBpedia"
    )
    if label_counts.wikilshtc_325k != dbpedia_labels:
        raise ValueError(
            "WikiLSHTC-325K and Large DBpedia have different label counts: "
            f"{label_counts.wikilshtc_325k} and {dbpedia_labels}."
        )
    # The annotation arrow must point at the marker of MIMIC-IV.
    mimic_labels = dataset_label_count(
        "singh2026graphconstrained", 0, "MIMIC-IV"
    )
    if largest_given_taxonomy != mimic_labels:
        raise ValueError(
            "The largest L with a given taxonomy is "
            f"{largest_given_taxonomy}, but MIMIC-IV has {mimic_labels} "
            "labels."
        )


def load_data() -> FigureData:
    """Loads and cross-checks all the numbers shown in the figure.

    Returns:
        The data of both panels.

    Raises:
        ValueError: If the facts file defines rare labels differently from
            what the left panel states.
    """
    longtail = load_json(os.path.join(FACTS_DIR, "r2-longtail-hierarchy.json"))
    cpv = load_cpv_facts()
    # Record 2 of lit/facts/r2-longtail-hierarchy.json,
    # value.largest_L_with_given_taxonomy_and_tail_claim.
    largest_given_taxonomy = int(
        longtail[2]["value"]["largest_L_with_given_taxonomy_and_tail_claim"]
    )
    # Record 4 of the same file, value.rare_share; the group header of the
    # left panel relies on "rare" meaning fewer than 10 positives.
    if not longtail[4]["value"]["bands"].startswith("rare < 10"):
        raise ValueError(
            "The bands of r2-longtail-hierarchy.json record 4 do not define "
            'rare labels as "rare < 10".'
        )
    label_counts = load_shared_label_counts()
    tail_groups = load_tail_groups(
        longtail[4]["value"]["rare_share"], cpv, label_counts
    )
    datasets = load_datasets(cpv.codes)
    check_cross_references(largest_given_taxonomy, label_counts)
    return FigureData(
        tail_groups=tail_groups,
        datasets=datasets,
        largest_given_taxonomy=largest_given_taxonomy,
        cpv=cpv,
    )


def configure_matplotlib() -> None:
    """Selects the Agg backend and applies the typography of the article."""
    matplotlib.use("Agg")
    # The typography is a hard requirement of the article: font size 8, tick
    # labels 7, DejaVu Sans, Type 42 fonts.
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "dejavusans",
            "hatch.linewidth": 0.5,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
        }
    )


def measure_text(
    fig: Figure,
    text: str,
    *,
    rotation: float = 0,
    weight: str = "normal",
    linespacing: float = 0.95,
) -> tuple[float, float]:
    """Measures a text as it will be drawn in the figure.

    Args:
        fig: Figure that provides the renderer and the resolution.
        text: Text to measure.
        rotation: Rotation of the text, in degrees.
        weight: Font weight.
        linespacing: Line spacing, in multiples of the font size.

    Returns:
        The width and the height of the bounding box, in inches.
    """
    artist = fig.text(
        0,
        0,
        text,
        rotation=rotation,
        fontsize=FONT_SIZE,
        fontweight=weight,
        linespacing=linespacing,
    )
    bbox = artist.get_window_extent()
    artist.remove()
    return bbox.width / fig.dpi, bbox.height / fig.dpi


def compute_layout(fig: Figure, data: FigureData) -> RightPanelLayout:
    """Computes the vertical layout of the right panel from the text sizes.

    Args:
        fig: Figure used to measure the labels.
        data: Data of the figure.

    Returns:
        The layout of the right panel.

    Raises:
        ValueError: If the panel does not fit into the figure.
    """
    annotation = (
        "найбільший $L$ із заданою таксономією\nяк механізмом хвоста = "
        + format_int(data.largest_given_taxonomy)
    )
    annotation_width, annotation_height = measure_text(
        fig, annotation, linespacing=1.05
    )

    # The tiers alternate; RCV1-v2, the first from the left, goes up so that
    # no bottom label sticks out beyond the left end of the axis.
    top_tier = tuple(
        dataset
        for i, dataset in enumerate(data.datasets)
        if i % 2 == 1 or i == 0
    )
    bottom_tier = tuple(
        dataset
        for i, dataset in enumerate(data.datasets)
        if i % 2 == 0 and i != 0
    )
    label_height: dict[str, float] = {}
    label_thickness: dict[str, float] = {}
    for dataset in data.datasets:
        weight = "bold" if dataset.is_cpv else "normal"
        label_height[dataset.name] = measure_text(
            fig, dataset.name, rotation=LABEL_ROTATION, weight=weight
        )[1]
        label_thickness[dataset.name] = measure_text(
            fig, dataset.name, rotation=0, weight=weight
        )[1]
    line_thickness = measure_text(fig, "Ag", rotation=0)[1]
    top_label_height = max(label_height[dataset.name] for dataset in top_tier)
    bottom_label_height = max(
        label_height[dataset.name] for dataset in bottom_tier
    )

    layout = RightPanelLayout(
        annotation=annotation,
        annotation_width=annotation_width,
        annotation_height=annotation_height,
        top_tier=top_tier,
        bottom_tier=bottom_tier,
        label_thickness=label_thickness,
        line_thickness=line_thickness,
        top_label_height=top_label_height,
        bottom_label_height=bottom_label_height,
        y_top=(
            LEADER_LENGTH + top_label_height + 0.03 + annotation_height + 0.03
        ),
        y_bottom=-(
            LEADER_LENGTH
            + bottom_label_height
            + 0.05
            + REGIME_BANDS[-1].height
            + 0.02
        ),
    )
    if AXES_BOTTOM + layout.panel_height / FIG_HEIGHT > 0.995:
        raise ValueError(
            f"The panel is too tall: {layout.panel_height:.2f} in "
            f"(top labels {top_label_height:.2f}, "
            f"bottom labels {bottom_label_height:.2f}, "
            f"annotation {annotation_height:.2f})."
        )
    return layout


def add_panels(fig: Figure, layout: RightPanelLayout) -> tuple[Axes, Axes]:
    """Adds the axes of the two panels to the figure.

    Args:
        fig: Figure to add the axes to.
        layout: Layout of the right panel, which sets the height of both.

    Returns:
        The axes of the left and of the right panel.
    """
    axes_height = layout.panel_height / FIG_HEIGHT
    ax_left = fig.add_axes(
        (
            LEFT_PANEL_LEFT,
            AXES_BOTTOM,
            LEFT_PANEL_RIGHT - LEFT_PANEL_LEFT,
            axes_height,
        )
    )
    ax_right = fig.add_axes(
        (
            RIGHT_PANEL_LEFT,
            AXES_BOTTOM,
            RIGHT_PANEL_RIGHT - RIGHT_PANEL_LEFT,
            axes_height,
        )
    )
    return ax_left, ax_right


def draw_share_bar(ax: Axes, y: float, bar: TailShare) -> None:
    """Draws one bar of the left panel with its value label.

    Args:
        ax: Axes of the left panel.
        y: Vertical position of the centre of the bar.
        bar: Share of rare labels to draw.
    """
    share = bar.share_pct
    ax.barh(
        y,
        share,
        height=0.6,
        color=STEP_COLOR[bar.step],
        alpha=0.9,
        edgecolor="black",
        linewidth=0.5,
        hatch=STEP_HATCH[bar.step],
        zorder=3,
    )
    if bar.approximate:
        value_label = f"≈{share:.0f} %"
    elif share < 10:
        value_label = f"{share:.2f} %"
    else:
        value_label = f"{share:.1f} %"
    if bar.zero_record_pct is not None:
        ax.barh(
            y,
            bar.zero_record_pct,
            height=0.6,
            color="black",
            edgecolor="black",
            linewidth=0.5,
            zorder=4,
        )
        value_label += f"\n({bar.zero_record_pct:.1f} % — 0 записів)"
    ax.text(
        share + 1.5,
        y,
        value_label,
        ha="left",
        va="center",
        fontsize=FONT_SIZE,
        zorder=5,
        linespacing=1.0,
    )


def draw_left_panel(ax: Axes, groups: Sequence[ThresholdGroup]) -> None:
    """Draws the bar chart of the shares of rare labels.

    Args:
        ax: Axes of the left panel.
        groups: Groups of bars, top to bottom.
    """
    tick_positions: list[float] = []
    tick_labels: list[str] = []
    y = 0.0
    for group in groups:
        ax.text(
            0,
            y,
            group.header,
            ha="left",
            va="center",
            fontsize=FONT_SIZE,
            fontweight="bold",
            color="#222222",
        )
        y += 0.75
        for bar in group.bars:
            # A two-line dataset name needs a taller row.
            row_height = 1.0 + 0.3 * bar.name.count("\n")
            y_bar = y + (row_height - 1.0) / 2
            draw_share_bar(ax, y_bar, bar)
            tick_positions.append(y_bar)
            tick_labels.append(
                f"{bar.name}\n$L$ = {format_int(bar.label_count)}"
            )
            y += row_height
        y += 0.2
    total_height = y - 0.2

    ax.set_yticks(tick_positions)
    ax.set_yticklabels(tick_labels, fontsize=FONT_SIZE, linespacing=1.0)
    ax.set_ylim(total_height - 0.3, -0.45)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("частка міток з $n_l < \\tau$, %")
    ax.xaxis.set_label_coords(0.5, -0.07)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.tick_params(axis="x", length=2.5, pad=2)
    ax.grid(axis="x", color="#cccccc", linewidth=0.4, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def setup_right_axes(ax: Axes, layout: RightPanelLayout) -> None:
    """Configures the logarithmic L axis and draws its guide lines.

    Args:
        ax: Axes of the right panel.
        layout: Layout of the right panel.
    """
    ax.set_xscale("log")
    ax.set_xlim(X_MIN, X_MAX)
    ax.set_ylim(layout.y_bottom, layout.y_top)
    ax.yaxis.set_visible(False)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_xticks([10**k for k in range(2, 10)])
    ax.set_xticklabels([f"$10^{{{k}}}$" for k in range(2, 10)])
    ax.tick_params(axis="x", length=2.5, pad=2)
    ax.set_xlabel("$L$ (логарифмічна шкала)")
    ax.xaxis.set_label_coords(0.5, -0.07)

    ax.axhline(0, color="black", linewidth=0.8, zorder=2)
    for boundary in (1e3, 1e4, 1e5, 1e6):
        ax.axvline(
            boundary,
            color="#bbbbbb",
            linewidth=0.5,
            linestyle=(0, (1.5, 2.5)),
            zorder=1,
        )


def draw_regime_stairs(ax: Axes, y_bottom: float) -> None:
    """Draws the staircase of the scale regimes at the bottom of the panel.

    Args:
        ax: Axes of the right panel.
        y_bottom: Lower limit of the y axis.
    """
    stair_base = y_bottom + 0.02
    for band in REGIME_BANDS:
        color = STEP_COLOR[band.step]
        ax.add_patch(
            Rectangle(
                (band.low, stair_base),
                band.high - band.low,
                band.height,
                facecolor=color,
                alpha=0.25,
                edgecolor=color,
                linewidth=0.6,
                zorder=1,
            )
        )
        # The name of the extreme regime is wider than its decade, so its
        # label is shifted to the left.
        x_center = math.sqrt(band.low * band.high) * (
            10**-0.08 if band.step == "екстремальний" else 1
        )
        ax.text(
            x_center,
            stair_base + band.height / 2,
            band.label,
            ha="center",
            va="center",
            fontsize=FONT_SIZE,
            color="black",
            linespacing=1.0,
            zorder=5,
            bbox={
                "boxstyle": "round,pad=0.1",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.75,
            },
        )


def pav_layout(
    targets: Sequence[float], half_widths: Sequence[float], gap: float
) -> list[float]:
    """Places labels as close to their targets as their widths allow.

    Minimises the sum of (x_i - t_i)^2 subject to
    x_{i+1} - x_i >= half_width_i + half_width_{i+1} + gap by isotonic
    regression (the pool-adjacent-violators algorithm).

    Args:
        targets: Desired positions t_i, in increasing order.
        half_widths: Half-width of each label, in the units of the targets.
        gap: Additional space between neighbouring labels.

    Returns:
        The positions x_i, in the order of the targets.
    """
    offsets = [0.0] * len(targets)
    for i in range(1, len(targets)):
        offsets[i] = offsets[i - 1] + half_widths[i - 1] + half_widths[i] + gap
    # Subtracting the offsets turns the spacing constraints into a plain
    # monotonicity constraint.
    reduced = [
        target - offset for target, offset in zip(targets, offsets, strict=True)
    ]
    # Each block is the sum and the number of the values pooled into it.
    blocks: list[tuple[float, int]] = []
    for value in reduced:
        blocks.append((value, 1))
        while (
            len(blocks) > 1
            and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]
        ):
            last_sum, last_size = blocks.pop()
            previous_sum, previous_size = blocks.pop()
            blocks.append((previous_sum + last_sum, previous_size + last_size))
    fitted: list[float] = []
    for block_sum, block_size in blocks:
        fitted.extend([block_sum / block_size] * block_size)
    return [
        value + offset for value, offset in zip(fitted, offsets, strict=True)
    ]


def slot_half_width(thickness: float) -> float:
    """Returns the horizontal half-width of a slanted label, in decades.

    The text lines of the slanted labels are parallel, so a label of the
    given thickness occupies thickness / sin(rotation) along the axis.

    Args:
        thickness: Thickness of the label across its text lines, in inches.

    Returns:
        Half of the horizontal extent of the label.
    """
    return thickness / 2 / ROTATION_SIN * DECADES_PER_INCH


def label_slots(
    datasets: Sequence[Dataset], label_thickness: Mapping[str, float]
) -> list[LabelSlot]:
    """Builds the label slots of the datasets of one tier.

    Args:
        datasets: Datasets of the tier.
        label_thickness: Thickness of each label, in inches, by dataset name.

    Returns:
        One slot per dataset, in the order of the datasets.
    """
    return [
        LabelSlot(
            math.log10(dataset.label_count),
            slot_half_width(label_thickness[dataset.name]),
        )
        for dataset in datasets
    ]


def place_slots(slots: Sequence[LabelSlot]) -> list[float]:
    """Computes non-overlapping positions for the labels of one tier.

    Args:
        slots: Slots of the tier, in any order.

    Returns:
        The x position of each slot on the L axis, in the order of the slots.
    """
    order = sorted(range(len(slots)), key=lambda i: slots[i].target)
    ordered = [slots[i] for i in order]
    positions = pav_layout(
        [slot.target for slot in ordered],
        [slot.half_width for slot in ordered],
        LABEL_GAP,
    )
    # The whole tier is shifted if an outer label would leave the axis.
    low_limit = math.log10(X_MIN) + ordered[0].half_width + 0.02
    high_limit = math.log10(X_MAX) - ordered[-1].half_width - 0.02
    shift = max(0.0, low_limit - positions[0])
    if positions[-1] + shift > high_limit:
        shift = high_limit - positions[-1]
    placed = [0.0] * len(slots)
    for index, position in zip(order, positions, strict=True):
        placed[index] = 10 ** (position + shift)
    return placed


def draw_tier_labels(
    ax: Axes,
    datasets: Sequence[Dataset],
    positions: Sequence[float],
    tier: str,
) -> None:
    """Draws the leader lines and the slanted labels of one tier.

    Args:
        ax: Axes of the right panel.
        datasets: Datasets of the tier.
        positions: The x position of the label of each dataset.
        tier: "top" for the tier above the axis, "bottom" for the one below.
    """
    if tier == "top":
        leader_y = [0.045, LEADER_LENGTH - 0.015]
        label_y = LEADER_LENGTH
        alignment = "left"
    else:
        leader_y = [-0.045, -LEADER_LENGTH + 0.015]
        label_y = -LEADER_LENGTH
        alignment = "right"
    for dataset, x_label in zip(datasets, positions, strict=True):
        ax.plot(
            [dataset.label_count, x_label],
            leader_y,
            color="#777777",
            linewidth=0.45,
            zorder=2,
        )
        ax.text(
            x_label,
            label_y,
            dataset.name,
            rotation=LABEL_ROTATION,
            rotation_mode="anchor",
            ha=alignment,
            va="center",
            fontsize=FONT_SIZE,
            linespacing=0.95,
            zorder=5,
            fontweight="bold" if dataset.is_cpv else "normal",
        )


def draw_markers(ax: Axes, datasets: Sequence[Dataset]) -> None:
    """Draws the markers of the datasets on the L axis.

    Args:
        ax: Axes of the right panel.
        datasets: Datasets to draw.
    """
    # A white outline separates neighbouring markers that overlap.
    outline = [
        patheffects.Stroke(linewidth=2.2, foreground="white"),
        patheffects.Normal(),
    ]
    for dataset in datasets:
        color = STEP_COLOR[dataset.step]
        x = [dataset.label_count]
        if dataset.is_cpv:
            ax.plot(
                x,
                [0],
                marker="*",
                markersize=11,
                markerfacecolor=color,
                markeredgecolor="black",
                markeredgewidth=0.7,
                linestyle="none",
                zorder=7,
                path_effects=outline,
            )
            continue
        style: dict[str, Any] = {
            "marker": STEP_MARKER[dataset.step],
            "markersize": 5.0,
            "markeredgecolor": color,
            "markeredgewidth": 0.9,
            "linestyle": "none",
            "zorder": 6,
            "path_effects": outline,
        }
        if dataset.taxonomy == "given":
            ax.plot(x, [0], markerfacecolor=color, **style)
        elif dataset.taxonomy == "none":
            ax.plot(x, [0], markerfacecolor="white", **style)
        else:
            # A given but unused taxonomy is a half-filled marker.
            ax.plot(
                x,
                [0],
                fillstyle="left",
                markerfacecolor=color,
                markerfacecoloralt="white",
                **style,
            )


def draw_arrow_annotation(
    ax: Axes, arrow_x: float, target: float, layout: RightPanelLayout
) -> None:
    """Draws the annotation of the largest L with a given taxonomy.

    The annotation is a slanted segment parallel to the labels, which has
    its own slot in the top tier, a leader with an arrowhead that points at
    the marker, and the text at the upper end of the segment.

    Args:
        ax: Axes of the right panel.
        arrow_x: The x position of the slot of the arrow in the top tier.
        target: Value of L at which the arrow points.
        layout: Layout of the right panel.
    """
    arrow_height = layout.top_label_height + 0.03
    x_end = arrow_x * 10 ** (arrow_height / ROTATION_TAN * DECADES_PER_INCH)
    ax.plot(
        [arrow_x, x_end],
        [LEADER_LENGTH, LEADER_LENGTH + arrow_height],
        color="black",
        linewidth=0.7,
        zorder=6,
    )
    ax.annotate(
        "",
        xy=(target, 0.055),
        xytext=(arrow_x, LEADER_LENGTH),
        zorder=6,
        arrowprops={
            "arrowstyle": "-|>",
            "color": "black",
            "linewidth": 0.7,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 6,
        },
    )
    ax.text(
        x_end,
        LEADER_LENGTH + arrow_height,
        layout.annotation,
        ha="left",
        va="bottom",
        fontsize=FONT_SIZE,
        linespacing=1.05,
        zorder=8,
    )


def draw_cpv_note(ax: Axes, cpv: CpvFacts, y_top: float) -> None:
    """Draws the note on the applied case in the free top-left corner.

    The numbers are those of the CPV row of the "Right panel" table of the
    figure specification.

    Args:
        ax: Axes of the right panel.
        cpv: Facts about the CPV and DK 021:2015 nomenclatures.
        y_top: Upper limit of the y axis.
    """
    note = (
        "★ CPV / ДК 021:2015\n"
        f"{format_int(cpv.codes)} кодів (ДК: {format_int(cpv.dk_codes)})\n"
        f"{format_int(cpv.leaves)} листок, дерево, $H(T)$ = {cpv.max_depth}"
    )
    ax.text(
        X_MIN * 10**0.03,
        y_top - 0.02,
        note,
        ha="left",
        va="top",
        fontsize=FONT_SIZE,
        linespacing=1.05,
        zorder=8,
    )


def draw_right_panel(
    ax: Axes, data: FigureData, layout: RightPanelLayout
) -> None:
    """Draws the ladder of scale regimes with the datasets on the L axis.

    Args:
        ax: Axes of the right panel.
        data: Data of the figure.
        layout: Layout of the right panel.
    """
    setup_right_axes(ax, layout)
    draw_regime_stairs(ax, layout.y_bottom)
    # The annotation arrow takes a slot in the top tier that is as thick as
    # a one-line label.
    arrow_slot = LabelSlot(
        math.log10(data.largest_given_taxonomy),
        slot_half_width(layout.line_thickness),
    )
    *top_positions, arrow_x = place_slots(
        [*label_slots(layout.top_tier, layout.label_thickness), arrow_slot]
    )
    draw_tier_labels(ax, layout.top_tier, top_positions, "top")
    bottom_positions = place_slots(
        label_slots(layout.bottom_tier, layout.label_thickness)
    )
    draw_tier_labels(ax, layout.bottom_tier, bottom_positions, "bottom")
    draw_markers(ax, data.datasets)
    draw_arrow_annotation(ax, arrow_x, data.largest_given_taxonomy, layout)
    draw_cpv_note(ax, data.cpv, layout.y_top)


def legend_marker(
    marker: str, facecolor: str, edgecolor: str, **kwargs: Any
) -> Line2D:
    """Builds a legend handle that shows a single marker.

    Args:
        marker: Shape of the marker.
        facecolor: Fill colour of the marker.
        edgecolor: Colour of the outline of the marker.
        **kwargs: Further properties of the line, which override the
            defaults.

    Returns:
        The handle.
    """
    properties: dict[str, Any] = {"markersize": 5, **kwargs}
    return Line2D(
        [],
        [],
        marker=marker,
        markerfacecolor=facecolor,
        markeredgecolor=edgecolor,
        linestyle="none",
        **properties,
    )


def draw_legend(fig: Figure) -> None:
    """Draws the legend shared by both panels at the bottom of the figure.

    Args:
        fig: Figure to draw the legend in.
    """
    step_handles = []
    for step in STEPS:
        color = STEP_COLOR[step]
        patch = Patch(
            facecolor=color,
            alpha=0.9,
            edgecolor="black",
            linewidth=0.5,
            hatch=STEP_HATCH[step],
        )
        step_handles.append(
            (patch, legend_marker(STEP_MARKER[step], color, color))
        )
    grey = "#444444"
    taxonomy_handles = [
        legend_marker("o", grey, grey),
        legend_marker("o", "white", grey),
        legend_marker(
            "o", grey, grey, fillstyle="left", markerfacecoloralt="white"
        ),
        legend_marker(
            "*",
            STEP_COLOR["великий"],
            "black",
            markersize=9,
            markeredgewidth=0.7,
        ),
    ]
    taxonomy_labels = [
        "задана таксономія",
        "без заданої таксономії",
        "задана, але не використовується",
        "прикладний випадок (CPV)",
    ]
    # The legend is filled column by column: each column pairs a regime with
    # a taxonomy marker.
    handles: list[Any] = []
    labels: list[str] = []
    for i, step in enumerate(STEPS):
        handles += [step_handles[i], taxonomy_handles[i]]
        labels += [STEP_LEGEND_LABEL[step], taxonomy_labels[i]]
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.0),
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)},
        handlelength=2.0,
        handletextpad=0.4,
        columnspacing=0.9,
        borderaxespad=0.05,
        labelspacing=0.3,
    )


def save_outputs(fig: Figure) -> tuple[str, str]:
    """Writes the figure, its caption and its width class.

    Args:
        fig: Finished figure.

    Returns:
        The paths of the PDF and of the PNG file.
    """
    os.makedirs(OUT_DIR, exist_ok=True)
    pdf_path = os.path.join(OUT_DIR, FIGURE_NAME + ".pdf")
    png_path = os.path.join(OUT_DIR, FIGURE_NAME + ".png")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.02)

    width_path = os.path.join(OUT_DIR, FIGURE_NAME + ".width.txt")
    with open(width_path, "w", encoding="utf-8") as fh:
        fh.write("double\n")
    caption_path = os.path.join(OUT_DIR, FIGURE_NAME + ".caption.txt")
    with open(caption_path, "w", encoding="utf-8") as fh:
        fh.write(CAPTION + "\n")
    return pdf_path, png_path


def print_report(
    fig: Figure, layout: RightPanelLayout, pdf_path: str, png_path: str
) -> None:
    """Prints the measured sizes of the figure and the written files.

    Args:
        fig: Finished figure.
        layout: Layout of the right panel.
        pdf_path: Path of the written PDF file.
        png_path: Path of the written PNG file.
    """
    bbox = fig.get_tightbbox()
    print(
        f"panel height {layout.panel_height:.2f} in; "
        f"T_LAB {layout.top_label_height:.2f}, "
        f"B_LAB {layout.bottom_label_height:.2f}, "
        f"ann {layout.annotation_width:.2f}x{layout.annotation_height:.2f}"
    )
    # The saved files are padded by 0.02 in on each side.
    print(f"tight bbox: {bbox.width + 0.04:.2f} x {bbox.height + 0.04:.2f} in")
    print("caption words:", len(CAPTION.split()))
    print("written:", pdf_path, png_path)


def main() -> None:
    """Draws figure 4 and writes its files."""
    configure_matplotlib()
    data = load_data()
    fig = plt.figure(figsize=(FIG_WIDTH, FIG_HEIGHT))
    layout = compute_layout(fig, data)
    ax_left, ax_right = add_panels(fig, layout)
    draw_left_panel(ax_left, data.tail_groups)
    draw_right_panel(ax_right, data, layout)
    draw_legend(fig)
    pdf_path, png_path = save_outputs(fig)
    print_report(fig, layout, pdf_path, png_path)


if __name__ == "__main__":
    main()
