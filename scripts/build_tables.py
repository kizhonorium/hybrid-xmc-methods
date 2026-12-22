"""Validates the coding records and builds the preview tables (gate 2).

Reads the coding record of every source (lit/cards/<key>.json, next to the
reading card lit/cards/<key>.md), checks each record against the coding
scheme, and writes the preview tables T6 to T10 as Markdown and CSV into
article/tables/preview/. The figure scripts and the web application read
these CSV files.

Usage:
    uv run python scripts/build_tables.py [--root PATH]
"""

import argparse
from collections import Counter
from collections.abc import Sequence
import csv
import glob
import json
import os
from typing import Any

# A coding record of a source, a record of the index or a table row.
Record = dict[str, Any]

# Admissible values of the coded fields. None means "not coded".
ALLOWED_VALUES: dict[str, set[str | None]] = {
    "P": {"none", "disjoint", "overlapping", "learned-index", None},
    "G": {"given-taxonomy", "learned", "none", None},
    "W": {
        "none",
        "reweighting",
        "propensity",
        "augmentation",
        "label-features",
        "transfer",
        None,
    },
    "M": {"text", "image", "cross-modal-in-domain", "cross-domain", None},
    "full_text": {"full", "abstract-tables", "unavailable"},
    "coding_source": {"stated", "inferred", None},
}
ROLE_LEVELS = (0, 1, 2, 3, 4)
MAX_QUOTE_WORDS = 15
PARTITIONED = ("disjoint", "overlapping", "learned-index")
# Label-space size from which a method counts as extreme-scale.
EXTREME_LABEL_COUNT = 100000
VENUE_CHARS = 28
SOURCES_CHARS = 120

T6_COLUMNS = (
    "key",
    "year",
    "venue",
    "P",
    "G",
    "R",
    "W",
    "M",
    "hybrid",
    "max_L",
    "max_L_src",
    "src",
    "full_text",
)
T7_COLUMNS = ("key", "year", "venue", "train", "inference", "memory", "src")
T8_COLUMNS = (
    "key",
    "year",
    "venue",
    "tree_dist",
    "given_tax",
    "multilabel",
    "partition_pipeline",
    "R",
    "M",
    "max_L",
    "max_L_src",
)
T9_COLUMNS = (
    "key",
    "year",
    "venue",
    "P",
    "G",
    "R",
    "given_tax",
    "hybrid_components",
    "max_L",
)
T10_COLUMNS = ("dataset", "L", "N", "used_by", "sources")


def read_json(path: str) -> Any:
    """Reads a UTF-8 JSON file.

    Args:
        path: File to read.

    Returns:
        The parsed content.
    """
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def validate_card(key: str, card: Record, has_reading_card: bool) -> list[str]:
    """Checks one coding record against the coding scheme.

    Args:
        key: Citation key taken from the file name.
        card: Coding record.
        has_reading_card: Whether the Markdown reading card exists.

    Returns:
        The problems found, one message per problem.
    """
    problems = []
    if card.get("key") != key:
        problems.append(f"{key}: поле key='{card.get('key')}' ≠ ім'я файлу")
    if not has_reading_card:
        problems.append(f"{key}: немає картки .md")
    for field, allowed in ALLOWED_VALUES.items():
        if field in card and card[field] not in allowed:
            problems.append(f"{key}: {field}='{card[field]}' поза переліком")
    if card.get("R") is not None and card["R"] not in ROLE_LEVELS:
        problems.append(f"{key}: R={card['R']} поза 0–4")
    if card.get("max_L") is not None and not isinstance(card["max_L"], int):
        problems.append(f"{key}: max_L не ціле ({card['max_L']})")
    if card.get("max_L") is not None and not card.get("max_L_source"):
        problems.append(f"{key}: max_L без адреси")
    for metric in card.get("metrics") or []:
        if not metric.get("source"):
            problems.append(f"{key}: метрика {metric.get('metric')} без адреси")
    for quote in card.get("quotes") or []:
        if len(str(quote.get("text", "")).split()) > MAX_QUOTE_WORDS:
            problems.append(
                f"{key}: цитата >15 слів: «{str(quote.get('text'))[:50]}…»"
            )
    if (
        card.get("is_method", True)
        and card.get("full_text") == "full"
        and card.get("P") is None
    ):
        problems.append(f"{key}: метод з повним текстом, але P=null")
    return problems


def load_cards(root: str) -> tuple[dict[str, Record], list[str]]:
    """Loads and validates all coding records.

    Files whose name starts with an underscore are service files and are
    skipped.

    Args:
        root: Repository root.

    Returns:
        The coding records by citation key and the validation problems.
    """
    cards: dict[str, Record] = {}
    problems: list[str] = []
    cards_dir = os.path.join(root, "lit", "cards")
    for path in sorted(glob.glob(os.path.join(cards_dir, "*.json"))):
        key = os.path.basename(path)[:-5]
        if key.startswith("_"):
            continue
        try:
            card = read_json(path)
        except (OSError, ValueError) as error:
            problems.append(f"{key}: JSON не парситься — {error}")
            continue
        has_reading_card = os.path.exists(os.path.join(cards_dir, key + ".md"))
        problems.extend(validate_card(key, card, has_reading_card))
        cards[key] = card
    return cards, problems


def to_markdown(rows: Sequence[Record], columns: Sequence[str]) -> str:
    """Renders rows as a Markdown table.

    Args:
        rows: Table rows.
        columns: Column names in output order.

    Returns:
        The table text without a trailing newline.
    """
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    for row in rows:
        cells = (
            str(
                row.get(column, "") if row.get(column) is not None else "—"
            ).replace("|", "/")
            for column in columns
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_table(
    root: str, name: str, rows: Sequence[Record], columns: Sequence[str]
) -> None:
    """Writes a preview table as Markdown and as CSV.

    Args:
        root: Repository root.
        name: File name without extension.
        rows: Table rows.
        columns: Column names in output order.
    """
    folder = os.path.join(root, "article", "tables", "preview")
    os.makedirs(folder, exist_ok=True)
    markdown_path = os.path.join(folder, name + ".md")
    with open(markdown_path, "w", encoding="utf-8") as handle:
        handle.write(
            f"# {name} (прев'ю з сайдкарів, {len(rows)} рядків)\n\n"
            + to_markdown(rows, columns)
            + "\n"
        )
    csv_path = os.path.join(folder, name + ".csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=columns, extrasaction="ignore"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column) for column in columns})


def base_row(card: Record, index: dict[str, Record]) -> Record:
    """Builds the columns shared by all method tables.

    Args:
        card: Coding record of a method.
        index: Records of lit/index.json by citation key.

    Returns:
        Key, year, shortened venue and full-text status.
    """
    record = index.get(card["key"], {})
    return {
        "key": card["key"],
        "year": card.get("year") or record.get("year"),
        "venue": (record.get("venue") or "")[:VENUE_CHARS],
        "full_text": card.get("full_text"),
    }


def build_concept_matrix(
    methods: Sequence[Record], index: dict[str, Record]
) -> list[Record]:
    """Builds table T6: every method coded by the five axes of the scheme.

    Args:
        methods: Coding records of the methods.
        index: Records of lit/index.json by citation key.

    Returns:
        The rows ordered by year and key.
    """
    rows = [
        {
            **base_row(card, index),
            "P": card.get("P"),
            "G": card.get("G"),
            "R": card.get("R"),
            "W": card.get("W"),
            "M": card.get("M"),
            "hybrid": card.get("hybrid"),
            "max_L": card.get("max_L"),
            "max_L_src": card.get("max_L_source"),
            "src": card.get("coding_source"),
        }
        for card in methods
    ]
    rows.sort(key=lambda row: (row["year"] or 0, row["key"]))
    return rows


def build_hierarchy_losses(
    methods: Sequence[Record], index: dict[str, Record]
) -> list[Record]:
    """Builds table T8: methods with hierarchy-aware loss functions.

    Args:
        methods: Coding records of the methods.
        index: Records of lit/index.json by citation key.

    Returns:
        The rows ordered by decreasing label-space size, then by key.
    """
    rows = [
        {
            **base_row(card, index),
            "tree_dist": card.get("uses_tree_distance"),
            "given_tax": card.get("uses_given_taxonomy"),
            "multilabel": card.get("multilabel"),
            "partition_pipeline": card.get("partition_pipeline"),
            "R": card.get("R"),
            "M": card.get("M"),
            "max_L": card.get("max_L"),
            "max_L_src": card.get("max_L_source"),
        }
        for card in methods
        if card.get("uses_tree_distance")
        or "8.4" in (card.get("sections") or [])
        or "T8" in (card.get("tables") or [])
    ]
    rows.sort(key=lambda row: (-(row["max_L"] or 0), row["key"]))
    return rows


def build_partition_schemes(
    methods: Sequence[Record], index: dict[str, Record]
) -> list[Record]:
    """Builds table T9: methods that partition the label space.

    Args:
        methods: Coding records of the methods.
        index: Records of lit/index.json by citation key.

    Returns:
        The rows ordered by year and key.
    """
    rows = [
        {
            **base_row(card, index),
            "P": card.get("P"),
            "G": card.get("G"),
            "R": card.get("R"),
            "given_tax": card.get("uses_given_taxonomy"),
            "hybrid_components": ",".join(card.get("hybrid_components") or []),
            "max_L": card.get("max_L"),
        }
        for card in methods
        if card.get("P") in PARTITIONED
        or "8.5" in (card.get("sections") or [])
        or "T9" in (card.get("tables") or [])
    ]
    rows.sort(key=lambda row: (row["year"] or 0, row["key"]))
    return rows


def build_complexity(
    methods: Sequence[Record], index: dict[str, Record]
) -> list[Record]:
    """Builds table T7: stated complexity of training and inference.

    Args:
        methods: Coding records of the methods.
        index: Records of lit/index.json by citation key.

    Returns:
        One row per method with a complexity statement.
    """
    return [
        {
            **base_row(card, index),
            "train": (card.get("complexity") or {}).get("train"),
            "inference": (card.get("complexity") or {}).get("inference"),
            "memory": (card.get("complexity") or {}).get("memory"),
            "src": (card.get("complexity") or {}).get("source"),
        }
        for card in methods
        if card.get("complexity")
    ]


def build_datasets(cards: dict[str, Record]) -> list[Record]:
    """Builds table T10: datasets with their sizes and users.

    Args:
        cards: All coding records by citation key.

    Returns:
        One row per dataset, ordered by decreasing number of labels.
    """
    datasets: dict[str, Record] = {}
    for card in cards.values():
        for dataset in card.get("datasets") or []:
            name = (dataset.get("name") or "").strip()
            if not name:
                continue
            row = datasets.setdefault(
                name,
                {
                    "dataset": name,
                    "L": None,
                    "N": None,
                    "used_by": set(),
                    "sources": set(),
                },
            )
            if dataset.get("L") and not row["L"]:
                row["L"] = dataset["L"]
            if dataset.get("N") and not row["N"]:
                row["N"] = dataset["N"]
            row["used_by"].add(card["key"])
            row["sources"].add(f"{card['key']}:{dataset.get('source')}")
    return sorted(
        (
            {
                **row,
                "used_by": len(row["used_by"]),
                "sources": "; ".join(sorted(row["sources"]))[:SOURCES_CHARS],
            }
            for row in datasets.values()
        ),
        key=lambda row: -(row["L"] or 0),
    )


def parse_args() -> argparse.Namespace:
    """Parses the command line.

    Returns:
        The repository root.
    """
    parser = argparse.ArgumentParser(
        description="Validates the coding records and builds preview tables."
    )
    parser.add_argument(
        "--root",
        default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        help="repository root (default: the parent of scripts/)",
    )
    return parser.parse_args()


def main() -> None:
    """Validates the coding records, writes the tables, prints a summary."""
    args = parse_args()
    cards, problems = load_cards(args.root)
    index_path = os.path.join(args.root, "lit", "index.json")
    index: dict[str, Record] = (
        {record["key"]: record for record in read_json(index_path)}
        if os.path.exists(index_path)
        else {}
    )
    print(f"Сайдкарів: {len(cards)}; проблем валідації: {len(problems)}")
    for problem in problems[:60]:
        print("  !", problem)
    methods = [card for card in cards.values() if card.get("is_method", True)]
    t6 = build_concept_matrix(methods, index)
    write_table(args.root, "T6_concept_matrix", t6, T6_COLUMNS)
    t8 = build_hierarchy_losses(methods, index)
    write_table(args.root, "T8_hierarchy_losses", t8, T8_COLUMNS)
    t9 = build_partition_schemes(methods, index)
    write_table(args.root, "T9_partition_schemes", t9, T9_COLUMNS)
    t7 = build_complexity(methods, index)
    write_table(args.root, "T7_complexity", t7, T7_COLUMNS)
    t10 = build_datasets(cards)
    write_table(args.root, "T10_datasets", t10, T10_COLUMNS)
    # The survey claims that no multi-label method combines a tree-distance
    # loss with a partitioning pipeline at extreme scale. Any row listed
    # here would refute that claim.
    counterexamples = [
        row
        for row in t8
        if row["tree_dist"]
        and row["multilabel"]
        and row["partition_pipeline"]
        and (row["max_L"] or 0) >= EXTREME_LABEL_COUNT
    ]
    print(
        "\nT6:",
        len(t6),
        "| T8:",
        len(t8),
        "| T9:",
        len(t9),
        "| T7:",
        len(t7),
        "| T10 датасетів:",
        len(t10),
    )
    print(
        "Розподіл P:",
        dict(Counter(row["P"] for row in t6)),
        "| R:",
        dict(Counter(row["R"] for row in t6)),
        "| G:",
        dict(Counter(row["G"] for row in t6)),
    )
    print(
        "КРИТЕРІЙ САМОСПРОСТУВАННЯ (d_T × multilabel × partition × L≥10^5):",
        [row["key"] for row in counterexamples]
        or "жодного — прогалина тримається (на цій вибірці)",
    )
    print(
        "Найбільше L серед T8:",
        [(row["key"], row["max_L"]) for row in t8[:5]],
    )
    preview_dir = os.path.join(args.root, "article", "tables", "preview")
    print(f"Записано в {preview_dir}/")


if __name__ == "__main__":
    main()
