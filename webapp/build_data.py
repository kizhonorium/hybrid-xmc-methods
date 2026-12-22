"""Builds the data of the web application from the pipeline results.

Inputs:
    lit/index.json: all sources after consolidation and verification.
    lit/cards/*.json: coding of the methods on the axes <P,G,R,W,M> and
        records of the other sources.
    webapp/en.json: English text for every string that is Ukrainian in the
        pipeline data.

Outputs:
    webapp/data.js: `window.SURVEY_DATA = {...}`, so that index.html opens
        without a server.
    webapp/methods.csv: table of the 137 methods (coding, largest label
        space with its source address, properties).

Usage:
    uv run python webapp/build_data.py

At the end the script prints control numbers that must match the article
(137 methods, 52 methods with hierarchy-aware loss functions or hierarchy
constraints, 5 methods that meet three of the four conditions), and exits
with status 1 if they do not.

The application is English only. The pipeline data (lit/) stay as they are;
the English text lives in webapp/en.json. The build stops without writing
anything if a displayed string has no English text or if its Ukrainian
source has changed since it was translated.
"""

from collections import Counter
import csv
from datetime import date
import glob
import hashlib
import json
import os
import re
import sys
from typing import Any

# A record of the index, a coding record or an item of the application.
Record = dict[str, Any]
# English texts of one source by field path: {"src": hash, "en": text}.
Overlay = dict[str, dict[str, str]]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "webapp", "data.js")
CSV_PATH = os.path.join(ROOT, "webapp", "methods.csv")
OVERLAY_PATH = os.path.join(ROOT, "webapp", "en.json")

# Label-space size from which a method counts as extreme-scale (10^5).
EXTREME_LABEL_COUNT = 100_000
CYRILLIC = re.compile("[\u0400-\u04ff]")
# Fields that are not displayed as text: addresses are used only as links,
# the original title only as a tooltip and in search.
NOT_DISPLAYED = frozenset({"url", "pdf", "title_orig"})
AXES = "PGRWM"
# Control numbers stated in the article.
EXPECTED_METHODS = 137
EXPECTED_HIERARCHY_LOSS_METHODS = 52
EXPECTED_THREE_CONDITIONS = 5
MAX_PROBLEMS_SHOWN = 40

CARD_FIELDS = (
    "P",
    "G",
    "R",
    "W",
    "M",
    "coding_source",
    "coding_justification",
    "conflict_resolution",
    "hybrid",
    "hybrid_components",
    "multilabel",
    "partition_pipeline",
    "uses_tree_distance",
    "uses_given_taxonomy",
    "max_L",
    "max_L_source",
    "full_text",
    "code_available",
)
DATASET_FIELDS = ("name", "L", "N", "depth", "source")
CSV_COLUMNS = (
    "key",
    "year",
    "title",
    "venue",
    "doi",
    "arxiv",
    "P",
    "G",
    "R",
    "W",
    "M",
    "max_L",
    "max_L_source",
    "multilabel",
    "partition_pipeline",
    "uses_tree_distance",
    "uses_given_taxonomy",
    "hybrid",
    "t8",
    "coding_source",
    "status",
)


def read_json(path: str) -> Any:
    """Reads a UTF-8 JSON file.

    Args:
        path: File to read.

    Returns:
        The parsed content.
    """
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def strip_quotes(value: Any) -> Any:
    """Removes the quotation marks that surround some strings of the index.

    Args:
        value: Field value of any type.

    Returns:
        A string without surrounding spaces and double quotes; any other
        value unchanged.
    """
    if not isinstance(value, str):
        return value
    text = value.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    return text


def in_table_t8(card: Record) -> bool:
    """Tells whether a method belongs to table T8 of the survey.

    The criterion is the one of scripts/build_tables.py (methods with
    hierarchy-aware loss functions or hierarchy constraints).

    Args:
        card: Coding record of a method.

    Returns:
        True if the method is listed in table T8.
    """
    return bool(
        card.get("uses_tree_distance")
        or "8.4" in (card.get("sections") or [])
        or "T8" in (card.get("tables") or [])
    )


def target_conditions(card: Record) -> dict[str, bool]:
    """Evaluates the four conditions of the target cell of the survey.

    Args:
        card: Coding record of a method.

    Returns:
        For each condition, whether the method meets it.
    """
    return {
        "multilabel": bool(card.get("multilabel")),
        "partition": bool(card.get("partition_pipeline")),
        "extreme": (card.get("max_L") or 0) >= EXTREME_LABEL_COUNT,
        "tree_dist": bool(card.get("uses_tree_distance")),
    }


def signature(text: str) -> str:
    """Returns the short hash that ties an English text to its source.

    Args:
        text: Ukrainian source string.

    Returns:
        The first ten hexadecimal digits of its SHA-1 hash.
    """
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]


class Translator:
    """Replaces the Ukrainian strings of one source by their English text.

    The English text of a string is stored in webapp/en.json under the
    citation key of the source and the path of the field, together with the
    hash of the Ukrainian string. A different hash shows that the source
    string has changed and the English text is out of date.

    Attributes:
        replaced: Number of strings replaced so far.
    """

    def __init__(self, key: str, overlay: Overlay, problems: list[str]) -> None:
        """Initializes the translator.

        Args:
            key: Citation key of the source.
            overlay: English texts of the source by field path.
            problems: Messages about missing or outdated texts; extended in
                place.
        """
        self._key = key
        self._overlay = overlay
        self._problems = problems
        self.replaced = 0

    def translate(self, value: Any, path: str) -> Any:
        """Translates every string inside a value.

        Args:
            value: String, list, dictionary or any other value.
            path: Path of the value inside the item, such as "quotes[0]".

        Returns:
            A copy of the value with Ukrainian strings replaced.
        """
        if isinstance(value, str):
            return self._translate_text(value, path)
        if isinstance(value, dict):
            return {
                name: self.translate(item, f"{path}.{name}" if path else name)
                for name, item in value.items()
            }
        if isinstance(value, list):
            return [
                self.translate(item, f"{path}[{position}]")
                for position, item in enumerate(value)
            ]
        return value

    def _translate_text(self, text: str, path: str) -> str:
        """Returns the English text of a string that contains Cyrillic.

        Args:
            text: String to translate.
            path: Path of the string inside the item.

        Returns:
            The English text, or the string itself if it has no Cyrillic or
            no valid English text.
        """
        if not CYRILLIC.search(text):
            return text
        entry = self._overlay.get(path)
        if entry is None or entry.get("src") != signature(text):
            reason = (
                "no English text" if entry is None else "source text changed"
            )
            self._problems.append(f"{self._key}: {path}: " + reason)
            return text
        if CYRILLIC.search(entry["en"]):
            self._problems.append(
                f"{self._key}: {path}: the English text contains Cyrillic"
            )
        self.replaced += 1
        return entry["en"]


def to_english(item: Record, overlay: Overlay, problems: list[str]) -> int:
    """Replaces the displayed Ukrainian strings of an item by English text.

    The original title and the original wording of the quotations are kept
    next to the English text.

    Args:
        item: Item of the application; changed in place.
        overlay: English texts of the source by field path.
        problems: Messages about missing or outdated texts; extended in
            place.

    Returns:
        The number of replaced strings.
    """
    translator = Translator(item["key"], overlay, problems)
    if isinstance(item.get("title"), str) and CYRILLIC.search(item["title"]):
        item["title_orig"] = item["title"]
    for field in list(item):
        if field in NOT_DISPLAYED:
            continue
        if field == "quotes":
            quotes = []
            for position, quote in enumerate(item[field]):
                original = quote.get("text")
                translated = translator.translate(
                    dict(quote), f"quotes[{position}]"
                )
                if isinstance(original, str) and (
                    translated.get("text") != original
                ):
                    translated["text_orig"] = original
                quotes.append(translated)
            item[field] = quotes
        else:
            item[field] = translator.translate(item[field], field)
    return translator.replaced


def build_item(record: Record, card: Record | None) -> Record:
    """Builds the item of the application for one source.

    Args:
        record: Record of the consolidated index.
        card: Coding record of the source, if it was read.

    Returns:
        The item with bibliographic data and, for read sources, the coding.
    """
    item: Record = {
        "key": record["key"],
        "title": strip_quotes(record.get("title")),
        "authors": record.get("authors") or [],
        "year": record.get("year"),
        "venue": strip_quotes(record.get("venue")),
        "type": record.get("type"),
        "doi": record.get("doi"),
        "arxiv": record.get("arxiv_id"),
        "url": record.get("url"),
        "pdf": record.get("pdf_url"),
        "status": record.get("_status"),
        "verified_how": record.get("verified_how"),
        "relevance": record.get("relevance"),
        "dir": record.get("_dir"),
        "dirs": record.get("_dirs") or [],
        "tags": record.get("axes") or [],
        "description": strip_quotes(record.get("description_uk")),
        "abstract": strip_quotes(record.get("abstract")),
        "has_card": card is not None,
        "is_method": bool(card and card.get("is_method", True)),
    }
    if card is not None:
        for field in CARD_FIELDS:
            item[field] = card.get(field)
        item["datasets"] = [
            {field: dataset.get(field) for field in DATASET_FIELDS}
            for dataset in (card.get("datasets") or [])
        ]
        item["quotes"] = card.get("quotes") or []
        if item["is_method"]:
            item["t8"] = in_table_t8(card)
            item["cond"] = target_conditions(card)
    if (
        item.get("max_L") is None
        and record.get("max_L") is not None
        and not item["is_method"]
    ):
        item["max_L"] = record.get("max_L")
        item["max_L_source"] = record.get("max_L_source")
    return item


def load_cards() -> dict[str, Record]:
    """Loads the coding records.

    Files whose name starts with an underscore are service files and are
    skipped.

    Returns:
        The coding records by citation key.
    """
    cards = {}
    pattern = os.path.join(ROOT, "lit", "cards", "*.json")
    for path in sorted(glob.glob(pattern)):
        if os.path.basename(path).startswith("_"):
            continue
        card = read_json(path)
        cards[card["key"]] = card
    return cards


def write_data(items: list[Record], stats: Record) -> None:
    """Writes webapp/data.js.

    Args:
        items: Items of all sources.
        stats: Summary numbers shown by the application.
    """
    with open(DATA_PATH, "w", encoding="utf-8") as handle:
        handle.write(
            "// Generated by webapp/build_data.py from lit/index.json, "
            "lit/cards/*.json and webapp/en.json. Do not edit by hand.\n"
        )
        handle.write("window.SURVEY_DATA = ")
        json.dump(
            {"stats": stats, "items": items},
            handle,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        handle.write(";\n")


def write_methods_csv(methods: list[Record]) -> None:
    """Writes webapp/methods.csv, ordered by citation key.

    Args:
        methods: Items of the coded methods.
    """
    with open(CSV_PATH, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=CSV_COLUMNS,
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        for item in sorted(methods, key=lambda method: method["key"]):
            writer.writerow(
                {column: item.get(column) for column in CSV_COLUMNS}
            )


def main() -> int:
    """Builds the data files and prints the control numbers.

    Returns:
        The exit status: 0 if the control numbers match the article.
    """
    index = read_json(os.path.join(ROOT, "lit", "index.json"))
    overlay = read_json(OVERLAY_PATH)
    cards = load_cards()

    # The consolidated index holds no real duplicates: consolidate_lit.py
    # merges them. The "_drop" mark stays on a record that was merged with
    # its aliases (its "_alias_of" target is the record itself), so only a
    # record whose target is a separate key of the index is skipped.
    keys = {record["key"] for record in index}
    items: list[Record] = []
    dropped: list[str] = []
    problems: list[str] = []
    translated = 0
    for record in index:
        if record.get("_drop") and record.get("_alias_of") in keys:
            dropped.append(record["key"])
            continue
        item = build_item(record, cards.get(record["key"]))
        translated += to_english(item, overlay.get(item["key"], {}), problems)
        items.append(item)

    if problems:
        print(
            "English text is missing or out of date for "
            f"{len(problems)} strings; nothing written:"
        )
        for problem in problems[:MAX_PROBLEMS_SHOWN]:
            print("  !", problem)
        return 1

    methods = [item for item in items if item["is_method"]]
    t8 = [item for item in methods if item.get("t8")]
    three = sorted(
        (item["key"], item.get("max_L"))
        for item in t8
        if sum(item["cond"].values()) == 3
    )
    four = [item["key"] for item in t8 if sum(item["cond"].values()) == 4]
    stats = {
        "sources": len(items),
        "methods": len(methods),
        "cards": sum(1 for item in items if item["has_card"]),
        "t8": len(t8),
        "built": date.today().isoformat(),
    }
    write_data(items, stats)
    write_methods_csv(methods)

    print(f"Wrote {os.path.relpath(CSV_PATH, ROOT)}: {len(methods)} methods")
    print(
        f"Wrote {os.path.relpath(DATA_PATH, ROOT)}: {len(items)} sources, "
        f"{stats['cards']} source cards, {len(methods)} methods"
    )
    print(
        f"English text: {translated} strings taken from "
        f"{os.path.relpath(OVERLAY_PATH, ROOT)}"
    )
    if dropped:
        print("Skipped as duplicates (_drop):", ", ".join(dropped))
    for axis in AXES:
        print(
            f"  {axis}:",
            dict(
                Counter(str(item.get(axis)) for item in methods).most_common()
            ),
        )
    print(
        f"Control: T8 = {len(t8)} methods; three of the four conditions = "
        f"{len(three)}: {three}; all four = {len(four)}"
    )
    matches = (
        len(methods) == EXPECTED_METHODS
        and len(t8) == EXPECTED_HIERARCHY_LOSS_METHODS
        and len(three) == EXPECTED_THREE_CONDITIONS
        and not four
    )
    print(
        "Matches the article (137 / 52 / 5 / 0):",
        "yes" if matches else "NO - check the source cards",
    )
    return 0 if matches else 1


if __name__ == "__main__":
    sys.exit(main())
