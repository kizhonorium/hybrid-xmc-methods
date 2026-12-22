"""Recounts the numbers of every search and selection step from the data.

The steps are described in docs/vidbir-dzherel.md. The script reads the
search outputs, the consolidated index, the full-text manifest, the coding
records and the method table of the web application, prints the count of
every step, and compares the totals with the numbers stated in the article.
It writes nothing.

Usage:
    uv run python scripts/selection_flow.py

The exit status is 1 if a total differs from the article and 0 otherwise.
"""

from collections import Counter
import csv
import dataclasses
import glob
import json
import os
import sys
from typing import Any

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
# Files of the additional search round carry this prefix.
SECOND_ROUND_PREFIX = "r2-"
# The five axes of the coding scheme, as column names of the method table.
AXES = "PGRWM"
# Totals stated in the article, in the order of the summary line.
EXPECTED = {
    "записів": 386,
    "напрямів": 13,
    "джерел": 314,
    "відібрано": 164,
    "з повним текстом": 144,
    "карток": 164,
    "методів": 137,
    "інших джерел": 27,
}


def read_json(*parts: str) -> Any:
    """Reads a UTF-8 JSON file of the repository.

    Args:
        *parts: Path components below the repository root.

    Returns:
        The parsed content.
    """
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as handle:
        return json.load(handle)


def count_search_records() -> dict[str, int]:
    """Counts the records of every search output file.

    Returns:
        The number of records by file name without extension, in name
        order.
    """
    counts = {}
    pattern = os.path.join(ROOT, "lit", "search", "*.json")
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding="utf-8") as handle:
            counts[os.path.basename(path)[:-5]] = len(json.load(handle))
    return counts


def read_methods() -> list[dict[str, str]]:
    """Reads the table of coded methods of the web application.

    Returns:
        One row per method.
    """
    path = os.path.join(ROOT, "webapp", "methods.csv")
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def print_counts(title: str, counts: dict[str, int]) -> None:
    """Prints a total with its breakdown by file.

    Args:
        title: Line that states the total.
        counts: Number of records by file name.
    """
    print(title)
    for name, count in counts.items():
        print(f"      {name:26s} {count:3d}")


@dataclasses.dataclass(frozen=True)
class FlowCounts:
    """Counts of the search and selection steps.

    Attributes:
        first: Records of the first search by direction.
        extra: Records of the additional search by file.
        index_size: Sources left after duplicates were merged.
        status: Sources by verification status.
        relevance: Sources by relevance level.
        selected: Sources selected for reading.
        selected_by_relevance: Selected sources by relevance level.
        text_status: Selected sources by full-text status.
        cards: Sources with a reading card.
        methods: Rows of the method table.
        methods_without_text: Coded methods whose full text is unavailable.
        others: Read sources that are not methods.
    """

    first: dict[str, int]
    extra: dict[str, int]
    index_size: int
    status: Counter[Any]
    relevance: Counter[Any]
    selected: int
    selected_by_relevance: Counter[Any]
    text_status: Counter[Any]
    cards: int
    methods: list[dict[str, str]]
    methods_without_text: int
    others: int

    @property
    def raw(self) -> int:
        """Total number of search records before duplicates were merged."""
        return sum(self.first.values()) + sum(self.extra.values())

    @property
    def obtained(self) -> int:
        """Number of selected sources whose full text was obtained."""
        return int(self.text_status["ok"] + self.text_status["cached"])

    def totals(self) -> dict[str, int]:
        """Returns the totals that the article states, by their label."""
        return {
            "записів": self.raw,
            "напрямів": len(self.first),
            "джерел": self.index_size,
            "відібрано": self.selected,
            "з повним текстом": self.obtained,
            "карток": self.cards,
            "методів": len(self.methods),
            "інших джерел": self.others,
        }


def gather_counts() -> FlowCounts:
    """Counts every step from the data of the repository.

    Returns:
        The counts of all steps.
    """
    per_file = count_search_records()
    index = read_json("lit", "index.json")
    relevance_of = {record["key"]: record.get("relevance") for record in index}
    manifest = read_json("lit", "text", "_manifest.json")
    cards = [
        os.path.basename(path)[:-5]
        for path in glob.glob(os.path.join(ROOT, "lit", "cards", "*.json"))
        if not os.path.basename(path).startswith("_")
    ]
    methods = read_methods()
    method_keys = {method["key"] for method in methods}
    return FlowCounts(
        first={
            name: count
            for name, count in per_file.items()
            if not name.startswith(SECOND_ROUND_PREFIX)
        },
        extra={
            name: count
            for name, count in per_file.items()
            if name.startswith(SECOND_ROUND_PREFIX)
        },
        index_size=len(index),
        status=Counter(record.get("_status") for record in index),
        relevance=Counter(record.get("relevance") for record in index),
        selected=len(manifest),
        selected_by_relevance=Counter(
            relevance_of.get(key) for key in manifest
        ),
        text_status=Counter(item.get("status") for item in manifest.values()),
        cards=len(cards),
        methods=methods,
        methods_without_text=sum(
            1
            for key in method_keys
            if manifest.get(key, {}).get("status") == "unavailable"
        ),
        others=len(set(cards) - method_keys),
    )


def print_report(counts: FlowCounts) -> None:
    """Prints the count of every step.

    Args:
        counts: Counts of all steps.
    """
    print("1. Пошук")
    print_counts(
        f"   перший пошук: {sum(counts.first.values())} записів за "
        f"{len(counts.first)} напрямами",
        counts.first,
    )
    print_counts(
        f"   додатковий пошук: {sum(counts.extra.values())} записів у "
        f"{len(counts.extra)} файлах",
        counts.extra,
    )
    print(f"   разом записів: {counts.raw}")
    print(
        f"2. Після вилучення дублікатів: {counts.index_size} джерел "
        f"(злито {counts.raw - counts.index_size} записів)"
    )
    print(f"3. Звіряння метаданих: {dict(counts.status)}")
    print(f"   релевантність: {dict(counts.relevance)}")
    print(
        f"4. Відібрано для опрацювання: {counts.selected} джерел "
        f"{dict(counts.selected_by_relevance)}"
    )
    print(
        f"   повний текст отримано для {counts.obtained} "
        f"({counts.text_status['ok']} завантажено, "
        f"{counts.text_status['cached']} з кешу); "
        f"недоступний для {counts.text_status['unavailable']}"
    )
    print(
        f"5. Карток джерел: {counts.cards}; методів, закодованих за схемою: "
        f"{len(counts.methods)} (з них без повного тексту: "
        f"{counts.methods_without_text}); інших джерел: {counts.others}"
    )
    for axis in AXES:
        values = Counter(
            method[axis] or "не закодовано" for method in counts.methods
        ).most_common()
        print(f"      {axis}: {dict(values)}")


def main() -> int:
    """Prints the count of every step and checks the totals.

    Returns:
        The exit status: 1 if a total differs from the article, else 0.
    """
    counts = gather_counts()
    print_report(counts)
    actual = counts.totals()
    mismatches = {
        name: (actual[name], expected)
        for name, expected in EXPECTED.items()
        if actual[name] != expected
    }
    print(
        "Збіг із числами статті (386 / 13 / 314 / 164 / 144 / 137 / 27):",
        "так" if not mismatches else f"НІ: {mismatches}",
    )
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
