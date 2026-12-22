"""Checks the section drafts of the article (gate 3, light version).

For every file article/sections/*.md the script checks that

- every citation [@key] exists in lit/index.json and is verified;
- every number of three or more digits has a source address
  (<!-- src: ... -->) in the same paragraph;
- no quotation in quotation marks is longer than 15 words;
- the tables and figures that the text refers to exist (counted as problems
  only with --strict).

The section drafts belong to the full article and are not part of this
repository; without them the script reports zero problems.

Usage:
    uv run python scripts/check_sections.py [--root PATH] [--strict]
"""

import argparse
from collections.abc import Iterable
import glob
import json
import os
import re
from typing import Any

CITATION = re.compile(r"\[@([^\]\s;]+)(?:;\s*@([^\]\s;]+))*\]")
CITATION_KEY = re.compile(r"@([A-Za-z0-9_:\-]+)")
# A number with digit groups (separated by a space, a no-break space or a
# comma) or a run of three or more digits.
NUMBER = re.compile(
    r"(?<![\w.,])\d{1,3}(?:[ \u00a0,]\d{3})+(?![\w])|(?<![\w.,])\d{3,}(?![\w])"
)
SOURCE_ADDRESS = re.compile(r"<!--\s*src:")
QUOTATION = re.compile(r"[«\"“]([^»\"”]{40,})[»\"”]")
TABLE_REFERENCE = re.compile(r"Табл\.\s*(\d+)")
FIGURE_REFERENCE = re.compile(r"Рис\.\s*(\d+)")
YEAR = re.compile(r"(19|20)\d\d")
VERIFIED_STATUSES = frozenset({"verified", "verified-doi-year"})
MAX_QUOTE_WORDS = 15


def read_text(path: str) -> str:
    """Reads a UTF-8 text file.

    Args:
        path: File to read.

    Returns:
        The file content.
    """
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def numbers_in_names(paths: Iterable[str], prefix: str) -> set[str]:
    """Collects the numbers that follow a prefix in file names.

    Args:
        paths: File paths.
        prefix: Leading part of the file name, such as "T" or "fig".

    Returns:
        The digit strings found, one per matching file.
    """
    pattern = re.compile(re.escape(prefix) + r"(\d+)")
    numbers = set()
    for path in paths:
        match = pattern.match(os.path.basename(path))
        if match:
            numbers.add(match.group(1))
    return numbers


def unsourced_numbers(text: str) -> list[tuple[list[str], str]]:
    """Finds paragraphs with numbers but without a source address.

    Tables, headings and comment blocks are skipped, and years are not
    counted as numbers.

    Args:
        text: Section text.

    Returns:
        For every such paragraph, its first numbers and its beginning.
    """
    found = []
    for paragraph in re.split(r"\n\s*\n", text):
        if paragraph.lstrip().startswith(("|", "#", "<!--")):
            continue
        numbers = [
            number
            for number in NUMBER.findall(paragraph)
            if not YEAR.fullmatch(number.replace(" ", ""))
        ]
        if numbers and not SOURCE_ADDRESS.search(paragraph):
            found.append((numbers[:4], paragraph.strip()[:70]))
    return found


def check_section(
    path: str,
    index: dict[str, dict[str, Any]],
    tables: set[str],
    figures: set[str],
    strict: bool,
) -> int:
    """Checks one section draft and prints what was found.

    Args:
        path: Section file.
        index: Records of lit/index.json by citation key.
        tables: Numbers of the existing tables.
        figures: Numbers of the existing figure specifications.
        strict: Whether missing tables and figures count as problems.

    Returns:
        The number of problems in the section.
    """
    text = read_text(path)
    name = os.path.basename(path)
    words = len(re.findall(r"\w+", text))
    keys = set(
        CITATION_KEY.findall(
            " ".join(match.group(0) for match in CITATION.finditer(text))
        )
    )
    unknown = [key for key in keys if key not in index]
    unverified = [
        key
        for key in keys
        if key in index
        and index[key].get("_status") not in VERIFIED_STATUSES
        and index[key].get("verified_how", "unverified") == "unverified"
    ]
    agent_only = [
        key
        for key in keys
        if key in index
        and index[key].get("_status") not in VERIFIED_STATUSES
        and key not in unverified
    ]
    unsourced = unsourced_numbers(text)
    long_quotes = [
        quote[:60]
        for quote in QUOTATION.findall(text)
        if len(quote.split()) > MAX_QUOTE_WORDS
    ]
    missing_tables = sorted(
        set(TABLE_REFERENCE.findall(text)) - tables, key=int
    )
    missing_figures = sorted(
        set(FIGURE_REFERENCE.findall(text)) - figures,
        key=int,
    )
    problems = (
        len(unknown)
        + len(unverified)
        + len(unsourced)
        + len(long_quotes)
        + (len(missing_tables) + len(missing_figures) if strict else 0)
    )
    print(
        f"\n== {name}: {words} слів, цитувань {len(keys)}, проблем {problems}"
    )
    if unknown:
        print("  ! ключі НЕ в індексі:", unknown)
    if unverified:
        print("  ! ключі unverified (не цитувати):", unverified)
    if agent_only:
        print(
            "  ~ ключі agent-only (допустимо лише для норм. "
            "актів/вебресурсів/PMLR):",
            agent_only,
        )
    for numbers, beginning in unsourced[:15]:
        print(f"  ! числа без адреси {numbers}: «{beginning}…»")
    for quote in long_quotes:
        print("  ! цитата >15 слів:", quote)
    if missing_tables:
        print("  ~ посилання на неіснуючі таблиці:", missing_tables)
    if missing_figures:
        print(
            "  ~ посилання на неіснуючі рисунки (специфікації):",
            missing_figures,
        )
    return problems


def parse_args() -> argparse.Namespace:
    """Parses the command line.

    Returns:
        The repository root and the strictness switch.
    """
    parser = argparse.ArgumentParser(
        description="Checks the section drafts of the article."
    )
    parser.add_argument(
        "--root",
        default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        help="repository root (default: the parent of scripts/)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="count references to missing tables and figures as problems",
    )
    return parser.parse_args()


def main() -> None:
    """Checks every section draft and prints the total number of problems."""
    args = parse_args()
    article = os.path.join(args.root, "article")
    with open(
        os.path.join(args.root, "lit", "index.json"), encoding="utf-8"
    ) as handle:
        index = {record["key"]: record for record in json.load(handle)}
    tables = numbers_in_names(
        glob.glob(os.path.join(article, "tables", "T*_*.md"))
        + glob.glob(os.path.join(article, "tables", "preview", "T*_*.md")),
        "T",
    )
    figures = {
        number.lstrip("0")
        for number in numbers_in_names(
            glob.glob(os.path.join(article, "figures", "fig*.md")), "fig"
        )
    }
    total = 0
    for path in sorted(glob.glob(os.path.join(article, "sections", "*.md"))):
        total += check_section(path, index, tables, figures, args.strict)
    print(f"\nУсього проблем: {total}")


if __name__ == "__main__":
    main()
