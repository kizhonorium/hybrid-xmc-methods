"""Consolidates the literature search results into one index (gate 1).

Reads the immutable outputs of the search agents (lit/search/*.json), applies
the curation rules (lit/overrides.json) and the evidence-backed corrections
of the second search round (lit/corrections/*.json), merges duplicates,
checks every record against the arXiv API and Crossref, and writes
lit/index.json and bib/master.bib. A report is printed to standard output.

API answers are cached in lit/.verify-cache.json. With --no-network only the
cache is used, which reproduces the published index byte for byte.

Usage:
    uv run python scripts/consolidate_lit.py [--no-network] [--root PATH]

arXiv and Crossref ask automated clients to name a contact address. It is
read from the environment variable XMC_CONTACT_EMAIL.
"""

import argparse
from collections import Counter
import glob
import http.client
import json
import os
import re
import sys
import time
from typing import Any
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

# A record of the index: a search entry or a group of merged entries.
Record = dict[str, Any]

REQUIRED_FIELDS = (
    "key",
    "type",
    "title",
    "authors",
    "year",
    "venue",
    "verified_how",
    "description_uk",
    "relevance",
    "sections",
)
STOP_WORDS = frozenset(
    {
        "the",
        "of",
        "for",
        "and",
        "a",
        "an",
        "in",
        "on",
        "with",
        "to",
        "via",
        "using",
        "by",
        "from",
        "at",
    }
)
BIB_TYPES = (
    "article",
    "inproceedings",
    "misc",
    "techreport",
    "book",
    "online",
    "legal",
)
# A record without a relevance level ranks below every known level.
RELEVANCE_RANK: dict[str | None, int] = {
    "core": 0,
    "supporting": 1,
    "positioning": 2,
}

# Two titles describe the same work from this word overlap (Jaccard) on.
SAME_WORK_OVERLAP = 0.85
# An API title confirms a record from this word overlap (Jaccard) on.
TITLE_MATCH = 0.6
# Share of the words of a short API title found in the record title.
SUBSET_MATCH = 0.8
# Label-space sizes reported for one work agree within this factor.
MAX_L_TOLERANCE = 1.1
ARXIV_BATCH_SIZE = 40
EVIDENCE_PREVIEW_CHARS = 160
ERROR_PREVIEW_CHARS = 60

_CONTACT_EMAIL = os.environ.get("XMC_CONTACT_EMAIL")
USER_AGENT = (
    f"phd-xmc-survey/0.3 (mailto:{_CONTACT_EMAIL})"
    if _CONTACT_EMAIL
    else "phd-xmc-survey/0.3"
)

# Failures of a request to arXiv: transport errors and malformed XML.
_ARXIV_ERRORS = (OSError, http.client.HTTPException, ET.ParseError)
# Failures of a request to Crossref: transport errors and unexpected JSON.
_CROSSREF_ERRORS = (
    OSError,
    http.client.HTTPException,
    ValueError,
    LookupError,
    TypeError,
    AttributeError,
)


def normalize_title(title: str | None) -> str:
    """Reduces a title to lower-case words separated by single spaces.

    Args:
        title: Title as given by a source; may be missing.

    Returns:
        The title without punctuation, in lower case.
    """
    text = (title or "").lower()
    text = re.sub(r"[^a-z0-9а-яіїєґ ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_arxiv_id(value: object) -> str | None:
    """Extracts a bare arXiv identifier without version and file suffix.

    Args:
        value: Identifier, "arXiv:..." string or arxiv.org address.

    Returns:
        The identifier, or None if the value is empty.
    """
    if not value:
        return None
    text = re.sub(
        r"^(arxiv:|https?://arxiv\.org/(abs|pdf)/)",
        "",
        str(value).strip(),
        flags=re.IGNORECASE,
    )
    text = re.sub(r"v\d+$", "", text)
    text = re.sub(r"\.pdf$", "", text)
    return text or None


def normalize_doi(value: object) -> str | None:
    """Extracts a lower-case DOI without resolver prefix.

    Args:
        value: DOI, "doi:..." string or doi.org address.

    Returns:
        The DOI, or None if the value is empty.
    """
    if not value:
        return None
    text = re.sub(
        r"^(doi:|https?://(dx\.)?doi\.org/)", "", str(value).strip().lower()
    )
    return text or None


def section_sort_key(section: object) -> tuple[int, ...]:
    """Returns a key that orders section numbers such as "4.2" numerically.

    Args:
        section: Section label of the article.

    Returns:
        The numbers of the label; labels without numbers sort last.
    """
    numbers = re.findall(r"\d+", str(section))
    return tuple(int(number) for number in numbers) if numbers else (999,)


def jaccard(first: str | None, second: str | None) -> float:
    """Computes the Jaccard overlap of the words of two titles.

    Args:
        first: One title.
        second: The other title.

    Returns:
        A value between 0 and 1.
    """
    first_words = set(normalize_title(first).split())
    second_words = set(normalize_title(second).split())
    return len(first_words & second_words) / max(
        1, len(first_words | second_words)
    )


def subset_match(short: str | None, long: str | None) -> float:
    """Computes the share of significant words of one title found in another.

    Args:
        short: Title whose words are looked up (stop words are ignored).
        long: Title that is searched.

    Returns:
        A value between 0 and 1.
    """
    short_words = {
        word
        for word in normalize_title(short).split()
        if word not in STOP_WORDS and len(word) > 1
    }
    long_words = set(normalize_title(long).split())
    return len(short_words & long_words) / max(1, len(short_words))


def venue_overlap(container: str | None, venue: str | None) -> bool:
    """Tells whether two venue names share a significant word.

    Args:
        container: Container title reported by Crossref.
        venue: Venue stored in the record.

    Returns:
        True if at least one word longer than two letters is shared.
    """
    container_words = {
        word
        for word in normalize_title(container).split()
        if len(word) > 2 and word not in STOP_WORDS
    }
    venue_words = {
        word
        for word in normalize_title(venue).split()
        if len(word) > 2 and word not in STOP_WORDS
    }
    return len(container_words & venue_words) > 0


def to_int(value: object) -> int | None:
    """Converts a value such as "670,091" to an integer.

    Args:
        value: Number or its text form with spaces or commas.

    Returns:
        The integer, or None if the value is not a whole number.
    """
    try:
        return int(str(value).replace(",", "").replace(" ", ""))
    except ValueError:
        return None


def read_json(path: str) -> Any:
    """Reads a UTF-8 JSON file.

    Args:
        path: File to read.

    Returns:
        The parsed content.
    """
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def load_search_results(root: str) -> tuple[list[Record], list[str]]:
    """Loads all search outputs and normalizes their identifiers.

    Args:
        root: Repository root.

    Returns:
        The entries of all search directions and the schema errors found.
    """
    entries: list[Record] = []
    errors: list[str] = []
    pattern = os.path.join(root, "lit", "search", "*.json")
    for path in sorted(glob.glob(pattern)):
        direction = os.path.basename(path)[:-5]
        try:
            data = read_json(path)
        except (OSError, ValueError) as error:
            errors.append(f"{direction}: не парситься — {error}")
            continue
        if isinstance(data, dict) and "entries" in data:
            data = data["entries"]
        if not isinstance(data, list):
            errors.append(f"{direction}: корінь не масив")
            continue
        for position, entry in enumerate(data):
            if not isinstance(entry, dict):
                errors.append(f"{direction}[{position}]: не об'єкт")
                continue
            missing = [
                field
                for field in REQUIRED_FIELDS
                if field not in entry or entry[field] in (None, "", [])
            ]
            if missing:
                errors.append(
                    f"{direction}[{position}] {entry.get('key', '?')}: "
                    f"бракує {missing}"
                )
            entry["_dir"] = direction
            entry["arxiv_id"] = normalize_arxiv_id(entry.get("arxiv_id"))
            entry["doi"] = normalize_doi(entry.get("doi"))
            entry["sections"] = [str(x) for x in (entry.get("sections") or [])]
            entry["year"] = to_int(entry.get("year")) or entry.get("year")
            entries.append(entry)
    return entries, errors


def _find_duplicate(
    entry: Record,
    groups: list[Record],
    index: dict[tuple[str, str], int],
) -> int | None:
    """Finds the group that describes the same work as an entry.

    Args:
        entry: Search entry.
        groups: Groups built so far.
        index: Position of a group by arXiv identifier, DOI or title.

    Returns:
        The position of the matching group, or None for a new work.
    """
    for field in ("arxiv_id", "doi"):
        if entry.get(field) and (field, entry[field]) in index:
            return index[(field, entry[field])]
    title = normalize_title(entry.get("title"))
    if title and ("t", title) in index:
        return index[("t", title)]
    for position, group in enumerate(groups):
        year_gap = abs(
            (to_int(group.get("year")) or 0) - (to_int(entry.get("year")) or 0)
        )
        if (
            jaccard(group["title"], entry.get("title")) >= SAME_WORK_OVERLAP
            and year_gap <= 1
        ):
            return position
    return None


def _start_group(
    entry: Record, hint: Record | None, candidate: Record | None
) -> Record:
    """Creates a group from the first entry of a work.

    Args:
        entry: Search entry.
        hint: Coding of the entry by the scheme, if the agent gave one.
        candidate: Label-space size reported by the entry, if any.

    Returns:
        The new group.
    """
    group = dict(entry)
    group["_dirs"] = [entry["_dir"]]
    group["_merged_keys"] = [entry["key"]]
    group["sections"] = list(entry.get("sections") or [])
    group["axes"] = list(entry.get("axes") or [])
    group["taxonomy_hints"] = [hint] if hint else []
    group["max_L_candidates"] = [candidate] if candidate else []
    group.pop("taxonomy_hint", None)
    return group


def _extend_group(
    group: Record, entry: Record, hint: Record | None, candidate: Record | None
) -> None:
    """Merges a further entry of the same work into its group.

    Args:
        group: Group of the work; changed in place.
        entry: Search entry.
        hint: Coding of the entry by the scheme, if the agent gave one.
        candidate: Label-space size reported by the entry, if any.
    """
    group["_dirs"].append(entry["_dir"])
    group["_merged_keys"].append(entry["key"])
    if hint:
        group["taxonomy_hints"].append(hint)
    if candidate:
        group["max_L_candidates"].append(candidate)
    for field in ("arxiv_id", "doi", "url", "pdf_url", "abstract"):
        if not group.get(field) and entry.get(field):
            group[field] = entry[field]
    if (
        entry.get("verified_how", "unverified") != "unverified"
        and group.get("verified_how", "unverified") == "unverified"
    ):
        group["verified_how"] = entry["verified_how"]
    if len(entry.get("description_uk") or "") > len(
        group.get("description_uk") or ""
    ):
        group["description_uk"] = entry["description_uk"]
    group["sections"] = sorted(
        set(group["sections"]) | set(entry.get("sections") or []),
        key=section_sort_key,
    )
    group["axes"] = sorted(set(group["axes"]) | set(entry.get("axes") or []))
    if RELEVANCE_RANK.get(entry.get("relevance"), 9) < RELEVANCE_RANK.get(
        group.get("relevance"), 9
    ):
        group["relevance"] = entry["relevance"]
    group["notes"] = (
        (group.get("notes") or "")
        + " || ["
        + entry["_dir"]
        + "] "
        + (entry.get("notes") or "")
    ).strip(" |")


def _settle_label_space_size(group: Record) -> None:
    """Chooses one label-space size for a group or records a conflict.

    The largest candidate is kept when all candidates agree within 10 %;
    otherwise the value stays empty and the conflict is described.

    Args:
        group: Group of merged entries; changed in place.
    """
    candidates = group["max_L_candidates"]
    values = [item["value"] for item in candidates if item["value"]]
    if values:
        low, high = min(values), max(values)
        if high <= low * MAX_L_TOLERANCE:
            group["max_L"] = high
            group["max_L_source"] = "; ".join(
                sorted({str(item["source"]) for item in candidates})
            )
        else:
            group["max_L"] = None
            group["max_L_source"] = "CONFLICT: " + ", ".join(
                f"{item['dir']}={item['value']}" for item in candidates
            )
    else:
        group["max_L"] = None
        group["max_L_source"] = None


def merge(entries: list[Record]) -> list[Record]:
    """Merges entries that describe the same work.

    Two entries are the same work if they share an arXiv identifier, a DOI or
    a normalized title, or if their titles overlap strongly and their years
    differ by at most one.

    Args:
        entries: Entries of all search directions.

    Returns:
        One group per work, in the order of first appearance.
    """
    groups: list[Record] = []
    index: dict[tuple[str, str], int] = {}
    for entry in entries:
        position = _find_duplicate(entry, groups, index)
        hint = (
            {"dir": entry["_dir"], "hint": entry.get("taxonomy_hint")}
            if entry.get("taxonomy_hint")
            else None
        )
        candidate = (
            {
                "dir": entry["_dir"],
                "value": to_int(entry.get("max_L")),
                "source": entry.get("max_L_source"),
            }
            if to_int(entry.get("max_L"))
            else None
        )
        if position is None:
            group = _start_group(entry, hint, candidate)
            groups.append(group)
            position = len(groups) - 1
        else:
            group = groups[position]
            _extend_group(group, entry, hint, candidate)
        for field in ("arxiv_id", "doi"):
            if group.get(field):
                index[(field, group[field])] = position
        index[("t", normalize_title(group.get("title")))] = position
    for group in groups:
        _settle_label_space_size(group)
        hints = [
            json.dumps(item["hint"], sort_keys=True, ensure_ascii=False)
            for item in group["taxonomy_hints"]
            if item.get("hint")
        ]
        group["taxonomy_conflict"] = len(set(hints)) > 1
    return groups


def find_group(groups: list[Record], reference: object) -> Record | None:
    """Finds a group by a reference used in overrides and corrections.

    Args:
        groups: All groups.
        reference: "arxiv:<id>", "doi:<doi>", "key:<key>" or a bare key.

    Returns:
        The group, or None if nothing matches.
    """
    ref = str(reference)
    if ref.startswith("arxiv:"):
        arxiv_id = normalize_arxiv_id(ref[6:])
        return next(
            (g for g in groups if g.get("arxiv_id") == arxiv_id),
            None,
        )
    if ref.startswith("doi:"):
        doi = normalize_doi(ref[4:])
        return next((g for g in groups if g.get("doi") == doi), None)
    if ref.startswith("key:"):
        ref = ref[4:]
    return next(
        (
            g
            for g in groups
            if g["key"] == ref or ref in g.get("_merged_keys", [])
        ),
        None,
    )


def _apply_patch(group: Record, patch: Record, provenance: str) -> None:
    """Applies field changes to a group and records where they came from.

    Args:
        group: Group to change in place.
        patch: New values by field name; some names are commands
            ("sections_add", "notes_add", "drop", "alias_of").
        provenance: Source of the change, stored with the group.
    """
    for field, value in patch.items():
        if field == "sections_add":
            group["sections"] = sorted(
                set(group["sections"]) | set(map(str, value)),
                key=section_sort_key,
            )
        elif field == "notes_add":
            group["notes"] = (
                (group.get("notes") or "") + " || " + str(value)
            ).strip(" |")
        elif field == "drop":
            group["_drop"] = bool(value)
        elif field == "alias_of":
            group["_drop"] = True
            group["_alias_of"] = value
        elif field == "arxiv_id":
            group["arxiv_id"] = normalize_arxiv_id(value)
        elif field == "doi":
            group["doi"] = normalize_doi(value)
        elif field == "max_L":
            group["max_L"] = to_int(value)
        else:
            group[field] = value
        group.setdefault("_corrections", []).append(
            {"field": field, "value": value, "prov": provenance}
        )


def _apply_overrides(groups: list[Record], root: str, log: list[str]) -> None:
    """Applies the curation rules of lit/overrides.json.

    Args:
        groups: All groups; changed in place.
        root: Repository root.
        log: Messages for the report; extended in place.
    """
    path = os.path.join(root, "lit", "overrides.json")
    if not os.path.exists(path):
        return
    overrides = read_json(path)
    for direction, rule in (overrides.get("by_dir") or {}).items():
        for group in groups:
            if direction not in group["_dirs"]:
                continue
            for source, additions in (rule.get("sections_map") or {}).items():
                if source in group["sections"]:
                    group["sections"] = sorted(
                        set(group["sections"]) | set(additions),
                        key=section_sort_key,
                    )
    for reference, patch in (overrides.get("by_id") or {}).items():
        target = find_group(groups, reference)
        if not target:
            log.append(f"override: не знайдено {reference}")
            continue
        _apply_patch(target, patch, "overrides.json")


def _correction_reference(correction: Record) -> str:
    """Returns the reference of the record a correction applies to.

    Args:
        correction: One item of a corrections file.

    Returns:
        The explicit reference, or one built from the identifiers given.
    """
    if correction.get("ref"):
        return str(correction["ref"])
    if correction.get("arxiv_id"):
        return "arxiv:" + str(correction["arxiv_id"])
    if correction.get("doi"):
        return "doi:" + str(correction["doi"])
    return "key:" + str(correction.get("key"))


def _apply_corrections(groups: list[Record], root: str, log: list[str]) -> None:
    """Applies the corrections of lit/corrections/*.json.

    Corrections with low confidence are skipped.

    Args:
        groups: All groups; changed in place.
        root: Repository root.
        log: Messages for the report; extended in place.
    """
    applied = 0
    pattern = os.path.join(root, "lit", "corrections", "*.json")
    for path in sorted(glob.glob(pattern)):
        name = os.path.basename(path)
        try:
            items = read_json(path)
        except (OSError, ValueError) as error:
            log.append(f"corrections {name}: не парситься — {error}")
            continue
        for correction in items if isinstance(items, list) else []:
            if str(correction.get("confidence", "high")).lower() == "low":
                continue
            reference = _correction_reference(correction)
            group = find_group(groups, reference)
            if not group:
                log.append(f"correction: не знайдено {reference} ({name})")
                continue
            evidence = str(correction.get("evidence", ""))
            _apply_patch(
                group,
                {correction["field"]: correction["value"]},
                name + " :: " + evidence[:EVIDENCE_PREVIEW_CHARS],
            )
            applied += 1
    if applied:
        log.append(f"застосовано виправлень: {applied}")


def _resolve_dropped(groups: list[Record], log: list[str]) -> None:
    """Removes dropped groups and folds aliases into their targets.

    A group marked as an alias is removed only when its target exists as a
    separate group; otherwise the record is kept and reported, so that real
    content is never deleted silently.

    Args:
        groups: All groups; changed in place.
        log: Messages for the report; extended in place.
    """
    for group in [g for g in groups if g.get("_drop")]:
        target = (
            find_group(groups, group["_alias_of"])
            if group.get("_alias_of")
            else None
        )
        if target and target is not group:
            target["_dirs"] += group["_dirs"]
            target["_merged_keys"] += group["_merged_keys"]
            target.setdefault("aliases", []).append(
                {
                    "key": group["key"],
                    "title": group["title"],
                    "venue": group.get("venue"),
                    "doi": group.get("doi"),
                    "arxiv_id": group.get("arxiv_id"),
                }
            )
            target["sections"] = sorted(
                set(target["sections"]) | set(group["sections"]),
                key=section_sort_key,
            )
            groups.remove(group)
        elif group.get("_alias_of"):
            log.append(
                f"alias_of target не знайдено окремо для {group['key']} -> "
                f"{group['_alias_of']!r} (лишаю запис, не видаляю)"
            )
        else:
            # An explicit "drop" without an alias is an intended removal.
            groups.remove(group)


def apply_overlays(
    groups: list[Record], root: str, log: list[str]
) -> list[Record]:
    """Applies overrides and corrections, then resolves drops and aliases.

    Args:
        groups: All groups; changed in place.
        root: Repository root.
        log: Messages for the report; extended in place.

    Returns:
        The same list of groups.
    """
    _apply_overrides(groups, root, log)
    _apply_corrections(groups, root, log)
    _resolve_dropped(groups, log)
    return groups


def http_get(url: str, timeout: float = 30) -> str:
    """Downloads a text resource.

    Args:
        url: Address to request.
        timeout: Time limit in seconds.

    Returns:
        The response body decoded as UTF-8.
    """
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body: bytes = response.read()
    return body.decode("utf-8", "replace")


def _fetch_arxiv_batch(batch: list[str], cache: Record) -> None:
    """Requests the metadata of a batch of arXiv identifiers.

    Args:
        batch: arXiv identifiers.
        cache: Verification cache; receives one item per identifier.
    """
    xml = http_get(
        "https://export.arxiv.org/api/query?id_list="
        + ",".join(batch)
        + "&max_results="
        + str(len(batch))
    )
    namespaces = {"a": "http://www.w3.org/2005/Atom"}
    seen = set()
    for item in ET.fromstring(xml).findall("a:entry", namespaces):
        address = item.findtext("a:id", default="", namespaces=namespaces)
        arxiv_id = (
            normalize_arxiv_id(address.split("/abs/")[-1])
            if "/abs/" in address
            else None
        )
        title = re.sub(
            r"\s+",
            " ",
            item.findtext("a:title", default="", namespaces=namespaces),
        ).strip()
        if arxiv_id:
            published = item.findtext(
                "a:published", default="", namespaces=namespaces
            )
            cache["arxiv:" + arxiv_id] = {
                "title": title,
                "year": published[:4],
            }
            seen.add(arxiv_id)
    for arxiv_id in batch:
        if arxiv_id not in seen:
            cache["arxiv:" + arxiv_id] = {"missing": True}


def verify_arxiv(
    groups: list[Record], cache: Record, sleep: float = 3.0, retries: int = 4
) -> None:
    """Checks the titles of records with arXiv identifiers against the API.

    Args:
        groups: All groups; each one with an identifier receives "_script"
            and "_ok".
        cache: Verification cache; extended in place.
        sleep: Pause between requests in seconds.
        retries: Attempts per batch.
    """
    identifiers = sorted(
        {
            group["arxiv_id"]
            for group in groups
            if group.get("arxiv_id")
            and ("arxiv:" + group["arxiv_id"]) not in cache
        }
    )
    failed: set[str] = set()
    for start in range(0, len(identifiers), ARXIV_BATCH_SIZE):
        batch = identifiers[start : start + ARXIV_BATCH_SIZE]
        done = False
        for attempt in range(retries):
            try:
                _fetch_arxiv_batch(batch, cache)
                done = True
                break
            except _ARXIV_ERRORS as error:
                wait = sleep * (2**attempt) + 5
                print(
                    f"  [arxiv] пакет {start // ARXIV_BATCH_SIZE}, спроба "
                    f"{attempt + 1}/{retries}: "
                    f"{str(error)[:ERROR_PREVIEW_CHARS]} — чекаю {wait:.0f}s",
                    file=sys.stderr,
                )
                time.sleep(wait)
        if not done:
            failed.update(batch)
        time.sleep(sleep)
    for group in groups:
        arxiv_id = group.get("arxiv_id")
        if not arxiv_id:
            continue
        cached = cache.get("arxiv:" + arxiv_id)
        if cached and not cached.get("missing"):
            score = jaccard(cached["title"], group["title"])
            group["_script"] = {
                "arxiv": {
                    "title": cached["title"],
                    "year": cached["year"],
                    "match": round(score, 2),
                }
            }
            group["_ok"] = score >= TITLE_MATCH
        elif cached and cached.get("missing"):
            group["_script"] = {"arxiv": "NOT FOUND"}
            group["_ok"] = False
        else:
            group["_script"] = {"arxiv": "API ERROR — перезапустити"}
            group["_ok"] = None
    if failed:
        print(
            f"  [arxiv] API відмовив для {len(failed)} ID — статус невідомий, "
            "перезапустіть пізніше",
            file=sys.stderr,
        )


def _crossref_match(cached: Record, group: Record) -> tuple[float, float, str]:
    """Compares a Crossref answer with a record.

    Args:
        cached: Cached Crossref answer with title, year and container.
        group: Record to check.

    Returns:
        The title overlap, the subset overlap and the level of the match:
        "strong" (titles agree), "doi-year" (only the year agrees and either
        the venue shares a word or the title is not in Latin script) or
        "none".
    """
    score = jaccard(cached["title"], group["title"])
    subset = subset_match(cached["title"], group["title"])
    year_ok = (
        cached["year"] is not None
        and abs(int(cached["year"]) - (to_int(group.get("year")) or 0)) <= 1
    )
    if score >= TITLE_MATCH or (subset >= SUBSET_MATCH and year_ok):
        return score, subset, "strong"
    if year_ok and (
        venue_overlap(cached["container"], group.get("venue", ""))
        or not re.search(r"[a-z]", normalize_title(group["title"]))
    ):
        return score, subset, "doi-year"
    return score, subset, "none"


def _fetch_crossref(doi: str) -> Record:
    """Requests the metadata of a DOI from Crossref.

    Args:
        doi: DOI to look up.

    Returns:
        Title, year and container title, or an "error" item on failure.
    """
    try:
        message = json.loads(
            http_get(
                "https://api.crossref.org/works/" + urllib.parse.quote(doi)
            )
        )["message"]
        return {
            "title": (message.get("title") or [""])[0],
            "year": (message.get("issued", {}).get("date-parts") or [[None]])[
                0
            ][0],
            "container": (message.get("container-title") or [""])[0],
        }
    except _CROSSREF_ERRORS as error:
        return {"error": str(error)[:ERROR_PREVIEW_CHARS]}


def verify_crossref(
    groups: list[Record], cache: Record, sleep: float = 1.0
) -> None:
    """Checks records with a DOI that arXiv did not confirm against Crossref.

    Args:
        groups: All groups; checked ones receive "_script" and "_ok".
        cache: Verification cache; extended in place.
        sleep: Pause after each request in seconds.
    """
    for group in groups:
        doi = group.get("doi")
        if not doi or group.get("_ok") is True:
            continue
        cache_key = "doi:" + doi
        if cache_key not in cache:
            cache[cache_key] = _fetch_crossref(doi)
            time.sleep(sleep)
        cached = cache[cache_key]
        if cached.get("error"):
            group.setdefault("_script", {})["crossref"] = (
                "ERROR " + cached["error"]
            )
            continue
        score, subset, level = _crossref_match(cached, group)
        group.setdefault("_script", {})["crossref"] = {
            "title": cached["title"],
            "year": cached["year"],
            "match": round(score, 2),
            "subset": round(subset, 2),
            "container": cached["container"],
            "level": level,
        }
        if level == "strong":
            group["_ok"] = True
        elif level == "doi-year" and not group.get("_ok"):
            group["_ok"] = "weak"


def verify_from_cache(groups: list[Record], cache: Record) -> None:
    """Repeats the verification using only cached API answers.

    Args:
        groups: All groups; confirmed ones receive "_ok".
        cache: Verification cache.
    """
    for group in groups:
        cached = (
            cache.get("arxiv:" + group["arxiv_id"])
            if group.get("arxiv_id")
            else None
        )
        if cached and not cached.get("missing"):
            group["_ok"] = (
                jaccard(cached["title"], group["title"]) >= TITLE_MATCH
            )
            group["_script"] = {"arxiv": "cache"}
        if (
            group.get("_ok") is not True
            and group.get("doi")
            and cache.get("doi:" + group["doi"])
            and not cache["doi:" + group["doi"]].get("error")
        ):
            _, _, level = _crossref_match(cache["doi:" + group["doi"]], group)
            if level == "strong":
                group["_ok"] = True
            elif level == "doi-year" and not group.get("_ok"):
                group["_ok"] = "weak"


def assign_keys_and_statuses(groups: list[Record]) -> None:
    """Makes citation keys unique and sets the verification status.

    A repeated key receives a letter suffix ("a" for the second use). The
    status combines the check of this script with the check reported by the
    search agent.

    Args:
        groups: All groups; changed in place.
    """
    seen: Counter[str] = Counter()
    for group in groups:
        seen[group["key"]] += 1
        uses = seen[group["key"]]
        if uses > 1:
            group["key"] = f"{group['key']}{chr(ord('a') + uses - 2)}"
        by_agent = group.get("verified_how", "unverified") != "unverified"
        confirmed = group.get("_ok")
        if confirmed is True:
            group["_status"] = "verified" if by_agent else "script-verified"
        elif confirmed == "weak":
            group["_status"] = (
                "verified-doi-year" if by_agent else "doi-year-only"
            )
        else:
            group["_status"] = "agent-only" if by_agent else "unverified"


def escape_bibtex(value: object) -> str:
    """Escapes the characters that are special in BibTeX field values.

    Args:
        value: Field value; None gives an empty string.

    Returns:
        The escaped text.
    """
    return re.sub(r"([&%$#_])", r"\\\1", str(value or ""))


def to_bibtex(group: Record) -> str:
    """Renders a record as a BibTeX entry.

    Internal metadata goes into a comment above the entry and not into the
    "note" field, because some bibliography styles print that field.

    Args:
        group: Record with its final key and status.

    Returns:
        The entry text ending with a newline.
    """
    kind = group.get("type", "misc")
    kind = kind if kind in BIB_TYPES else "misc"
    entry_type = {"online": "misc", "legal": "misc"}.get(kind, kind)
    fields = {
        "title": "{" + escape_bibtex(group["title"]) + "}",
        "author": " and ".join(
            escape_bibtex(author) for author in group.get("authors") or []
        ),
        "year": str(group.get("year", "")),
    }
    venue = escape_bibtex(group.get("venue") or "")
    if entry_type == "article":
        fields["journal"] = venue
    elif entry_type == "inproceedings":
        fields["booktitle"] = venue
    elif entry_type == "book":
        fields["publisher"] = venue
    else:
        fields["howpublished"] = venue
    if group.get("doi"):
        fields["doi"] = group["doi"]
    if group.get("url"):
        fields["url"] = group["url"]
    if group.get("arxiv_id"):
        fields["eprint"] = group["arxiv_id"]
        fields["archiveprefix"] = "arXiv"
    meta = (
        "% status: "
        + group["_status"]
        + "; dirs: "
        + ",".join(sorted(set(group["_dirs"])))
    )
    body = ",\n".join(
        f"  {name} = {{{value}}}" if name != "title" else f"  {name} = {value}"
        for name, value in fields.items()
        if value
    )
    return f"{meta}\n@{entry_type}{{{group['key']},\n{body}\n}}\n"


def write_atomically(path: str, text: str) -> None:
    """Writes a text file through a temporary file and a rename.

    Args:
        path: File to write.
        text: New content.
    """
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.replace(temporary, path)


def print_report(groups: list[Record], no_network: bool) -> None:
    """Prints the summary of the consolidated index.

    Args:
        groups: All groups with their final statuses.
        no_network: Whether the run used only the cache.
    """
    print("Статуси:", dict(Counter(group["_status"] for group in groups)))
    unchecked = (
        0
        if no_network
        else sum(
            1
            for group in groups
            if group.get("_ok") is None and group.get("arxiv_id")
        )
    )
    if unchecked:
        print(
            f"УВАГА: {unchecked} arXiv-записів не перевірено через відмову "
            "API — перезапустіть скрипт"
        )
    print(
        "За напрямами (унікальних):",
        dict(
            Counter(
                direction
                for group in groups
                for direction in set(group["_dirs"])
            )
        ),
    )
    print(
        "За релевантністю:",
        dict(Counter(group.get("relevance") for group in groups)),
    )
    print(
        "Конфлікти кодування ⟨P,G,R,W,M⟩:",
        sum(1 for group in groups if group.get("taxonomy_conflict")),
        "; конфлікти max_L:",
        sum(
            1
            for group in groups
            if str(group.get("max_L_source") or "").startswith("CONFLICT")
        ),
    )
    sections = Counter(
        section for group in groups for section in group.get("sections") or []
    )
    print(
        "За секціями:",
        dict(
            sorted(sections.items(), key=lambda item: section_sort_key(item[0]))
        ),
    )
    unconfirmed = [
        group
        for group in groups
        if group["_status"] in ("unverified", "agent-only", "doi-year-only")
    ]
    if unconfirmed:
        print(
            f"\nБЕЗ СКРИПТОВОГО ПІДТВЕРДЖЕННЯ ({len(unconfirmed)}; без "
            "arXiv/DOI або API не збігся):"
        )
        for group in unconfirmed[:80]:
            print(
                f"  - {group['key']} | {group['title'][:70]} | "
                f"{str(group.get('venue', ''))[:30]} | "
                f"{group.get('_script', '')}"
            )


def write_outputs(groups: list[Record], root: str) -> None:
    """Writes lit/index.json and bib/master.bib.

    Args:
        groups: All groups with their final keys and statuses.
        root: Repository root.
    """
    index_path = os.path.join(root, "lit", "index.json")
    bib_path = os.path.join(root, "bib", "master.bib")
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    os.makedirs(os.path.dirname(bib_path), exist_ok=True)
    write_atomically(
        index_path, json.dumps(groups, ensure_ascii=False, indent=2)
    )
    write_atomically(
        bib_path,
        "% master.bib — згенеровано scripts/consolidate_lit.py; "
        "не редагувати вручну\n\n"
        + "".join(
            to_bibtex(group) + "\n"
            for group in sorted(groups, key=lambda item: item["key"])
        ),
    )
    print(f"\nЗаписано: {index_path} ({len(groups)}), {bib_path}")


def parse_args() -> argparse.Namespace:
    """Parses the command line.

    Returns:
        The repository root and the network switch.
    """
    parser = argparse.ArgumentParser(
        description="Consolidates the literature search results."
    )
    parser.add_argument(
        "--root",
        default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        help="repository root (default: the parent of scripts/)",
    )
    parser.add_argument(
        "--no-network",
        action="store_true",
        help="verify from the cache only, without API requests",
    )
    return parser.parse_args()


def main() -> None:
    """Runs the consolidation and prints its report."""
    args = parse_args()
    cache_path = os.path.join(args.root, "lit", ".verify-cache.json")
    cache: Record = read_json(cache_path) if os.path.exists(cache_path) else {}
    entries, errors = load_search_results(args.root)
    log: list[str] = []
    print(
        f"Прочитано записів: {len(entries)} з "
        f"{len({entry['_dir'] for entry in entries})} файлів; "
        f"помилок схеми: {len(errors)}"
    )
    for error in errors[:40]:
        print("  !", error)
    groups = merge(entries)
    merged_count = len(groups)
    groups = apply_overlays(groups, args.root, log)
    print(
        f"Після дедуплікації: {merged_count} унікальних "
        f"(злито {len(entries) - merged_count}); "
        f"після overlays: {len(groups)}"
    )
    for message in log:
        print("  ~", message)
    if args.no_network:
        verify_from_cache(groups, cache)
    else:
        print("Верифікація arXiv API…")
        verify_arxiv(groups, cache)
        print("Верифікація Crossref…")
        verify_crossref(groups, cache)
        write_atomically(
            cache_path, json.dumps(cache, ensure_ascii=False, indent=1)
        )
    assign_keys_and_statuses(groups)
    print_report(groups, args.no_network)
    write_outputs(groups, args.root)


if __name__ == "__main__":
    main()
