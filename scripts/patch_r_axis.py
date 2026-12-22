"""Applies the codebook adjudication of the R axis to the coding records.

One-off migration of 2026-09-07 (see docs/codebook-adjudications.md). For
each listed source the script sets the adjudicated values in
lit/cards/<key>.json, records the adjudication in the "_adjudications" field
of that file, and appends a note to the reading card lit/cards/<key>.md.

A field that already holds the adjudicated value is left alone, so the
script can be repeated. It is kept as a record of how the coding records
were changed. A value that was revised after the adjudication would be set
back by a new run, so review the result with `git diff` before keeping it.

Usage:
    uv run python scripts/patch_r_axis.py
"""

import json
import os
from typing import Any

# The value expected before the change (None: any), the adjudicated value,
# and the reason.
Change = tuple[Any, Any, str]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARDS_DIR = os.path.join(ROOT, "lit", "cards")

# Changes by citation key and field. The reasons are written into the
# reading cards, which are in Ukrainian.
PATCHES: dict[str, dict[str, Change]] = {
    "you2019attentionxml": {
        "R": (
            1,
            2,
            (
                "PLT chain-rule факторизація (rubric R=2 приклад); текст:"
                " 'trains a single deep model for each level of a given PLT'"
            ),
        )
    },
    "yu2022pecos": {
        "R": (1, 2, "матчер індуковано кластерами — та сама PLT-факторизація")
    },
    "lin2024space": {"R": (1, 2, "та сама деревна лінійна PLT-модель")},
    "medini2019mach": {
        "R": (
            4,
            2,
            (
                "мета-мітки-бакети = логіка HOMER (R=2); count-min декодування"
                " — не 'ціль виводу'"
            ),
        )
    },
    "ye2024matchxml": {
        "R": (
            3,
            2,
            (
                "немає явного доданка втрат, зваженого деревом — лише"
                " факторизація рівнів"
            ),
        )
    },
    "molfetta2025feast": {
        "R": (
            3,
            1,
            (
                "d_hop формує розподіл НЕГАТИВІВ (Eq. 4-5), втрата MNR без"
                " структури (Eq. 6) — прецедент Slice"
            ),
        ),
        "uses_tree_distance": (
            True,
            False,
            "структурна відстань у семплюванні негативів, не в loss",
        ),
    },
    "xu2026improving": {
        "max_L": (
            4000,
            4130,
            "Appendix Table 3: по-датасетний вихід GO, максимум Seq=4130",
        ),
        "max_L_source": (None, "Appendix Table 3 (GO Seq)", "уточнено джерело"),
    },
    "siciliani2023cpv": {
        "uses_given_taxonomy": (
            False,
            True,
            (
                "оцінювання явно ієрархічне/префіксне (Tables 3-5), хоч"
                " тренування — ні (R=0 лишається)"
            ),
        )
    },
    "jain2016extreme": {
        "G": (
            "learned",
            "none",
            (
                "дерево розбиває ПРИКЛАДИ, не мітки — конвенція"
                " instance-partition (як dahiya2023ngame)"
            ),
        ),
        "R": (1, 0, "instance-partition ⇒ R=0 (структура міток відсутня)"),
        "coding_source": (
            "inferred",
            "stated",
            (
                "текст прямо: 'PfastXML was trained using propensity scored"
                " nDCG' (§7)"
            ),
        ),
    },
}


def update_fields(card: dict[str, Any], fields: dict[str, Change]) -> list[str]:
    """Sets the adjudicated values in a coding record.

    Args:
        card: Coding record; changed in place.
        fields: Changes by field name.

    Returns:
        One message per change; empty if nothing had to be changed.
    """
    changes = []
    for field, (expected, adjudicated, reason) in fields.items():
        current = card.get(field)
        if current == adjudicated:
            continue
        if expected is not None and current != expected:
            changes.append(
                f"  ! {field}: очікував {expected!r}, знайшов {current!r} —"
                f" застосовую {adjudicated!r} все одно ({reason})"
            )
        card[field] = adjudicated
        changes.append(
            f"  ~ {field}: {expected!r} -> {adjudicated!r} ({reason})"
        )
    return changes


def adjudication_note(fields: dict[str, Change]) -> str:
    """Builds the note appended to the reading card.

    Args:
        fields: Changes by field name.

    Returns:
        A Markdown block that lists every change with its reason.
    """
    return (
        "\n\n---\n**Кодекс-адюдикація 2026-09-07**"
        " (docs/codebook-adjudications.md):\n"
        + "\n".join(
            f"- {field}: {change[0]!r} → {change[1]!r} — {change[2]}"
            for field, change in fields.items()
        )
    )


def main() -> None:
    """Applies all adjudications and prints what was changed."""
    applied: list[str] = []
    skipped: list[str] = []
    for key, fields in PATCHES.items():
        record_path = os.path.join(CARDS_DIR, key + ".json")
        note_path = os.path.join(CARDS_DIR, key + ".md")
        if not os.path.exists(record_path):
            skipped.append(f"{key}: немає {record_path}")
            continue
        with open(record_path, encoding="utf-8") as handle:
            card = json.load(handle)
        changes = update_fields(card, fields)
        if not changes:
            skipped.append(f"{key}: уже застосовано")
            continue
        card.setdefault("_adjudications", []).append(
            {
                "date": "2026-09-07",
                "doc": "docs/codebook-adjudications.md",
                "fields": list(fields.keys()),
            }
        )
        with open(record_path, "w", encoding="utf-8") as handle:
            json.dump(card, handle, ensure_ascii=False, indent=1)
        if os.path.exists(note_path):
            with open(note_path, "a", encoding="utf-8") as handle:
                handle.write(adjudication_note(fields))
        applied.append(key)
        for change in changes:
            print(change)
        print(f"✓ {key}")
    print(f"\nЗастосовано: {len(applied)} ({', '.join(applied)})")
    if skipped:
        print(f"Пропущено: {len(skipped)}")
        for message in skipped:
            print(" ", message)


if __name__ == "__main__":
    main()
