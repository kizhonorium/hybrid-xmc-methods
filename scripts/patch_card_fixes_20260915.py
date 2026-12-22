"""Applies the card fixes found by the verification of reading wave B.

One-off migration of 2026-09-15, kept as a record of how the reading cards
(lit/cards/<key>.md) and coding records (lit/cards/<key>.json) were changed:

- quotations longer than 15 words are cut to a verbatim part of at most 15
  words (28 quotations);
- three quotations that turned out to be paraphrases (no full text to check
  them against) are moved from "quotes" to "notes" without quotation marks;
- one misquoted word is corrected (huang2021balancing);
- one value outside the scheme is cleared (tian2025hybrid, axis M);
- one value of axis P is recoded for consistency (liu2005support).

Every change is recorded in the "_adjustments" field of the coding record.
Changes that are already in place are skipped, so the script can be
repeated.

The list of quotation cuts was a working file that is not preserved; the
cuts themselves are recorded in the "_adjustments" fields (type
"quote_trim_15w"). To repeat that step, pass a JSON file with a list of
[key, old text, new text] triples:

Usage:
    uv run python scripts/patch_card_fixes_20260915.py [--trims FILE]
"""

import argparse
from collections.abc import Sequence
import json
import os
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARDS_DIR = os.path.join(ROOT, "lit", "cards")
ADJUSTMENT_DATE = "2026-09-15"

PARAPHRASED_KEYS = ("tagami2017annexml", "liu2017xmlcnn", "jain2023renee")
MISQUOTED = "the core idea of these balancing methods is to reweight BCE"
VERBATIM = "the main idea of these balancing methods is to reweight BCE"

# The notes below are written into the coding records, which are in
# Ukrainian.
PARAPHRASE_NOTE = (
    " || [2026-09-15 verify] Парафраз(и), не дослівна цитата (немає"
    " повного тексту для звірки), перенесено з quotes: "
)
MODALITY_NOTE = (
    " || [2026-09-15 verify] M='other (audio)' поза дозволеним"
    " переліком рубрики"
    " {text,image,cross-modal-in-domain,cross-domain} — датасети"
    " аудіо-природи (OrchideaSOL); поле встановлено null, метод"
    " виключається зі стовпця M у T6, лишається в T7/T8 за іншими"
    " осями."
)
PARTITION_NOTE = (
    " || [2026-09-15 verify] Перекодовано disjoint->none: задана"
    " таксономія використана ЛИШЕ для top-down маршрутизації"
    " (pachinko-подібно), метод НЕ будує власного розбиття міток —"
    " корпусна конвенція для ВСІХ given-taxonomy-only методів у"
    " вибірці (zhou2020hiagm, chen2021himatch, zhu2023hitin,"
    " mao2019hilap, peng2021hierarchical, gopal2013recursive,"
    " cesabianchi2006incremental, kiritchenko2005/2006,"
    " cai2004hierarchical, xue2008deep) — P=none. Аргумент 'each"
    " category has exactly one parent' застосовний до кожного"
    " given-taxonomy дерева і не є підставою для P=disjoint (сам"
    " silla2011survey: 'framework has no axis for label-space"
    " partitioning because the hierarchy is always given')."
)


def load_card(key: str) -> dict[str, Any]:
    """Reads the coding record of a source.

    Args:
        key: Citation key.

    Returns:
        The coding record.
    """
    path = os.path.join(CARDS_DIR, key + ".json")
    with open(path, encoding="utf-8") as handle:
        card: dict[str, Any] = json.load(handle)
    return card


def save_card(key: str, card: dict[str, Any]) -> None:
    """Writes the coding record of a source.

    Args:
        key: Citation key.
        card: Coding record.
    """
    path = os.path.join(CARDS_DIR, key + ".json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(card, handle, ensure_ascii=False, indent=1)


def reading_card_path(key: str) -> str:
    """Returns the path of the Markdown reading card of a source.

    Args:
        key: Citation key.

    Returns:
        The path; the file may be absent.
    """
    return os.path.join(CARDS_DIR, key + ".md")


def read_text(path: str) -> str:
    """Reads a UTF-8 text file.

    Args:
        path: File to read.

    Returns:
        The file content.
    """
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def write_text(path: str, text: str) -> None:
    """Writes a UTF-8 text file.

    Args:
        path: File to write.
        text: New content.
    """
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def record_adjustment(card: dict[str, Any], kind: str, **details: Any) -> None:
    """Appends an entry to the adjustment log of a coding record.

    Args:
        card: Coding record; changed in place.
        kind: Type of the adjustment.
        **details: Further fields of the entry.
    """
    card.setdefault("_adjustments", []).append(
        {"date": ADJUSTMENT_DATE, "type": kind, **details}
    )


def apply_quote_trims(trims: Sequence[Sequence[str]]) -> None:
    """Replaces over-long quotations by their shortened versions.

    Args:
        trims: Triples of citation key, old quotation and new quotation.
    """
    touched: dict[str, int] = {}
    for key, old, new in trims:
        card = load_card(key)
        found = False
        for quote in card.get("quotes") or []:
            if quote.get("text") == old:
                quote["text"] = new
                found = True
        if found:
            record_adjustment(card, "quote_trim_15w", old=old, new=new)
            save_card(key, card)
            touched[key] = touched.get(key, 0) + 1
        else:
            print(
                f"  ! {key}: старий текст цитати не знайдено в .json"
                f" (пропущено) — {old[:50]}..."
            )
        path = reading_card_path(key)
        if os.path.exists(path):
            text = read_text(path)
            if old in text:
                write_text(path, text.replace(old, new))
            elif new not in text:
                print(
                    f"  ~ {key}: .md не містить ні старого, ні нового тексту"
                    " (перевір вручну)"
                )
    print(
        f"Обрізано цитат (json): {sum(touched.values())} у {len(touched)}"
        " картках"
    )


def move_paraphrases_to_notes() -> None:
    """Moves paraphrases from the quotations to the notes of three cards."""
    for key in PARAPHRASED_KEYS:
        card = load_card(key)
        quotes = card.get("quotes") or []
        if not quotes:
            print(f"  = {key}: quotes вже порожній (пропущено)")
            continue
        moved = "; ".join(
            f"«{quote['text']}» ({quote.get('loc', '')})" for quote in quotes
        )
        card["notes"] = (
            (card.get("notes") or "") + PARAPHRASE_NOTE + moved
        ).strip(" |")
        card["quotes"] = []
        record_adjustment(card, "quote_to_paraphrase_note", moved=moved)
        save_card(key, card)
        path = reading_card_path(key)
        if os.path.exists(path):
            text = read_text(path)
            for quote in quotes:
                quoted = f"«{quote['text']}»"
                if quoted in text:
                    text = text.replace(
                        quoted,
                        f"{quote['text']} (парафраз, не дослівно —"
                        f" {quote.get('loc', '')})",
                    )
            write_text(path, text)
    print(
        "Парафрази перенесено в notes: tagami2017annexml, liu2017xmlcnn,"
        " jain2023renee"
    )


def fix_misquoted_word() -> None:
    """Restores the wording of the source in a quotation of one card."""
    key = "huang2021balancing"
    card = load_card(key)
    fixed = False
    for quote in card.get("quotes") or []:
        if MISQUOTED in quote.get("text", ""):
            quote["text"] = quote["text"].replace(MISQUOTED, VERBATIM)
            fixed = True
    if not fixed:
        print("  = huang2021balancing: вже виправлено або не знайдено")
        return
    record_adjustment(
        card,
        "verbatim_fix",
        note=(
            "'core idea' -> 'main idea' (джерело: 'The main idea...', §2"
            " p.2)"
        ),
    )
    save_card(key, card)
    path = reading_card_path(key)
    if os.path.exists(path):
        write_text(path, read_text(path).replace(MISQUOTED, VERBATIM))
    print("huang2021balancing: 'core idea' -> 'main idea' виправлено")


def clear_unlisted_modality() -> None:
    """Clears a value of axis M that the coding scheme does not list."""
    key = "tian2025hybrid"
    card = load_card(key)
    if card.get("M") != "other (audio)":
        print("  = tian2025hybrid: M вже не 'other (audio)'")
        return
    card["M"] = None
    card["notes"] = ((card.get("notes") or "") + MODALITY_NOTE).strip(" |")
    record_adjustment(
        card, "enum_fix", field="M", old="other (audio)", new=None
    )
    save_card(key, card)
    print("tian2025hybrid: M 'other (audio)' -> null (+ примітка)")


def recode_given_taxonomy_partition() -> None:
    """Recodes axis P of a method that only routes along a given taxonomy.

    Methods that use a given taxonomy without building their own label
    partition are coded P=none throughout the corpus.
    """
    key = "liu2005support"
    card = load_card(key)
    if card.get("P") != "disjoint":
        print("  = liu2005support: P вже не 'disjoint'")
        return
    card["P"] = "none"
    justification = card.setdefault("coding_justification", {})
    justification["P"] = (
        (justification.get("P") or "") + PARTITION_NOTE
    ).strip(" |")
    record_adjustment(
        card,
        "codebook_consistency_fix",
        field="P",
        old="disjoint",
        new="none",
    )
    save_card(key, card)
    print("liu2005support: P disjoint -> none (корпусна консистентність)")


def parse_args() -> argparse.Namespace:
    """Parses the command line.

    Returns:
        The optional file with the quotation cuts.
    """
    parser = argparse.ArgumentParser(
        description="Applies the card fixes of 2026-09-15."
    )
    parser.add_argument(
        "--trims",
        help="JSON file with [key, old text, new text] triples",
    )
    return parser.parse_args()


def main() -> None:
    """Applies all fixes and prints what was changed."""
    args = parse_args()
    if args.trims:
        with open(args.trims, encoding="utf-8") as handle:
            apply_quote_trims(json.load(handle))
    else:
        print("Обрізання цитат пропущено: не задано файл --trims")
    move_paraphrases_to_notes()
    fix_misquoted_word()
    clear_unlisted_modality()
    recode_given_taxonomy_partition()


if __name__ == "__main__":
    main()
