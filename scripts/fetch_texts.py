"""Downloads the PDF files of a wave of sources and extracts their text.

The files are fetched one after another, so that the reading step can later
work from disk. For every selected record the script tries arXiv, then the
direct PDF address of the record, then an open-access copy found through
OpenAlex, and converts the PDF with the pdftotext program.

A wave file (lit/waves/<name>.json) holds a "select" list of selectors:
"arxiv:ID", "doi:DOI", "key:KEY" or "title:substring".

Outputs, relative to the current directory (run from the repository root):
lit/pdf/<key>.pdf, lit/text/<key>.txt and lit/text/_manifest.json. The PDF
and text files are full texts under copyright and are not part of this
repository; only the manifest is.

Usage:
    uv run python scripts/fetch_texts.py --wave lit/waves/waveA.json

Requests to arXiv are at least 3.5 seconds apart, with a longer pause after
an answer 429 or 503. The contact address sent to the servers is read from
the environment variable XMC_CONTACT_EMAIL.
"""

import argparse
from collections.abc import Sequence
import http.client
import json
import os
import subprocess
import time
from typing import Any
import urllib.parse
import urllib.request

# A record of lit/index.json.
Record = dict[str, Any]
# A place to download from: its kind and its address.
Candidate = tuple[str, str]

MANIFEST_PATH = "lit/text/_manifest.json"
# A shorter extracted text means that the PDF holds scanned pages only.
MIN_TEXT_BYTES = 2000
DOWNLOAD_ATTEMPTS = 3
ERROR_PREVIEW_CHARS = 80

_CONTACT_EMAIL = os.environ.get("XMC_CONTACT_EMAIL")
USER_AGENT = (
    f"phd-xmc-survey/0.3 (mailto:{_CONTACT_EMAIL})"
    if _CONTACT_EMAIL
    else "phd-xmc-survey/0.3"
)

# Failures of a download: transport errors, malformed addresses, and errors
# while writing the file.
_DOWNLOAD_ERRORS = (OSError, http.client.HTTPException, ValueError)
# Failures of the OpenAlex lookup: transport errors and unexpected JSON.
_LOOKUP_ERRORS = (
    OSError,
    http.client.HTTPException,
    ValueError,
    LookupError,
    TypeError,
    AttributeError,
)


class Throttle:
    """Keeps a minimum interval between requests to one server."""

    def __init__(self, interval: float) -> None:
        """Initializes the throttle.

        Args:
            interval: Minimum time between two requests in seconds.
        """
        self._interval = interval
        self._last_request = 0.0

    def wait(self) -> None:
        """Sleeps until the interval since the last request has passed."""
        remaining = self._interval - (time.time() - self._last_request)
        if remaining > 0:
            time.sleep(remaining)

    def mark(self) -> None:
        """Records that a request has just been made."""
        self._last_request = time.time()


def read_json(path: str) -> Any:
    """Reads a UTF-8 JSON file.

    Args:
        path: File to read.

    Returns:
        The parsed content.
    """
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def fetch(url: str, timeout: float = 60) -> tuple[bytes, str]:
    """Downloads a resource.

    Args:
        url: Address to request.
        timeout: Time limit in seconds.

    Returns:
        The response body and its content type.
    """
    request = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/pdf,*/*"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body: bytes = response.read()
        content_type: str = response.headers.get("Content-Type", "")
    return body, content_type


def select(
    index: Sequence[Record], selectors: Sequence[str]
) -> tuple[list[Record], list[str]]:
    """Resolves the selectors of a wave to records of the index.

    Args:
        index: Records of lit/index.json.
        selectors: Selectors "arxiv:ID", "doi:DOI", "key:KEY" or
            "title:substring".

    Returns:
        The selected records without repetitions and the selectors that
        match nothing.
    """
    chosen: list[Record] = []
    missing: list[str] = []
    for selector in selectors:
        kind, _, value = selector.partition(":")
        needle = value.strip().lower()
        hit = None
        for record in index:
            if (
                (
                    kind == "arxiv"
                    and (record.get("arxiv_id") or "").lower() == needle
                )
                or (
                    kind == "doi"
                    and (record.get("doi") or "").lower() == needle
                )
                or (
                    kind == "key"
                    and (
                        record["key"] == value
                        or value in record.get("_merged_keys", [])
                    )
                )
                or (
                    kind == "title"
                    and needle in (record.get("title") or "").lower()
                )
            ):
                hit = record
                break
        if not hit:
            missing.append(selector)
        elif hit not in chosen:
            chosen.append(hit)
    return chosen, missing


def find_open_access_pdf(record: Record) -> str | None:
    """Asks OpenAlex for an open-access copy of a work.

    The lookup is best effort: on any failure the work simply has no
    open-access candidate.

    Args:
        record: Record with a DOI or a title.

    Returns:
        The address of an open-access copy, or None.
    """
    try:
        if record.get("doi"):
            query = "https://api.openalex.org/works/doi:" + record["doi"]
        else:
            query = (
                "https://api.openalex.org/works?search="
                + urllib.parse.quote(record["title"][:120])
                + "&per-page=1"
            )
        answer = json.loads(fetch(query)[0].decode("utf-8", "replace"))
        work = (
            answer if record.get("doi") else (answer.get("results") or [{}])[0]
        )
        address = (work.get("best_oa_location") or {}).get("pdf_url") or (
            work.get("open_access") or {}
        ).get("oa_url")
        time.sleep(1.0)
    except _LOOKUP_ERRORS:
        return None
    return address or None


def download_candidates(record: Record) -> list[Candidate]:
    """Lists the places from which the PDF of a record may be downloaded.

    Args:
        record: Record of lit/index.json.

    Returns:
        Candidates in the order in which they are tried.
    """
    candidates: list[Candidate] = []
    if record.get("arxiv_id"):
        candidates.append(
            ("arxiv", f"https://export.arxiv.org/pdf/{record['arxiv_id']}")
        )
    for address in (record.get("pdf_url"), record.get("url")):
        if (
            address
            and "pdf" in address.lower()
            and all(address != known for _, known in candidates)
        ):
            candidates.append(("direct", address))
    if not candidates and (record.get("doi") or record.get("title")):
        address = find_open_access_pdf(record)
        if address:
            candidates.append(("openalex-oa", address))
    return candidates


def download_pdf(
    candidates: Sequence[Candidate], pdf_path: str, throttle: Throttle
) -> tuple[str, str | None, str]:
    """Downloads a PDF from the first candidate that delivers one.

    Args:
        candidates: Places to try, in order.
        pdf_path: Where to store the PDF.
        throttle: Throttle for requests to arXiv.

    Returns:
        The status ("ok" or "unavailable"), the address that worked and the
        last error message.
    """
    status = "unavailable"
    source = None
    error = ""
    for kind, url in candidates:
        if kind == "arxiv" or "arxiv.org" in url:
            throttle.wait()
        for attempt in range(DOWNLOAD_ATTEMPTS):
            try:
                data, content_type = fetch(url)
                if "arxiv" in url:
                    throttle.mark()
                if not data.startswith(b"%PDF"):
                    error = f"not a PDF ({content_type[:30]})"
                    break
                with open(pdf_path, "wb") as handle:
                    handle.write(data)
                source = url
                status = "ok"
                break
            except _DOWNLOAD_ERRORS as failure:
                error = str(failure)[:ERROR_PREVIEW_CHARS]
                if "429" in error or "503" in error:
                    time.sleep(60 * (attempt + 1))
                    throttle.mark()
                else:
                    break
        if status == "ok":
            break
    return status, source, error


def process_record(record: Record, throttle: Throttle) -> Record:
    """Downloads one source and extracts its text.

    Args:
        record: Record of lit/index.json.
        throttle: Throttle for requests to arXiv.

    Returns:
        The manifest item of the source.
    """
    key = record["key"]
    pdf_path = f"lit/pdf/{key}.pdf"
    text_path = f"lit/text/{key}.txt"
    candidates = download_candidates(record)
    status, source, error = download_pdf(candidates, pdf_path, throttle)
    if status != "ok":
        return {
            "status": status,
            "source": source,
            "error": error,
            "tried": [url for _, url in candidates],
        }
    result = subprocess.run(
        ["pdftotext", "-layout", pdf_path, text_path],
        capture_output=True,
        check=False,
    )
    text_bytes = os.path.getsize(text_path) if os.path.exists(text_path) else 0
    if result.returncode != 0 or text_bytes < MIN_TEXT_BYTES:
        status = "pdf-but-no-text"
        error = result.stderr.decode()[:ERROR_PREVIEW_CHARS]
    return {
        "status": status,
        "source": source,
        "pdf_bytes": os.path.getsize(pdf_path),
        "text_chars": text_bytes,
        "error": error,
    }


def parse_args() -> argparse.Namespace:
    """Parses the command line.

    Returns:
        The wave file, the index file and the pause between arXiv requests.
    """
    parser = argparse.ArgumentParser(
        description="Downloads the PDF files of a wave and extracts text."
    )
    parser.add_argument("--wave", required=True, help="wave file to process")
    parser.add_argument(
        "--index", default="lit/index.json", help="consolidated index"
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=3.5,
        help="seconds between two requests to arXiv",
    )
    return parser.parse_args()


def main() -> None:
    """Processes the wave and keeps the manifest up to date."""
    args = parse_args()
    index = read_json(args.index)
    wave = read_json(args.wave)
    chosen, missing = select(index, wave["select"])
    print(f"Обрано {len(chosen)} записів; не знайдено в індексі: {missing}")
    manifest: dict[str, Record] = (
        read_json(MANIFEST_PATH) if os.path.exists(MANIFEST_PATH) else {}
    )
    throttle = Throttle(args.sleep)
    for record in chosen:
        key = record["key"]
        text_path = f"lit/text/{key}.txt"
        if (
            os.path.exists(text_path)
            and os.path.getsize(text_path) > MIN_TEXT_BYTES
        ):
            manifest[key] = {**manifest.get(key, {}), "status": "cached"}
            print(f"  = {key} (є)")
            continue
        item = process_record(record, throttle)
        manifest[key] = item
        mark = "✓" if item["status"] == "ok" else "✗"
        print(f"  {mark} {key}: {item['status']} {item['error']}")
        with open(MANIFEST_PATH, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=1)
    done = sum(
        1
        for record in chosen
        if manifest.get(record["key"], {}).get("status") in ("ok", "cached")
    )
    print(
        f"\nГотово: {done}/{len(chosen)} текстів у lit/text/. "
        f"Маніфест: {MANIFEST_PATH}"
    )


if __name__ == "__main__":
    main()
