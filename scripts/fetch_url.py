"""Downloads the PDF of one source from an explicit address.

Used for sources that scripts/fetch_texts.py could not obtain. The PDF is
converted with the pdftotext program and the manifest is updated.

Outputs, relative to the current directory (run from the repository root):
lit/pdf/<key>.pdf, lit/text/<key>.txt and lit/text/_manifest.json.

Usage:
    uv run python scripts/fetch_url.py KEY URL

The contact address sent to the server is read from the environment
variable XMC_CONTACT_EMAIL.
"""

import argparse
import http.client
import json
import os
import subprocess
from typing import Any
import urllib.request

MANIFEST_PATH = "lit/text/_manifest.json"
# A shorter extracted text means that the PDF holds scanned pages only.
MIN_TEXT_BYTES = 2000

_CONTACT_EMAIL = os.environ.get("XMC_CONTACT_EMAIL")
USER_AGENT = (
    f"phd-xmc-survey/0.3 (mailto:{_CONTACT_EMAIL})"
    if _CONTACT_EMAIL
    else "phd-xmc-survey/0.3"
)

# Failures of the download or of the conversion to text.
_FETCH_ERRORS = (
    OSError,
    http.client.HTTPException,
    ValueError,
    subprocess.SubprocessError,
)


def download_and_extract(key: str, url: str) -> dict[str, Any]:
    """Downloads a PDF and extracts its text.

    Args:
        key: Citation key of the source.
        url: Address of the PDF.

    Returns:
        The manifest item of the source.

    Raises:
        ValueError: If the server did not answer with a PDF.
    """
    pdf_path = f"lit/pdf/{key}.pdf"
    text_path = f"lit/text/{key}.txt"
    request = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/pdf,*/*"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        data: bytes = response.read()
    if not data.startswith(b"%PDF"):
        raise ValueError("not a PDF: " + data[:60].decode("latin1", "replace"))
    with open(pdf_path, "wb") as handle:
        handle.write(data)
    subprocess.run(["pdftotext", "-layout", pdf_path, text_path], check=True)
    text_bytes = os.path.getsize(text_path)
    return {
        "status": "ok" if text_bytes > MIN_TEXT_BYTES else "pdf-but-no-text",
        "source": url,
        "pdf_bytes": len(data),
        "text_chars": text_bytes,
    }


def parse_args() -> argparse.Namespace:
    """Parses the command line.

    Returns:
        The citation key and the address of the PDF.
    """
    parser = argparse.ArgumentParser(
        description="Downloads the PDF of one source from an explicit URL."
    )
    parser.add_argument("key", help="citation key of the source")
    parser.add_argument("url", help="address of the PDF")
    return parser.parse_args()


def main() -> None:
    """Fetches the source and records the outcome in the manifest."""
    args = parse_args()
    manifest: dict[str, Any] = {}
    if os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH, encoding="utf-8") as handle:
            manifest = json.load(handle)
    try:
        item = download_and_extract(args.key, args.url)
        manifest[args.key] = item
        print(f"✓ {args.key}: {item['text_chars']} chars from {args.url}")
    except _FETCH_ERRORS as error:
        manifest[args.key] = {
            "status": "unavailable",
            "source": args.url,
            "error": str(error)[:100],
        }
        print(f"✗ {args.key}: {error}")
    with open(MANIFEST_PATH, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
