#!/usr/bin/env python3
"""
Fetch the public-domain research paper used as a demo document.

The PDF (TraceMonkey: "Trace-based Just-in-Time Type Specialization for Dynamic
Languages", Gal et al., Mozilla) is already committed at
``data/sample_docs/research_tracemonkey_jit.pdf``. This script exists so the
document can be re-downloaded if it is ever removed, and so its provenance is
recorded in code.

Source: the public ``mozilla/pdf.js`` test corpus (Apache-2.0 repository, public
test documents). It is used here purely as a realistic, multi-page research paper
for retrieval demos.

    python scripts/fetch_public_paper.py            # only fetches if missing
    python scripts/fetch_public_paper.py --force    # re-download
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DESTINATION = PROJECT_ROOT / "data" / "sample_docs" / "research_tracemonkey_jit.pdf"
SOURCE_URL = "https://raw.githubusercontent.com/mozilla/pdf.js/master/test/pdfs/tracemonkey.pdf"
MIN_BYTES = 100_000


def fetch(force: bool = False) -> int:
    if DESTINATION.exists() and not force:
        print(f"already present: {DESTINATION.relative_to(PROJECT_ROOT)} "
              f"({DESTINATION.stat().st_size / 1024:.0f} KB)")
        return 0
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {SOURCE_URL}")
    try:
        with urllib.request.urlopen(SOURCE_URL, timeout=60) as response:
            payload = response.read()
    except Exception as exc:  # noqa: BLE001 - offline is an expected outcome
        print(f"download failed: {exc}", file=sys.stderr)
        print(
            "The demo corpus still works without this file; the other four sample "
            "documents are generated locally by scripts/build_sample_docs.py.",
            file=sys.stderr,
        )
        return 1
    if len(payload) < MIN_BYTES or not payload.startswith(b"%PDF"):
        print("downloaded file is not a valid PDF; aborting", file=sys.stderr)
        return 1
    DESTINATION.write_bytes(payload)
    print(f"wrote {DESTINATION.relative_to(PROJECT_ROOT)} ({len(payload) / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    raise SystemExit(fetch(parser.parse_args().force))
