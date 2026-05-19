"""Convert the raw transcript PDF into the cleaned one-paragraph-per-turn
text file we use in `data/transcripts/`.

Usage:
    python scripts/extract_transcript.py <path/to/transcript.pdf> <out.txt>
"""
from __future__ import annotations

import re
import sys
from pathlib import Path


def extract(pdf_path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    raw = ""
    for page in reader.pages:
        raw += page.extract_text() + "\n"

    # The original Google-Docs export puts every word on its own line.
    raw = re.sub(r"\s+", " ", raw)

    # Split on the two speaker labels. The transcript only ever has two.
    parts = re.split(r"(Analyst\s+[12])", raw)
    turns = []
    for i in range(1, len(parts) - 1, 2):
        speaker = parts[i].strip()
        content = parts[i + 1].strip()
        turns.append(f"{speaker}: {content}")
    return "\n\n".join(turns) + "\n"


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    pdf_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(extract(pdf_path))
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
