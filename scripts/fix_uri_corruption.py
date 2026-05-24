#!/usr/bin/env python3
"""Fix :  # corruption that broke URL schemes (from over-aggressive // → # conversion)."""

from __future__ import annotations

import re
from pathlib import Path

CHAPTERS = Path(__file__).resolve().parent.parent / "chapters" / "python"

# Order matters: longer patterns first
REPLACEMENTS = [
    ("jdbc:postgresql:  #", "jdbc:postgresql://"),
    ("http:  #", "http://"),
    ("https:  #", "https://"),
    ("redis:  #", "redis://"),
    ("postgresql:  #", "postgresql://"),
    ("sqlite:  #", "sqlite://"),
    ("s3:  #", "s3://"),
    ("gs:  #", "gs://"),
    # MCP resource URIs (scheme://path)
    ('"config:  # ', '"config://'),
    ('"data:  # ', '"data://'),
    ('config:  # app-settings', 'config://app-settings'),
    ('data:  # current-quarter-summary', 'data://current-quarter-summary'),
    ('scheme:  # path', 'scheme://path'),
    ("# gs:  # =", "# gs:// ="),
]


def fix_content(text: str) -> str:
    for old, new in REPLACEMENTS:
        text = text.replace(old, new)
    # Space after // (leftover from markdown comment conversion)
    text = re.sub(r"https://\s+", "https://", text)
    text = re.sub(r"http://\s+", "http://", text)
    return text


def main() -> None:
    for path in sorted(CHAPTERS.glob("*.md")):
        original = path.read_text(encoding="utf-8")
        updated = fix_content(original)
        if updated != original:
            path.write_text(updated, encoding="utf-8")
            print(f"  fixed URIs: {path.name}")


if __name__ == "__main__":
    main()
