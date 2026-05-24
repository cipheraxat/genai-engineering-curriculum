#!/usr/bin/env python3
"""Fix :  # corruption that broke URL schemes (from over-aggressive // → # conversion)."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CHAPTER_DIRS = [
    REPO_ROOT / "chapters" / "python",
    REPO_ROOT / "chapters" / "java",
]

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
    for chapter_dir in CHAPTER_DIRS:
        if not chapter_dir.is_dir():
            continue
        for path in sorted(chapter_dir.glob("*.md")):
            original = path.read_text(encoding="utf-8")
            updated = fix_content(original)
            if updated != original:
                path.write_text(updated, encoding="utf-8")
                print(f"  fixed URIs: {chapter_dir.name}/{path.name}")


if __name__ == "__main__":
    main()
