#!/usr/bin/env python3
"""Replace // comments with # inside ```python blocks in chapter markdown."""

from __future__ import annotations

import re
from pathlib import Path

CHAPTERS = Path(__file__).resolve().parent.parent / "chapters" / "python"


def fix_python_block(block: str) -> str:
    lines = block.split("\n")
    out = []
    for line in lines:
        if "//" in line and not line.strip().startswith("//"):
            # Inline comment after code
            idx = line.find("//")
            code, comment = line[:idx].rstrip(), line[idx + 2 :].strip()
            if code:
                out.append(f"{code}  # {comment}" if comment else code)
            else:
                out.append(f"# {comment}" if comment else "")
        elif line.strip().startswith("//"):
            indent = line[: len(line) - len(line.lstrip())]
            comment = line.strip()[2:].strip()
            out.append(f"{indent}# {comment}")
        else:
            out.append(line)
    return "\n".join(out)


def fix_file(content: str) -> str:
    def replacer(match: re.Match[str]) -> str:
        return "```python\n" + fix_python_block(match.group(1)) + "\n```"

    return re.sub(r"```python\n(.*?)```", replacer, content, flags=re.DOTALL)


def main() -> None:
    for path in sorted(CHAPTERS.glob("*.md")):
        original = path.read_text(encoding="utf-8")
        updated = fix_file(original)
        if updated != original:
            path.write_text(updated, encoding="utf-8")
            print(f"  fixed comments: {path.name}")


if __name__ == "__main__":
    main()
