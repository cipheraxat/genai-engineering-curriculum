#!/usr/bin/env python3
"""Convert Markdown under chapters/ to sibling HTML files with readable styling."""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path

try:
    import markdown
    from pygments.formatters import HtmlFormatter
except ImportError as e:
    print("Install dependencies: pip install markdown pygments", file=sys.stderr)
    raise SystemExit(1) from e

REPO_ROOT = Path(__file__).resolve().parent.parent
CHAPTERS = REPO_ROOT / "chapters"

EXTENSIONS = ["fenced_code", "tables", "codehilite"]
EXTENSION_CONFIGS = {
    "codehilite": {
        "css_class": "codehilite",
        "guess_lang": True,
        "pygments_style": "default",
        "noclasses": False,
    }
}


def document_css(pygments_defs: str) -> str:
    return f"""
    :root {{
      --bg: #faf9f7;
      --text: #1c1917;
      --muted: #57534e;
      --border: #e7e5e4;
      --link: #b45309;
      --link-hover: #92400e;
      --blockquote-bg: #f5f5f4;
      --inline-code-bg: #f5f5f4;
      --pre-border: #d6d3d1;
    }}
    * {{ box-sizing: border-box; }}
    html {{ font-size: 18px; scroll-behavior: smooth; }}
    body {{
      margin: 0;
      padding: 2rem 1.25rem 4rem;
      font-family: "Source Serif 4", ui-serif, "Iowan Old Style", "Palatino Linotype",
        Palatino, Georgia, serif;
      line-height: 1.7;
      color: var(--text);
      background: var(--bg);
      hyphens: auto;
    }}
    .wrap {{
      max-width: 48rem;
      margin: 0 auto;
    }}
    h1, h2, h3, h4, h5, h6 {{
      font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue",
        Arial, sans-serif;
      font-weight: 650;
      line-height: 1.28;
      margin-top: 1.65em;
      margin-bottom: 0.45em;
      letter-spacing: -0.02em;
    }}
    h1 {{ font-size: 2rem; border-bottom: 1px solid var(--border); padding-bottom: 0.35em; margin-top: 0; }}
    h2 {{ font-size: 1.4rem; border-bottom: 1px solid var(--border); padding-bottom: 0.22em; }}
    h3 {{ font-size: 1.18rem; }}
    h4 {{ font-size: 1.06rem; }}
    p {{ margin: 0.85em 0; }}
    a {{ color: var(--link); text-underline-offset: 0.25ex; }}
    a:hover {{ color: var(--link-hover); }}
    blockquote {{
      margin: 1rem 0;
      padding: 0.6rem 1rem;
      border-left: 4px solid var(--border);
      background: var(--blockquote-bg);
      color: var(--muted);
    }}
    blockquote p {{ margin: 0.45em 0; }}
    code, tt {{
      font-family: ui-monospace, "Cascadia Code", "SF Mono", Menlo, Consolas, monospace;
      font-size: 0.88em;
      background: var(--inline-code-bg);
      padding: 0.12em 0.38em;
      border-radius: 4px;
      border: 1px solid var(--border);
    }}
    pre {{
      font-family: ui-monospace, "Cascadia Code", "SF Mono", Menlo, Consolas, monospace;
      font-size: 0.8rem;
      line-height: 1.55;
      padding: 0;
      margin: 1.1em 0;
      border-radius: 8px;
      overflow-x: auto;
      border: 1px solid var(--pre-border);
      background: #fff;
    }}
    pre code {{
      background: none;
      padding: 0;
      border: none;
      font-size: inherit;
      display: block;
      padding: 1rem 1.1rem;
    }}
    table {{
      border-collapse: collapse;
      width: 100%;
      margin: 1.25em 0;
      font-size: 0.92em;
    }}
    th, td {{
      border: 1px solid var(--border);
      padding: 0.5rem 0.75rem;
      text-align: left;
      vertical-align: top;
    }}
    th {{
      background: var(--blockquote-bg);
      font-family: ui-sans-serif, system-ui, sans-serif;
      font-weight: 600;
    }}
    hr {{
      border: none;
      border-top: 1px solid var(--border);
      margin: 2rem 0;
    }}
    ul, ol {{ padding-left: 1.5rem; }}
    li {{ margin: 0.4em 0; }}
    img {{ max-width: 100%; height: auto; }}
    .codehilite {{ margin: 1.1em 0; }}
    .codehilite pre {{ margin: 0; border: none; }}
    {nav_css()}
    {pygments_defs}
    """


def fix_internal_md_links(html_fragment: str) -> str:
    return re.sub(
        r'href="([^"]*?)\.md((?:#[^"]*)?)"',
        r'href="\1.html\2"',
        html_fragment,
    )


CHAPTER_NUM_RE = re.compile(r"^(\d{2})_")


def chapter_siblings(md_path: Path) -> tuple[tuple[int, Path] | None, tuple[int, Path] | None]:
    """Return (prev, next) as (number, path) for numbered chapters in python/java."""
    if md_path.parent.name not in ("python", "java"):
        return None, None
    match = CHAPTER_NUM_RE.match(md_path.name)
    if not match:
        return None, None
    current = int(match.group(1))
    numbered = []
    for p in sorted(md_path.parent.glob("[0-9][0-9]_*.md")):
        m = CHAPTER_NUM_RE.match(p.name)
        if m:
            numbered.append((int(m.group(1)), p))
    prev = next_ = None
    for num, path in numbered:
        if num < current:
            prev = (num, path)
        elif num > current and next_ is None:
            next_ = (num, path)
            break
    return prev, next_


def build_navigation(md_path: Path) -> str:
    if md_path.parent.name in ("python", "java"):
        index_href = "../index.html"
        study_href = "../index.html#study-path"
    elif md_path.parent == CHAPTERS:
        index_href = "index.html"
        study_href = "index.html#study-path"
    else:
        index_href = "../index.html"
        study_href = "../index.html#study-path"

    prev, next_ = chapter_siblings(md_path)
    parts = []

    # Back + study path
    parts.append(
        f'<a class="nav-btn nav-back" href="{html.escape(index_href)}">'
        f"← All chapters</a>"
    )
    parts.append(
        f'<a class="nav-btn nav-muted" href="{html.escape(study_href)}">Study path</a>'
    )

    # Prev / next
    if prev:
        num, p = prev
        href = html.escape(p.stem + ".html")
        label = html.escape(f"Ch {num}")
        parts.append(f'<a class="nav-btn nav-prev" href="{href}">← {label}</a>')
    else:
        parts.append('<span class="nav-btn nav-disabled">← Prev</span>')

    if next_:
        num, p = next_
        href = html.escape(p.stem + ".html")
        label = html.escape(f"Ch {num}")
        parts.append(f'<a class="nav-btn nav-next" href="{href}">{label} →</a>')
    else:
        parts.append('<span class="nav-btn nav-disabled">Next →</span>')

    chapter_label = ""
    m = CHAPTER_NUM_RE.match(md_path.name)
    if m:
        chapter_label = f'<span class="nav-current">Chapter {int(m.group(1))}</span>'

    nav_inner = "\n      ".join(parts)
    return f"""<nav class="chapter-nav" aria-label="Chapter navigation">
    <div class="chapter-nav-inner">
      {nav_inner}
      {chapter_label}
    </div>
  </nav>"""


def nav_css() -> str:
    return """
    .chapter-nav {
      font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
      font-size: 0.86rem;
      margin-bottom: 2rem;
      padding: 0.75rem 0;
      border-bottom: 1px solid var(--border);
      position: sticky;
      top: 0;
      z-index: 10;
      background: var(--bg);
      box-shadow: 0 1px 0 var(--border);
    }
    .chapter-nav-bottom {
      margin-top: 2.5rem;
      margin-bottom: 0;
      padding-top: 1.25rem;
      padding-bottom: 0;
      border-bottom: none;
      border-top: 1px solid var(--border);
      position: static;
      box-shadow: none;
    }
    .chapter-nav-inner {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.5rem 0.75rem;
    }
    .nav-btn {
      display: inline-block;
      padding: 0.32rem 0.75rem;
      border-radius: 6px;
      text-decoration: none;
      font-weight: 600;
      border: 1px solid var(--border);
      background: #fff;
      color: var(--text);
      transition: border-color 0.15s, color 0.15s, background 0.15s;
    }
    a.nav-btn:hover {
      border-color: var(--link);
      color: var(--link);
      background: #fffbeb;
    }
    .nav-back {
      font-weight: 650;
    }
    .nav-muted {
      font-weight: 500;
      color: var(--muted);
      background: var(--blockquote-bg);
    }
    a.nav-muted:hover {
      color: var(--link);
    }
    .nav-prev, .nav-next {
      font-variant-numeric: tabular-nums;
    }
    .nav-disabled {
      opacity: 0.45;
      cursor: not-allowed;
      background: var(--blockquote-bg);
    }
    .nav-current {
      margin-left: auto;
      font-size: 0.8rem;
      font-weight: 600;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    @media (max-width: 36rem) {
      .nav-current { margin-left: 0; width: 100%; }
    }
    """


def extract_title(md_text: str, fallback: str) -> str:
    for line in md_text.splitlines():
        s = line.strip()
        if s.startswith("# "):
            return s[2:].strip()
    return fallback


def convert_file(md_path: Path, formatter: HtmlFormatter) -> None:
    text = md_path.read_text(encoding="utf-8")
    title = extract_title(text, md_path.stem.replace("_", " "))
    md = markdown.Markdown(
        extensions=EXTENSIONS,
        extension_configs=EXTENSION_CONFIGS,
    )
    body = md.convert(text)
    body = fix_internal_md_links(body)
    pygments_css = formatter.get_style_defs(".codehilite")
    nav_top = build_navigation(md_path)
    nav_bottom = nav_top.replace('class="chapter-nav"', 'class="chapter-nav chapter-nav-bottom"', 1)
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)}</title>
  <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Source+Serif+4:ital,wght@0,400;0,600;1,400&display=swap">
  <style>
{document_css(pygments_css)}
  </style>
</head>
<body>
  <main class="wrap">
{nav_top}
{body}
{nav_bottom}
  </main>
</body>
</html>
"""
    out_path = md_path.with_suffix(".html")
    out_path.write_text(page, encoding="utf-8")
    print(out_path.relative_to(REPO_ROOT))


def main() -> None:
    if not CHAPTERS.is_dir():
        print(f"Missing chapters dir: {CHAPTERS}", file=sys.stderr)
        raise SystemExit(1)
    md_files = sorted(CHAPTERS.rglob("*.md"))
    if not md_files:
        print("No .md files found.", file=sys.stderr)
        raise SystemExit(1)
    formatter = HtmlFormatter(style="default")
    for md_path in md_files:
        convert_file(md_path, formatter)
    print(f"Converted {len(md_files)} files.", file=sys.stderr)


if __name__ == "__main__":
    main()
