#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline import build_index


def main() -> None:
    n = build_index()
    print(f"Indexed {n} chunks into Chroma (storage/chroma/)")


if __name__ == "__main__":
    main()
