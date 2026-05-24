#!/usr/bin/env python3
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline import rag_query


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: python scripts/02_ask.py "your question"')
        sys.exit(1)
    result = rag_query(" ".join(sys.argv[1:]))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
