#!/usr/bin/env python3
"""Golden-set smoke eval — extend with RAGAS (Ch 7) for production CI."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import LAB_ROOT
from src.pipeline import rag_query

GOLDEN_PATH = LAB_ROOT / "eval" / "golden.jsonl"


def main() -> None:
    cases = [
        json.loads(line)
        for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    passed = 0
    for case in cases:
        result = rag_query(case["question"])
        answer_lower = result["answer"].lower()
        missing = [kw for kw in case["must_contain"] if kw.lower() not in answer_lower]
        sources = {s["source"] for s in result["sources"]}
        source_ok = case.get("source_file") in sources if case.get("source_file") else True

        ok = not missing and source_ok and bool(result["sources"])
        status = "PASS" if ok else "FAIL"
        print(f"{status}  {case['question'][:60]}...")
        if not ok:
            if missing:
                print(f"       missing keywords: {missing}")
            if not source_ok:
                print(f"       expected source: {case.get('source_file')}, got: {sources}")
        passed += int(ok)

    print(f"\n{passed}/{len(cases)} passed")
    sys.exit(0 if passed == len(cases) else 1)


if __name__ == "__main__":
    main()
