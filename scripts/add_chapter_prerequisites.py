#!/usr/bin/env python3
"""Add Prerequisites and tutor Interview framing to chapters 02-26."""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent / "chapters" / "python"

# chapter_file -> prerequisites line (inserted before **In production today:**)
PREREQUISITES: dict[str, str] = {
    "02_javascript_frontend.md": "**Prerequisites:** Chapter 1 (Python async — you'll mirror these patterns in JavaScript).",
    "03_langchain_langgraph.md": "**Prerequisites:** Chapter 1 (Python, Pydantic). You'll use LCEL in every RAG and agent chapter after this.",
    "04_model_context_protocol.md": "**Prerequisites:** Chapter 3 (LangChain tools). MCP replaces ad-hoc tool wiring in modern agent stacks.",
    "05_rag_architectures.md": "",  # already has prerequisites
    "06_ml_deep_learning.md": "**Prerequisites:** Chapter 1 (Python). Useful before Chapters 19 (vLLM) and any fine-tuning work.",
    "07_model_evaluation.md": "**Prerequisites:** Chapter 5 (RAG). Eval metrics only matter once you have a pipeline to measure.",
    "08_prompt_engineering.md": "**Prerequisites:** Chapter 3 (LangChain prompts). Prompts are one layer in compound AI systems — not the whole system.",
    "09_vector_databases.md": "**Prerequisites:** Chapter 5 (embeddings). This chapter picks the store; Chapter 5 explains what you're storing.",
    "10_semantic_search.md": "**Prerequisites:** Chapters 5 and 9. Search quality = retrieval algorithm + vector store + reranking.",
    "11_data_processing.md": "**Prerequisites:** Chapter 5 (RAG indexing). Garbage in, garbage out — data prep happens before chunking.",
    "12_ui_ux_patterns.md": "**Prerequisites:** Chapter 2 (React/SSE). UX patterns wire to the streaming APIs you built there.",
    "13_containers_microservices.md": "**Prerequisites:** Chapters 1 and 3 (Python services). Complete Chapter 15 (FastAPI) before deploying containers — or read 15 first if you learn backend-first.",
    "14_infrastructure_as_code.md": "**Prerequisites:** Chapter 13 (Docker). IaC provisions the infrastructure containers run on.",
    "15_rest_web_apis.md": "**Prerequisites:** Chapters 1 and 3. FastAPI + async LLM calls are the backend every frontend chapter expects.",
    "16_cicd_pipelines.md": "**Prerequisites:** Chapters 7 (eval) and 15 (API). CI gates should block deploys when eval scores regress.",
    "17_observability.md": "**Prerequisites:** Chapter 16 (CI/CD). Observability closes the loop — metrics feed back into pipeline decisions.",
    "18_cloud_platforms.md": "**Prerequisites:** Chapter 14 (IaC). Cloud AI platforms are often provisioned via Terraform modules.",
    "19_llm_inferencing.md": "**Prerequisites:** Chapters 6 and 15 (ML basics + API layer). Add Chapter 13 after you containerize.",
    "20_adk_autogen_openai.md": "**Prerequisites:** Chapters 3, 4, and 5. Multi-agent systems compose orchestration, tools, and retrieval.",
    "21_enterprise_usecases.md": "**Prerequisites:** Chapters 5, 15, and 25 (RAG, APIs, security). Read Chapter 22 (Responsible AI) after this chapter for governance depth.",
    "22_responsible_ai.md": "**Prerequisites:** Chapter 5 (RAG) and Chapter 8 (prompts). Guardrails wrap generation and retrieval.",
    "23_performance_cost.md": "**Prerequisites:** Chapters 5 and 19. Optimize retrieval and inference after you understand both layers.",
    "24_mlops.md": "**Prerequisites:** Chapters 7 and 17. LLMOps = eval frameworks + production monitoring.",
    "25_security.md": "**Prerequisites:** Chapters 5, 8, and 15. LLM security spans retrieval ACLs, prompt injection, and API auth.",
    "26_agile_tdd_devops.md": "**Prerequisites:** Chapters 7, 16, and 24. Process chapters assume you know eval, CI/CD, and LLMOps.",
}

INTERVIEW_FRAMING = "**Tutor's framing:** Connect these answers to 2026 production reality — compound AI systems, eval gates, and observability — not just textbook definitions.\n\n"


def add_prerequisites(content: str, prereq: str) -> str:
    if not prereq or "**Prerequisites:**" in content:
        return content
    # Insert before **In production today:**
    marker = "**In production today:**"
    if marker not in content:
        return content
    return content.replace(marker, f"{prereq}\n\n{marker}", 1)


def add_interview_framing(content: str) -> str:
    pattern = r"(## Interview Questions & Answers\n\n)(?!\*\*Tutor's framing:\*\*)"
    if re.search(pattern, content):
        return re.sub(pattern, rf"\1{INTERVIEW_FRAMING}", content, count=1)
    return content


def main() -> None:
    for fname, prereq in PREREQUISITES.items():
        path = REPO / fname
        if not path.exists():
            print(f"  missing {fname}")
            continue
        content = path.read_text(encoding="utf-8")
        original = content
        content = add_prerequisites(content, prereq)
        content = add_interview_framing(content)
        if content != original:
            path.write_text(content, encoding="utf-8")
            print(f"  updated {fname}")
        else:
            print(f"  unchanged {fname}")


if __name__ == "__main__":
    main()
