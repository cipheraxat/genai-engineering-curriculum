#!/usr/bin/env python3
"""Sync Java chapter content with Python edition (interview prep, supplements, URIs)."""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PY = REPO / "chapters" / "python"
JAVA = REPO / "chapters" / "java"
INDEX = REPO / "chapters" / "index.html"

INTERVIEW_START = re.compile(
    r"(<!-- interview-prep-2026 -->\s*)?## Interview Questions & Answers",
    re.MULTILINE,
)

# Order matters: longer / more specific first
JAVA_ADAPTATIONS: list[tuple[str, str]] = [
    (r"15_rest_web_apis\.md", "15_rest_web_apis.md"),
    (r"01_python_proficiency", "01_java_proficiency"),
    (r"03_langchain_langgraph", "03_langchain_langgraph"),
    (r"chapters/python/", "chapters/java/"),
    (r"python/", "java/"),
    (r"Chapter 1 \(Python async[^)]*\)", "Chapter 1 (Java concurrency)"),
    (r"Python async", "Java Virtual Threads / CompletableFuture"),
    (r"FastAPI `StreamingResponse`", "Spring WebFlux `Flux` / SSE endpoint"),
    (r"FastAPI/SSE", "Spring Boot SSE"),
    (r"FastAPI \+ async", "Spring Boot + reactive/async"),
    (r"FastAPI", "Spring Boot"),
    (r"LangGraph4j4j", "LangGraph4j"),  # fix double replace
    (r"LangChain4j4j", "LangChain4j"),
    (r"LangGraph(?!4j)", "LangGraph4j"),
    (r"LangChain(?!4j)", "LangChain4j"),
    (r"Pydantic", "Java records / Bean Validation"),
    (r"`pip install`", "Maven/Gradle"),
    (r"pip install", "Maven/Gradle"),
    (r"Foundation: Python async", "Foundation: Java concurrency, Spring APIs"),
    (r"PyTorch \+ HuggingFace", "DJL + HuggingFace"),
    (r"from langfuse\.decorators import observe", "Langfuse4j / Micrometer tracing"),
    (r"@observe\(\)", "@Observed / custom span"),
    (r"Python Proficiency", "Java Proficiency"),
    (r"Python chapter", "Java chapter"),
    (r"Every Python chapter", "Every Java chapter"),
    (r"Python track", "Java track"),
    (r"Python services", "Spring Boot services"),
    (r"Python is", "Java is"),
    (r"Python orchestrates", "Java orchestrates"),
    (r"Python SDKs", "Java SDKs"),
    (r"Python orchestration", "LangChain4j orchestration"),
    (r"your Python backend", "your Spring Boot backend"),
    (r"Python backends", "Java backends"),
    (r"Python engineer", "Java engineer"),
    (r"Python code", "Java code"),
    (r"```python", "```java"),
]

JAVA_PREREQUISITES: dict[str, str] = {
    "02_javascript_frontend.md": "**Prerequisites:** Chapter 1 (Java concurrency). Read Chapter 15 (Spring Boot/SSE) before building a full-stack chat.",
    "03_langchain_langgraph.md": "**Prerequisites:** Chapter 1 (Java, records). You'll use LangChain4j in every RAG and agent chapter after this.",
    "04_model_context_protocol.md": "**Prerequisites:** Chapter 3 (LangChain4j tools). MCP replaces ad-hoc tool wiring in modern agent stacks.",
    "06_ml_deep_learning.md": "**Prerequisites:** Chapter 1 (Java). Useful before Chapters 19 (vLLM) and any fine-tuning work.",
    "07_model_evaluation.md": "**Prerequisites:** Chapter 5 (RAG). Eval metrics only matter once you have a pipeline to measure.",
    "08_prompt_engineering.md": "**Prerequisites:** Chapter 3 (LangChain4j prompts). Best studied after Chapter 5.",
    "09_vector_databases.md": "**Prerequisites:** Chapter 5 (embeddings). This chapter picks the store; Chapter 5 explains what you're storing.",
    "10_semantic_search.md": "**Prerequisites:** Chapters 5 and 9. Search quality = retrieval algorithm + vector store + reranking.",
    "11_data_processing.md": "**Prerequisites:** Chapters 1 and 3. **Golden RAG lab path:** study this chapter *before* Chapter 5 (ingest → chunk → index).",
    "12_ui_ux_patterns.md": "**Prerequisites:** Chapters 2 and 15 (React/SSE + Spring Boot). UX patterns wire to streaming APIs.",
    "13_containers_microservices.md": "**Prerequisites:** Chapters 1 and 3. Complete Chapter 15 before deploying containers.",
    "14_infrastructure_as_code.md": "**Prerequisites:** Chapter 13 (Docker). IaC provisions the infrastructure containers run on.",
    "15_rest_web_apis.md": "**Prerequisites:** Chapters 1 and 3. Spring Boot + async LLM calls are the backend every frontend chapter expects.",
    "16_cicd_pipelines.md": "**Prerequisites:** Chapters 7 (eval) and 15 (API). CI gates should block deploys when eval scores regress.",
    "17_observability.md": "**Prerequisites:** Chapter 16 (CI/CD). Observability closes the loop — metrics feed back into pipeline decisions.",
    "18_cloud_platforms.md": "**Prerequisites:** Chapter 14 (IaC). Cloud AI platforms are often provisioned via Terraform modules.",
    "19_llm_inferencing.md": "**Prerequisites:** Chapters 6 and 15 (ML basics + API layer). Add Chapter 13 after you containerize.",
    "20_adk_autogen_openai.md": "**Prerequisites:** Chapters 3, 4, and 5. Multi-agent systems compose orchestration, tools, and retrieval.",
    "21_enterprise_usecases.md": "**Prerequisites:** Chapters 5, 15, and 25 (RAG, APIs, security). Read Chapter 22 after this chapter for governance depth.",
    "22_responsible_ai.md": "**Prerequisites:** Chapter 5 (RAG) and Chapter 8 (prompts). Guardrails wrap generation and retrieval.",
    "23_performance_cost.md": "**Prerequisites:** Chapters 5 and 19. Optimize retrieval and inference after you understand both layers.",
    "24_mlops.md": "**Prerequisites:** Chapters 7 and 17. LLMOps = eval frameworks + production monitoring.",
    "25_security.md": "**Prerequisites:** Chapters 5, 8, and 15. LLM security spans retrieval ACLs, prompt injection, and API auth.",
    "26_agile_tdd_devops.md": "**Prerequisites:** Chapters 7, 16, and 24. Process chapters assume you know eval, CI/CD, and LLMOps.",
    "27_continuous_learning.md": "**Prerequisites:** Chapters 5, 7, and 21. You evaluate new tech against the same golden sets and system-design patterns from the course.",
}

SECTIONS_TO_COPY: dict[str, list[str]] = {
    "05_rag_architectures.md": ["### RAG vs Fine-tuning vs Prompt Engineering"],
    "21_enterprise_usecases.md": [
        "<!-- interview-prep-2026 -->",
        "## 21.6 System design capstone",
    ],
    "23_performance_cost.md": ["## 23.5 Worked cost model"],
    "25_security.md": [
        "## 25.1 OWASP LLM Top 10",
        "## 25.5 OWASP controls in code",
        "<!-- interview-prep-2026 -->",
    ],
    "27_continuous_learning.md": ["## 27.6 2026 interview reading list"],
}


def adapt_for_java(text: str) -> str:
    for pattern, repl in JAVA_ADAPTATIONS:
        text = re.sub(pattern, repl, text)
    text = text.replace("LangGraph4j4j", "LangGraph4j")
    text = text.replace("LangChain4j4j", "LangChain4j")
    return text


JAVA_TO_PY: dict[str, str] = {
    "01_java_proficiency.md": "01_python_proficiency.md",
    "15_rest_web_apis.md": "15_rest_web_apis.md",
}


def py_chapter_path(java_name: str) -> Path | None:
    """Map java filename to python counterpart."""
    py_name = JAVA_TO_PY.get(java_name, java_name)
    py_path = PY / py_name
    return py_path if py_path.exists() else None


def extract_from_python(content: str, start_marker: str) -> str | None:
    idx = content.find(start_marker)
    if idx < 0:
        return None
    tail = content[idx:]
    # Stop at next major chapter section after supplements, or **Next:**
    stop = re.search(
        r"\n\*\*Next:\*\* \[Chapter|\n# Chapter \d+:",
        tail[50:],
    )
    if stop:
        return tail[: 50 + stop.start()].rstrip()
    return tail.rstrip()


def extract_interview_block(py_content: str) -> str | None:
    m = INTERVIEW_START.search(py_content)
    if not m:
        return None
    start = m.start()
    tail = py_content[start:]
    end_m = re.search(
        r"\n---\n\n\n(?:<!-- gap-section-2026 -->|\*\*Next:\*\*)",
        tail,
    )
    if end_m:
        block = tail[: end_m.start()].rstrip() + "\n\n---\n"
    else:
        block = tail.rstrip() + "\n\n---\n"
    return adapt_for_java(block)


def insert_before_next_or_end(content: str, block: str) -> str:
    if "## Interview Questions & Answers" in content:
        replaced, n = re.subn(
            r"(<!-- interview-prep-2026 -->\s*)?## Interview Questions & Answers[\s\S]*?\n---\n",
            block.rstrip() + "\n",
            content,
            count=1,
        )
        if n:
            return replaced
    markers = ["<!-- gap-section-2026 -->", "**Next:**"]
    for marker in markers:
        if marker in content:
            return content.replace(marker, block + "\n\n" + marker, 1)
    return content.rstrip() + "\n\n" + block


def add_prerequisites(content: str, fname: str) -> str:
    prereq = JAVA_PREREQUISITES.get(fname)
    if not prereq or "**Prerequisites:**" in content:
        return content
    marker = "**In production today:**"
    if marker in content:
        return content.replace(marker, f"{prereq}\n\n\n\n{marker}", 1)
    return content


def copy_sections(py_content: str, java_content: str, markers: list[str]) -> str:
    for marker in markers:
        if marker in java_content:
            continue
        section = extract_from_python(py_content, marker)
        if not section:
            continue
        section = adapt_for_java(section)
        if marker.startswith("## 25.5"):
            section = section.replace("```python", "```java")
            section = section.replace("sanitize_input", "InputSanitizer.sanitize")
            section = section.replace("strip_html_and_scripts", "HtmlSanitizer.stripScripts")
            section = section.replace("extract_text(path)", "documentParser.parse(path)")
            section = section.replace("vectorstore.similarity_search", "embeddingStore.search")
        if "**Next:**" in java_content:
            java_content = java_content.replace(
                "**Next:**",
                section + "\n\n---\n\n\n**Next:**",
                1,
            )
        else:
            java_content = java_content.rstrip() + "\n\n---\n\n\n" + section
    return java_content


def trim_chapter_02(content: str) -> str:
    if "## 2.3 Legacy enterprise UIs" in content:
        return content
    legacy = """## 2.3 Legacy enterprise UIs (awareness only)

**Tutor's framing:** Not tested in typical AI engineer interviews. Some enterprises still run **jQuery** or **Angular** dashboards — they call the same Spring Boot `/api/chat` and SSE endpoints you build in Chapter 15. Greenfield AI products use **React** (§2.4).

---

"""
    # Remove jQuery + Angular sections
    content = re.sub(
        r"## 2\.3 jQuery[\s\S]*?## 2\.5 React",
        legacy + "## 2.4 React",
        content,
        count=1,
    )
    content = content.replace(
        "# Chapter 2: JavaScript, AJAX, jQuery & Angular/React",
        "# Chapter 2: JavaScript, AJAX & React for AI Apps",
    )
    content = re.sub(
        r"\| §2\.3 \|.*\n\| §2\.4 \|.*Angular.*\n\| §2\.5 \|",
        "| §2.3 | Legacy enterprise UIs (awareness) | jQuery/Angular call the same REST/SSE APIs — interview focus is React. |\n| §2.4 |",
        content,
    )
    return content


def trim_chapter_15(content: str) -> str:
    if "## 15.3 SOAP" not in content:
        return content
    content = re.sub(
        r"## 15\.3 SOAP APIs[\s\S]*?---\n\n",
        "",
        content,
        count=1,
    )
    # Renumber 15.4 -> 15.3, etc.
    content = content.replace("## 15.5 API Integration", "## 15.4 API Integration")
    content = content.replace("## 15.4 API Versioning", "## 15.3 API Versioning")
    content = content.replace(
        "# Chapter 15: REST & SOAP Web APIs",
        "# Chapter 15: REST Web APIs (Spring Boot)",
    )
    return content


def fix_uris_in_java() -> None:
    import subprocess

    subprocess.run(["python3", str(REPO / "scripts" / "fix_uri_corruption.py")], check=True, cwd=REPO)


def update_java_links(content: str) -> str:
    return content.replace("15_rest_soap_apis", "15_rest_web_apis")


def update_index_java_paths(html: str) -> str:
    """Add Java interview tier links alongside Python where missing."""
    if 'java/01_java_proficiency.html">1</a>' in html and "Tier 1" in html:
        # Add Java edition note in interview path if not present
        if "Java edition" not in html:
            html = html.replace(
                "study by tier, then drill the linked chapters.</p>",
                "study by tier, then drill the linked chapters. "
                "<strong>Java edition:</strong> same chapter numbers under "
                '<code>chapters/java/</code> (LangChain4j, Spring Boot).</p>',
                1,
            )
    # Fix java ch15 links
    html = html.replace("java/15_rest_soap_apis.html", "java/15_rest_web_apis.html")
    return html


def main() -> None:
    # Rename Java ch15 first
    old15 = JAVA / "15_rest_soap_apis.md"
    new15 = JAVA / "15_rest_web_apis.md"
    if old15.exists() and not new15.exists():
        old15.rename(new15)
        print("  renamed: 15_rest_soap_apis.md -> 15_rest_web_apis.md")
    old15html = JAVA / "15_rest_soap_apis.html"
    new15html = JAVA / "15_rest_web_apis.html"
    if old15html.exists() and not new15html.exists():
        old15html.unlink(missing_ok=True)

    fix_uris_in_java()

    for java_path in sorted(JAVA.glob("*.md")):
        if java_path.name == "README.md":
            continue
        fname = java_path.name
        py_path = py_chapter_path(fname)
        if not py_path:
            print(f"  skip (no python): {fname}")
            continue

        py_content = py_path.read_text(encoding="utf-8")
        content = java_path.read_text(encoding="utf-8")
        original = content

        content = update_java_links(content)
        if fname == "02_javascript_frontend.md":
            content = trim_chapter_02(content)
        if fname == "15_rest_web_apis.md":
            content = trim_chapter_15(content)

        content = add_prerequisites(content, fname)

        if fname == "25_security.md":
            new_251 = extract_from_python(py_content, "## 25.1 OWASP LLM Top 10")
            if new_251:
                replacement = adapt_for_java(new_251) + "\n\n"
                content = re.sub(
                    r"## 25\.1 OWASP[\s\S]*?(?=\n## 25\.2)",
                    lambda _m: replacement,
                    content,
                    count=1,
                )
            if "## What you'll learn" not in content:
                learn = extract_from_python(py_content, "## What you'll learn")
                if learn and learn in py_content:
                    pass  # skip if complex

        if fname in SECTIONS_TO_COPY:
            content = copy_sections(py_content, content, SECTIONS_TO_COPY[fname])

        interview = extract_interview_block(py_content)
        if interview:
            content = insert_before_next_or_end(content, interview)

        if content != original:
            java_path.write_text(content, encoding="utf-8")
            print(f"  synced: {fname}")

    # README
    readme = JAVA / "README.md"
    if readme.exists():
        text = update_java_links(readme.read_text(encoding="utf-8"))
        text = text.replace(
            "jQuery, Angular, React",
            "React, SSE (legacy jQuery/Angular awareness in Ch 2)",
        )
        text = text.replace(
            "REST & SOAP APIs](15_rest_soap_apis.md)",
            "REST Web APIs (Spring Boot)](15_rest_web_apis.md)",
        )
        text = text.replace(
            "Spring Boot WebFlux, Spring Security, JAX-WS, Bucket4j",
            "Spring Boot WebFlux, SSE streaming, Spring Security, Bucket4j",
        )
        readme.write_text(text, encoding="utf-8")
        print("  synced: README.md")

    if INDEX.exists():
        idx = INDEX.read_text(encoding="utf-8")
        updated = update_index_java_paths(idx)
        if updated != idx:
            INDEX.write_text(updated, encoding="utf-8")
            print("  updated: index.html")


if __name__ == "__main__":
    main()
