# Chapter 12: UI/UX Design Patterns for AI Interfaces

> **Your tutor's note:** UX separates AI toys from AI products. Confidence indicators, citations, feedback buttons, and graceful failures build user trust.

---

## What you'll learn in this chapter

| Section | Topic | Why it matters |
|---------|-------|----------------|
| §12.1 | Core Patterns | Core patterns: streaming text, citation chips, confidence bars, suggested follow-ups, and human handoff. |
| §12.2 | Implementation Examples | Implementation examples you can adapt — wire these to your FastAPI backend from Chapter 15. |
| §12.3 | Anti-Patterns to Avoid | Anti-patterns: hiding uncertainty, no sources, infinite loading, and unbounded context — avoid these in production. |
| §12.5 | Citation cards & tool-call UI | Expandable source cards and live tool-status UI for agent products — interview differentiator. |

**Prerequisites:** Chapters 2 and 15 (React/SSE + FastAPI). UX patterns wire to streaming APIs.




**In production today:** Regulators and enterprise buyers ask: 'How do users know when AI is wrong?' Good AI UX shows sources, uncertainty, and escalation paths — not just a chat bubble.

**Checkpoint:** Design a chat UI mockup with streaming, source cards, thumbs up/down, and a 'I don't know' state.

---

## 12.1 Core Patterns

**Tutor's framing:** Core patterns: streaming text, citation chips, confidence bars, suggested follow-ups, and human handoff.

| Pattern | What | Example |
|---|---|---|
| **Progressive Disclosure** | Show output gradually | Token-by-token streaming |
| **Confidence Indicators** | Show certainty level | "85% confident" + color bar |
| **Explainability** | Show reasoning | "Sources: [doc1], [doc2]" |
| **Graceful Degradation** | Handle failures elegantly | "I couldn't find that. Try rephrasing?" |
| **Human-in-the-Loop** | Let users correct AI | Thumbs up/down, edit suggestion |
| **Suggested Actions** | Guide users | Clickable chips: "Summarize", "Translate" |
| **Skeleton Loading** | Show shape before content | Animated placeholder blocks |

---

## 12.2 Implementation Examples

**Tutor's framing:** Implementation examples you can adapt — wire these to your FastAPI backend from Chapter 15.

```jsx
// Confidence Indicator
function ConfidenceBar({ score }) {
  const color = score > 0.8 ? 'green' : score > 0.5 ? 'yellow' : 'red';
  return (
    <div className="flex items-center gap-2 text-sm text-gray-500">
      <div className="w-20 h-2 bg-gray-200 rounded">
        <div className={`h-full bg-${color}-500 rounded`}
             style={{ width: `${score * 100}%` }} />
      </div>
      <span>{Math.round(score * 100)}% confident</span>
    </div>
  );
}

// Source Citations
function SourceCitations({ sources }) {
  return (
    <div className="mt-2 text-xs text-gray-400">
      <span>Sources: </span>
      {sources.map((src, i) => (
        <a key={i} href={src.url} className="text-blue-400 hover:underline mx-1">
          [{i + 1}] {src.title}
        </a>
      ))}
    </div>
  );
}

// Feedback (Thumbs Up/Down for RLHF)
function Feedback({ messageId, onFeedback }) {
  const [selected, setSelected] = useState(null);
  const handleClick = (type) => { setSelected(type); onFeedback(messageId, type); };
  return (
    <div className="flex gap-1 mt-1">
      <button onClick={() => handleClick('up')}
        className={selected === 'up' ? 'text-green-500' : 'text-gray-300'}>👍</button>
      <button onClick={() => handleClick('down')}
        className={selected === 'down' ? 'text-red-500' : 'text-gray-300'}>👎</button>
    </div>
  );
}

// Suggested Actions
function SuggestedActions({ onSelect }) {
  const suggestions = ["Summarize this", "Explain simply", "Find related topics", "Translate"];
  return (
    <div className="flex flex-wrap gap-2 my-4">
      {suggestions.map(s => (
        <button key={s} onClick={() => onSelect(s)}
          className="px-3 py-1 border rounded-full text-sm hover:bg-blue-50">{s}</button>
      ))}
    </div>
  );
}
```

---

## 12.3 Anti-Patterns to Avoid

**Tutor's framing:** Anti-patterns: hiding uncertainty, no sources, infinite loading, and unbounded context — avoid these in production.

- **No loading state** — Users think the app froze
- **No error messages** — Silently failing LLM calls
- **Overloading with controls** — Too many knobs (temperature, top-p) for non-technical users
- **No way to regenerate** — Users stuck with bad responses
- **Showing raw JSON** — Always parse and format AI output

---

## 12.5 Citation Cards & Tool-Call UI

**Tutor's framing:** Enterprise buyers judge AI products on trust UX. Citations prove grounding; tool-call UI proves the agent is doing real work — not hallucinating actions.

### Expandable citation cards (RAG)

```jsx
import { useState } from "react";

function CitationCard({ source, index }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="border rounded-lg p-2 mt-2 text-sm">
      <button
        type="button"
        onClick={() => setOpen(!open)}
        className="font-medium text-blue-600 hover:underline"
        aria-expanded={open}
      >
        [{index + 1}] {source.title} — p.{source.page}
      </button>
      {open && (
        <blockquote className="mt-2 pl-3 border-l-2 text-gray-600">
          {source.snippet}
        </blockquote>
      )}
    </div>
  );
}

function AssistantMessage({ content, sources, confidence }) {
  if (confidence < 0.5) {
    return (
      <div className="bg-amber-50 border border-amber-200 rounded p-3">
        <p>I couldn't find reliable sources for that. Try rephrasing or contact support.</p>
      </div>
    );
  }
  return (
    <div aria-live="polite">
      <p>{content}</p>
      {sources?.length > 0 && (
        <div className="mt-3">
          <span className="text-xs text-gray-500 uppercase">Sources</span>
          {sources.map((s, i) => (
            <CitationCard key={s.id} source={s} index={i} />
          ))}
        </div>
      )}
    </div>
  );
}
```

### Tool-call status (agents)

When the model invokes MCP tools, show progress — users abandon chat if nothing happens for 10+ seconds.

```jsx
function ToolCallStatus({ tools }) {
  if (!tools?.length) return null;
  return (
    <ul className="text-sm text-gray-500 space-y-1 my-2" aria-live="polite">
      {tools.map((t) => (
        <li key={t.id} className="flex items-center gap-2">
          {t.status === "running" && <span className="animate-pulse">⏳</span>}
          {t.status === "done" && <span>✓</span>}
          {t.status === "error" && <span className="text-red-500">✗</span>}
          <span>{t.name}</span>
          {t.summary && <span className="text-gray-400">— {t.summary}</span>}
        </li>
      ))}
    </ul>
  );
}

// Wire to SSE events from FastAPI: event: tool_start | tool_end
// { "tool": "search_docs", "status": "running" }
```

### Three UI states (memorize for interviews)

| State | When | UI |
|-------|------|-----|
| **Grounded** | Retrieval score high, faithfulness pass | Answer + citation cards |
| **Partial** | Weak retrieval | Answer + "limited sources" banner |
| **Refuse** | No relevant docs or policy block | No fake answer — suggest rephrase or human |

---



<!-- interview-prep-2026 -->

## Interview Questions & Answers

**Tutor's framing:** Product-minded AI engineers differentiate on trust UX — citations, feedback loops, and graceful failure — not just model quality.

**Q: How should a RAG chat UI display sources to build user trust?**
> Inline citation chips linked to expandable source cards (title, snippet, page). Never hide retrieval entirely. If no sources pass confidence threshold, show "I couldn't find supporting docs" instead of a confident wrong answer.

**Q: What feedback mechanisms should you log in production?**
> Thumbs up/down per message, optional free-text on downvote, copy/export transcript, and "escalate to human" with full context (question, answer, retrieved chunk IDs). Feed downvotes into golden eval sets (Chapter 7).

**Q: How do you design for low-confidence answers?**
> Three states: (1) high confidence + citations, (2) partial — answer with "based on limited sources" warning, (3) refuse — suggest rephrasing or human help. Never identical UI for all three; users learn when to trust the bot.

**Q: What accessibility requirements matter for streaming chat?**
> `aria-live="polite"` on the message region, keyboard-navigable suggested prompts, focus management after send, sufficient color contrast on citation links. Regulated buyers (finance, healthcare) ask this explicitly.

---

<!-- gap-section-2026 -->

## 12.4 Production UX requirements (2026 supplement)

**Tutor's framing:** Enterprise and regulated buyers expect accessibility and audit-friendly UX — not just a chat bubble.

**Accessibility (WCAG):** Streamed text must live in an `aria-live="polite"` region; citation links need discernible names; keyboard navigation for suggested actions.

**Human escalation flow:** When confidence is low or user clicks "Talk to human," preserve conversation transcript + retrieved sources for the support agent — don't discard context.

**Complete streaming chat checklist:** loading state → token stream → citation cards per claim → thumbs up/down → "I don't know" empty state → error retry → copy/export transcript.

**Next:** [Chapter 13 — Containerization & Microservices Architecture →](13_containers_microservices.md)