# Chapter 12: UI/UX Design Patterns for AI Interfaces

> **AI interfaces are different** from traditional UIs. Output is non-deterministic, latency is variable, and users need to understand what the AI can and can't do.

---

## 12.1 Core Patterns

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

- **No loading state** — Users think the app froze
- **No error messages** — Silently failing LLM calls
- **Overloading with controls** — Too many knobs (temperature, top-p) for non-technical users
- **No way to regenerate** — Users stuck with bad responses
- **Showing raw JSON** — Always parse and format AI output

---

**Next:** [Chapter 13 — Containerization & Microservices Architecture →](13_containers_microservices.md)
