# Chapter 2: JavaScript, AJAX & React for AI Apps

> **Your tutor's note:** Every AI product has a face — the chat UI. This chapter teaches the JavaScript side: streaming responses, SSE, and React patterns you'll wire to your Python backends.

---

## What you'll learn in this chapter

| Section | Topic | Why it matters |
|---------|-------|----------------|
| §2.1 | JavaScript Essentials for AI Apps | Modern AI frontends are async-first — `fetch`, Promises, and `async/await` mirror the Python async patterns from Chapter 1. |
| §2.2 | AJAX — Asynchronous API Communication | AJAX and SSE are how the browser talks to your LLM API without full page reloads. |
| §2.3 | Legacy enterprise UIs (awareness) | jQuery/Angular still exist in old dashboards — not interview focus; know they call the same REST/SSE APIs. |
| §2.4 | React for AI Applications (Deep Dive) | React + hooks is the dominant stack for new AI UIs. |

**Prerequisites:** Chapter 1 (Python async). Read Chapter 15 (FastAPI/SSE) before building a full-stack chat — or skim it first if you prefer frontend-first.





**In production today:** In 2026, users expect token-by-token streaming, source citations, and responsive chat UIs. Python builds the brain; JavaScript builds the experience. Full-stack AI engineers must speak both languages.

**Checkpoint:** Build a React chat component that consumes an SSE stream from FastAPI and renders tokens as they arrive.

---

## 2.1 JavaScript Essentials for AI Apps

**Tutor's framing:** Modern AI frontends are async-first — `fetch`, Promises, and `async/await` mirror the Python async patterns from Chapter 1.

### Async/Await (Calling LLM APIs from the Browser)

```javascript
// Modern async pattern — calling your AI backend
async function askAI(question) {
  const response = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message: question })
  });

  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return await response.json();
}

// Usage
const answer = await askAI("What is RAG?");
console.log(answer.reply);
```

### Streaming with Fetch (Token-by-Token from LLM)

```javascript
async function streamAI(question, onToken) {
  const response = await fetch('/api/chat/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message: question })
  });

  const reader = response.body.getReader();
  const decoder = new TextDecoder();

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    const chunk = decoder.decode(value);
    onToken(chunk);  // Callback for each token
  }
}

// Usage: update UI token by token
let fullResponse = '';
await streamAI("Explain transformers", (token) => {
  fullResponse += token;
  document.getElementById('output').textContent = fullResponse;
});
```

### Promises & Error Handling

```javascript
// Promise.all for parallel API calls (like Python's asyncio.gather)
const [embedding, classification] = await Promise.all([
  fetch('/api/embed', { method: 'POST', body: JSON.stringify({ text }) }),
  fetch('/api/classify', { method: 'POST', body: JSON.stringify({ text }) })
]);

// Retry logic for flaky LLM APIs
async function retryFetch(url, options, maxRetries = 3) {
  for (let attempt = 0; attempt < maxRetries; attempt++) {
    try {
      const res = await fetch(url, options);
      if (res.ok) return res;
      if (res.status === 429) {  // Rate limited
        await new Promise(r => setTimeout(r, 1000 * (2 ** attempt)));
        continue;
      }
      throw new Error(`HTTP ${res.status}`);
    } catch (err) {
      if (attempt === maxRetries - 1) throw err;
    }
  }
}
```

### ES6+ Features Used Everywhere

```javascript
// Destructuring — common in React props and API responses
const { messages, isLoading, error } = useChat();
const { data: { choices } } = await response.json();

// Spread operator — immutable state updates in React
const newMessages = [...messages, { role: 'user', content: input }];

// Optional chaining — safe access on potentially null LLM responses
const content = response?.choices?.[0]?.message?.content ?? 'No response';

// Template literals — building prompts
const prompt = `Summarize the following in ${language}:\n\n${document}`;

// Array methods — processing search results
const topResults = results
  .filter(r => r.score > 0.8)
  .sort((a, b) => b.score - a.score)
  .slice(0, 5)
  .map(r => r.content);
```

---

## 2.2 AJAX — Asynchronous API Communication

**Tutor's framing:** AJAX and SSE are how the browser talks to your LLM API without full page reloads. SSE is the standard for streaming chat.

AJAX = sending HTTP requests without reloading the page. Foundation of every AI chat interface.

```javascript
// Modern AJAX with fetch (preferred)
async function sendToLLM(messages) {
  const res = await fetch('/api/chat', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'Authorization': `Bearer ${token}`
    },
    body: JSON.stringify({ messages, model: 'gpt-4o' })
  });
  return res.json();
}

// Server-Sent Events (SSE) — server pushes tokens to client
const evtSource = new EventSource('/api/stream?query=explain+RAG');
evtSource.onmessage = (event) => {
  const data = JSON.parse(event.data);
  if (data.done) {
    evtSource.close();
  } else {
    appendToken(data.token);
  }
};

// WebSocket — bidirectional, for real-time AI apps
const ws = new WebSocket('wss://api.example.com/chat');
ws.onopen = () => ws.send(JSON.stringify({ type: 'query', text: 'Hello' }));
ws.onmessage = (event) => {
  const msg = JSON.parse(event.data);
  displayMessage(msg);
};
```

---

## 2.3 Legacy enterprise UIs (awareness only)

**Tutor's framing:** Not tested in typical AI engineer interviews. Some banks and enterprises still run **jQuery** or **Angular** dashboards — they call the same FastAPI `/api/chat` and SSE endpoints you build in Chapter 15. If you inherit a legacy UI, read existing `$.ajax` or Angular `HttpClient` calls and wire them to your new backend; greenfield AI products use **React** (§2.4) or the Vercel AI SDK (§2.5).

---

## 2.4 React for AI Applications (Deep Dive)

**Tutor's framing:** React + hooks is the dominant stack for new AI UIs. Master `useState`, streaming fetch, and component composition here.

### Streaming Chat UI (Full Implementation)

```jsx
import { useState, useRef, useEffect } from 'react';

export default function ChatWindow() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [isStreaming, setIsStreaming] = useState(false);
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const sendMessage = async () => {
    if (!input.trim() || isStreaming) return;

    const userMsg = { role: 'user', content: input };
    setMessages(prev => [...prev, userMsg]);
    setInput('');
    setIsStreaming(true);
    setMessages(prev => [...prev, { role: 'assistant', content: '' }]);

    try {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ messages: [...messages, userMsg] })
      });

      const reader = res.body.getReader();
      const decoder = new TextDecoder();

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        const chunk = decoder.decode(value);
        setMessages(prev => {
          const updated = [...prev];
          updated[updated.length - 1] = {
            ...updated[updated.length - 1],
            content: updated[updated.length - 1].content + chunk
          };
          return updated;
        });
      }
    } catch (err) {
      console.error('Stream error:', err);
    } finally {
      setIsStreaming(false);
    }
  };

  return (
    <div className="flex flex-col h-screen max-w-3xl mx-auto">
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {messages.map((msg, i) => (
          <div key={i} className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
            <div className={`rounded-lg p-3 max-w-[80%] ${
              msg.role === 'user' ? 'bg-blue-500 text-white' : 'bg-gray-100'
            }`}>
              {msg.content}
              {isStreaming && i === messages.length - 1 && msg.role === 'assistant' && (
                <span className="animate-pulse">▊</span>
              )}
            </div>
          </div>
        ))}
        <div ref={bottomRef} />
      </div>
      <div className="p-4 border-t flex gap-2">
        <input value={input} onChange={e => setInput(e.target.value)}
          onKeyDown={e => e.key === 'Enter' && sendMessage()}
          placeholder="Type a message..." className="flex-1 border rounded-lg px-4 py-2"
          disabled={isStreaming} />
        <button onClick={sendMessage} disabled={isStreaming}
          className="bg-blue-500 text-white px-6 py-2 rounded-lg disabled:opacity-50">Send</button>
      </div>
    </div>
  );
}
```

### Vercel AI SDK (Shortcut for AI React Apps)

```jsx
// app/api/chat/route.js (Next.js backend)
import { openai } from '@ai-sdk/openai';
import { streamText } from 'ai';

export async function POST(req) {
  const { messages } = await req.json();
  const result = streamText({ model: openai('gpt-4o'), messages });
  return result.toDataStreamResponse();
}

// app/page.jsx (React frontend — 10 lines for a full chat!)
'use client';
import { useChat } from 'ai/react';

export default function Chat() {
  const { messages, input, handleInputChange, handleSubmit, isLoading } = useChat();
  return (
    <div>
      {messages.map(m => <div key={m.id}>{m.role}: {m.content}</div>)}
      <form onSubmit={handleSubmit}>
        <input value={input} onChange={handleInputChange} />
        <button type="submit" disabled={isLoading}>Send</button>
      </form>
    </div>
  );
}
```

### Rendering Markdown/Code from AI

```jsx
import ReactMarkdown from 'react-markdown';
import { Prism as SyntaxHighlighter } from 'react-syntax-highlighter';
import { oneDark } from 'react-syntax-highlighter/dist/esm/styles/prism';

function AIMessage({ content }) {
  return (
    <ReactMarkdown
      components={{
        code({ node, inline, className, children, ...props }) {
          const match = /language-(\w+)/.exec(className || '');
          return !inline && match ? (
            <SyntaxHighlighter style={oneDark} language={match[1]}>
              {String(children).replace(/\n$/, '')}
            </SyntaxHighlighter>
          ) : (
            <code className="bg-gray-100 px-1 rounded" {...props}>{children}</code>
          );
        }
      }}
    >{content}</ReactMarkdown>
  );
}
```

---



<!-- interview-prep-2026 -->

## Interview Questions & Answers

**Tutor's framing:** Full-stack AI roles expect you to explain streaming UX and why API keys never live in the browser. These questions appear in full-stack and frontend-heavy loops.

**Q: How do you stream LLM tokens from a Python backend to a React frontend?**
> Backend: FastAPI `StreamingResponse` with `text/event-stream`, yielding `data: {token}\n\n` per chunk. Frontend: `fetch` + `response.body.getReader()` (or Vercel AI SDK `useChat`) to append tokens to state. SSE is one-way and proxy-friendly; WebSocket when you need bidirectional tool-status updates.

**Q: Why must the OpenAI/Anthropic API key stay on the server?**
> Browser-exposed keys can be scraped from DevTools and abused at your cost. Pattern: React → your `/api/chat` route → LLM provider. The client never sees the provider key. Same rule applies to vector DB credentials.

**Q: SSE vs WebSocket for a RAG chat app — which do you pick?**
> Default to **SSE** for token streaming — simpler, works through corporate proxies, auto-reconnects. Use **WebSocket** when the client must send mid-stream signals (cancel generation, voice duplex, live collaboration). Most interviewers accept SSE for standard chat.

**Q: What UX patterns reduce perceived latency in AI apps?**
> Show typing indicator immediately, stream tokens (don't wait for full response), skeleton loaders for citations, optimistic UI for "Send," and disable submit while streaming. Surface retrieved source titles as they arrive, not only at the end.

---

<!-- gap-section-2026 -->

## 2.5 Modern AI frontend stack (2026 supplement)

**Tutor's framing:** Greenfield AI UIs in 2026 rarely start from raw fetch + DOM. Teams standardize on React meta-frameworks and AI-specific SDKs.

| Approach | When to use |
|----------|-------------|
| **Vercel AI SDK** (`useChat`, `useCompletion`) | Fastest path to streaming chat with tool-call UI — handles SSE parsing and message state |
| **Next.js App Router** | Production SSR/edge + API routes proxying LLM keys server-side |
| **Raw fetch + ReadableStream** | Full control; what this chapter teaches — still the foundation |

**SSE vs WebSocket for LLM streams:** SSE is one-way (server → client) and works through most corporate proxies — use it for token streaming. WebSocket fits bidirectional flows (live tool status, multi-user collab, voice). Most RAG chat apps use SSE.

```tsx
// Vercel AI SDK — industry default for React chat UIs (2026)
import { useChat } from "ai/react";

export function Chat() {
  const { messages, input, handleSubmit, handleInputChange, isLoading } = useChat({
    api: "/api/chat",  // Your FastAPI or Next.js route proxy
  });
  return (
    <form onSubmit={handleSubmit}>
      {messages.map(m => <div key={m.id}>{m.role}: {m.content}</div>)}
      <input value={input} onChange={handleInputChange} disabled={isLoading} />
    </form>
  );
}
```

**Next:** [Chapter 3 — LLM Orchestration: LangChain & LangGraph →](03_langchain_langgraph.md)