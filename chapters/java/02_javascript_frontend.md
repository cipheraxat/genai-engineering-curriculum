# Chapter 2: JavaScript, AJAX, jQuery & Angular/React

> **Why JS for AI?** The frontend of every AI application is JavaScript. You need it for streaming chat UIs, real-time updates, API calls, and reactive interfaces.

---

## 2.1 JavaScript Essentials for AI Apps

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

## 2.3 jQuery (Legacy but Still in Enterprise)

jQuery is still found in many enterprise apps. Know enough to read and maintain it.

```javascript
// jQuery AJAX — calling an AI endpoint
$.ajax({
  url: '/api/chat',
  method: 'POST',
  contentType: 'application/json',
  data: JSON.stringify({ message: userInput }),
  success: function(response) {
    $('#chat-output').append(`<div class="ai-msg">${response.reply}</div>`);
  },
  error: function(xhr) {
    $('#chat-output').append('<div class="error">Something went wrong</div>');
  }
});

// Shorthand
$.post('/api/chat', { message: userInput }, function(data) {
  $('#response').text(data.reply);
});

// DOM manipulation (jQuery vs modern JS)
$('#send-btn').click(handleSend);                    // jQuery
document.getElementById('send-btn').addEventListener('click', handleSend); // Vanilla

$('.message').addClass('highlight');                  // jQuery
document.querySelectorAll('.message').forEach(el => el.classList.add('highlight'));
```

**When you'll encounter jQuery:** Legacy enterprise dashboards, WordPress integrations, older admin panels with AI features bolted on.

---

## 2.4 Angular for AI Applications

Angular is a **full framework** (opinionated, batteries-included). Used in enterprise AI dashboards.

```typescript
// chat.service.ts — Angular service for AI backend
import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';

interface ChatResponse {
  reply: string;
  sources: string[];
}

@Injectable({ providedIn: 'root' })
export class ChatService {
  private apiUrl = '/api/chat';

  constructor(private http: HttpClient) {}

  sendMessage(message: string): Observable<ChatResponse> {
    return this.http.post<ChatResponse>(this.apiUrl, { message });
  }

  // Streaming with SSE using Observable
  streamMessage(message: string): Observable<string> {
    return new Observable(observer => {
      const eventSource = new EventSource(
        `${this.apiUrl}/stream?q=${encodeURIComponent(message)}`
      );
      eventSource.onmessage = (event) => {
        const data = JSON.parse(event.data);
        if (data.done) {
          observer.complete();
          eventSource.close();
        } else {
          observer.next(data.token);
        }
      };
      eventSource.onerror = (err) => observer.error(err);
      return () => eventSource.close();  // Cleanup on unsubscribe
    });
  }
}
```

```typescript
// chat.component.ts — Angular chat component
import { Component } from '@angular/core';
import { ChatService } from './chat.service';

@Component({
  selector: 'app-chat',
  template: `
    <div class="chat-container">
      <div *ngFor="let msg of messages" [ngClass]="msg.role">
        {{ msg.content }}
      </div>
      <div *ngIf="isStreaming" class="typing-indicator">AI is typing...</div>
      <input [(ngModel)]="input" (keyup.enter)="send()" placeholder="Ask anything..." />
      <button (click)="send()" [disabled]="isStreaming">Send</button>
    </div>
  `
})
export class ChatComponent {
  messages: { role: string; content: string }[] = [];
  input = '';
  isStreaming = false;

  constructor(private chatService: ChatService) {}

  send() {
    if (!this.input.trim()) return;
    this.messages.push({ role: 'user', content: this.input });
    const query = this.input;
    this.input = '';
    this.isStreaming = true;

    let aiResponse = '';
    this.messages.push({ role: 'assistant', content: '' });

    this.chatService.streamMessage(query).subscribe({
      next: (token) => {
        aiResponse += token;
        this.messages[this.messages.length - 1].content = aiResponse;
      },
      complete: () => { this.isStreaming = false; },
      error: () => { this.isStreaming = false; }
    });
  }
}
```

### Angular vs React (Quick Comparison)

| Feature | Angular | React |
|---|---|---|
| **Type** | Full framework | Library |
| **Language** | TypeScript (required) | JS/TS (optional) |
| **State** | Services + RxJS | useState/useReducer/Redux |
| **Rendering** | Two-way binding | One-way data flow |
| **Learning Curve** | Steep | Moderate |
| **Enterprise Use** | Very common | Very common |
| **AI Ecosystem** | Smaller | Larger (Vercel AI SDK) |

---

## 2.5 React for AI Applications (Deep Dive)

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

**Next:** [Chapter 3 — LLM Orchestration: LangChain & LangGraph →](03_langchain_langgraph.md)
