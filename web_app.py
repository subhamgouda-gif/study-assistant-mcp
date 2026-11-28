"""
Web Server & Interactive UI for the AI Study Assistant (MCP).

Serves:
- GET  /            Interactive beginner-friendly Study Assistant web UI
- GET  /health      Healthcheck endpoint for Railway
- GET  /api/topics  List all topics parsed from study notes
- POST /api/ask     Ask a question, explain a concept, summarize, or search notes
- POST /api/notes   Save a new study note section
- /mcp              Live Streamable HTTP MCP server endpoint (FastMCP)
"""

from __future__ import annotations

import asyncio
import contextlib
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

import assistant
import server

PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env")

# Configure FastMCP for hosted HTTP deployment behind a reverse proxy (Railway).
server.mcp.settings.stateless_http = True
server.mcp.settings.json_response = True
server.mcp.settings.transport_security = TransportSecuritySettings(
    enable_dns_rebinding_protection=False
)

_mcp_http_app = server.mcp.streamable_http_app()

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AI Study Assistant (MCP)</title>
  <style>
    :root {
      --bg: #0b1020;
      --panel: #131a2e;
      --panel-2: #1a2340;
      --border: #2a3558;
      --text: #e8ecf8;
      --muted: #9aa7c7;
      --accent: #6c8cff;
      --accent-2: #38d399;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: radial-gradient(circle at top, #162040 0%, var(--bg) 55%);
      color: var(--text);
      min-height: 100vh;
    }
    .container {
      max-width: 1100px;
      margin: 0 auto;
      padding: 24px 18px 40px;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 20px;
      padding-bottom: 16px;
      border-bottom: 1px solid var(--border);
    }
    h1 { margin: 0; font-size: 1.45rem; }
    .subtitle { color: var(--muted); font-size: 0.92rem; margin-top: 4px; }
    .badges { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
    .badge {
      padding: 6px 11px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
      background: var(--panel-2);
      border: 1px solid var(--border);
      color: var(--muted);
    }
    .badge.live { color: var(--accent-2); border-color: rgba(56, 211, 153, 0.4); }
    .grid {
      display: grid;
      grid-template-columns: 300px 1fr;
      gap: 18px;
    }
    @media (max-width: 820px) {
      .grid { grid-template-columns: 1fr; }
    }
    .card {
      background: rgba(19, 26, 46, 0.92);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 16px;
    }
    .card h2 {
      margin: 0 0 12px;
      font-size: 1rem;
      color: #fff;
    }
    .topic-list {
      display: flex;
      flex-direction: column;
      gap: 8px;
      margin-bottom: 16px;
    }
    .topic-btn {
      text-align: left;
      background: var(--panel-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 9px 11px;
      cursor: pointer;
      font-size: 0.88rem;
      transition: border-color 0.15s, transform 0.1s;
    }
    .topic-btn:hover { border-color: var(--accent); transform: translateY(-1px); }
    .topic-source { display: block; color: var(--muted); font-size: 0.75rem; margin-top: 2px; }
    label { display: block; font-size: 0.8rem; color: var(--muted); margin: 8px 0 4px; }
    input, textarea, select {
      width: 100%;
      background: #0e1426;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 12px;
      font: inherit;
      font-size: 0.92rem;
    }
    textarea { resize: vertical; min-height: 76px; }
    .btn {
      background: var(--accent);
      color: #fff;
      border: none;
      border-radius: 10px;
      padding: 10px 15px;
      font-weight: 600;
      cursor: pointer;
      font-size: 0.9rem;
    }
    .btn:disabled { opacity: 0.6; cursor: wait; }
    .btn-secondary {
      background: var(--panel-2);
      border: 1px solid var(--border);
      color: var(--text);
    }
    .controls {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      margin-top: 10px;
    }
    .messages {
      display: flex;
      flex-direction: column;
      gap: 12px;
      margin-top: 16px;
      max-height: 520px;
      overflow-y: auto;
    }
    .msg {
      border-radius: 12px;
      padding: 12px 14px;
      border: 1px solid var(--border);
      background: #0e1426;
      white-space: pre-wrap;
      line-height: 1.5;
      font-size: 0.92rem;
    }
    .msg.user { background: #182346; border-color: rgba(108, 140, 255, 0.4); }
    .tool-tag {
      display: inline-block;
      margin-bottom: 8px;
      padding: 3px 9px;
      border-radius: 6px;
      background: rgba(56, 211, 153, 0.14);
      color: var(--accent-2);
      font-size: 0.76rem;
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    }
    .empty { color: var(--muted); font-size: 0.9rem; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>AI Study Assistant</h1>
        <div class="subtitle">MCP-powered notes search, simple explanations, and topic summaries</div>
      </div>
      <div class="badges">
        <span class="badge live" id="modeBadge">Checking mode...</span>
        <span class="badge">MCP Endpoint: <code>/mcp</code></span>
      </div>
    </header>

    <div class="grid">
      <aside class="card">
        <h2>Saved Study Topics</h2>
        <div class="topic-list" id="topicList">
          <div class="empty">Loading topics...</div>
        </div>

        <hr style="border: 0; border-top: 1px solid var(--border); margin: 14px 0;">
        <h2>Add Study Note</h2>
        <form id="noteForm">
          <label for="noteTopic">Topic Title</label>
          <input id="noteTopic" placeholder="e.g. Vector Databases" required />
          <label for="noteContent">Note Content</label>
          <textarea id="noteContent" placeholder="Write simple study notes..." required></textarea>
          <div class="controls">
            <button class="btn btn-secondary" type="submit">Save Note via MCP</button>
          </div>
          <div id="noteStatus" class="subtitle" style="margin-top:8px;"></div>
        </form>
      </aside>

      <main class="card">
        <h2>Ask Your Study Notes</h2>
        <form id="askForm">
          <label for="modeSelect">Action</label>
          <select id="modeSelect">
            <option value="ask">Ask a Question</option>
            <option value="explain">Explain Simply</option>
            <option value="summarize">Summarize Topic</option>
            <option value="search">Search Notes</option>
          </select>
          <label for="questionInput">Ask or Search Anything</label>
          <input id="questionInput" placeholder="e.g. What is composition in Python? or What is MCP?" required />
          <div class="controls">
            <button class="btn" id="askBtn" type="submit">Ask Assistant</button>
            <button class="btn btn-secondary" type="button" onclick="quickAsk('ask', 'What is MCP?')">Try: What is MCP?</button>
            <button class="btn btn-secondary" type="button" onclick="quickAsk('summarize', 'FastMCP')">Try: Summarize FastMCP</button>
          </div>
        </form>

        <div class="messages" id="messages">
          <div class="empty">Click a topic on the left or ask a question above to see MCP tools fetch your notes.</div>
        </div>
      </main>
    </div>
  </div>

  <script>
    const topicListEl = document.getElementById("topicList");
    const messagesEl = document.getElementById("messages");
    const modeBadge = document.getElementById("modeBadge");
    const askForm = document.getElementById("askForm");
    const modeSelect = document.getElementById("modeSelect");
    const questionInput = document.getElementById("questionInput");
    const askBtn = document.getElementById("askBtn");

    function appendMessage(role, text, toolTrace = []) {
      const empty = messagesEl.querySelector(".empty");
      if (empty) empty.remove();
      const div = document.createElement("div");
      div.className = "msg " + role;
      if (toolTrace.length) {
        const tag = document.createElement("div");
        tag.className = "tool-tag";
        tag.textContent = "MCP: " + toolTrace.join(" -> ");
        div.appendChild(tag);
      }
      const body = document.createElement("div");
      body.textContent = text;
      div.appendChild(body);
      messagesEl.prepend(div);
    }

    async function loadTopics() {
      const res = await fetch("/api/topics");
      const data = await res.json();
      modeBadge.textContent = data.gemini_enabled
        ? `Gemini (${data.model}) + MCP`
        : "Local Notes Mode + MCP";
      topicListEl.innerHTML = "";
      if (!data.topics.length) {
        topicListEl.innerHTML = '<div class="empty">No notes found yet.</div>';
        return;
      }
      for (const item of data.topics) {
        const btn = document.createElement("button");
        btn.className = "topic-btn";
        btn.type = "button";
        btn.innerHTML = `${item.title}<span class="topic-source">${item.source_file}</span>`;
        btn.onclick = () => quickAsk("summarize", item.title);
        topicListEl.appendChild(btn);
      }
    }

    async function quickAsk(mode, query) {
      modeSelect.value = mode;
      questionInput.value = query;
      await submitQuery(mode, query);
    }

    async function submitQuery(mode, query) {
      askBtn.disabled = true;
      appendMessage("user", `[${mode}] ${query}`);
      try {
        const res = await fetch("/api/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mode, query }),
        });
        const data = await res.json();
        appendMessage("assistant", data.answer || data.error || "No response", data.tools_used || []);
      } catch (err) {
        appendMessage("assistant", "Error contacting server: " + err.message);
      } finally {
        askBtn.disabled = false;
      }
    }

    askForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const query = questionInput.value.trim();
      if (!query) return;
      await submitQuery(modeSelect.value, query);
    });

    document.getElementById("noteForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const topic = document.getElementById("noteTopic").value.trim();
      const content = document.getElementById("noteContent").value.trim();
      const statusEl = document.getElementById("noteStatus");
      statusEl.textContent = "Saving...";
      const res = await fetch("/api/notes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ topic, content }),
      });
      const data = await res.json();
      statusEl.textContent = data.message || data.error || "Done";
      if (res.ok) {
        document.getElementById("noteTopic").value = "";
        document.getElementById("noteContent").value = "";
        await loadTopics();
      }
    });

    loadTopics();
  </script>
</body>
</html>
"""


def _get_gemini_settings() -> tuple[Any | None, str]:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or api_key in {"your_gemini_api_key_here", "MY_GEMINI_API_KEY"}:
        return None, ""
    from google import genai
    from google.genai import types

    model = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash").strip()
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=20000,
            retry_options=types.HttpRetryOptions(attempts=2, initial_delay=0.5),
        ),
    )
    return client, model


def _friendly_gemini_error(exc: Exception) -> str:
    msg = str(exc)
    if "503" in msg or "UNAVAILABLE" in msg:
        return "Gemini is temporarily busy (503). Showing matching study notes via MCP instead:"
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        return "Gemini rate limit reached (429). Showing matching study notes via MCP instead:"
    return f"Gemini unavailable ({type(exc).__name__}). Showing matching study notes via MCP instead:"


_FALLBACK_MODELS_CACHE: list[str] | None = None


def _get_candidate_models(gemini_client: Any, primary_model: str) -> list[str]:
    """Return the primary model followed by any available fallback flash/gemini models."""
    global _FALLBACK_MODELS_CACHE
    candidates = [primary_model]
    if _FALLBACK_MODELS_CACHE is None:
        discovered: list[str] = []
        try:
            for m in gemini_client.models.list():
                name = (getattr(m, "name", "") or "").removeprefix("models/")
                actions = getattr(m, "supported_actions", None) or []
                if not name or name == primary_model:
                    continue
                if actions and "generateContent" not in actions:
                    continue
                if "flash" in name or "gemini" in name:
                    discovered.append(name)
        except Exception:
            discovered = []
        discovered.sort(key=lambda n: (0 if "flash" in n else 1, n), reverse=False)
        _FALLBACK_MODELS_CACHE = discovered[:4]

    for m in _FALLBACK_MODELS_CACHE:
        if m not in candidates:
            candidates.append(m)
    return candidates


def _execute_local_mcp_tool(mode: str, query: str) -> tuple[str, list[str]]:
    """Run matching MCP tools (saved notes first, then general reference lookup)."""
    keywords = assistant._extract_keywords(query)
    search_term = keywords or query

    if mode == "summarize":
        raw = server.get_topic_notes(search_term)
        tools = [f"get_topic_notes({search_term!r})"]
        if raw.startswith("Topic ") and "was not found" in raw:
            ref = server.search_reference(search_term)
            tools.append(f"search_reference({search_term!r})")
            return assistant._format_local_summary(ref), tools
        return assistant._format_local_summary(raw), tools

    if mode == "explain":
        raw = server.get_topic_notes(search_term)
        tools = [f"get_topic_notes({search_term!r})"]
        missing = [t for t in server._tokenize(keywords) if len(t) > 2 and t not in raw.lower()]
        if (raw.startswith("Topic ") and "was not found" in raw) or missing:
            ref = server.search_reference(search_term)
            tools.append(f"search_reference({search_term!r})")
            return f"(Not in your saved notes yet — looked up via MCP reference search)\n\n{ref}", tools
        return raw, tools

    raw = server.search_notes(search_term if mode == "ask" else query, max_results=2)
    tools = [f"search_notes({(search_term if mode == 'ask' else query)!r})"]
    missing = [
        tok for tok in server._tokenize(keywords)
        if len(tok) > 2 and tok not in raw.lower()
    ]
    if raw.startswith("No notes matched") or missing:
        ref = server.search_reference(search_term)
        tools.append(f"search_reference({search_term!r})")
        if not ref.startswith(("No external reference", "Reference lookup failed")):
            return (
                f"(Not in your saved study notes yet — found via MCP reference search)\n\n{ref}",
                tools,
            )
    return raw, tools


def _run_gemini_with_mcp_tools(
    gemini_client: Any,
    model: str,
    mode: str,
    query: str,
) -> tuple[str, list[str]]:
    """Use Gemini function calling backed by our FastMCP tool functions."""
    from google.genai import types

    tool_map = {
        "list_topics": lambda args: server.list_topics(),
        "search_notes": lambda args: server.search_notes(
            query=str(args.get("query", query)),
            max_results=int(args.get("max_results", 3)),
        ),
        "get_topic_notes": lambda args: server.get_topic_notes(
            topic=str(args.get("topic", query)),
        ),
        "add_note": lambda args: server.add_note(
            topic=str(args.get("topic", "")),
            content=str(args.get("content", "")),
        ),
        "search_reference": lambda args: server.search_reference(
            query=str(args.get("query", query)),
        ),
    }

    declarations = [
        types.FunctionDeclaration(
            name="list_topics",
            description="List all study topics available in the user's saved study notes.",
            parameters_json_schema={"type": "object", "properties": {}},
        ),
        types.FunctionDeclaration(
            name="search_notes",
            description="Search study notes by topic or keyword.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer"},
                },
                "required": ["query"],
            },
        ),
        types.FunctionDeclaration(
            name="get_topic_notes",
            description="Retrieve the complete study notes for a specific topic.",
            parameters_json_schema={
                "type": "object",
                "properties": {"topic": {"type": "string"}},
                "required": ["topic"],
            },
        ),
        types.FunctionDeclaration(
            name="search_reference",
            description="Search Wikipedia reference summaries when a topic is not in the saved study notes.",
            parameters_json_schema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        ),
    ]

    if mode == "explain":
        prompt_text = server.explain_simply(query)
    elif mode == "summarize":
        prompt_text = server.summarize_topic(query)
    elif mode == "search":
        prompt_text = f"Search my study notes (and reference if needed) for '{query}'."
    else:
        prompt_text = query

    contents: list[Any] = [
        types.Content(role="user", parts=[types.Part.from_text(text=prompt_text)])
    ]
    config = types.GenerateContentConfig(
        system_instruction=assistant.SYSTEM_INSTRUCTION,
        tools=[types.Tool(function_declarations=declarations)],
        temperature=0.3,
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
    )

    candidates = _get_candidate_models(gemini_client, model)
    last_exc: Exception | None = None
    active_model = model

    for candidate in candidates[:3]:
        active_model = candidate
        try:
            tools_used: list[str] = []
            turn_contents = list(contents)
            for _ in range(5):
                response = gemini_client.models.generate_content(
                    model=active_model,
                    contents=turn_contents,
                    config=config,
                )
                if not response.function_calls:
                    return (response.text or "").strip() or "No answer generated.", tools_used

                if response.candidates and response.candidates[0].content:
                    turn_contents.append(response.candidates[0].content)

                parts = []
                for fc in response.function_calls:
                    args = dict(fc.args) if fc.args else {}
                    tools_used.append(f"{fc.name}({args})")
                    fn = tool_map.get(fc.name)
                    result_text = fn(args) if fn else f"Unknown tool: {fc.name}"
                    parts.append(
                        types.Part.from_function_response(
                            name=fc.name,
                            response={"result": result_text},
                        )
                    )
                turn_contents.append(types.Content(role="user", parts=parts))

            return "Reached maximum tool steps.", tools_used
        except Exception as exc:
            last_exc = exc
            err_str = str(exc)
            if any(code in err_str for code in ("503", "404", "429", "DEADLINE_EXCEEDED")):
                print(f"[Gemini model fallback] {active_model} failed: {exc}", flush=True)
                continue
            raise

    if last_exc is not None:
        raise last_exc
    return "No Gemini model succeeded.", []


async def homepage(request: Request) -> HTMLResponse:
    return HTMLResponse(HTML_PAGE)


async def health(request: Request) -> JSONResponse:
    gemini_client, model = _get_gemini_settings()
    sections = server.load_note_sections()
    return JSONResponse(
        {
            "status": "ok",
            "topics": len(sections),
            "gemini_enabled": bool(gemini_client),
            "model": model or None,
        }
    )


async def api_topics(request: Request) -> JSONResponse:
    gemini_client, model = _get_gemini_settings()
    sections = server.load_note_sections()
    return JSONResponse(
        {
            "gemini_enabled": bool(gemini_client),
            "model": model or None,
            "topics": [
                {"title": sec.title, "source_file": sec.source_file}
                for sec in sections
            ],
        }
    )


async def api_ask(request: Request) -> JSONResponse:
    body = await request.json()
    mode = str(body.get("mode", "ask")).strip().lower()
    query = str(body.get("query", "")).strip()
    if not query:
        return JSONResponse({"error": "Please provide a question or topic."}, status_code=400)

    gemini_client, model = _get_gemini_settings()
    if gemini_client:
        try:
            answer, tools_used = await asyncio.to_thread(
                _run_gemini_with_mcp_tools, gemini_client, model, mode, query
            )
        except Exception as exc:
            print(f"[Gemini error] {type(exc).__name__}: {exc}", flush=True)
            answer, tools_used = _execute_local_mcp_tool(mode, query)
            answer = f"[{_friendly_gemini_error(exc)}]\n\n{answer}"
    else:
        answer, tools_used = _execute_local_mcp_tool(mode, query)

    return JSONResponse({"answer": answer, "tools_used": tools_used})


async def api_notes(request: Request) -> JSONResponse:
    body = await request.json()
    topic = str(body.get("topic", "")).strip()
    content = str(body.get("content", "")).strip()
    if not topic or not content:
        return JSONResponse({"error": "Both topic and content are required."}, status_code=400)
    message = server.add_note(topic=topic, content=content)
    return JSONResponse({"message": message})


@contextlib.asynccontextmanager
async def lifespan(app: Starlette):
    async with server.mcp.session_manager.run():
        yield


app = Starlette(
    routes=[
        Route("/", endpoint=homepage, methods=["GET"]),
        Route("/health", endpoint=health, methods=["GET"]),
        Route("/api/topics", endpoint=api_topics, methods=["GET"]),
        Route("/api/ask", endpoint=api_ask, methods=["POST"]),
        Route("/api/notes", endpoint=api_notes, methods=["POST"]),
        *_mcp_http_app.routes,
    ],
    lifespan=lifespan,
)
