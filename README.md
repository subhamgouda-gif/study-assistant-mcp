# AI Study Assistant (MCP Project)

A beginner-friendly **Model Context Protocol (MCP)** project that connects an AI assistant to your local study notes (`notes/study_notes.txt`) using **Python**, **FastMCP**, and **Gemini**.

---

## How It Works

```text
You ask a question ("Explain MCP in simple words.")
        │
        ▼
AI Assistant (assistant.py + Gemini)
        │  uses MCP Client (stdio)
        ▼
MCP Server (server.py via FastMCP)
        │  searches & reads
        ▼
Study Notes (notes/*.txt, notes/*.md)
        │
        ▼
AI explains or summarizes using your saved notes!
```

## Features

- **Search notes by topic or keyword** (`search_notes`)
- **List all study topics** (`list_topics`)
- **Fetch full notes for a topic** (`get_topic_notes`)
- **Save new study notes** (`add_note`)
- **Ask questions, get simple explanations, or summarize topics** via `assistant.py`
- **Works with or without an API key**:
  - **Gemini Mode** (when `GEMINI_API_KEY` is set): Gemini autonomously calls the MCP tools to search and read your notes, then answers clearly.
  - **Local Notes Mode** (no API key needed): Still runs the real MCP client & server over `stdio`, queries your notes via MCP tools, and displays formatted answers and summaries.

---

## Project Structure

```text
study-assistant-mcp/
├── notes/
│   └── study_notes.txt        # Plain text study notes (add your own .txt or .md files here!)
├── tests/
│   └── test_server.py         # Automated tests for notes parsing, MCP server, and web app
├── server.py                  # FastMCP server exposing tools, resources, and prompts
├── assistant.py               # MCP client + Gemini AI assistant CLI
├── web_app.py                 # Web UI + REST API + Streamable HTTP MCP server (/mcp)
├── Procfile                   # Process start command for cloud deployment
├── railway.json               # Railway Railpack deployment configuration
├── mcp_config.example.json    # Example MCP config for Cursor / Claude Desktop
├── requirements.txt           # Python dependencies
├── .env.example               # Environment template for GEMINI_API_KEY
└── README.md
```

---

## Quick Start

### 1. Activate the virtual environment

```powershell
# From inside study-assistant-mcp/
.\.venv\Scripts\Activate.ps1
```

If creating a fresh environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. (Optional) Add your Gemini API key

Copy `.env.example` to `.env` and set your key:

```env
GEMINI_API_KEY=your_actual_api_key_here
```

*(If you skip this step, the assistant automatically runs in **Local Notes Mode** using the MCP server directly.)*

### 3. Run the AI Study Assistant

Interactive mode:

```powershell
python assistant.py
```

Or ask a single question directly:

```powershell
python assistant.py --question "What is MCP?"
```

### Interactive Commands

Inside `assistant.py`:
- Ask any question naturally: `What is MCP?`, `Explain async and await simply`
- `/topics` — list all topics in your notes
- `/search <keyword>` — search your notes via MCP
- `/explain <topic>` — get a beginner-friendly explanation of a concept
- `/summarize <topic>` — summarize a selected topic
- `/quit` — exit

---

## Using with Cursor (or Claude Desktop)

You can connect `server.py` directly to **Cursor** so Cursor's built-in AI uses your study notes as an MCP tool:

1. Open Cursor Settings -> **MCP** -> **Add new MCP server** (or edit `.cursor/mcp.json`).
2. Add the configuration from `mcp_config.example.json` (using full paths to `.venv\Scripts\python.exe` and `server.py`).

---

## Running Tests

```powershell
pytest
```
