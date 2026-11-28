"""Tests for the AI Study Assistant MCP server and local MCP client."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

import assistant  # noqa: E402
import server  # noqa: E402


@pytest.fixture()
def temp_notes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create a temporary notes directory for isolated unit tests."""
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    (notes_dir / "sample.txt").write_text(
        "# Model Context Protocol (MCP)\n"
        "MCP is an open protocol that connects AI assistants to external tools and data.\n"
        "\n"
        "# Python Decorators\n"
        "A decorator wraps a function to add behavior.\n"
        "```python\n"
        "# This comment inside code must NOT be treated as a topic heading\n"
        "@mcp.tool()\n"
        "def demo(): pass\n"
        "```\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("STUDY_NOTES_DIR", str(notes_dir))
    return notes_dir


def test_load_note_sections_ignores_code_block_comments(temp_notes: Path) -> None:
    sections = server.load_note_sections()
    titles = [sec.title for sec in sections]
    assert titles == ["Model Context Protocol (MCP)", "Python Decorators"]


def test_list_topics_and_search_notes(temp_notes: Path) -> None:
    topics = server.list_topics()
    assert "Model Context Protocol (MCP)" in topics
    assert "Python Decorators" in topics

    search_hit = server.search_notes("MCP")
    assert "Model Context Protocol (MCP)" in search_hit
    assert "open protocol" in search_hit

    search_miss = server.search_notes("quantum physics")
    assert "No notes matched" in search_miss


def test_get_topic_notes_exact_and_partial(temp_notes: Path) -> None:
    res = server.get_topic_notes("Decorators")
    assert "# Python Decorators" in res
    assert "wraps a function" in res


def test_add_note_saves_safely_inside_notes_dir(temp_notes: Path) -> None:
    msg = server.add_note(
        topic="FastMCP",
        content="FastMCP lets you create MCP tools with @mcp.tool().",
        filename="../evil/custom.txt",
    )
    assert "custom.txt" in msg
    saved_file = temp_notes / "custom.txt"
    assert saved_file.exists()
    assert "# FastMCP" in saved_file.read_text(encoding="utf-8")
    assert not (temp_notes.parent / "evil").exists()


def test_resources_and_prompts(temp_notes: Path) -> None:
    assert "Python Decorators" in server.topics_resource()
    assert "open protocol" in server.all_notes_resource()
    assert "MCP" in server.explain_simply("MCP")
    assert "Decorators" in server.summarize_topic("Decorators")


def test_mcp_stdio_server_end_to_end() -> None:
    """Spawn server.py over stdio and exercise tools, resources, and prompts via MCP."""

    async def _run() -> None:
        params = StdioServerParameters(
            command=sys.executable,
            args=[str(PROJECT_DIR / "server.py")],
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()

                tools_result = await session.list_tools()
                tool_names = {t.name for t in tools_result.tools}
                assert {"list_topics", "search_notes", "get_topic_notes", "add_note"} <= tool_names

                search_res = await session.call_tool("search_notes", {"query": "MCP"})
                text = "\n".join(b.text for b in search_res.content if hasattr(b, "text"))
                assert "Model Context Protocol" in text

                topic_res = await session.call_tool("get_topic_notes", {"topic": "FastMCP"})
                topic_text = "\n".join(b.text for b in topic_res.content if hasattr(b, "text"))
                assert "FastMCP" in topic_text

                resources_res = await session.list_resources()
                uris = {str(r.uri) for r in resources_res.resources}
                assert "notes://topics" in uris
                assert "notes://all" in uris

                prompt_res = await session.get_prompt("summarize_topic", {"topic": "FastMCP"})
                assert "FastMCP" in prompt_res.messages[0].content.text

    asyncio.run(_run())


def test_assistant_local_mode_single_question() -> None:
    reply = asyncio.run(assistant.run_assistant(question="What is MCP?", force_local=True))
    assert "Model Context Protocol" in reply


def test_web_app_endpoints(temp_notes: Path) -> None:
    from starlette.testclient import TestClient
    import web_app

    with TestClient(web_app.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        home = client.get("/")
        assert home.status_code == 200
        assert "AI Study Assistant" in home.text

        topics = client.get("/api/topics")
        assert topics.status_code == 200
        titles = [t["title"] for t in topics.json()["topics"]]
        assert "Model Context Protocol (MCP)" in titles

        ask = client.post("/api/ask", json={"mode": "ask", "query": "What is MCP?"})
        assert ask.status_code == 200
        assert "open protocol" in ask.json()["answer"]

        followup = client.post(
            "/api/ask",
            json={
                "mode": "summarize",
                "query": "summarize it",
                "history": [{"role": "user", "text": "What is MCP?"}],
            },
        )
        assert followup.status_code == 200
        assert "Summary from your study notes" in followup.json()["answer"]

        topic_res = client.get("/api/topic", params={"name": "Python Decorators"})
        assert topic_res.status_code == 200
        assert "wraps a function" in topic_res.json()["content"]

        export_res = client.get("/api/export")
        assert export_res.status_code == 200
        assert "# Model Context Protocol (MCP)" in export_res.text

        fc_res = client.post(
            "/api/study-kit",
            json={"topic": "Model Context Protocol (MCP)", "kind": "flashcards"},
        )
        assert fc_res.status_code == 200
        assert len(fc_res.json()["flashcards"]) >= 1

        quiz_res = client.post(
            "/api/study-kit",
            json={"topic": "Model Context Protocol (MCP)", "kind": "quiz"},
        )
        assert quiz_res.status_code == 200
        assert len(quiz_res.json()["quiz"]) >= 1

        courses_res = client.get("/api/courses", params={"category": "Python"})
        assert courses_res.status_code == 200
        assert any("Python" in c["title"] for c in courses_res.json()["courses"])

        yt_chat = client.post(
            "/api/ask",
            json={"mode": "ask", "query": "Recommend a Python YouTube course"},
        )
        assert yt_chat.status_code == 200
        assert "youtube.com/watch?v=" in yt_chat.json()["answer"]

        assert "Add Study Note" not in home.text
        assert "YouTube Courses" in home.text

        mcp_res = client.post(
            "/mcp",
            headers={
                "Accept": "application/json, text/event-stream",
                "Content-Type": "application/json",
            },
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest", "version": "1.0"},
                },
            },
        )
        assert mcp_res.status_code == 200
        assert "study-assistant" in mcp_res.text


def test_search_reference_and_general_topic_fallback(
    temp_notes: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import web_app

    monkeypatch.setattr(
        server,
        "search_reference",
        lambda query: (
            "## Object composition\n"
            "(Source: Wikipedia — https://en.wikipedia.org/wiki/Object_composition)\n\n"
            "In OOP, composition combines simple objects to build complex ones."
        ),
    )

    answer, tools_used = web_app._execute_local_mcp_tool(
        "ask", "what is composition in python"
    )
    assert "composition combines simple objects" in answer
    assert any(t.startswith("search_reference(") for t in tools_used)
