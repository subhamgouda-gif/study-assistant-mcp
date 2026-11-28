"""
AI Study Assistant (MCP Client + Gemini / Local Notes Mode).

Connects to `server.py` over stdio using the official MCP ClientSession,
discovers the study-note tools, and answers questions, explains concepts,
and summarizes topics using your saved study notes.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import re
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PROJECT_DIR = Path(__file__).resolve().parent
SERVER_SCRIPT = PROJECT_DIR / "server.py"

SYSTEM_INSTRUCTION = (
    "You are a friendly, beginner-focused AI Study Assistant. "
    "You have access to the user's saved study notes and reference search through MCP tools "
    "(`list_topics`, `search_notes`, `get_topic_notes`, `add_note`, `search_reference`). "
    "Always check the user's saved study notes first before answering. "
    "If the topic is in their saved notes, explain it clearly using those notes. "
    "If the topic is NOT in their saved notes, mention that briefly and still give a clear, "
    "simple, beginner-friendly answer using `search_reference` or your general knowledge."
)

STOP_WORDS = {
    "a", "an", "and", "are", "about", "can", "could", "do", "does", "explain",
    "for", "from", "how", "i", "in", "is", "it", "me", "my", "notes", "of",
    "on", "please", "simple", "simply", "summarize", "summary", "tell", "the",
    "this", "to", "topic", "what", "words", "you", "your",
}


def _extract_tool_text(result: Any) -> str:
    """Extract plain text from an MCP CallToolResult."""
    parts = [
        block.text
        for block in getattr(result, "content", [])
        if hasattr(block, "text") and block.text
    ]
    return "\n".join(parts).strip() or "(empty result)"


def _extract_keywords(text: str) -> str:
    """Strip common conversational stop words to form a clean search query."""
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    keywords = [t for t in tokens if t not in STOP_WORDS]
    return " ".join(keywords) if keywords else text.strip()


def _format_local_summary(notes_text: str) -> str:
    """Produce a concise bullet summary from retrieved note text without an LLM."""
    lines = [line.strip() for line in notes_text.splitlines() if line.strip()]
    bullets: list[str] = []
    for line in lines:
        if line.startswith("#") or line.startswith("(Source:"):
            continue
        cleaned = line.lstrip("-* ").strip()
        if cleaned:
            bullets.append(f"- {cleaned}")
        if len(bullets) >= 5:
            break
    if not bullets:
        return notes_text
    return "Summary from your study notes:\n" + "\n".join(bullets)


async def handle_local_query(session: ClientSession, user_input: str) -> str:
    """Handle a command or question using only the MCP server (no API key required)."""
    text = user_input.strip()
    lower = text.lower()

    if lower == "/topics":
        res = await session.call_tool("list_topics", {})
        return _extract_tool_text(res)

    if lower.startswith("/search "):
        query = text[8:].strip()
        res = await session.call_tool("search_notes", {"query": query})
        return _extract_tool_text(res)

    if lower.startswith("/summarize "):
        topic = text[11:].strip()
        res = await session.call_tool("get_topic_notes", {"topic": topic})
        return _format_local_summary(_extract_tool_text(res))

    if lower.startswith("/explain "):
        topic = text[9:].strip()
        res = await session.call_tool("get_topic_notes", {"topic": topic})
        return _extract_tool_text(res)

    keywords = _extract_keywords(text)
    if "summarize" in lower or "summary" in lower:
        res = await session.call_tool("get_topic_notes", {"topic": keywords})
        return _format_local_summary(_extract_tool_text(res))

    res = await session.call_tool("search_notes", {"query": keywords, "max_results": 2})
    notes_text = _extract_tool_text(res)
    missing = [
        tok for tok in re.findall(r"[a-z0-9]+", keywords.lower())
        if len(tok) > 2 and tok not in notes_text.lower()
    ]
    if notes_text.startswith("No notes matched") or missing:
        ref_res = await session.call_tool("search_reference", {"query": keywords or text})
        ref_text = _extract_tool_text(ref_res)
        if not ref_text.startswith(("No external reference", "Reference lookup failed")):
            return f"(Not in your saved notes yet — found via MCP reference search)\n\n{ref_text}"
    return notes_text


def _clean_json_schema(schema: dict[str, Any] | None) -> dict[str, Any]:
    """Remove JSON Schema metadata fields that Gemini FunctionDeclaration does not need."""
    if not schema:
        return {"type": "object", "properties": {}}
    cleaned = dict(schema)
    cleaned.pop("$schema", None)
    return cleaned


async def _build_gemini_tools(session: ClientSession) -> list[Any]:
    """Convert MCP server tools into Gemini FunctionDeclaration objects."""
    from google.genai import types

    tools_response = await session.list_tools()
    declarations = [
        types.FunctionDeclaration(
            name=tool.name,
            description=tool.description or "",
            parameters_json_schema=_clean_json_schema(tool.inputSchema),
        )
        for tool in tools_response.tools
    ]
    return [types.Tool(function_declarations=declarations)]


async def _preprocess_slash_command(session: ClientSession, user_input: str) -> str:
    """Turn slash commands into rich instructions (using MCP prompts when applicable)."""
    text = user_input.strip()
    lower = text.lower()

    if lower == "/topics":
        return "List all available topics in my study notes using the list_topics tool."
    if lower.startswith("/search "):
        query = text[8:].strip()
        return f"Search my study notes for '{query}' and show what you found."
    if lower.startswith("/explain "):
        topic = text[9:].strip()
        prompt_res = await session.get_prompt("explain_simply", {"topic": topic})
        if prompt_res.messages:
            return prompt_res.messages[0].content.text
        return f"Explain '{topic}' simply using my study notes."
    if lower.startswith("/summarize "):
        topic = text[11:].strip()
        prompt_res = await session.get_prompt("summarize_topic", {"topic": topic})
        if prompt_res.messages:
            return prompt_res.messages[0].content.text
        return f"Summarize the topic '{topic}' using my study notes."
    return text


async def handle_gemini_query(
    session: ClientSession,
    gemini_client: Any,
    gemini_tools: list[Any],
    model: str,
    user_input: str,
) -> str:
    """Run a Gemini tool-calling turn backed by the MCP server."""
    from google.genai import types

    prompt_text = await _preprocess_slash_command(session, user_input)
    contents: list[Any] = [
        types.Content(role="user", parts=[types.Part.from_text(text=prompt_text)])
    ]
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        tools=gemini_tools,
        temperature=0.3,
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
    )

    for _ in range(6):
        response = await asyncio.to_thread(
            gemini_client.models.generate_content,
            model=model,
            contents=contents,
            config=config,
        )

        if not response.function_calls:
            return (response.text or "").strip() or "I could not generate an answer."

        if response.candidates and response.candidates[0].content:
            contents.append(response.candidates[0].content)

        function_response_parts = []
        for fc in response.function_calls:
            args = dict(fc.args) if fc.args else {}
            print(f"[MCP] Calling tool '{fc.name}' with {args}")
            tool_result = await session.call_tool(fc.name, args)
            tool_text = _extract_tool_text(tool_result)
            function_response_parts.append(
                types.Part.from_function_response(
                    name=fc.name,
                    response={"result": tool_text},
                )
            )

        contents.append(types.Content(role="user", parts=function_response_parts))

    return "Reached maximum tool-calling steps before getting a final answer."


def _get_gemini_client(force_local: bool) -> tuple[Any | None, str]:
    """Initialize the Gemini client if a valid GEMINI_API_KEY is available."""
    if force_local:
        return None, ""

    load_dotenv(PROJECT_DIR / ".env")
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or api_key in {"your_gemini_api_key_here", "MY_GEMINI_API_KEY"}:
        return None, ""

    from google import genai
    from google.genai import types

    model = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash").strip()
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=15000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    return client, model


def _print_help() -> None:
    print(
        "\nCommands:\n"
        "  Ask any question       e.g. What is MCP?\n"
        "  /topics                List all topics in your notes\n"
        "  /search <query>        Search notes by keyword\n"
        "  /explain <topic>       Explain a difficult concept simply\n"
        "  /summarize <topic>     Summarize a selected topic\n"
        "  /help                  Show this help menu\n"
        "  /quit                  Exit\n"
    )


async def run_assistant(question: str | None = None, force_local: bool = False) -> str:
    """Start the MCP server over stdio and answer either one question or chat interactively."""
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_SCRIPT)],
        env=dict(os.environ),
    )

    gemini_client, model = _get_gemini_client(force_local)

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            gemini_tools = (
                await _build_gemini_tools(session) if gemini_client else []
            )

            async def answer(user_text: str) -> str:
                if gemini_client:
                    return await handle_gemini_query(
                        session, gemini_client, gemini_tools, model, user_text
                    )
                return await handle_local_query(session, user_text)

            if question is not None:
                reply = await answer(question)
                print(reply)
                return reply

            mode_label = (
                f"Gemini ({model}) + MCP"
                if gemini_client
                else "Local Notes Mode + MCP (set GEMINI_API_KEY in .env for AI answers)"
            )
            print("=" * 60)
            print("AI Study Assistant (MCP)")
            print(f"Mode: {mode_label}")
            print("Type /help for commands or /quit to exit.")
            print("=" * 60)

            while True:
                try:
                    user_text = input("\nYou: ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nGoodbye!")
                    break

                if not user_text:
                    continue
                if user_text.lower() in {"/quit", "/exit", "quit", "exit"}:
                    print("Goodbye!")
                    break
                if user_text.lower() == "/help":
                    _print_help()
                    continue

                reply = await answer(user_text)
                print(f"\nAssistant:\n{reply}")

    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description="MCP-Powered AI Study Assistant")
    parser.add_argument(
        "-q", "--question",
        type=str,
        default=None,
        help="Ask a single question and exit.",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Run in Local Notes Mode without calling Gemini.",
    )
    args = parser.parse_args()
    asyncio.run(run_assistant(question=args.question, force_local=args.local))


if __name__ == "__main__":
    main()
