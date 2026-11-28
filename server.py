"""
MCP Server for the AI Study Assistant.

Exposes local study notes (plain .txt and .md files) to any MCP-compatible AI
client (Gemini CLI assistant, Cursor, Claude Desktop, etc.) using FastMCP.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import httpx
from mcp.server.fastmcp import FastMCP

DEFAULT_NOTES_DIR = Path(__file__).resolve().parent / "notes"

mcp = FastMCP("study-assistant")


@dataclass
class NoteSection:
    """Represents a single topic section parsed from a study notes file."""

    title: str
    content: str
    source_file: str
    line_start: int


def get_notes_dir() -> Path:
    """Return the configured directory containing study note files."""
    env_dir = os.environ.get("STUDY_NOTES_DIR")
    return Path(env_dir).expanduser().resolve() if env_dir else DEFAULT_NOTES_DIR


def _tokenize(text: str) -> list[str]:
    """Split text into lowercase alphanumeric tokens for simple keyword search."""
    return re.findall(r"[a-z0-9]+", text.lower())


def load_note_sections(notes_dir: Path | None = None) -> list[NoteSection]:
    """Load and split all .txt and .md note files into topic sections."""
    target_dir = notes_dir or get_notes_dir()
    if not target_dir.exists():
        return []

    note_files = sorted(
        p for p in target_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".txt", ".md"}
    )

    sections: list[NoteSection] = []
    for file_path in note_files:
        text = file_path.read_text(encoding="utf-8")
        lines = text.splitlines()

        current_title: str | None = None
        current_lines: list[str] = []
        current_start = 1
        in_code_block = False

        for idx, line in enumerate(lines, start=1):
            stripped = line.lstrip()
            if stripped.startswith("```"):
                in_code_block = not in_code_block

            heading_match = (
                None if in_code_block else re.match(r"^#{1,3}\s+(.+?)\s*$", stripped)
            )
            if heading_match:
                if current_title is not None:
                    sections.append(
                        NoteSection(
                            title=current_title,
                            content="\n".join(current_lines).strip(),
                            source_file=file_path.name,
                            line_start=current_start,
                        )
                    )
                current_title = heading_match.group(1).strip()
                current_lines = []
                current_start = idx
            else:
                current_lines.append(line)

        if current_title is not None:
            sections.append(
                NoteSection(
                    title=current_title,
                    content="\n".join(current_lines).strip(),
                    source_file=file_path.name,
                    line_start=current_start,
                )
            )
        elif text.strip():
            # Fallback if a plain text file has no markdown headings.
            sections.append(
                NoteSection(
                    title=file_path.stem.replace("_", " ").title(),
                    content=text.strip(),
                    source_file=file_path.name,
                    line_start=1,
                )
            )

    return sections


def _score_section(section: NoteSection, query: str) -> float:
    """Score how well a note section matches a user search query."""
    query_lower = query.strip().lower()
    if not query_lower:
        return 0.0

    title_lower = section.title.lower()
    content_lower = section.content.lower()
    query_tokens = _tokenize(query_lower)

    score = 0.0
    if query_lower in title_lower:
        score += 10.0
    if query_lower in content_lower:
        score += 4.0

    title_tokens = set(_tokenize(title_lower))
    content_tokens = _tokenize(content_lower)

    for token in query_tokens:
        if len(token) <= 1:
            continue
        if token in title_tokens:
            score += 4.0
        elif token in title_lower:
            score += 2.5

        content_hits = sum(1 for t in content_tokens if t == token)
        if content_hits:
            score += min(content_hits, 5) * 1.0

    return score


@mcp.tool()
def list_topics() -> str:
    """List all study topics available in the user's saved study notes."""
    sections = load_note_sections()
    if not sections:
        return (
            f"No study notes found in '{get_notes_dir()}'. "
            "Add a .txt or .md file to start studying."
        )

    lines = ["Available study topics:"]
    for i, sec in enumerate(sections, start=1):
        lines.append(f"{i}. {sec.title} (from {sec.source_file})")
    return "\n".join(lines)


@mcp.tool()
def search_notes(query: str, max_results: int = 3) -> str:
    """
    Search study notes by topic or keyword and return the most relevant sections.

    Args:
        query: The topic, concept, or keywords to search for (e.g. "MCP", "async await").
        max_results: Maximum number of matching sections to return (1 to 10).
    """
    cleaned_query = query.strip()
    if not cleaned_query:
        return "Please provide a non-empty search query."

    limit = max(1, min(max_results, 10))
    sections = load_note_sections()
    if not sections:
        return f"No study notes found in '{get_notes_dir()}'."

    scored = [
        (score, sec)
        for sec in sections
        if (score := _score_section(sec, cleaned_query)) > 0
    ]
    scored.sort(key=lambda item: item[0], reverse=True)

    if not scored:
        available = ", ".join(sec.title for sec in sections)
        return (
            f"No notes matched '{cleaned_query}'. "
            f"Available topics: {available}"
        )

    results = []
    for score, sec in scored[:limit]:
        results.append(
            f"## {sec.title}\n"
            f"(Source: {sec.source_file}, line {sec.line_start}, relevance: {score:.1f})\n\n"
            f"{sec.content}"
        )
    return "\n\n---\n\n".join(results)


@mcp.tool()
def get_topic_notes(topic: str) -> str:
    """
    Retrieve the complete study notes for a specific topic.

    Useful when summarizing a selected topic or explaining a concept in detail.

    Args:
        topic: Exact or partial name of the topic (e.g. "FastMCP", "Decorators").
    """
    cleaned_topic = topic.strip()
    if not cleaned_topic:
        return "Please provide a topic name."

    sections = load_note_sections()
    if not sections:
        return f"No study notes found in '{get_notes_dir()}'."

    topic_lower = cleaned_topic.lower()

    # 1. Exact title match
    for sec in sections:
        if sec.title.lower() == topic_lower:
            return f"# {sec.title}\n(Source: {sec.source_file})\n\n{sec.content}"

    # 2. Substring title match
    for sec in sections:
        if topic_lower in sec.title.lower():
            return f"# {sec.title}\n(Source: {sec.source_file})\n\n{sec.content}"

    # 3. Fallback to best keyword score
    scored = sorted(
        ((_score_section(sec, cleaned_topic), sec) for sec in sections),
        key=lambda item: item[0],
        reverse=True,
    )
    if scored and scored[0][0] > 0:
        best = scored[0][1]
        return f"# {best.title}\n(Source: {best.source_file})\n\n{best.content}"

    available = ", ".join(sec.title for sec in sections)
    return f"Topic '{cleaned_topic}' was not found. Available topics: {available}"


@mcp.tool()
def add_note(topic: str, content: str, filename: str = "study_notes.txt") -> str:
    """
    Save a new study topic section into a note file in the notes directory.

    Args:
        topic: Heading/title for the new study note.
        content: Body text of the study note.
        filename: Target .txt or .md filename inside the notes directory.
    """
    clean_topic = topic.strip()
    clean_content = content.strip()
    if not clean_topic or not clean_content:
        return "Both 'topic' and 'content' must be non-empty."

    safe_name = Path(filename.strip() or "study_notes.txt").name
    if Path(safe_name).suffix.lower() not in {".txt", ".md"}:
        safe_name = f"{safe_name}.txt"

    notes_dir = get_notes_dir()
    notes_dir.mkdir(parents=True, exist_ok=True)
    target_file = (notes_dir / safe_name).resolve()

    if target_file.parent != notes_dir.resolve():
        return "Invalid filename."

    existing = target_file.read_text(encoding="utf-8") if target_file.exists() else ""
    separator = "\n\n" if existing and not existing.endswith("\n\n") else ""
    if existing and existing.endswith("\n") and not existing.endswith("\n\n"):
        separator = "\n"

    new_block = f"{separator}# {clean_topic}\n{clean_content}\n"
    target_file.write_text(existing + new_block, encoding="utf-8")
    return f"Saved note '{clean_topic}' to {safe_name}."


@mcp.tool()
def search_reference(query: str) -> str:
    """
    Search general reference knowledge (Wikipedia) when a topic is not in the user's saved study notes.

    Args:
        query: Topic or question to look up (e.g. "composition in python", "photosynthesis").
    """
    cleaned = query.strip()
    if not cleaned:
        return "Please provide a non-empty search query."

    headers = {"User-Agent": "StudyAssistantMCP/1.0 (https://github.com/subhamgouda-gif/study-assistant-mcp)"}
    api_url = "https://en.wikipedia.org/w/api.php"
    try:
        with httpx.Client(timeout=8.0, headers=headers) as client:
            search_res = client.get(
                api_url,
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": cleaned,
                    "srlimit": 5,
                    "format": "json",
                },
            )
            search_res.raise_for_status()
            hits = search_res.json().get("query", {}).get("search", [])
            if not hits:
                return f"No external reference summary found for '{cleaned}'."

            query_tokens = [t for t in _tokenize(cleaned) if len(t) > 2]
            lang_words = {"python", "java", "javascript", "typescript", "rust", "golang", "cpp"}
            non_lang = [t for t in query_tokens if t not in lang_words]

            # If a programming language word skewed Wikipedia toward an unrelated page (e.g. Monty Python),
            # re-query with "<concept> programming" so we match CS concepts like "Object composition".
            if non_lang and any(t in lang_words for t in query_tokens):
                prog_res = client.get(
                    api_url,
                    params={
                        "action": "query",
                        "list": "search",
                        "srsearch": f"{' '.join(non_lang)} programming",
                        "srlimit": 5,
                        "format": "json",
                    },
                )
                if prog_res.status_code == 200:
                    prog_hits = prog_res.json().get("query", {}).get("search", [])
                    if prog_hits:
                        hits = prog_hits
                        query_tokens = non_lang + ["programming"]

            def _hit_score(hit: dict) -> float:
                title_l = hit.get("title", "").lower()
                snippet_l = re.sub(r"<[^>]+>", "", hit.get("snippet", "")).lower()
                score = 0.0
                for tok in query_tokens:
                    if tok in title_l:
                        score += 4.0
                    if tok in snippet_l:
                        score += 1.5
                if "programming" in snippet_l or "software" in snippet_l or "computer" in snippet_l:
                    if any(t in query_tokens for t in ("python", "code", "programming", "object", "class", "function")):
                        score += 3.0
                return score

            best_hit = max(hits, key=_hit_score)
            top_title = best_hit["title"]
            extract_res = client.get(
                api_url,
                params={
                    "action": "query",
                    "prop": "extracts",
                    "exintro": 1,
                    "explaintext": 1,
                    "titles": top_title,
                    "format": "json",
                },
            )
            extract_res.raise_for_status()
            pages = extract_res.json().get("query", {}).get("pages", {})
            page = next(iter(pages.values()), {})
            extract = (page.get("extract") or "").strip()
            if not extract:
                snippet = re.sub(r"<[^>]+>", "", hits[0].get("snippet", "")).strip()
                extract = snippet or "Summary unavailable."

            page_url = f"https://en.wikipedia.org/wiki/{top_title.replace(' ', '_')}"
            return f"## {top_title}\n(Source: Wikipedia — {page_url})\n\n{extract}"
    except Exception as exc:
        return f"Reference lookup failed for '{cleaned}': {exc}"


YOUTUBE_COURSES: list[dict[str, str]] = [
    {
        "video_id": "rfscVS0vtbw",
        "title": "Learn Python - Full Course for Beginners",
        "channel": "freeCodeCamp.org",
        "category": "Python",
        "duration": "4h 26m",
        "description": "Complete beginner-friendly Python programming course covering variables, functions, OOP, and files.",
    },
    {
        "video_id": "nLRL_NcnK-4",
        "title": "Python for Beginners – Full Course",
        "channel": "freeCodeCamp.org",
        "category": "Python",
        "duration": "4h 40m",
        "description": "Hands-on Python tutorial building Rock Paper Scissors and Blackjack projects from scratch.",
    },
    {
        "video_id": "HGTJBPNC-Gw",
        "title": "Learn HTML & CSS – Full Course for Beginners",
        "channel": "freeCodeCamp.org",
        "category": "Web Dev",
        "duration": "11h 00m",
        "description": "Master modern HTML5 and CSS3 layouts, Flexbox, Grid, and responsive web design.",
    },
    {
        "video_id": "jS4aFq5-91M",
        "title": "JavaScript Programming - Full Course",
        "channel": "freeCodeCamp.org",
        "category": "Web Dev",
        "duration": "7h 44m",
        "description": "Learn JavaScript fundamentals by building interactive browser apps step by step.",
    },
    {
        "video_id": "bMknfKXIFA8",
        "title": "React Course - Beginner's Tutorial",
        "channel": "freeCodeCamp.org",
        "category": "Web Dev",
        "duration": "11h 55m",
        "description": "Build modern React interfaces using components, props, state, and hooks.",
    },
    {
        "video_id": "i_LwzRVP7bg",
        "title": "Machine Learning for Everybody – Full Course",
        "channel": "freeCodeCamp.org",
        "category": "Machine Learning",
        "duration": "3h 53m",
        "description": "Beginner introduction to supervised/unsupervised ML, KNN, SVM, neural networks, and TensorFlow.",
    },
    {
        "video_id": "7eh4d6sabA0",
        "title": "Learn Machine Learning – Full Comprehensive Course",
        "channel": "freeCodeCamp.org",
        "category": "Machine Learning",
        "duration": "3h 10m",
        "description": "Core ML theory, regression, classification, evaluation metrics, and an end-to-end Python project.",
    },
    {
        "video_id": "NWONeJKn6kc",
        "title": "Free 10-Hour Machine Learning Course",
        "channel": "freeCodeCamp.org",
        "category": "Machine Learning",
        "duration": "9h 52m",
        "description": "Deep dive into linear/logistic regression, gradient descent, PCA, and regularization.",
    },
    {
        "video_id": "RBSGKlAvoiM",
        "title": "Data Structures Easy to Advanced Course",
        "channel": "freeCodeCamp.org",
        "category": "DSA",
        "duration": "8h 03m",
        "description": "Big-O notation, arrays, linked lists, stacks, queues, trees, and hash tables with animations.",
    },
    {
        "video_id": "8hly31xKli0",
        "title": "Algorithms and Data Structures Tutorial - Full Course",
        "channel": "freeCodeCamp.org",
        "category": "DSA",
        "duration": "5h 22m",
        "description": "Foundational algorithms, binary search, merge sort, quicksort, and complexity analysis.",
    },
]


def find_youtube_courses(query: str = "", category: str = "") -> list[dict[str, str]]:
    """Return matching curated + live YouTube courses for a query/category."""
    q = query.strip()
    cat = category.strip().lower()

    results: list[dict[str, str]] = []
    seen_ids: set[str] = set()

    # 1. Match curated verified courses first
    q_tokens = _tokenize(q)
    for course in YOUTUBE_COURSES:
        if cat and cat != "all" and course["category"].lower() != cat:
            continue
        haystack = f"{course['title']} {course['category']} {course['description']}".lower()
        if not q_tokens or any(tok in haystack for tok in q_tokens):
            results.append(dict(course))
            seen_ids.add(course["video_id"])

    # 2. If user searched something specific, also try live YouTube search (fast 4s timeout)
    if q:
        try:
            search_q = f"{q} full course" if "course" not in q.lower() and "tutorial" not in q.lower() else q
            with httpx.Client(
                timeout=4.0,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
            ) as client:
                resp = client.get("https://www.youtube.com/results", params={"search_query": search_q})
                if resp.status_code == 200:
                    match = re.search(r"var ytInitialData = (\{.*?\});</script>", resp.text)
                    if match:
                        data = json.loads(match.group(1))
                        sections = (
                            data.get("contents", {})
                            .get("twoColumnSearchResultsRenderer", {})
                            .get("primaryContents", {})
                            .get("sectionListRenderer", {})
                            .get("contents", [])
                        )
                        for sec in sections:
                            items = sec.get("itemSectionRenderer", {}).get("contents", [])
                            for item in items:
                                v = item.get("videoRenderer")
                                if not v:
                                    continue
                                vid = v.get("videoId", "")
                                if not vid or vid in seen_ids:
                                    continue
                                title = v.get("title", {}).get("runs", [{}])[0].get("text", "")
                                channel = v.get("ownerText", {}).get("runs", [{}])[0].get("text", "YouTube")
                                duration = v.get("lengthText", {}).get("simpleText", "Video")
                                if title:
                                    results.append(
                                        {
                                            "video_id": vid,
                                            "title": title,
                                            "channel": channel,
                                            "category": "YouTube Live",
                                            "duration": duration,
                                            "description": f"Found via live YouTube search for '{q}'.",
                                        }
                                    )
                                    seen_ids.add(vid)
                                if len(results) >= 12:
                                    break
        except Exception:
            pass

    return results


@mcp.tool()
def search_youtube_courses(query: str = "", category: str = "") -> str:
    """
    Find free YouTube courses and tutorials for a study topic.

    Args:
        query: Topic or keyword (e.g. "Python", "Machine Learning", "React", "DSA").
        category: Optional category filter ("Python", "Web Dev", "Machine Learning", "DSA").
    """
    courses = find_youtube_courses(query=query, category=category)
    if not courses:
        return f"No courses matched '{query}'. Try searching on YouTube directly."
    lines = ["Recommended YouTube Courses:"]
    for c in courses[:8]:
        lines.append(
            f"- {c['title']} ({c['duration']}, {c['channel']}) — https://www.youtube.com/watch?v={c['video_id']}"
        )
    return "\n".join(lines)


@mcp.resource("notes://topics")
def topics_resource() -> str:
    """Expose the list of study topics as an MCP resource."""
    return list_topics()


@mcp.resource("notes://all")
def all_notes_resource() -> str:
    """Expose all study notes combined as an MCP resource."""
    sections = load_note_sections()
    if not sections:
        return "No study notes available."
    return "\n\n".join(f"# {sec.title}\n{sec.content}" for sec in sections)


@mcp.prompt()
def explain_simply(topic: str) -> str:
    """Prompt template to explain a difficult study topic in simple words."""
    return (
        f"Use the study notes MCP tools (`get_topic_notes` or `search_notes`) to look up "
        f"'{topic}'. Then explain it in simple, beginner-friendly language with a relatable "
        f"real-world analogy, staying faithful to the saved notes."
    )


@mcp.prompt()
def summarize_topic(topic: str) -> str:
    """Prompt template to summarize a selected study topic."""
    return (
        f"Use `get_topic_notes` to read the notes for '{topic}', and summarize the topic "
        f"into 3-5 clear bullet points plus one key takeaway."
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
