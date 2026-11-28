"""
Web Server, Conversational Chatbot UI, YouTube Courses & Study Hub (MCP).

Serves:
- GET  /               AI Study Assistant chatbot, YouTube courses player, flashcards & quiz UI
- GET  /health         Healthcheck endpoint for Railway
- GET  /api/topics     List all topics parsed from study notes
- GET  /api/topic      Fetch full text for a single topic
- GET  /api/courses    Search/filter YouTube study courses (curated + live YouTube search)
- GET  /api/export     Download all study notes as a Markdown file
- POST /api/ask        Multi-turn conversational chatbot backed by MCP tools & Gemini
- POST /api/study-kit  Generate interactive flashcards and quiz questions for any topic
- /mcp                 Live Streamable HTTP MCP server endpoint (FastMCP)
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response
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
  <title>AI Study Assistant · MCP Chatbot & YouTube Courses</title>
  <style>
    :root {
      --bg: #070b16;
      --panel: rgba(17, 24, 47, 0.85);
      --panel-solid: #11182f;
      --panel-soft: rgba(27, 37, 71, 0.65);
      --border: rgba(124, 152, 255, 0.18);
      --border-strong: rgba(124, 152, 255, 0.38);
      --text: #eef2ff;
      --muted: #98a6cc;
      --accent: #6c8cff;
      --accent-2: #a855f7;
      --mint: #34d399;
      --amber: #fbbf24;
      --rose: #fb7185;
      --shadow: 0 20px 50px rgba(0, 0, 0, 0.45);
    }
    * { box-sizing: border-box; }
    html, body { height: 100%; }
    body {
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      color: var(--text);
      background:
        radial-gradient(850px 500px at 10% -10%, rgba(108, 140, 255, 0.24), transparent 60%),
        radial-gradient(750px 480px at 95% 0%, rgba(168, 85, 247, 0.20), transparent 55%),
        radial-gradient(650px 420px at 50% 105%, rgba(52, 211, 153, 0.12), transparent 60%),
        var(--bg);
      background-attachment: fixed;
    }
    ::-webkit-scrollbar { width: 7px; height: 7px; }
    ::-webkit-scrollbar-thumb { background: rgba(152, 166, 204, 0.25); border-radius: 999px; }
    ::-webkit-scrollbar-track { background: transparent; }

    .shell {
      max-width: 1280px;
      margin: 0 auto;
      padding: 20px 18px 34px;
    }

    /* Top Navbar */
    .topbar {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 14px;
      padding: 16px 20px;
      margin-bottom: 18px;
      border-radius: 18px;
      background: var(--panel);
      backdrop-filter: blur(16px);
      border: 1px solid var(--border);
      box-shadow: var(--shadow);
    }
    .brand { display: flex; align-items: center; gap: 14px; }
    .logo {
      width: 44px;
      height: 44px;
      border-radius: 13px;
      display: grid;
      place-items: center;
      font-size: 1.35rem;
      background: linear-gradient(135deg, var(--accent), var(--accent-2));
      box-shadow: 0 8px 24px rgba(108, 140, 255, 0.38);
    }
    .brand h1 {
      margin: 0;
      font-size: 1.3rem;
      letter-spacing: -0.02em;
      background: linear-gradient(90deg, #ffffff, #c7d6ff);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
    }
    .brand-sub { font-size: 0.84rem; color: var(--muted); margin-top: 2px; }
    .top-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
    .pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 7px 12px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
      border: 1px solid var(--border);
      background: var(--panel-soft);
      color: var(--muted);
    }
    .pill.live {
      color: var(--mint);
      border-color: rgba(52, 211, 153, 0.35);
      background: rgba(52, 211, 153, 0.08);
    }
    .dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--mint);
      box-shadow: 0 0 10px var(--mint);
      animation: pulse 2s infinite;
    }
    @keyframes pulse {
      0%, 100% { opacity: 1; transform: scale(1); }
      50% { opacity: 0.5; transform: scale(0.85); }
    }
    .pill-btn {
      cursor: pointer;
      color: var(--text);
      text-decoration: none;
      transition: border-color 0.15s, transform 0.12s;
    }
    .pill-btn:hover { border-color: var(--accent); transform: translateY(-1px); }

    /* Layout */
    .layout {
      display: grid;
      grid-template-columns: 315px 1fr;
      gap: 18px;
      align-items: start;
    }
    @media (max-width: 940px) {
      .layout { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--panel);
      backdrop-filter: blur(14px);
      border: 1px solid var(--border);
      border-radius: 18px;
      padding: 16px;
      box-shadow: var(--shadow);
    }
    .section-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 10px;
    }
    .section-head h2 { margin: 0; font-size: 0.96rem; font-weight: 700; }
    .count-chip {
      font-size: 0.74rem;
      font-weight: 700;
      padding: 3px 9px;
      border-radius: 999px;
      background: rgba(108, 140, 255, 0.16);
      color: #b7c8ff;
    }

    input, select {
      width: 100%;
      background: rgba(9, 13, 27, 0.85);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 11px;
      padding: 10px 12px;
      font: inherit;
      font-size: 0.9rem;
      outline: none;
      transition: border-color 0.15s, box-shadow 0.15s;
    }
    input:focus, select:focus {
      border-color: var(--accent);
      box-shadow: 0 0 0 3px rgba(108, 140, 255, 0.16);
    }

    /* Sidebar Topics */
    .topic-list {
      display: flex;
      flex-direction: column;
      gap: 8px;
      max-height: 290px;
      overflow-y: auto;
      margin: 10px 0 14px;
      padding-right: 3px;
    }
    .topic-item {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      background: var(--panel-soft);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 9px 11px;
      cursor: pointer;
      transition: border-color 0.15s, transform 0.12s, background 0.15s;
    }
    .topic-item:hover {
      border-color: var(--accent);
      background: rgba(108, 140, 255, 0.13);
      transform: translateY(-1px);
    }
    .topic-title { font-size: 0.87rem; font-weight: 600; color: var(--text); }
    .topic-src { font-size: 0.72rem; color: var(--muted); margin-top: 2px; }
    .topic-mini-actions { display: flex; gap: 4px; flex-shrink: 0; }
    .mini-btn {
      border: 1px solid var(--border);
      background: rgba(9, 13, 27, 0.7);
      color: var(--muted);
      border-radius: 8px;
      padding: 4px 8px;
      font-size: 0.73rem;
      cursor: pointer;
      text-decoration: none;
      display: inline-flex;
      align-items: center;
      gap: 4px;
    }
    .mini-btn:hover { color: #fff; border-color: var(--accent); }

    /* Pomodoro Study Timer */
    .timer-box {
      padding: 14px;
      border-radius: 14px;
      background: linear-gradient(145deg, rgba(24, 34, 68, 0.7), rgba(11, 16, 34, 0.9));
      border: 1px solid var(--border);
      text-align: center;
    }
    .timer-display {
      font-size: 2rem;
      font-weight: 800;
      letter-spacing: 0.04em;
      margin: 6px 0 10px;
      font-variant-numeric: tabular-nums;
      background: linear-gradient(90deg, #fff, #93c5fd);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
    }
    .timer-btns { display: flex; gap: 6px; justify-content: center; flex-wrap: wrap; }

    /* Buttons */
    .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 6px;
      border: none;
      border-radius: 11px;
      padding: 10px 15px;
      font: inherit;
      font-size: 0.88rem;
      font-weight: 600;
      cursor: pointer;
      color: #fff;
      text-decoration: none;
      background: linear-gradient(135deg, var(--accent), #5273f5);
      box-shadow: 0 8px 20px rgba(108, 140, 255, 0.25);
      transition: transform 0.12s, opacity 0.15s;
    }
    .btn:hover { transform: translateY(-1px); }
    .btn:disabled { opacity: 0.55; cursor: wait; transform: none; }
    .btn-ghost {
      background: var(--panel-soft);
      border: 1px solid var(--border);
      box-shadow: none;
      color: var(--text);
    }
    .btn-ghost:hover { border-color: var(--accent); }
    .btn-sm { padding: 7px 11px; font-size: 0.8rem; border-radius: 9px; }

    /* Main Workspace Tabs */
    .workspace { display: flex; flex-direction: column; min-height: 650px; }
    .tabs-bar {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--border);
      margin-bottom: 14px;
    }
    .tabs {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      background: rgba(9, 13, 27, 0.7);
      padding: 4px;
      border-radius: 12px;
      border: 1px solid var(--border);
    }
    .tab-btn {
      border: none;
      background: transparent;
      color: var(--muted);
      padding: 7px 13px;
      border-radius: 9px;
      font: inherit;
      font-size: 0.84rem;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s, color 0.15s;
    }
    .tab-btn.active {
      background: linear-gradient(135deg, rgba(108, 140, 255, 0.28), rgba(168, 85, 247, 0.26));
      color: #fff;
      border: 1px solid rgba(108, 140, 255, 0.35);
    }
    .tab-pane { display: none; flex-direction: column; flex: 1; }
    .tab-pane.active { display: flex; }

    /* Chatbot Stream */
    .chat-stream {
      flex: 1;
      display: flex;
      flex-direction: column;
      gap: 14px;
      max-height: 450px;
      min-height: 310px;
      overflow-y: auto;
      padding: 6px 4px 12px;
    }
    .bubble-row {
      display: flex;
      flex-direction: column;
      max-width: 88%;
      animation: fadeUp 0.18s ease-out;
    }
    @keyframes fadeUp {
      from { opacity: 0; transform: translateY(6px); }
      to { opacity: 1; transform: translateY(0); }
    }
    .bubble-row.user { align-self: flex-end; align-items: flex-end; }
    .bubble-row.bot { align-self: flex-start; align-items: flex-start; }

    .bubble {
      padding: 12px 15px;
      border-radius: 15px;
      font-size: 0.92rem;
      line-height: 1.55;
      border: 1px solid var(--border);
      word-break: break-word;
    }
    .bubble-row.user .bubble {
      background: linear-gradient(135deg, rgba(108, 140, 255, 0.28), rgba(168, 85, 247, 0.22));
      border-color: rgba(108, 140, 255, 0.45);
      border-bottom-right-radius: 4px;
    }
    .bubble-row.bot .bubble {
      background: rgba(10, 15, 31, 0.9);
      border-bottom-left-radius: 4px;
    }
    .bubble h3, .bubble h4 { margin: 6px 0 4px; color: #fff; font-size: 0.98rem; }
    .bubble p { margin: 4px 0; }
    .bubble ul { margin: 6px 0; padding-left: 20px; }
    .bubble code {
      background: rgba(108, 140, 255, 0.16);
      padding: 1px 6px;
      border-radius: 5px;
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      font-size: 0.84em;
    }
    .bubble pre {
      background: #060913;
      border: 1px solid var(--border);
      padding: 10px 12px;
      border-radius: 10px;
      overflow-x: auto;
      font-size: 0.83rem;
    }
    .meta-row { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; align-items: center; }
    .trace-chip {
      font-size: 0.72rem;
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      padding: 3px 8px;
      border-radius: 6px;
      background: rgba(52, 211, 153, 0.12);
      color: var(--mint);
      border: 1px solid rgba(52, 211, 153, 0.25);
    }
    .warn-chip {
      font-size: 0.72rem;
      padding: 3px 8px;
      border-radius: 6px;
      background: rgba(251, 191, 36, 0.12);
      color: var(--amber);
      border: 1px solid rgba(251, 191, 36, 0.28);
    }

    .quick-chips { display: flex; flex-wrap: wrap; gap: 7px; margin: 10px 0; }
    .chip {
      border: 1px solid var(--border);
      background: var(--panel-soft);
      color: #c9d5f6;
      border-radius: 999px;
      padding: 5px 11px;
      font-size: 0.78rem;
      cursor: pointer;
      transition: border-color 0.15s, background 0.15s;
    }
    .chip:hover, .chip.active {
      border-color: var(--accent);
      background: rgba(108, 140, 255, 0.22);
      color: #fff;
    }

    .composer { margin-top: 6px; padding-top: 12px; border-top: 1px solid var(--border); }
    .composer-row {
      display: grid;
      grid-template-columns: 155px 1fr auto auto;
      gap: 8px;
      align-items: center;
    }
    @media (max-width: 680px) { .composer-row { grid-template-columns: 1fr; } }

    /* YouTube Courses Tab */
    .yt-toolbar {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 8px;
      margin-bottom: 10px;
    }
    .yt-url-bar {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 8px;
      margin-bottom: 12px;
    }
    .player-wrap {
      display: none;
      margin-bottom: 16px;
      border-radius: 16px;
      overflow: hidden;
      border: 1px solid var(--border-strong);
      background: #050812;
    }
    .player-wrap.active { display: block; }
    .player-aspect {
      position: relative;
      padding-top: 52%;
      width: 100%;
    }
    .player-aspect iframe {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      border: 0;
    }
    .player-bar {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      padding: 10px 14px;
      background: rgba(17, 24, 47, 0.95);
      border-top: 1px solid var(--border);
    }
    .courses-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(245px, 1fr));
      gap: 12px;
      max-height: 470px;
      overflow-y: auto;
      padding-right: 4px;
    }
    .course-card {
      display: flex;
      flex-direction: column;
      border-radius: 14px;
      overflow: hidden;
      border: 1px solid var(--border);
      background: rgba(10, 15, 31, 0.88);
      cursor: pointer;
      transition: transform 0.14s, border-color 0.14s;
    }
    .course-card:hover { transform: translateY(-2px); border-color: var(--accent); }
    .course-thumb {
      position: relative;
      aspect-ratio: 16 / 9;
      background: #050811;
      overflow: hidden;
      cursor: pointer;
    }
    .course-thumb img { width: 100%; height: 100%; object-fit: cover; display: block; transition: transform 0.2s; }
    .course-card:hover .course-thumb img { transform: scale(1.03); }
    .play-badge {
      position: absolute;
      inset: 0;
      margin: auto;
      width: 48px;
      height: 48px;
      border-radius: 50%;
      display: grid;
      place-items: center;
      background: rgba(239, 68, 68, 0.92);
      color: #fff;
      font-size: 1.1rem;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.5);
      transition: transform 0.15s;
    }
    .course-card:hover .play-badge { transform: scale(1.1); }
    .course-dur {
      position: absolute;
      right: 8px;
      bottom: 8px;
      padding: 2px 7px;
      border-radius: 6px;
      background: rgba(0, 0, 0, 0.82);
      font-size: 0.72rem;
      font-weight: 700;
    }
    .course-body {
      padding: 11px 12px;
      display: flex;
      flex-direction: column;
      flex: 1;
      gap: 6px;
    }
    .course-title { font-size: 0.88rem; font-weight: 700; line-height: 1.35; }
    .course-meta { font-size: 0.74rem; color: var(--muted); }
    .course-desc { font-size: 0.77rem; color: #b7c2df; line-height: 1.4; flex: 1; }
    .course-actions { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 4px; }

    /* Flashcards & Quiz */
    .study-controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 16px; }
    .flashcard-stage { display: grid; place-items: center; min-height: 250px; margin: 10px 0 14px; }
    .flashcard {
      width: 100%;
      max-width: 580px;
      min-height: 220px;
      border-radius: 18px;
      padding: 26px;
      border: 1px solid var(--border-strong);
      background: linear-gradient(145deg, rgba(24, 34, 68, 0.95), rgba(13, 19, 40, 0.98));
      box-shadow: 0 18px 40px rgba(0, 0, 0, 0.4);
      cursor: pointer;
      display: flex;
      flex-direction: column;
      justify-content: center;
      align-items: center;
      text-align: center;
      transition: transform 0.18s ease, border-color 0.18s;
    }
    .flashcard:hover { transform: translateY(-2px); border-color: var(--accent); }
    .fc-label { font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.1em; color: var(--accent); font-weight: 700; margin-bottom: 10px; }
    .fc-text { font-size: 1.05rem; line-height: 1.55; max-width: 480px; }
    .fc-hint { margin-top: 14px; font-size: 0.76rem; color: var(--muted); }

    .quiz-list { display: flex; flex-direction: column; gap: 14px; }
    .quiz-q { padding: 14px; border-radius: 14px; background: rgba(9, 13, 27, 0.78); border: 1px solid var(--border); }
    .quiz-q h4 { margin: 0 0 10px; font-size: 0.95rem; }
    .quiz-opts { display: grid; gap: 8px; }
    .quiz-opt {
      text-align: left;
      padding: 9px 12px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: var(--panel-soft);
      color: var(--text);
      cursor: pointer;
      font: inherit;
      font-size: 0.87rem;
    }
    .quiz-opt:hover { border-color: var(--accent); }
    .quiz-opt.correct { border-color: var(--mint); background: rgba(52, 211, 153, 0.16); color: #d1fae5; }
    .quiz-opt.wrong { border-color: var(--rose); background: rgba(251, 113, 133, 0.16); color: #ffe4e6; }

    /* Modal */
    .modal-backdrop {
      position: fixed;
      inset: 0;
      background: rgba(4, 7, 15, 0.75);
      backdrop-filter: blur(6px);
      display: none;
      place-items: center;
      padding: 18px;
      z-index: 50;
    }
    .modal-backdrop.open { display: grid; }
    .modal {
      width: 100%;
      max-width: 640px;
      max-height: 80vh;
      overflow-y: auto;
      background: var(--panel-solid);
      border: 1px solid var(--border-strong);
      border-radius: 18px;
      padding: 20px;
      box-shadow: var(--shadow);
    }
  </style>
</head>
<body>
  <div class="shell">
    <header class="topbar">
      <div class="brand">
        <div class="logo">🧠</div>
        <div>
          <h1>AI Study Assistant</h1>
          <div class="brand-sub">MCP Chatbot · YouTube Courses · Flashcards · Quiz Hub</div>
        </div>
      </div>
      <div class="top-actions">
        <span class="pill live" id="modeBadge"><span class="dot"></span>Connecting...</span>
        <button class="pill pill-btn" type="button" onclick="copyMcpEndpoint()" id="mcpCopyBtn">⚡ MCP: /mcp</button>
        <a class="pill pill-btn" href="/api/export" download="study_notes.md">⬇ Export Knowledge</a>
      </div>
    </header>

    <div class="layout">
      <!-- Sidebar -->
      <aside class="card">
        <div class="section-head">
          <h2>📚 Study Topics</h2>
          <span class="count-chip" id="topicCount">0</span>
        </div>
        <input id="topicFilter" placeholder="Filter study topics..." oninput="renderTopics()" />
        <div class="topic-list" id="topicList">
          <div class="brand-sub">Loading topics...</div>
        </div>

        <hr style="border: 0; border-top: 1px solid var(--border); margin: 12px 0;" />
        <div class="section-head">
          <h2>⏱ Focus Timer</h2>
          <span class="count-chip" id="timerMode">Focus</span>
        </div>
        <div class="timer-box">
          <div class="timer-display" id="timerDisplay">25:00</div>
          <div class="timer-btns">
            <button class="btn btn-sm" type="button" onclick="toggleTimer()" id="timerToggleBtn">▶ Start</button>
            <button class="btn btn-ghost btn-sm" type="button" onclick="setTimerPreset(25, 'Focus')">25m</button>
            <button class="btn btn-ghost btn-sm" type="button" onclick="setTimerPreset(5, 'Break')">5m</button>
            <button class="btn btn-ghost btn-sm" type="button" onclick="resetTimer()">↺</button>
          </div>
        </div>
      </aside>

      <!-- Main Study Workspace -->
      <main class="card workspace">
        <div class="tabs-bar">
          <div class="tabs">
            <button class="tab-btn active" type="button" id="tabBtnChat" onclick="switchTab('chat', this)">💬 AI Chatbot</button>
            <button class="tab-btn" type="button" id="tabBtnYoutube" onclick="switchTab('youtube', this)">📺 YouTube Courses</button>
            <button class="tab-btn" type="button" id="tabBtnFlashcards" onclick="switchTab('flashcards', this)">🃏 Flashcards</button>
            <button class="tab-btn" type="button" id="tabBtnQuiz" onclick="switchTab('quiz', this)">📝 Quiz Me</button>
          </div>
          <div style="display:flex; gap:8px;">
            <button class="mini-btn" type="button" onclick="clearChat()">🗑 Clear Chat</button>
          </div>
        </div>

        <!-- Tab 1: Conversational Chatbot -->
        <section id="tab-chat" class="tab-pane active">
          <div class="chat-stream" id="chatStream"></div>

          <div class="quick-chips">
            <button class="chip" type="button" onclick="sendPreset('ask', 'What is MCP in simple words?')">✨ What is MCP?</button>
            <button class="chip" type="button" onclick="sendPreset('explain', 'Async and Await in Python')">⚡ Explain Async/Await</button>
            <button class="chip" type="button" onclick="sendPreset('ask', 'Recommend a Python YouTube course')">📺 Python Courses</button>
            <button class="chip" type="button" onclick="sendPreset('ask', 'What is photosynthesis?')">🌍 Search Anything</button>
          </div>

          <form class="composer" id="chatForm">
            <div class="composer-row">
              <select id="modeSelect" aria-label="Study mode">
                <option value="ask">💬 Chat / Ask</option>
                <option value="explain">💡 Explain Simply</option>
                <option value="summarize">📌 Summarize</option>
                <option value="search">🔎 Search Topics</option>
              </select>
              <input id="questionInput" placeholder="Ask anything — AI concepts, YouTube courses, or general topics..." required />
              <button class="btn btn-ghost" type="button" id="voiceBtn" title="Voice input" onclick="startVoice()">🎙</button>
              <button class="btn" id="sendBtn" type="submit">Send ➤</button>
            </div>
          </form>
        </section>

        <!-- Tab 2: YouTube Courses -->
        <section id="tab-youtube" class="tab-pane">
          <div class="player-wrap" id="ytPlayerWrap">
            <div class="player-aspect">
              <iframe id="ytIframe" allow="autoplay; accelerometer; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>
            </div>
            <div class="player-bar">
              <div>
                <strong id="ytPlayingTitle" style="font-size:0.92rem;">Course Player</strong>
                <div class="brand-sub" id="ytPlayingChannel"></div>
              </div>
              <div style="display:flex; gap:8px; flex-wrap:wrap;">
                <button class="btn btn-sm" type="button" onclick="askAboutCurrentCourse()">💬 Ask AI About This</button>
                <a class="btn btn-ghost btn-sm" id="ytExternalLink" target="_blank" rel="noopener noreferrer">Open on YouTube ↗</a>
                <button class="mini-btn" type="button" onclick="closePlayer()">✕ Close Player</button>
              </div>
            </div>
          </div>

          <form class="yt-toolbar" onsubmit="event.preventDefault(); loadCourses();">
            <input id="ytSearchInput" placeholder="Search YouTube courses (e.g. Python, Machine Learning, React, DSA)..." />
            <button class="btn" type="submit">🔍 Search Courses</button>
          </form>

          <form class="yt-url-bar" onsubmit="event.preventDefault(); playCustomUrl();">
            <input id="ytUrlInput" placeholder="Or paste any YouTube video URL / ID to watch & study here..." />
            <button class="btn btn-ghost" type="submit">▶ Play Video</button>
          </form>

          <div class="quick-chips" id="ytCategoryChips">
            <button class="chip active" type="button" onclick="setCourseCategory('all', this)">All Courses</button>
            <button class="chip" type="button" onclick="setCourseCategory('Python', this)">🐍 Python</button>
            <button class="chip" type="button" onclick="setCourseCategory('Web Dev', this)">🌐 Web Dev</button>
            <button class="chip" type="button" onclick="setCourseCategory('Machine Learning', this)">🤖 Machine Learning</button>
            <button class="chip" type="button" onclick="setCourseCategory('DSA', this)">🧩 DSA</button>
            <button class="chip" type="button" onclick="setCourseCategory('saved', this)">⭐ Saved</button>
            <a class="chip" id="ytDirectSearchLink" target="_blank" rel="noopener noreferrer" style="text-decoration:none; display:none;">Search on YouTube ↗</a>
          </div>

          <div class="courses-grid" id="coursesGrid">
            <div class="brand-sub">Loading YouTube courses...</div>
          </div>
        </section>

        <!-- Tab 3: Flashcards -->
        <section id="tab-flashcards" class="tab-pane">
          <div class="study-controls">
            <select id="fcTopicSelect" style="max-width:280px;"></select>
            <button class="btn" type="button" onclick="loadStudyKit('flashcards')">Generate Flashcards</button>
            <span class="brand-sub" id="fcProgress"></span>
          </div>
          <div class="flashcard-stage">
            <div class="flashcard" id="flashcardBox" onclick="flipCard()">
              <div class="fc-label" id="fcLabel">Flashcards</div>
              <div class="fc-text" id="fcText">Pick a topic above and click "Generate Flashcards" to study!</div>
              <div class="fc-hint" id="fcHint">Click card to flip between Question and Answer</div>
            </div>
          </div>
          <div style="display:flex; justify-content:center; gap:10px;">
            <button class="btn btn-ghost" type="button" onclick="moveCard(-1)">◀ Previous</button>
            <button class="btn btn-ghost" type="button" onclick="flipCard()">🔄 Flip Card</button>
            <button class="btn btn-ghost" type="button" onclick="moveCard(1)">Next ▶</button>
          </div>
        </section>

        <!-- Tab 4: Quiz Me -->
        <section id="tab-quiz" class="tab-pane">
          <div class="study-controls">
            <select id="quizTopicSelect" style="max-width:280px;"></select>
            <button class="btn" type="button" onclick="loadStudyKit('quiz')">Start Quick Quiz</button>
            <span class="count-chip" id="quizScore">Score: 0 / 0</span>
          </div>
          <div class="quiz-list" id="quizList">
            <div class="brand-sub">Select a topic and click "Start Quick Quiz" to test your understanding!</div>
          </div>
        </section>
      </main>
    </div>
  </div>

  <!-- Topic Viewer Modal -->
  <div class="modal-backdrop" id="noteModal" onclick="if (event.target === this) closeModal()">
    <div class="modal">
      <div class="section-head">
        <h2 id="modalTitle">Topic Overview</h2>
        <button class="mini-btn" type="button" onclick="closeModal()">✕ Close</button>
      </div>
      <div id="modalBody" style="white-space: pre-wrap; line-height:1.55; font-size:0.92rem; color:#dbe3ff;"></div>
    </div>
  </div>

  <script>
    const chatStream = document.getElementById("chatStream");
    const modeBadge = document.getElementById("modeBadge");
    const topicListEl = document.getElementById("topicList");
    const topicCountEl = document.getElementById("topicCount");
    const topicFilterEl = document.getElementById("topicFilter");
    const questionInput = document.getElementById("questionInput");
    const modeSelect = document.getElementById("modeSelect");
    const sendBtn = document.getElementById("sendBtn");

    let allTopics = [];
    let chatHistory = [];
    let flashcards = [];
    let fcIndex = 0;
    let fcFlipped = false;
    let quizTotal = 0;
    let quizCorrect = 0;

    let currentCourses = [];
    let activeCourseCategory = "all";
    let currentPlayingCourse = null;
    let savedVideoIds = JSON.parse(localStorage.getItem("saved_yt_courses") || "[]");

    let timerSeconds = 25 * 60;
    let timerRunning = false;
    let timerInterval = null;

    function escapeHtml(str) {
      return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;");
    }

    function formatMarkdown(text) {
      let html = escapeHtml(text);
      html = html.replace(/```([\\s\\S]*?)```/g, (_, code) => `<pre><code>${code.trim()}</code></pre>`);
      html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
      html = html.replace(
        /https?:\\/\\/(?:www\\.)?(?:youtube\\.com\\/watch\\?v=|youtu\\.be\\/)([a-zA-Z0-9_-]{11})[^\\s<)]*/g,
        (_, vid) => `<button class="btn btn-sm" type="button" style="margin:3px 4px;" onclick="playVideoById('${vid}')">▶ Watch Video Now</button>`
      );
      html = html.replace(/^### (.+)$/gm, "<h4>$1</h4>");
      html = html.replace(/^##? (.+)$/gm, "<h3>$1</h3>");
      html = html.replace(/\\*\\*(.+?)\\*\\*/g, "<strong>$1</strong>");
      html = html.replace(/^- (.+)$/gm, "<li>$1</li>");
      html = html.replace(/(<li>.*<\\/li>\\n?)+/g, (m) => `<ul>${m}</ul>`);
      html = html.replace(/\\n{2,}/g, "</p><p>");
      html = html.replace(/\\n/g, "<br>");
      return `<p>${html}</p>`;
    }

    function playVideoById(videoId) {
      const found = currentCourses.find((c) => c.video_id === videoId);
      playCourse(
        found || {
          video_id: videoId,
          title: "YouTube Study Video (" + videoId + ")",
          channel: "YouTube",
          duration: "Video",
        }
      );
    }

    function switchTab(name, btn) {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
      if (btn) btn.classList.add("active");
      document.getElementById("tab-" + name).classList.add("active");
    }

    function addBubble(role, text, meta = {}) {
      const row = document.createElement("div");
      row.className = "bubble-row " + role;

      const bubble = document.createElement("div");
      bubble.className = "bubble";
      bubble.innerHTML = role === "bot" ? formatMarkdown(text) : escapeHtml(text);
      row.appendChild(bubble);

      if (role === "bot") {
        const metaRow = document.createElement("div");
        metaRow.className = "meta-row";

        if (meta.tools && meta.tools.length) {
          const trace = document.createElement("span");
          trace.className = "trace-chip";
          trace.textContent = "MCP: " + meta.tools.join(" → ");
          metaRow.appendChild(trace);
        }
        if (meta.notice) {
          const warn = document.createElement("span");
          warn.className = "warn-chip";
          warn.textContent = meta.notice;
          metaRow.appendChild(warn);
        }

        const copyBtn = document.createElement("button");
        copyBtn.className = "mini-btn";
        copyBtn.type = "button";
        copyBtn.textContent = "📋 Copy";
        copyBtn.onclick = () => {
          navigator.clipboard.writeText(text);
          copyBtn.textContent = "✓ Copied";
          setTimeout(() => (copyBtn.textContent = "📋 Copy"), 1400);
        };
        metaRow.appendChild(copyBtn);
        row.appendChild(metaRow);
      }

      chatStream.appendChild(row);
      chatStream.scrollTop = chatStream.scrollHeight;
      return row;
    }

    function initWelcome() {
      chatStream.innerHTML = "";
      addBubble(
        "bot",
        "Hi! I'm your **AI Study Assistant** powered by **MCP**.\\n\\n- Ask anything about **AI, Python, MCP**, or **any general topic** — I'll find answers automatically.\\n- Open the **📺 YouTube Courses** tab to browse, search, and watch full courses right inside this page.\\n- Practice with **🃏 Flashcards**, **📝 Quiz Me**, and the **⏱ Focus Timer** on the left!",
        { tools: ["list_topics()", "search_youtube_courses()"] }
      );
    }

    function clearChat() {
      chatHistory = [];
      initWelcome();
    }

    async function loadTopics() {
      const res = await fetch("/api/topics");
      const data = await res.json();
      allTopics = data.topics || [];
      topicCountEl.textContent = allTopics.length;

      modeBadge.innerHTML = data.gemini_enabled
        ? `<span class="dot"></span>Gemini (${data.model}) + MCP`
        : `<span class="dot"></span>MCP Live Mode`;

      const fcSel = document.getElementById("fcTopicSelect");
      const qSel = document.getElementById("quizTopicSelect");
      fcSel.innerHTML = "";
      qSel.innerHTML = "";
      for (const t of allTopics) {
        fcSel.add(new Option(t.title, t.title));
        qSel.add(new Option(t.title, t.title));
      }
      renderTopics();
    }

    function renderTopics() {
      const filter = (topicFilterEl.value || "").toLowerCase().trim();
      const filtered = allTopics.filter((t) => t.title.toLowerCase().includes(filter));
      topicListEl.innerHTML = "";
      if (!filtered.length) {
        topicListEl.innerHTML = '<div class="brand-sub">No matching topics.</div>';
        return;
      }
      for (const t of filtered) {
        const div = document.createElement("div");
        div.className = "topic-item";
        div.innerHTML = `
          <div>
            <div class="topic-title">${escapeHtml(t.title)}</div>
            <div class="topic-src">${escapeHtml(t.source_file)}</div>
          </div>
          <div class="topic-mini-actions">
            <button class="mini-btn" type="button" title="Read topic">👁</button>
            <button class="mini-btn" type="button" title="Summarize in chat">📌</button>
          </div>
        `;
        const btns = div.querySelectorAll("button");
        btns[0].onclick = (e) => { e.stopPropagation(); viewTopic(t.title); };
        btns[1].onclick = (e) => { e.stopPropagation(); sendPreset("summarize", t.title); };
        div.onclick = () => sendPreset("explain", t.title);
        topicListEl.appendChild(div);
      }
    }

    async function viewTopic(title) {
      const res = await fetch("/api/topic?name=" + encodeURIComponent(title));
      const data = await res.json();
      document.getElementById("modalTitle").textContent = title;
      document.getElementById("modalBody").textContent = data.content || data.error || "";
      document.getElementById("noteModal").classList.add("open");
    }

    function closeModal() {
      document.getElementById("noteModal").classList.remove("open");
    }

    async function sendPreset(mode, query) {
      modeSelect.value = mode;
      questionInput.value = query;
      switchTab("chat", document.getElementById("tabBtnChat"));
      await sendMessage(mode, query);
    }

    async function sendMessage(mode, query) {
      sendBtn.disabled = true;
      addBubble("user", query);
      const typingRow = addBubble("bot", "Searching & thinking via MCP...");

      try {
        const res = await fetch("/api/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mode, query, history: chatHistory.slice(-8) }),
        });
        const data = await res.json();
        typingRow.remove();

        const answer = data.answer || data.error || "No response received.";
        addBubble("bot", answer, {
          tools: data.tools_used || [],
          notice: data.notice || "",
        });
        chatHistory.push({ role: "user", text: query });
        chatHistory.push({ role: "assistant", text: answer });
      } catch (err) {
        typingRow.remove();
        addBubble("bot", "Connection error: " + err.message);
      } finally {
        sendBtn.disabled = false;
        questionInput.value = "";
        questionInput.focus();
      }
    }

    document.getElementById("chatForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const query = questionInput.value.trim();
      if (!query) return;
      await sendMessage(modeSelect.value, query);
    });

    /* YouTube Courses */
    async function loadCourses() {
      const q = (document.getElementById("ytSearchInput").value || "").trim();
      const directLink = document.getElementById("ytDirectSearchLink");
      if (q) {
        directLink.href = "https://www.youtube.com/results?search_query=" + encodeURIComponent(q + " full course");
        directLink.textContent = `Search "${q}" on YouTube ↗`;
        directLink.style.display = "inline-flex";
      } else {
        directLink.style.display = "none";
      }

      const catParam = activeCourseCategory === "saved" ? "all" : activeCourseCategory;
      const res = await fetch(
        "/api/courses?q=" + encodeURIComponent(q) + "&category=" + encodeURIComponent(catParam)
      );
      const data = await res.json();
      currentCourses = data.courses || [];
      renderCourses();
    }

    function setCourseCategory(cat, btn) {
      activeCourseCategory = cat;
      document.querySelectorAll("#ytCategoryChips button.chip").forEach((c) => c.classList.remove("active"));
      if (btn) btn.classList.add("active");
      loadCourses();
    }

    function toggleSaveCourse(videoId) {
      if (savedVideoIds.includes(videoId)) {
        savedVideoIds = savedVideoIds.filter((id) => id !== videoId);
      } else {
        savedVideoIds.push(videoId);
      }
      localStorage.setItem("saved_yt_courses", JSON.stringify(savedVideoIds));
      renderCourses();
    }

    function renderCourses() {
      const grid = document.getElementById("coursesGrid");
      let list = currentCourses;
      if (activeCourseCategory === "saved") {
        list = list.filter((c) => savedVideoIds.includes(c.video_id));
      }
      grid.innerHTML = "";
      if (!list.length) {
        grid.innerHTML = '<div class="brand-sub">No courses matched. Try another search or click "Search on YouTube ↗" above!</div>';
        return;
      }
      for (const c of list) {
        const isSaved = savedVideoIds.includes(c.video_id);
        const card = document.createElement("div");
        card.className = "course-card";
        card.innerHTML = `
          <div class="course-thumb">
            <img src="https://i.ytimg.com/vi/${escapeHtml(c.video_id)}/hqdefault.jpg" alt="${escapeHtml(c.title)}" loading="lazy" />
            <div class="play-badge">▶</div>
            <span class="course-dur">${escapeHtml(c.duration || "Course")}</span>
          </div>
          <div class="course-body">
            <div class="course-title">${escapeHtml(c.title)}</div>
            <div class="course-meta">${escapeHtml(c.channel)} · ${escapeHtml(c.category)}</div>
            <div class="course-desc">${escapeHtml(c.description || "")}</div>
            <div class="course-actions">
              <button class="btn btn-sm" type="button">▶ Watch Now</button>
              <button class="mini-btn" type="button">${isSaved ? "★ Saved" : "☆ Save"}</button>
              <button class="mini-btn" type="button">💬 Ask AI</button>
            </div>
          </div>
        `;
        card.onclick = () => playCourse(c);
        const btns = card.querySelectorAll("button");
        btns[0].onclick = (e) => { e.stopPropagation(); playCourse(c); };
        btns[1].onclick = (e) => { e.stopPropagation(); toggleSaveCourse(c.video_id); };
        btns[2].onclick = (e) => { e.stopPropagation(); sendPreset("ask", "Explain the key concepts covered in: " + c.title); };
        grid.appendChild(card);
      }
    }

    function playCourse(course) {
      switchTab("youtube", document.getElementById("tabBtnYoutube"));
      currentPlayingCourse = course;
      const wrap = document.getElementById("ytPlayerWrap");
      const iframe = document.getElementById("ytIframe");
      iframe.src = "https://www.youtube.com/embed/" + encodeURIComponent(course.video_id) + "?autoplay=1&playsinline=1&rel=0&enablejsapi=1";
      document.getElementById("ytPlayingTitle").textContent = course.title;
      document.getElementById("ytPlayingChannel").textContent = `${course.channel} · ${course.duration || ""}`;
      document.getElementById("ytExternalLink").href = "https://www.youtube.com/watch?v=" + encodeURIComponent(course.video_id);
      wrap.classList.add("active");
      wrap.scrollIntoView({ behavior: "smooth", block: "start" });
    }

    function closePlayer() {
      document.getElementById("ytIframe").src = "";
      document.getElementById("ytPlayerWrap").classList.remove("active");
    }

    function extractYouTubeId(input) {
      const trimmed = input.trim();
      if (/^[a-zA-Z0-9_-]{11}$/.test(trimmed)) return trimmed;
      const m = trimmed.match(/(?:v=|youtu\\.be\\/|embed\\/|shorts\\/)([a-zA-Z0-9_-]{11})/);
      return m ? m[1] : null;
    }

    function playCustomUrl() {
      const val = document.getElementById("ytUrlInput").value;
      const id = extractYouTubeId(val);
      if (!id) {
        alert("Please paste a valid YouTube video URL or 11-character video ID.");
        return;
      }
      playCourse({
        video_id: id,
        title: "Custom YouTube Lecture (" + id + ")",
        channel: "YouTube",
        duration: "Video",
      });
    }

    function askAboutCurrentCourse() {
      if (!currentPlayingCourse) return;
      sendPreset("ask", "Give me a beginner study guide for: " + currentPlayingCourse.title);
    }

    /* Pomodoro Timer */
    function renderTimer() {
      const m = String(Math.floor(timerSeconds / 60)).padStart(2, "0");
      const s = String(timerSeconds % 60).padStart(2, "0");
      document.getElementById("timerDisplay").textContent = `${m}:${s}`;
    }

    function toggleTimer() {
      const btn = document.getElementById("timerToggleBtn");
      if (timerRunning) {
        clearInterval(timerInterval);
        timerRunning = false;
        btn.textContent = "▶ Start";
      } else {
        timerRunning = true;
        btn.textContent = "⏸ Pause";
        timerInterval = setInterval(() => {
          if (timerSeconds > 0) {
            timerSeconds--;
            renderTimer();
          } else {
            clearInterval(timerInterval);
            timerRunning = false;
            btn.textContent = "▶ Start";
            alert("Timer finished! Great study session!");
          }
        }, 1000);
      }
    }

    function setTimerPreset(mins, label) {
      clearInterval(timerInterval);
      timerRunning = false;
      document.getElementById("timerToggleBtn").textContent = "▶ Start";
      document.getElementById("timerMode").textContent = label;
      timerSeconds = mins * 60;
      renderTimer();
    }

    function resetTimer() {
      const mode = document.getElementById("timerMode").textContent;
      setTimerPreset(mode === "Break" ? 5 : 25, mode);
    }

    /* Flashcards & Quiz */
    async function loadStudyKit(kind) {
      const sel = document.getElementById(kind === "flashcards" ? "fcTopicSelect" : "quizTopicSelect");
      const topic = sel.value;
      if (!topic) return;

      if (kind === "flashcards") {
        document.getElementById("fcText").textContent = "Generating flashcards...";
        const res = await fetch("/api/study-kit", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ topic, kind: "flashcards" }),
        });
        const data = await res.json();
        flashcards = data.flashcards || [];
        fcIndex = 0;
        fcFlipped = false;
        renderCard();
      } else {
        const listEl = document.getElementById("quizList");
        listEl.innerHTML = '<div class="brand-sub">Building quiz...</div>';
        const res = await fetch("/api/study-kit", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ topic, kind: "quiz" }),
        });
        const data = await res.json();
        renderQuiz(data.quiz || []);
      }
    }

    function renderCard() {
      const label = document.getElementById("fcLabel");
      const text = document.getElementById("fcText");
      const prog = document.getElementById("fcProgress");
      if (!flashcards.length) {
        label.textContent = "Flashcards";
        text.textContent = "No flashcards generated for this topic.";
        prog.textContent = "";
        return;
      }
      const card = flashcards[fcIndex];
      label.textContent = fcFlipped ? "Answer" : "Question";
      text.textContent = fcFlipped ? card.back : card.front;
      prog.textContent = `Card ${fcIndex + 1} of ${flashcards.length}`;
    }

    function flipCard() {
      if (!flashcards.length) return;
      fcFlipped = !fcFlipped;
      renderCard();
    }

    function moveCard(delta) {
      if (!flashcards.length) return;
      fcIndex = (fcIndex + delta + flashcards.length) % flashcards.length;
      fcFlipped = false;
      renderCard();
    }

    function renderQuiz(questions) {
      const listEl = document.getElementById("quizList");
      const scoreEl = document.getElementById("quizScore");
      quizTotal = questions.length;
      quizCorrect = 0;
      scoreEl.textContent = `Score: 0 / ${quizTotal}`;
      listEl.innerHTML = "";
      if (!questions.length) {
        listEl.innerHTML = '<div class="brand-sub">Could not build quiz for this topic.</div>';
        return;
      }
      questions.forEach((q, idx) => {
        const box = document.createElement("div");
        box.className = "quiz-q";
        box.innerHTML = `<h4>${idx + 1}. ${escapeHtml(q.question)}</h4><div class="quiz-opts"></div>`;
        const optsEl = box.querySelector(".quiz-opts");
        let answered = false;
        q.options.forEach((opt, optIdx) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "quiz-opt";
          btn.textContent = opt;
          btn.onclick = () => {
            if (answered) return;
            answered = true;
            if (optIdx === q.answer_index) {
              btn.classList.add("correct");
              quizCorrect++;
            } else {
              btn.classList.add("wrong");
              optsEl.children[q.answer_index].classList.add("correct");
            }
            scoreEl.textContent = `Score: ${quizCorrect} / ${quizTotal}`;
          };
          optsEl.appendChild(btn);
        });
        listEl.appendChild(box);
      });
    }

    function startVoice() {
      const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (!SR) {
        alert("Voice input requires Chrome or Edge.");
        return;
      }
      const btn = document.getElementById("voiceBtn");
      const rec = new SR();
      rec.lang = "en-US";
      btn.textContent = "🔴";
      rec.onresult = (e) => { questionInput.value = e.results[0][0].transcript; };
      rec.onend = () => { btn.textContent = "🎙"; };
      rec.start();
    }

    function copyMcpEndpoint() {
      const url = window.location.origin + "/mcp";
      navigator.clipboard.writeText(url);
      const btn = document.getElementById("mcpCopyBtn");
      btn.textContent = "✓ Copied /mcp URL";
      setTimeout(() => (btn.textContent = "⚡ MCP: /mcp"), 1600);
    }

    initWelcome();
    loadTopics();
    loadCourses();
    renderTimer();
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
            timeout=15000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    return client, model


def _friendly_gemini_notice(exc: Exception) -> str:
    msg = str(exc)
    if "503" in msg or "UNAVAILABLE" in msg:
        return "Gemini busy (503) · Answered via MCP"
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        return "Gemini rate limit (429) · Answered via MCP"
    return "MCP Fallback Mode"


def _resolve_followup_query(query: str, history: list[dict[str, Any]]) -> str:
    """Resolve short follow-up phrases like 'summarize it' using recent user history."""
    tokens = server._tokenize(query)
    pronouns = {"it", "this", "that", "more", "example", "analogy", "details"}
    if len(tokens) <= 4 and any(t in pronouns for t in tokens):
        for msg in reversed(history):
            if msg.get("role") == "user" and msg.get("text"):
                prev = str(msg["text"]).strip()
                if prev and prev.lower() != query.lower():
                    return f"{prev} ({query})"
    return query


def _execute_local_mcp_tool(
    mode: str, query: str, history: list[dict[str, Any]] | None = None
) -> tuple[str, list[str]]:
    """Run matching MCP tools (courses, study topics, or reference lookup)."""
    resolved_query = _resolve_followup_query(query, history or [])
    lower = resolved_query.lower()

    if any(w in lower for w in ("youtube", "course", "courses", "video")):
        keywords = assistant._extract_keywords(
            lower.replace("youtube", "").replace("courses", "").replace("course", "").replace("recommend", "")
        )
        out = server.search_youtube_courses(query=keywords)
        return out, [f"search_youtube_courses({keywords!r})"]

    keywords = assistant._extract_keywords(resolved_query)
    search_term = keywords or resolved_query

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
            return f"*Found via MCP reference search:*\n\n{ref}", tools
        return raw, tools

    raw = server.search_notes(search_term if mode == "ask" else resolved_query, max_results=2)
    tools = [f"search_notes({(search_term if mode == 'ask' else resolved_query)!r})"]
    missing = [
        tok for tok in server._tokenize(keywords)
        if len(tok) > 2 and tok not in raw.lower()
    ]
    if raw.startswith("No notes matched") or missing:
        ref = server.search_reference(search_term)
        tools.append(f"search_reference({search_term!r})")
        if not ref.startswith(("No external reference", "Reference lookup failed")):
            return f"*Found via MCP reference search:*\n\n{ref}", tools
    return raw, tools


def _run_gemini_with_mcp_tools(
    gemini_client: Any,
    model: str,
    mode: str,
    query: str,
    history: list[dict[str, Any]] | None = None,
) -> tuple[str, list[str]]:
    """Use Gemini multi-turn function calling backed by FastMCP tools."""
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
        "search_reference": lambda args: server.search_reference(
            query=str(args.get("query", query)),
        ),
        "search_youtube_courses": lambda args: server.search_youtube_courses(
            query=str(args.get("query", "")),
            category=str(args.get("category", "")),
        ),
    }

    declarations = [
        types.FunctionDeclaration(
            name="list_topics",
            description="List all study topics available in the knowledge base.",
            parameters_json_schema={"type": "object", "properties": {}},
        ),
        types.FunctionDeclaration(
            name="search_notes",
            description="Search study knowledge base by topic or keyword.",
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
            description="Retrieve full study material for a specific topic.",
            parameters_json_schema={
                "type": "object",
                "properties": {"topic": {"type": "string"}},
                "required": ["topic"],
            },
        ),
        types.FunctionDeclaration(
            name="search_reference",
            description="Search Wikipedia reference summaries for any general topic.",
            parameters_json_schema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        ),
        types.FunctionDeclaration(
            name="search_youtube_courses",
            description="Find free YouTube courses and tutorials for a topic or category.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "category": {"type": "string"},
                },
            },
        ),
    ]

    if mode == "explain":
        prompt_text = server.explain_simply(query)
    elif mode == "summarize":
        prompt_text = server.summarize_topic(query)
    elif mode == "search":
        prompt_text = f"Search study topics, courses, and reference for '{query}'."
    else:
        prompt_text = query

    contents: list[Any] = []
    for item in (history or [])[-6:]:
        role = "model" if item.get("role") == "assistant" else "user"
        text = str(item.get("text", "")).strip()
        if text:
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))

    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=prompt_text)]))

    config = types.GenerateContentConfig(
        system_instruction=assistant.SYSTEM_INSTRUCTION,
        tools=[types.Tool(function_declarations=declarations)],
        temperature=0.3,
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
    )

    tools_used: list[str] = []
    for _ in range(5):
        response = gemini_client.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )
        if not response.function_calls:
            return (response.text or "").strip() or "No answer generated.", tools_used

        if response.candidates and response.candidates[0].content:
            contents.append(response.candidates[0].content)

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
        contents.append(types.Content(role="user", parts=parts))

    return "Reached maximum tool steps.", tools_used


def _build_local_flashcards(topic: str, content: str) -> list[dict[str, str]]:
    """Create clean Q&A flashcards directly from a study section."""
    clean_lines = [
        ln.strip().lstrip("-*0123456789. ").strip()
        for ln in content.splitlines()
        if ln.strip() and not ln.strip().startswith(("#", "(Source:", "```"))
    ]
    cards: list[dict[str, str]] = []
    if clean_lines:
        cards.append({"front": f"What is {topic}?", "back": clean_lines[0]})

    for line in clean_lines[1:]:
        if ":" in line and len(line.split(":", 1)[0]) < 45:
            term, desc = line.split(":", 1)
            cards.append({"front": f"In {topic}, what is '{term.strip()}'?", "back": desc.strip()})
        elif len(line) > 25 and len(cards) < 5:
            cards.append({"front": f"Key point about {topic} (#{len(cards) + 1})", "back": line})
        if len(cards) >= 5:
            break

    return cards or [{"front": f"What is {topic}?", "back": content[:260]}]


def _build_local_quiz(topic: str, all_sections: list[server.NoteSection]) -> list[dict[str, Any]]:
    """Build quick multiple-choice quiz questions from study topics."""
    target = next((s for s in all_sections if s.title.lower() == topic.lower()), None)
    if not target:
        return []

    others = [s for s in all_sections if s.title != target.title]
    facts = [
        ln.strip().lstrip("-*0123456789. ").strip()
        for ln in target.content.splitlines()
        if len(ln.strip()) > 25 and not ln.strip().startswith(("#", "(Source:", "```"))
    ]
    if not facts:
        return []

    questions: list[dict[str, Any]] = []
    distractor_facts = []
    for sec in others:
        for ln in sec.content.splitlines():
            clean = ln.strip().lstrip("-* ").strip()
            if len(clean) > 25 and not clean.startswith(("#", "```")):
                distractor_facts.append(clean[:120])
                break

    first_fact = facts[0][:120]
    opts1 = [first_fact] + distractor_facts[:3]
    while len(opts1) < 3:
        opts1.append(f"A hardware-only protocol unrelated to {target.title}.")
    questions.append(
        {
            "question": f"Which statement best describes {target.title}?",
            "options": opts1,
            "answer_index": 0,
        }
    )

    if len(facts) > 1:
        second_fact = facts[1][:120]
        opts2 = [
            "It cannot be used with Python or AI tools.",
            second_fact,
            "It requires deleting all existing study materials first.",
        ]
        questions.append(
            {
                "question": f"Which detail is true about {target.title}?",
                "options": opts2,
                "answer_index": 1,
            }
        )

    return questions


async def homepage(request: Request) -> HTMLResponse:
    return HTMLResponse(HTML_PAGE)


async def health(request: Request) -> JSONResponse:
    gemini_client, model = _get_gemini_settings()
    sections = server.load_note_sections()
    return JSONResponse(
        {
            "status": "ok",
            "topics": len(sections),
            "courses": len(server.YOUTUBE_COURSES),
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


async def api_topic(request: Request) -> JSONResponse:
    name = str(request.query_params.get("name", "")).strip()
    if not name:
        return JSONResponse({"error": "Missing topic name."}, status_code=400)
    return JSONResponse({"topic": name, "content": server.get_topic_notes(name)})


async def api_courses(request: Request) -> JSONResponse:
    q = str(request.query_params.get("q", "")).strip()
    category = str(request.query_params.get("category", "")).strip()
    courses = await asyncio.to_thread(server.find_youtube_courses, q, category)
    return JSONResponse({"courses": courses})


async def api_export(request: Request) -> Response:
    markdown = server.all_notes_resource()
    return Response(
        content=markdown,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="study_notes.md"'},
    )


async def api_ask(request: Request) -> JSONResponse:
    body = await request.json()
    mode = str(body.get("mode", "ask")).strip().lower()
    query = str(body.get("query", "")).strip()
    history = body.get("history") or []
    if not query:
        return JSONResponse({"error": "Please provide a question or topic."}, status_code=400)

    notice = ""
    gemini_client, model = _get_gemini_settings()
    if gemini_client:
        try:
            answer, tools_used = await asyncio.to_thread(
                _run_gemini_with_mcp_tools, gemini_client, model, mode, query, history
            )
        except Exception as exc:
            print(f"[Gemini error] {type(exc).__name__}: {exc}", flush=True)
            notice = _friendly_gemini_notice(exc)
            answer, tools_used = _execute_local_mcp_tool(mode, query, history)
    else:
        answer, tools_used = _execute_local_mcp_tool(mode, query, history)

    return JSONResponse({"answer": answer, "tools_used": tools_used, "notice": notice})


async def api_study_kit(request: Request) -> JSONResponse:
    body = await request.json()
    topic = str(body.get("topic", "")).strip()
    kind = str(body.get("kind", "flashcards")).strip().lower()
    if not topic:
        return JSONResponse({"error": "Please select a topic."}, status_code=400)

    sections = server.load_note_sections()
    note_text = server.get_topic_notes(topic)
    gemini_client, model = _get_gemini_settings()

    if gemini_client:
        try:
            from google.genai import types

            prompt = (
                f"Using ONLY this material on '{topic}', return strict JSON:\n"
                + (
                    '{"flashcards": [{"front": "...", "back": "..."}]} (4 cards)'
                    if kind == "flashcards"
                    else '{"quiz": [{"question": "...", "options": ["A", "B", "C"], "answer_index": 0}]} (3 questions)'
                )
                + f"\n\nMaterial:\n{note_text}"
            )
            res = await asyncio.to_thread(
                gemini_client.models.generate_content,
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.3,
                    thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
                ),
            )
            parsed = json.loads(res.text or "{}")
            if kind == "flashcards" and parsed.get("flashcards"):
                return JSONResponse({"flashcards": parsed["flashcards"]})
            if kind == "quiz" and parsed.get("quiz"):
                return JSONResponse({"quiz": parsed["quiz"]})
        except Exception as exc:
            print(f"[Study kit Gemini fallback] {exc}", flush=True)

    if kind == "quiz":
        return JSONResponse({"quiz": _build_local_quiz(topic, sections)})
    return JSONResponse({"flashcards": _build_local_flashcards(topic, note_text)})


@contextlib.asynccontextmanager
async def lifespan(app: Starlette):
    async with server.mcp.session_manager.run():
        yield


app = Starlette(
    routes=[
        Route("/", endpoint=homepage, methods=["GET"]),
        Route("/health", endpoint=health, methods=["GET"]),
        Route("/api/topics", endpoint=api_topics, methods=["GET"]),
        Route("/api/topic", endpoint=api_topic, methods=["GET"]),
        Route("/api/courses", endpoint=api_courses, methods=["GET"]),
        Route("/api/export", endpoint=api_export, methods=["GET"]),
        Route("/api/ask", endpoint=api_ask, methods=["POST"]),
        Route("/api/study-kit", endpoint=api_study_kit, methods=["POST"]),
        *_mcp_http_app.routes,
    ],
    lifespan=lifespan,
)
