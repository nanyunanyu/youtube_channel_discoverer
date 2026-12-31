"""Local web review workbench (127.0.0.1:8768) for fast visual vetting of discovered YouTube channels."""

from __future__ import annotations

import json
import os
import re
import threading
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import parse_qs, unquote, urlparse

import requests
from requests.adapters import HTTPAdapter

from .config import (
    DEFAULT_PROXY,
    DEFAULT_REVIEW_HOST,
    DEFAULT_REVIEW_PORT,
    DEFAULT_USER_AGENT,
    LINK_SAVER_SYNC_LANGUAGES,
)
from .db import DiscoveryDB
from .scoring import score_video_for_queue
from .sync_client import (
    check_link_saver_health,
    export_candidates_csv_bytes,
    sync_channels_to_link_saver,
)

MAX_BODY_BYTES = 1024 * 1024
VIDEO_ID_SAFE_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
VALID_YT_THUMB_SLOTS = frozenset({"hq1", "hq2", "hq3", "hqdefault", "mqdefault"})
VALID_REVIEW_STATES = frozenset({"candidate", "pending_review", "approved", "synced", "rejected", "skipped"})

HOME_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>YouTube 频道视觉快筛与复核台</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #080c14;
    --surface: rgba(17, 24, 39, 0.92);
    --surface-2: rgba(15, 23, 42, 0.84);
    --surface-3: rgba(30, 41, 59, 0.72);
    --border: rgba(148, 163, 184, 0.16);
    --border-strong: rgba(148, 163, 184, 0.30);
    --text: #f1f5f9;
    --muted: #94a3b8;
    --dim: #64748b;
    --accent: #38bdf8;
    --emerald: #34d399;
    --rose: #fb7185;
    --amber: #fbbf24;
    --violet: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    min-height: 100vh;
    font: 14px/1.5 -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", sans-serif;
    background:
      radial-gradient(960px 440px at 8% -10%, rgba(56, 189, 248, 0.12), transparent 60%),
      radial-gradient(760px 380px at 92% -8%, rgba(16, 185, 129, 0.10), transparent 55%),
      var(--bg);
    color: var(--text);
  }
  main { max-width: 1480px; margin: 0 auto; padding: 18px 18px 56px; }
  a { color: var(--accent); text-decoration: none; }
  a:hover { text-decoration: underline; }

  .hero { display: flex; justify-content: space-between; align-items: center; gap: 14px; flex-wrap: wrap; margin-bottom: 14px; }
  .hero-left h1 { margin: 0 0 3px; font-size: 20px; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .subtitle { margin: 0; color: var(--muted); font-size: 12px; }
  .pill { display: inline-flex; align-items: center; gap: 6px; padding: 2px 9px; border-radius: 999px; font-size: 11px; font-weight: 600; background: rgba(16, 185, 129, 0.14); border: 1px solid rgba(52, 211, 153, 0.3); color: var(--emerald); }
  .pill.warn { background: rgba(251, 191, 36, 0.12); border-color: rgba(251, 191, 36, 0.3); color: var(--amber); }

  .hero-actions { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  .mode-switch { display: inline-flex; background: var(--surface-2); border: 1px solid var(--border-strong); border-radius: 10px; padding: 2px; gap: 2px; }
  .mode-tab {
    border: none; background: transparent; color: var(--muted); padding: 6px 12px; border-radius: 8px;
    font: 600 13px/1 -apple-system, BlinkMacSystemFont, sans-serif; cursor: pointer;
  }
  .mode-tab.active { background: rgba(56, 189, 248, 0.18); color: #e0f2fe; }

  .btn {
    display: inline-flex; align-items: center; gap: 6px; padding: 7px 12px; border-radius: 9px;
    font: 600 13px/1.1 -apple-system, BlinkMacSystemFont, sans-serif;
    border: 1px solid var(--border-strong); background: var(--surface); color: var(--text); cursor: pointer;
    text-decoration: none; white-space: nowrap;
  }
  .btn:hover { background: rgba(30, 41, 59, 0.95); text-decoration: none; }
  .btn:disabled { opacity: 0.42; cursor: not-allowed; }
  .btn-primary { background: linear-gradient(135deg, #059669, #10b981); border-color: rgba(52, 211, 153, 0.45); color: #fff; }
  .btn-primary:hover { filter: brightness(1.06); }
  .btn-emerald { background: rgba(16, 185, 129, 0.16); border-color: rgba(52, 211, 153, 0.45); color: var(--emerald); }
  .btn-danger { background: rgba(244, 63, 94, 0.16); border-color: rgba(244, 63, 94, 0.42); color: var(--rose); }
  .btn-danger:hover { background: rgba(244, 63, 94, 0.26); }

  .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; margin-bottom: 12px; }
  .stat { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 10px 13px; }
  .stat-label { font-size: 11px; color: var(--muted); }
  .stat-val { font-size: 20px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .stat-sub { font-size: 11px; color: var(--dim); margin-top: 2px; }

  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 14px 16px; margin-bottom: 12px; }
  .preset-bar { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; margin-bottom: 10px; }
  .preset-btn {
    border: 1px solid var(--border-strong); background: var(--surface-2); color: var(--muted);
    border-radius: 999px; padding: 5px 12px; font: 600 12px/1.2 -apple-system, BlinkMacSystemFont, sans-serif;
    cursor: pointer; display: inline-flex; align-items: center; gap: 6px;
  }
  .preset-btn:hover { color: var(--text); border-color: rgba(56, 189, 248, 0.45); }
  .preset-btn.active { background: rgba(56, 189, 248, 0.18); border-color: rgba(56, 189, 248, 0.55); color: #e0f2fe; }
  .preset-cnt { font-size: 11px; opacity: 0.85; font-variant-numeric: tabular-nums; }

  .filters { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .search-input, select, input[type="number"] {
    background: var(--surface-2); border: 1px solid var(--border-strong); border-radius: 8px;
    padding: 6px 9px; color: var(--text); font: inherit; font-size: 12px; outline: none;
  }
  .search-input { width: 220px; }
  .search-input:focus, select:focus, input[type="number"]:focus { border-color: var(--accent); }
  .quads { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; padding-top: 10px; border-top: 1px solid rgba(148, 163, 184, 0.10); align-items: center; }
  .quad-chip {
    padding: 3px 9px; border-radius: 999px; font-size: 11px; background: rgba(15, 23, 42, 0.72);
    border: 1px solid var(--border); color: var(--text); cursor: pointer;
  }
  .quad-chip:hover { border-color: rgba(56, 189, 248, 0.5); }

  .badge { display: inline-flex; align-items: center; padding: 2px 7px; border-radius: 6px; font-size: 11px; font-weight: 600; white-space: nowrap; }
  .b-pass { background: rgba(16, 185, 129, 0.16); color: var(--emerald); }
  .b-fail, .b-rejected { background: rgba(244, 63, 94, 0.16); color: var(--rose); }
  .b-pending { background: rgba(56, 189, 248, 0.15); color: var(--accent); }
  .b-approved, .b-synced { background: rgba(16, 185, 129, 0.22); color: #6ee7b7; }
  .b-skipped { background: rgba(148, 163, 184, 0.18); color: #cbd5e1; }
  .b-warn { background: rgba(251, 191, 36, 0.18); color: var(--amber); }
  .b-violet { background: rgba(167, 139, 250, 0.18); color: #ddd6fe; }

  .kbd {
    display: inline-flex; align-items: center; justify-content: center; min-width: 19px; height: 19px;
    padding: 0 5px; border-radius: 5px; font: 700 11px/1 ui-monospace, SFMono-Regular, Menlo, monospace;
    background: rgba(15, 23, 42, 0.85); border: 1px solid rgba(148, 163, 184, 0.34); color: #e2e8f0;
  }

  /* ── Card Triage Layout ── */
  .triage-grid { display: grid; grid-template-columns: minmax(0, 1fr) 410px; gap: 14px; align-items: start; }
  @media (max-width: 1140px) {
    .triage-grid { grid-template-columns: minmax(0, 1fr); }
  }
  .triage-card { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; overflow: hidden; }
  .triage-top {
    display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap;
    padding: 10px 16px; background: rgba(15, 23, 42, 0.78); border-bottom: 1px solid var(--border);
  }
  .progress-wrap { display: flex; align-items: center; gap: 10px; flex: 1; min-width: 220px; }
  .progress-bar { flex: 1; max-width: 220px; height: 6px; background: rgba(148, 163, 184, 0.16); border-radius: 999px; overflow: hidden; }
  .progress-fill { height: 100%; background: linear-gradient(90deg, var(--accent), var(--emerald)); transition: width 0.2s ease; }
  .session-tally { font-size: 12px; color: var(--muted); white-space: nowrap; }

  .triage-body { padding: 14px 16px 16px; }
  .ch-header { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; flex-wrap: wrap; margin-bottom: 10px; }
  .ch-title-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .ch-title { font-size: 19px; font-weight: 700; color: #f8fafc; line-height: 1.25; }
  .ch-meta { font-size: 12px; color: var(--muted); margin-top: 3px; display: flex; flex-wrap: wrap; gap: 10px; }
  .ch-badges { display: flex; gap: 5px; flex-wrap: wrap; margin-top: 6px; }
  .diag-note {
    margin-top: 8px; padding: 7px 10px; border-radius: 9px; font-size: 12px;
    background: rgba(15, 23, 42, 0.72); border: 1px solid var(--border); color: #cbd5e1;
  }
  .diag-note.ok { border-color: rgba(52, 211, 153, 0.3); color: #a7f3d0; }
  .diag-note.warn { border-color: rgba(251, 191, 36, 0.3); color: #fde68a; }
  .diag-note.bad { border-color: rgba(244, 63, 94, 0.32); color: #fecdd3; }

  .classify-box {
    display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
    background: rgba(15, 23, 42, 0.75); border: 1px solid var(--border); border-radius: 10px; padding: 6px 10px;
  }
  .seg-group { display: inline-flex; background: rgba(9, 13, 22, 0.8); border: 1px solid var(--border-strong); border-radius: 8px; padding: 2px; gap: 2px; }
  .seg-btn {
    border: none; background: transparent; color: var(--muted); padding: 4px 10px; border-radius: 6px;
    font: 600 12px/1.2 -apple-system, BlinkMacSystemFont, sans-serif; cursor: pointer;
  }
  .seg-btn.active-conv { background: rgba(37, 99, 235, 0.34); color: #bfdbfe; }
  .seg-btn.active-obj { background: rgba(217, 119, 6, 0.34); color: #fde68a; }

  .section-hdr {
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
    margin: 12px 0 7px; font-size: 12px; font-weight: 600; color: var(--muted);
  }
  .vis-strip { display: grid; grid-template-columns: repeat(auto-fill, minmax(175px, 1fr)); gap: 8px; margin-bottom: 10px; }
  .vis-tile {
    position: relative; border-radius: 8px; overflow: hidden; border: 1px solid rgba(52, 211, 153, 0.32);
    background: #0b1120; cursor: pointer;
  }
  .vis-tile img { width: 100%; aspect-ratio: 16 / 9; object-fit: cover; display: block; }
  .vis-cap {
    position: absolute; left: 0; right: 0; bottom: 0; padding: 3px 6px; font-size: 10px;
    background: linear-gradient(transparent, rgba(0,0,0,0.86)); color: #e2e8f0; display: flex; justify-content: space-between;
  }

  .sample-rows { display: flex; flex-direction: column; gap: 10px; }
  .sample-row {
    background: rgba(15, 23, 42, 0.56); border: 1px solid var(--border); border-radius: 10px; padding: 8px 10px;
  }
  .sample-row.playing { border-color: rgba(56, 189, 248, 0.65); background: rgba(14, 116, 144, 0.12); }
  .sample-hdr { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 6px; }
  .sample-title { font-size: 12px; font-weight: 600; color: #e2e8f0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1; }
  .sample-actions { display: flex; align-items: center; gap: 6px; flex-shrink: 0; }
  .frames-3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 7px; }
  .frame-box {
    position: relative; border-radius: 7px; overflow: hidden; border: 1px solid rgba(148, 163, 184, 0.2);
    background: #050811; aspect-ratio: 16 / 9; cursor: pointer;
  }
  .frame-box:hover { border-color: var(--accent); transform: translateY(-1px); transition: transform 0.12s ease; }
  .frame-box img { width: 100%; height: 100%; object-fit: cover; display: block; }
  .frame-tag {
    position: absolute; left: 5px; bottom: 4px; padding: 1px 5px; border-radius: 4px;
    background: rgba(2, 6, 23, 0.78); color: #e2e8f0; font-size: 10px; font-weight: 600;
  }
  .frame-face {
    position: absolute; right: 5px; top: 4px; padding: 1px 5px; border-radius: 4px;
    background: rgba(2, 6, 23, 0.82); font-size: 10px; font-weight: 700;
  }
  .frame-face.f0 { color: var(--rose); }
  .frame-face.f1 { color: var(--amber); }
  .frame-face.f2 { color: var(--emerald); }
  .frame-zoom {
    position: absolute; left: 5px; top: 4px; padding: 1px 5px; border-radius: 4px;
    background: rgba(2, 6, 23, 0.75); color: #cbd5e1; font-size: 10px; opacity: 0; border: none; cursor: pointer;
  }
  .frame-box:hover .frame-zoom { opacity: 1; }
  .frame-err {
    display: flex; align-items: center; justify-content: center; height: 100%;
    color: var(--dim); font-size: 11px; text-align: center; padding: 6px;
  }

  .decision-bar {
    position: sticky; bottom: 0; z-index: 10;
    padding: 12px 16px; background: rgba(11, 17, 32, 0.96); border-top: 1px solid var(--border-strong);
    backdrop-filter: blur(8px);
  }
  .decision-primary { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .decision-reasons { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-top: 8px; font-size: 11px; color: var(--dim); }
  .reason-btn {
    border: 1px solid rgba(244, 63, 94, 0.28); background: rgba(244, 63, 94, 0.08); color: #fda4af;
    border-radius: 7px; padding: 4px 8px; font-size: 11px; font-weight: 600; cursor: pointer;
    display: inline-flex; align-items: center; gap: 5px;
  }
  .reason-btn:hover { background: rgba(244, 63, 94, 0.22); }

  /* ── Right Side Panel (Player + Queue) ── */
  .side-col { display: flex; flex-direction: column; gap: 12px; position: sticky; top: 14px; }
  .player-card { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; overflow: hidden; }
  .player-hdr {
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
    padding: 10px 13px; border-bottom: 1px solid var(--border); font-size: 12px; font-weight: 600;
  }
  .player-stage { position: relative; width: 100%; aspect-ratio: 16 / 9; background: #020617; }
  .player-stage iframe { width: 100%; height: 100%; border: 0; display: block; }
  .player-poster {
    position: relative; width: 100%; height: 100%; cursor: pointer; overflow: hidden;
    display: flex; align-items: center; justify-content: center;
  }
  .player-poster img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; opacity: 0.45; }
  .play-cta {
    position: relative; z-index: 2; padding: 9px 15px; border-radius: 999px;
    background: rgba(15, 23, 42, 0.9); border: 1px solid rgba(56, 189, 248, 0.55); color: #f8fafc;
    font: 600 13px/1 -apple-system, BlinkMacSystemFont, sans-serif; display: inline-flex; align-items: center; gap: 8px;
  }
  .player-controls { padding: 10px 12px; display: flex; flex-direction: column; gap: 7px; }
  .player-now { font-size: 12px; color: #e2e8f0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .pill-row { display: flex; flex-wrap: wrap; gap: 5px; align-items: center; }
  .mini-btn {
    border: 1px solid var(--border-strong); background: rgba(15, 23, 42, 0.78); color: var(--text);
    border-radius: 7px; padding: 4px 8px; font-size: 11px; cursor: pointer; font-weight: 600;
    display: inline-flex; align-items: center; gap: 4px;
  }
  .mini-btn:hover { background: rgba(30, 41, 59, 0.95); }
  .mini-btn.active { border-color: var(--accent); color: #bae6fd; background: rgba(56, 189, 248, 0.16); }
  .mini-btn.ok { border-color: rgba(52, 211, 153, 0.42); color: var(--emerald); }
  .mini-btn.no { border-color: rgba(244, 63, 94, 0.42); color: var(--rose); }

  .queue-card { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 10px 12px; }
  .queue-list { display: flex; flex-direction: column; gap: 6px; max-height: 330px; overflow-y: auto; margin-top: 8px; }
  .q-item {
    display: flex; gap: 8px; align-items: center; padding: 5px 6px; border-radius: 8px;
    border: 1px solid transparent; cursor: pointer; background: rgba(15, 23, 42, 0.45);
  }
  .q-item:hover { background: rgba(30, 41, 59, 0.65); }
  .q-item.active { border-color: rgba(56, 189, 248, 0.55); background: rgba(56, 189, 248, 0.12); }
  .q-thumb { width: 62px; aspect-ratio: 16 / 9; border-radius: 5px; object-fit: cover; background: #020617; flex-shrink: 0; }
  .q-info { min-width: 0; flex: 1; }
  .q-name { font-size: 12px; font-weight: 600; color: #e2e8f0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .q-sub { font-size: 10px; color: var(--dim); margin-top: 1px; }

  /* ── Table Mode ── */
  .batch-bar { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; justify-content: space-between; margin-bottom: 10px; color: var(--muted); font-size: 12px; }
  .table-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 9px 8px; border-bottom: 1px solid rgba(148, 163, 184, 0.12); vertical-align: top; }
  th { color: var(--muted); font-weight: 600; font-size: 12px; white-space: nowrap; }
  tbody tr:hover { background: rgba(30, 41, 59, 0.42); }
  .subline { font-size: 11px; color: var(--dim); margin-top: 2px; }
  .tbl-thumbs { display: flex; gap: 5px; flex-wrap: wrap; margin-bottom: 5px; }
  .tbl-thumb {
    width: 112px; aspect-ratio: 16 / 9; object-fit: cover; border-radius: 5px;
    border: 1px solid var(--border); cursor: pointer; display: block; background: #020617;
  }
  .tbl-thumb:hover { border-color: var(--accent); }
  .samples { margin: 3px 0 0; padding-left: 16px; font-size: 12px; color: #cbd5e1; max-width: 440px; }
  .samples li { margin: 2px 0; }
  .row-actions { display: flex; flex-direction: column; gap: 5px; min-width: 120px; }
  .row-actions-inline { display: flex; gap: 4px; flex-wrap: wrap; }

  /* ── Modals & Toast ── */
  .modal-backdrop {
    position: fixed; inset: 0; background: rgba(2, 6, 23, 0.82); backdrop-filter: blur(4px);
    display: none; align-items: center; justify-content: center; z-index: 120; padding: 20px;
  }
  .modal-backdrop.open { display: flex; }
  .modal-box {
    background: #0f172a; border: 1px solid var(--border-strong); border-radius: 14px;
    max-width: 880px; width: 100%; overflow: hidden; box-shadow: 0 24px 60px rgba(0,0,0,0.65);
  }
  .modal-hdr { display: flex; justify-content: space-between; align-items: center; padding: 10px 14px; border-bottom: 1px solid var(--border); font-weight: 600; font-size: 13px; }
  .modal-body { padding: 14px; }
  .lightbox-img { max-width: 100%; max-height: 78vh; display: block; margin: 0 auto; border-radius: 8px; }
  .help-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 8px; font-size: 12px; }
  .help-row { display: flex; justify-content: space-between; gap: 10px; padding: 5px 8px; border-radius: 7px; background: rgba(15, 23, 42, 0.7); border: 1px solid var(--border); }

  .toast {
    position: fixed; right: 18px; bottom: 18px; padding: 10px 16px; border-radius: 10px;
    background: #0f172a; border: 1px solid var(--border-strong); color: var(--text);
    font-size: 13px; box-shadow: 0 12px 32px rgba(0,0,0,0.45); display: none; z-index: 150;
  }
  .empty { text-align: center; padding: 42px 16px; color: var(--dim); }
</style>
</head>
<body>
<main>
  <header class="hero">
    <div class="hero-left">
      <h1>
        YouTube 频道视觉快筛与复核台
        <span class="pill" id="saver-pill">检测 8767 中…</span>
      </h1>
      <p class="subtitle">独立 discovery.db（不修改 links.db）· 看 3 帧真实画面 + 页内播放 + 全键盘过筛；中/英批准项可一键同步 8767</p>
    </div>
    <div class="hero-actions">
      <div class="mode-switch">
        <button class="mode-tab active" id="tab-card" title="快捷键 V">⚡ 逐条快筛</button>
        <button class="mode-tab" id="tab-table" title="快捷键 V">📋 表格批量</button>
      </div>
      <button class="btn" id="help-btn" title="快捷键 ?">⌨ 快捷键</button>
      <a class="btn" id="export-btn" href="/api/export.csv">导出 CSV</a>
      <button class="btn btn-primary" id="sync-btn">同步到 8767</button>
    </div>
  </header>

  <section class="stats" id="stats"></section>

  <section class="card" style="padding:12px 14px">
    <div class="preset-bar" id="presets">
      <button class="preset-btn active" data-preset="priority">🔥 优先待筛 <span class="preset-cnt" id="pc-priority">-</span></button>
      <button class="preset-btn" data-preset="borderline">🟡 边缘待筛 <span class="preset-cnt" id="pc-borderline">-</span></button>
      <button class="preset-btn" data-preset="all_pending">📥 全部待复核 <span class="preset-cnt" id="pc-all-pending">-</span></button>
      <button class="preset-btn" data-preset="visual_pass">🎯 仅视觉通过 <span class="preset-cnt" id="pc-visual-pass">-</span></button>
      <button class="preset-btn" data-preset="approved">✅ 已批准 <span class="preset-cnt" id="pc-approved">-</span></button>
      <button class="preset-btn" data-preset="rejected">🚫 已排除 <span class="preset-cnt" id="pc-rejected">-</span></button>
      <button class="preset-btn" data-preset="synced">🔗 已同步/正式库 <span class="preset-cnt" id="pc-synced">-</span></button>
    </div>
    <div class="filters">
      <select id="f-state" title="复核状态">
        <option value="pending_review">待复核</option>
        <option value="approved">已批准（待同步/仅本库）</option>
        <option value="synced">已同步 8767</option>
        <option value="rejected">已排除/拒绝</option>
        <option value="skipped">已跳过</option>
        <option value="candidate">待初筛</option>
        <option value="">全部状态</option>
      </select>
      <select id="f-tier" title="综合分档">
        <option value="priority">优先档 (视觉通过+3帧通过)</option>
        <option value="">全部分档</option>
        <option value="borderline">边缘档</option>
        <option value="fail">预筛/视觉未过</option>
        <option value="unchecked">尚未视觉/3帧检</option>
      </select>
      <select id="f-kind" title="内容类型">
        <option value="">全部类型</option>
        <option value="conversation">多人对话</option>
        <option value="object_interaction">物体交互</option>
      </select>
      <select id="f-lang" title="语种">
        <option value="">全部语种</option>
        <option value="zh">中文 (zh)</option>
        <option value="en">英文 (en)</option>
        <option value="ja">日语 (ja)</option>
        <option value="fr">法语 (fr)</option>
        <option value="de">德语 (de)</option>
        <option value="other">其他 (other)</option>
      </select>
      <select id="f-thumb" title="3帧预筛">
        <option value="">全部3帧状态</option>
        <option value="pass">3帧通过</option>
        <option value="borderline">3帧边缘</option>
        <option value="fail">3帧未过</option>
        <option value="unknown">未3帧预筛</option>
      </select>
      <select id="f-visual" title="视觉抽检">
        <option value="">全部视觉状态</option>
        <option value="pass">视觉通过</option>
        <option value="borderline">视觉边缘</option>
        <option value="fail">视觉未过</option>
        <option value="unknown">未视觉检</option>
        <option value="error">视觉报错</option>
      </select>
      <select id="f-spec" title="规格探测">
        <option value="">全部规格状态</option>
        <option value="pass">规格达标 (≥1080p/24fps)</option>
        <option value="unknown">规格未探测</option>
        <option value="fail">规格不达标</option>
        <option value="error">探测失败</option>
      </select>
      <select id="f-source" title="数据来源">
        <option value="discovered">仅新发现候选</option>
        <option value="all">含已入 links.db</option>
        <option value="links_db">仅 links.db 种子/已入库</option>
      </select>
      <label style="font-size:12px;color:var(--muted)">最低分 <input id="f-min-score" type="number" min="0" max="100" value="0" style="width:60px" /></label>
      <input class="search-input" id="search" type="search" placeholder="搜索频道/Handle/视频标题 (按 /)" />
      <button class="btn" id="refresh-btn">刷新</button>
    </div>
    <div class="quads" id="quads"></div>
  </section>

  <!-- Card Triage Mode -->
  <section id="card-view"></section>

  <!-- Table Batch Mode -->
  <section class="card" id="table-view" style="display:none">
    <div class="batch-bar">
      <div style="display:flex;gap:7px;flex-wrap:wrap;align-items:center">
        <button class="mini-btn" id="sel-all">全选本页</button>
        <button class="mini-btn" id="sel-none">取消勾选</button>
        <span id="sel-count">已选 0</span>
        <button class="mini-btn ok" id="batch-approve">批量批准</button>
        <button class="mini-btn no" id="batch-reject">批量排除</button>
        <button class="mini-btn" id="batch-skip">批量跳过</button>
      </div>
      <div style="display:flex;gap:8px;align-items:center">
        <span id="tbl-summary">0 条</span>
        <button class="mini-btn" id="tbl-prev">← 上一页</button>
        <span id="tbl-page-info">1 / 1</span>
        <button class="mini-btn" id="tbl-next">下一页 →</button>
      </div>
    </div>
    <div class="table-wrap" id="list"><div class="empty">加载中…</div></div>
  </section>
</main>

<!-- Modal for table inline player / image lightbox / keyboard help -->
<div class="modal-backdrop" id="modal">
  <div class="modal-box" id="modal-box">
    <div class="modal-hdr">
      <span id="modal-title">预览</span>
      <button class="mini-btn" id="modal-close">✕ 关闭 (Esc)</button>
    </div>
    <div class="modal-body" id="modal-body"></div>
  </div>
</div>

<div class="toast" id="toast"></div>

<script>
const KIND_LABELS = { conversation: "多人对话", object_interaction: "物体交互" };
const LANG_LABELS = { zh: "中文", en: "英文", ja: "日语", fr: "法语", de: "德语", other: "其他" };
const STATE_LABELS = { candidate: "待初筛", pending_review: "待复核", approved: "已批准", synced: "已同步", rejected: "已排除", skipped: "已跳过" };
const QUICK_REASONS = [
  { key: "q", label: "无人脸/纯手", reason: "人工排除: 无人脸/纯手" },
  { key: "w", label: "单人非多人", reason: "人工排除: 单人非多人" },
  { key: "d", label: "分屏/动画/低质", reason: "人工排除: 分屏/动画/低质" },
  { key: "f", label: "内容不相关", reason: "人工排除: 内容不相关" },
];
const VID_RE = /^[A-Za-z0-9_-]{11}$/;
const PAGE_SIZE = 40;

const state = {
  mode: "card", // "card" | "table"
  activePreset: "priority",
  items: [],
  total: 0,
  stats: null,
  linkSaver: null,
  idx: 0,
  expandedSamples: false,
  player: null, // { videoId, title, startSec, durationSec }
  autoplay: false,
  busy: false,
  tablePage: 1,
  selected: new Set(),
  undoStack: [], // [{ key, prev, itemSnapshot, prevIdx }]
  sessionTally: { approve: 0, reject: 0, skip: 0 },
};

function esc(s) {
  return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;");
}
function safeHttpUrl(u) {
  const s = String(u || "").trim();
  return (s.startsWith("https://") || s.startsWith("http://")) ? s : "#";
}
function channelVideosUrl(ch) {
  if (ch.handle) return `https://www.youtube.com/@${encodeURIComponent(ch.handle)}/videos`;
  if (ch.channel_id && ch.channel_id.startsWith("UC")) return `https://www.youtube.com/channel/${encodeURIComponent(ch.channel_id)}/videos`;
  return safeHttpUrl(ch.canonical_url);
}
function validVid(v) {
  const s = String(v || "").trim();
  return VID_RE.test(s) ? s : "";
}
function toast(msg, ms = 2400) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.style.display = "block";
  clearTimeout(window._tt);
  window._tt = setTimeout(() => { el.style.display = "none"; }, ms);
}
function fmtDur(sec) {
  const n = Math.round(Number(sec || 0));
  if (!n) return "-";
  const h = Math.floor(n / 3600);
  const m = Math.floor((n % 3600) / 60);
  const s = n % 60;
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}` : `${m}:${String(s).padStart(2, "0")}`;
}
function fmtNum(n) {
  const x = Number(n || 0);
  if (!x) return "-";
  if (x >= 10000) return (x / 10000).toFixed(1) + "万";
  return String(x);
}
function ytThumbUrl(vid, slot) {
  return `/yt-thumb/${encodeURIComponent(vid)}/${slot}.jpg`;
}
function slotStartSec(durationSec, slotIdx) {
  const d = Number(durationSec || 0);
  const ratios = [0.25, 0.50, 0.75];
  const fallbacks = [30, 90, 180];
  if (d >= 20) return Math.max(0, Math.floor(d * (ratios[slotIdx] ?? 0.25)));
  return fallbacks[slotIdx] ?? 30;
}
function orderedSampleVideos(ch) {
  const raw = Array.isArray(ch.sample_videos) ? ch.sample_videos : [];
  const perVid = (ch.thumb_face_summary && ch.thumb_face_summary.per_video) || {};
  const byId = new Map();
  const out = [];
  for (const sv of raw) {
    const vid = validVid(sv && sv.video_id);
    if (!vid || byId.has(vid)) continue;
    const item = { video_id: vid, title: sv.title || vid, duration_sec: Number(sv.duration_sec || 0), views_text: sv.views_text || "", faces: perVid[vid] || null };
    byId.set(vid, item);
  }
  // Screened videos first so reviewer sees exact YuNet evidence immediately
  for (const vid of Object.keys(perVid)) {
    if (byId.has(vid)) {
      out.push(byId.get(vid));
      byId.delete(vid);
    } else if (validVid(vid)) {
      out.push({ video_id: vid, title: vid, duration_sec: 0, views_text: "", faces: perVid[vid] });
    }
  }
  for (const item of byId.values()) out.push(item);
  return out;
}

function filterQs(includeLimit) {
  const p = new URLSearchParams();
  const fState = document.getElementById("f-state").value;
  const fTier = document.getElementById("f-tier").value;
  const fKind = document.getElementById("f-kind").value;
  const fLang = document.getElementById("f-lang").value;
  const fThumb = document.getElementById("f-thumb").value;
  const fVisual = document.getElementById("f-visual").value;
  const fSpec = document.getElementById("f-spec").value;
  const fSource = document.getElementById("f-source").value;
  const minScore = document.getElementById("f-min-score").value;
  const q = document.getElementById("search").value.trim();
  if (fState) p.set("state", fState);
  if (fTier) p.set("quality_tier", fTier);
  if (fKind) p.set("content_kind", fKind);
  if (fLang) p.set("language", fLang);
  if (fThumb) p.set("thumb_status", fThumb);
  if (fVisual) p.set("visual_status", fVisual);
  if (fSpec) p.set("spec_status", fSpec);
  if (fSource && fSource !== "discovered") p.set("source", fSource);
  if (Number(minScore) > 0) p.set("min_score", minScore);
  if (q) p.set("q", q);
  if (includeLimit) p.set("limit", "1000");
  return p.toString();
}

function applyPreset(name, shouldLoad = true) {
  state.activePreset = name;
  document.querySelectorAll(".preset-btn").forEach(b => b.classList.toggle("active", b.dataset.preset === name));
  const set = (id, v) => { document.getElementById(id).value = v; };
  set("f-kind", "");
  set("f-lang", "");
  set("f-thumb", "");
  set("f-visual", "");
  set("f-spec", "");
  set("f-source", "discovered");
  set("f-min-score", "0");
  if (name === "priority") {
    set("f-state", "pending_review");
    set("f-tier", "priority");
  } else if (name === "borderline") {
    set("f-state", "pending_review");
    set("f-tier", "borderline");
  } else if (name === "all_pending") {
    set("f-state", "pending_review");
    set("f-tier", "");
  } else if (name === "visual_pass") {
    set("f-state", "pending_review");
    set("f-tier", "");
    set("f-visual", "pass");
  } else if (name === "approved") {
    set("f-state", "approved");
    set("f-tier", "");
  } else if (name === "rejected") {
    set("f-state", "rejected");
    set("f-tier", "");
  } else if (name === "synced") {
    set("f-state", "synced");
    set("f-tier", "");
    set("f-source", "all");
  }
  if (shouldLoad) load();
}

function clearPresetHighlight() {
  state.activePreset = "";
  document.querySelectorAll(".preset-btn").forEach(b => b.classList.remove("active"));
}

function renderStats(stats, saver) {
  state.stats = stats;
  state.linkSaver = saver;
  const pill = document.getElementById("saver-pill");
  if (saver && saver.ok) {
    pill.textContent = "8767 在线（中/英可同步）";
    pill.className = "pill";
  } else {
    pill.textContent = "8767 离线（仅本库保存）";
    pill.className = "pill warn";
  }
  const c = (stats && stats.channels) || {};
  document.getElementById("pc-priority").textContent = c.priority_pending ?? 0;
  document.getElementById("pc-borderline").textContent = c.borderline_pending ?? 0;
  document.getElementById("pc-all-pending").textContent = c.pending_review_discovered ?? c.pending_review ?? 0;
  document.getElementById("pc-visual-pass").textContent = c.visual_pass_pending ?? c.visual_pass ?? 0;
  document.getElementById("pc-approved").textContent = c.approved ?? 0;
  document.getElementById("pc-rejected").textContent = c.rejected ?? 0;
  document.getElementById("pc-synced").textContent = c.synced ?? 0;

  const cards = [
    ["优先待筛 (视觉+3帧通过)", c.priority_pending || 0, `视觉通过 ${c.visual_pass || 0} · 3帧通过 ${c.thumb_pass || 0}`, "var(--emerald)"],
    ["全部待复核", c.pending_review_discovered || c.pending_review || 0, `边缘 ${c.borderline_pending || 0} · 规格达标 ${c.qualified_pending || 0}`, "var(--accent)"],
    ["已批准 / 已同步", `${c.approved || 0} / ${c.synced || 0}`, "中/英可一键同步至 8767", "#60a5fa"],
    ["已排除 / 已跳过", `${c.rejected || 0} / ${c.skipped || 0}`, `其中规格未过 ${c.spec_fail || 0}`, "var(--rose)"],
    ["新发现频道池", c.discovered || 0, `已初筛 ${c.enriched || 0} · links.db ${c.from_links_db || 0}`, "var(--violet)"],
  ];
  document.getElementById("stats").innerHTML = cards.map(([l, val, sub, color]) => `
    <div class="stat"><div class="stat-label">${esc(l)}</div><div class="stat-val" style="color:${color}">${esc(val)}</div><div class="stat-sub">${esc(sub)}</div></div>
  `).join("");

  const q = (stats && (stats.priority_by_kind_lang || stats.qualified_by_kind_lang)) || {};
  const chips = [];
  Object.keys(q).sort().forEach(k => {
    Object.keys(q[k]).sort().forEach(l => {
      chips.push(`<button class="quad-chip" data-kind="${esc(k)}" data-lang="${esc(l)}">${esc(KIND_LABELS[k] || k)} · ${esc(LANG_LABELS[l] || l)}：<b>${q[k][l]}</b></button>`);
    });
  });
  const quadsEl = document.getElementById("quads");
  quadsEl.innerHTML = `<span style="font-size:11px;color:var(--dim)">优先候选分布（点击直达）：</span>` + (chips.length ? chips.join("") : '<span style="color:var(--dim);font-size:11px">暂无</span>');
  quadsEl.querySelectorAll(".quad-chip").forEach(btn => {
    btn.onclick = () => {
      clearPresetHighlight();
      document.getElementById("f-state").value = "pending_review";
      document.getElementById("f-tier").value = "priority";
      document.getElementById("f-kind").value = btn.dataset.kind || "";
      document.getElementById("f-lang").value = btn.dataset.lang || "";
      load();
    };
  });
}

function preloadUpcoming() {
  for (let offset = 1; offset <= 2; offset++) {
    const nxt = state.items[state.idx + offset];
    if (!nxt) continue;
    const svs = orderedSampleVideos(nxt).slice(0, 2);
    for (const sv of svs) {
      ["hq1", "hq2", "hq3"].forEach(slot => {
        const img = new Image();
        img.src = ytThumbUrl(sv.video_id, slot);
      });
    }
  }
}

function setMode(mode) {
  state.mode = mode;
  document.getElementById("tab-card").classList.toggle("active", mode === "card");
  document.getElementById("tab-table").classList.toggle("active", mode === "table");
  document.getElementById("card-view").style.display = mode === "card" ? "block" : "none";
  document.getElementById("table-view").style.display = mode === "table" ? "block" : "none";
  if (mode === "table") state.player = null;
  renderCurrentView();
}

function openVideoInCardPlayer(videoId, title, startSec, durationSec) {
  const vid = validVid(videoId);
  if (!vid) return;
  state.player = { videoId: vid, title: title || vid, startSec: Math.max(0, Math.floor(Number(startSec || 0))), durationSec: Number(durationSec || 0) };
  renderCardView();
}

function openModal(title, bodyHtml) {
  document.getElementById("modal-title").textContent = title;
  document.getElementById("modal-body").innerHTML = bodyHtml;
  document.getElementById("modal").classList.add("open");
}
function closeModal() {
  document.getElementById("modal").classList.remove("open");
  document.getElementById("modal-body").innerHTML = "";
}
function openLightbox(src, title) {
  openModal(title || "画面放大", `<img class="lightbox-img" src="${esc(src)}" />`);
}
function openTablePlayerModal(videoId, title, startSec, durationSec) {
  const vid = validVid(videoId);
  if (!vid) return;
  const st = Math.max(0, Math.floor(Number(startSec || 0)));
  const dur = Number(durationSec || 0);
  const ytLink = `https://www.youtube.com/watch?v=${encodeURIComponent(vid)}${st ? "&t=" + st + "s" : ""}`;
  const embed = `https://www.youtube-nocookie.com/embed/${encodeURIComponent(vid)}?autoplay=1&rel=0&start=${st}`;
  openModal(
    title || vid,
    `<div style="position:relative;width:100%;aspect-ratio:16/9;background:#020617;border-radius:8px;overflow:hidden">
      <iframe src="${esc(embed)}" style="width:100%;height:100%;border:0" allow="autoplay; encrypted-media; picture-in-picture; fullscreen" allowfullscreen></iframe>
    </div>
    <div style="margin-top:10px;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
      <div style="display:flex;gap:6px">
        <button class="mini-btn modal-seek-btn" data-start="0">0:00</button>
        <button class="mini-btn modal-seek-btn" data-start="${slotStartSec(dur, 0)}">25%</button>
        <button class="mini-btn modal-seek-btn" data-start="${slotStartSec(dur, 1)}">50%</button>
        <button class="mini-btn modal-seek-btn" data-start="${slotStartSec(dur, 2)}">75%</button>
      </div>
      <a class="mini-btn" href="${esc(ytLink)}" target="_blank" rel="noreferrer">在 YouTube 打开 ↗</a>
    </div>`
  );
  document.querySelectorAll("#modal-body .modal-seek-btn").forEach(btn => {
    btn.onclick = () => openTablePlayerModal(vid, title, Number(btn.dataset.start || 0), dur);
  });
}
function openHelpModal() {
  const rows = [
    ["A", "批准通过并下一条"],
    ["E", "批准 + 加入扩图种子"],
    ["R", "排除（人工排除）并下一条"],
    ["Q / W / D / F", "带原因快速排除（无人脸/单人/分屏动画/不相关）"],
    ["S", "跳过并下一条"],
    ["Z", "撤销上一次操作（支持连续撤销）"],
    ["J / ↓ / →", "切换到下一个频道"],
    ["K / ↑ / ←", "切换到上一个频道"],
    ["C", "切换内容类型（多人对话 ↔ 物体交互）"],
    ["Space / P", "页内播放 / 关闭当前样本 #1"],
    ["1 ~ 5", "页内直接播放样本视频 #1 ~ #5"],
    ["O", "新标签页打开当前频道 /videos"],
    ["V", "切换「逐条快筛」/「表格批量」"],
    ["/", "聚焦搜索框"],
    ["Esc", "关闭弹窗 / 退出输入框"],
  ];
  openModal(
    "键盘快捷键（逐条快筛模式）",
    `<div class="help-grid">${rows.map(([k, desc]) => `<div class="help-row"><span>${esc(desc)}</span><span class="kbd">${esc(k)}</span></div>`).join("")}</div>`
  );
}

function badgesHtml(ch) {
  const specCls = ch.spec_check_status === "pass" ? "b-pass" : (ch.spec_check_status === "fail" ? "b-fail" : "b-pending");
  const specTxt = ch.spec_check_status === "pass" ? `${ch.max_height_seen}p@${Math.round(ch.max_fps_seen || 0)}` : (ch.spec_check_status === "fail" ? "规格不达标" : "规格未探");
  const vis = ch.visual_status || "unknown";
  const visCls = vis === "pass" ? "b-pass" : (vis === "borderline" ? "b-warn" : (vis === "fail" ? "b-fail" : "b-pending"));
  const visLabel = { pass: "视觉通过", borderline: "视觉边缘", fail: "视觉未过", error: "视觉报错", unknown: "未视觉检" }[vis] || vis;
  const th = ch.thumb_screen_status || "unknown";
  const thCls = th === "pass" ? "b-pass" : (th === "borderline" ? "b-warn" : (th === "fail" ? "b-fail" : "b-pending"));
  const thLabel = { pass: "3帧通过", borderline: "3帧边缘", fail: "3帧未过", error: "3帧报错", unknown: "未3帧检" }[th] || th;
  const stCls = ch.state === "approved" ? "b-approved" : (ch.state === "synced" ? "b-synced" : (ch.state === "rejected" ? "b-rejected" : (ch.state === "skipped" ? "b-skipped" : "b-pending")));
  const extras = [];
  if (ch.mixed_zh_en) extras.push(`<span class="badge b-warn">中英混排</span>`);
  if (ch.language_guess && !["zh", "en"].includes(ch.language_guess)) extras.push(`<span class="badge b-violet">仅本库/CSV</span>`);
  if (ch.in_links_db) extras.push(`<span class="badge b-synced">links.db</span>`);
  return `
    <span class="badge ${stCls}">${esc(STATE_LABELS[ch.state] || ch.state)}</span>
    <span class="badge ${visCls}">${esc(visLabel)}</span>
    <span class="badge ${thCls}">${esc(thLabel)}</span>
    <span class="badge ${specCls}">${esc(specTxt)}</span>
    ${extras.join("")}
  `;
}

function renderCardView() {
  const container = document.getElementById("card-view");
  if (!state.items.length) {
    const undoBtn = state.undoStack.length
      ? `<div style="margin-top:14px"><button class="btn" id="empty-undo-btn">↩ 撤销上次操作 (Z)</button></div>`
      : "";
    container.innerHTML = `<div class="card empty">当前筛选下已全部处理完毕或没有匹配的候选频道。${undoBtn}</div>`;
    const ub = document.getElementById("empty-undo-btn");
    if (ub) ub.onclick = undoLast;
    return;
  }
  if (state.idx < 0) state.idx = 0;
  if (state.idx >= state.items.length) state.idx = state.items.length - 1;
  const ch = state.items[state.idx];
  const key = ch.canonical_key;
  const samples = orderedSampleVideos(ch);
  const shownSamples = state.expandedSamples ? samples.slice(0, 10) : samples.slice(0, 3);
  const pct = state.items.length ? Math.round(((state.idx + 1) / state.items.length) * 100) : 0;
  const lastUndo = state.undoStack.length ? state.undoStack[state.undoStack.length - 1] : null;

  // Diagnostic banner
  const notes = [];
  let noteCls = "";
  if (ch.visual_note) {
    notes.push(`视觉抽检：${ch.visual_note}`);
    noteCls = ch.visual_status === "pass" ? "ok" : (ch.visual_status === "borderline" ? "warn" : "bad");
  }
  if (ch.thumb_screen_note) {
    notes.push(`3帧预筛：${ch.thumb_screen_note}`);
    if (!noteCls) noteCls = ch.thumb_screen_status === "pass" ? "ok" : (ch.thumb_screen_status === "borderline" ? "warn" : "bad");
  }
  if (ch.reject_reason) {
    notes.push(`原因：${ch.reject_reason}`);
    noteCls = "bad";
  }

  // Visual-check verified frames
  const visThumbs = Array.isArray(ch.visual_thumbs) ? ch.visual_thumbs : [];
  const visWindows = Array.isArray(ch.visual_windows) ? ch.visual_windows : [];
  let visBlock = "";
  if (visThumbs.length) {
    const tiles = visThumbs.slice(0, 6).map((rel, i) => {
      const win = visWindows[i] || {};
      const vid = validVid(win.video_id) || ((rel.match(/_([A-Za-z0-9_-]{11})\.jpg$/) || [])[1] || "");
      const off = Math.floor(Number(win.offset_sec || 0));
      const cleanTxt = win.clean_sec ? `达标 ${Math.round(win.clean_sec)}s · ${win.cuts || 0}切` : `窗口 #${i + 1}`;
      return `<div class="vis-tile" data-vid="${esc(vid)}" data-start="${off}" data-title="视觉抽检帧 #${i + 1} (${fmtDur(off)})">
        <img src="/thumbs/${esc(rel)}" loading="eager" />
        <div class="vis-cap"><span>${fmtDur(off)}</span><span>${esc(cleanTxt)}</span></div>
      </div>`;
    }).join("");
    visBlock = `<div class="section-hdr"><span>🔬 视觉抽检实采帧（点击从该片段播放）</span><span>${visThumbs.length} 张</span></div><div class="vis-strip">${tiles}</div>`;
  }

  // Sample video 3-frame strips
  const sampleHtml = shownSamples.length ? shownSamples.map((sv, sIdx) => {
    const isPlaying = state.player && state.player.videoId === sv.video_id;
    const faceArr = Array.isArray(sv.faces) ? sv.faces : null;
    const faceBadge = faceArr ? `<span class="badge b-violet">YuNet人脸: ${faceArr.join("/")}</span>` : "";
    const frames = ["hq1", "hq2", "hq3"].map((slot, fIdx) => {
      const start = slotStartSec(sv.duration_sec, fIdx);
      const fc = faceArr && fIdx < faceArr.length ? faceArr[fIdx] : null;
      const fcHtml = fc !== null ? `<span class="frame-face ${fc === 0 ? "f0" : (fc === 1 ? "f1" : "f2")}">${fc}人</span>` : "";
      const imgSrc = ytThumbUrl(sv.video_id, slot);
      return `<div class="frame-box" data-vid="${esc(sv.video_id)}" data-start="${start}" data-dur="${sv.duration_sec}" data-title="${esc(sv.title)}">
        <img src="${esc(imgSrc)}" loading="eager" onerror="this.style.display='none';this.parentElement.querySelector('.frame-err').style.display='flex';" />
        <div class="frame-err" style="display:none">截帧未加载<br/>点击直接播放</div>
        <button class="frame-zoom" data-zoom="${esc(imgSrc)}" data-ztitle="${esc(sv.title)} (${[25,50,75][fIdx]}%)" title="放大查看">🔍</button>
        ${fcHtml}
        <span class="frame-tag">${[25, 50, 75][fIdx]}% · ${fmtDur(start)}</span>
      </div>`;
    }).join("");
    return `<div class="sample-row ${isPlaying ? "playing" : ""}">
      <div class="sample-hdr">
        <div class="sample-title" title="${esc(sv.title)}"><span class="kbd" style="margin-right:6px">${sIdx + 1}</span>${esc(sv.title)}</div>
        <div class="sample-actions">
          ${faceBadge}
          <span style="font-size:11px;color:var(--dim)">${fmtDur(sv.duration_sec)}</span>
          <button class="mini-btn play-sample-btn" data-vid="${esc(sv.video_id)}" data-start="${slotStartSec(sv.duration_sec, 0)}" data-dur="${sv.duration_sec}" data-title="${esc(sv.title)}">▶ 播放</button>
          <a class="mini-btn" href="https://www.youtube.com/watch?v=${encodeURIComponent(sv.video_id)}" target="_blank" rel="noreferrer">↗ YT</a>
        </div>
      </div>
      <div class="frames-3">${frames}</div>
    </div>`;
  }).join("") : '<div class="empty" style="padding:20px">该频道暂无样本视频记录。</div>';

  const moreBtn = samples.length > 3
    ? `<button class="mini-btn" id="toggle-more-samples">${state.expandedSamples ? "收起样本" : `展开更多样本 (共 ${samples.length} 条)`}</button>`
    : "";

  // Right-side Inline Player
  let playerStageHtml = "";
  let playerControlsHtml = "";
  const firstSample = samples[0] || null;
  if (state.player && validVid(state.player.videoId)) {
    const p = state.player;
    const embed = `https://www.youtube-nocookie.com/embed/${encodeURIComponent(p.videoId)}?autoplay=1&rel=0&start=${p.startSec}`;
    const ytHref = `https://www.youtube.com/watch?v=${encodeURIComponent(p.videoId)}${p.startSec ? "&t=" + p.startSec + "s" : ""}`;
    playerStageHtml = `<iframe src="${esc(embed)}" allow="autoplay; encrypted-media; picture-in-picture; fullscreen" allowfullscreen></iframe>`;
    playerControlsHtml = `
      <div class="player-now" title="${esc(p.title)}">正在播放：${esc(p.title)}</div>
      <div class="pill-row">
        <button class="mini-btn seek-btn" data-start="0">0:00</button>
        <button class="mini-btn seek-btn" data-start="${slotStartSec(p.durationSec, 0)}">25%</button>
        <button class="mini-btn seek-btn" data-start="${slotStartSec(p.durationSec, 1)}">50%</button>
        <button class="mini-btn seek-btn" data-start="${slotStartSec(p.durationSec, 2)}">75%</button>
        <a class="mini-btn" href="${esc(ytHref)}" target="_blank" rel="noreferrer">↗ YouTube</a>
        <button class="mini-btn" id="close-player-btn">✕ 停止</button>
      </div>`;
  } else if (firstSample) {
    playerStageHtml = `<div class="player-poster" id="poster-play">
      <img src="${esc(ytThumbUrl(firstSample.video_id, "hqdefault"))}" onerror="this.style.display='none'" />
      <div class="play-cta">▶ 按空格 / 点击页内播放样本 #1</div>
    </div>`;
    playerControlsHtml = `<div class="player-now" style="color:var(--muted)">点击左侧任意截帧，或按数字键 1–5 直接页内播放</div>`;
  } else {
    playerStageHtml = `<div class="frame-err">暂无可播放样本视频</div>`;
    playerControlsHtml = "";
  }

  const videoPills = samples.slice(0, 5).map((sv, i) => {
    const active = state.player && state.player.videoId === sv.video_id ? "active" : "";
    return `<button class="mini-btn ${active} play-sample-btn" data-vid="${esc(sv.video_id)}" data-start="${slotStartSec(sv.duration_sec, 0)}" data-dur="${sv.duration_sec}" data-title="${esc(sv.title)}">#${i + 1} (${fmtDur(sv.duration_sec)})</button>`;
  }).join("");

  // Upcoming queue
  const qStart = Math.max(0, state.idx - 1);
  const qSlice = state.items.slice(qStart, qStart + 10);
  const queueHtml = qSlice.map((item, relIdx) => {
    const absIdx = qStart + relIdx;
    const sv0 = orderedSampleVideos(item)[0];
    const thumb = sv0 ? ytThumbUrl(sv0.video_id, "hq2") : "";
    return `<div class="q-item ${absIdx === state.idx ? "active" : ""}" data-qidx="${absIdx}">
      ${thumb ? `<img class="q-thumb" src="${esc(thumb)}" loading="lazy" onerror="this.style.visibility='hidden'" />` : `<div class="q-thumb"></div>`}
      <div class="q-info">
        <div class="q-name">${absIdx + 1}. ${esc(item.title || item.canonical_key)}</div>
        <div class="q-sub">${esc(KIND_LABELS[item.content_kind_guess] || "-")} · ${esc(LANG_LABELS[item.language_guess] || "-")} · ${Number(item.relevance_score || 0).toFixed(0)}分</div>
      </div>
    </div>`;
  }).join("");

  const quickReasonBtns = QUICK_REASONS.map(r =>
    `<button class="reason-btn" data-reason="${esc(r.reason)}"><span class="kbd">${r.key.toUpperCase()}</span>${esc(r.label)}</button>`
  ).join("");

  const chUrl = channelVideosUrl(ch);
  container.innerHTML = `
  <div class="triage-grid">
    <div class="triage-card">
      <div class="triage-top">
        <div class="progress-wrap">
          <b style="font-variant-numeric:tabular-nums">第 ${state.idx + 1} / ${state.items.length}</b>
          <div class="progress-bar"><div class="progress-fill" style="width:${pct}%"></div></div>
          <span class="session-tally">本轮: ✓${state.sessionTally.approve} · ✕${state.sessionTally.reject} · ↷${state.sessionTally.skip}</span>
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap">
          <button class="mini-btn" id="nav-prev" ${state.idx <= 0 ? "disabled" : ""}>← 上一个 <span class="kbd">K</span></button>
          <button class="mini-btn" id="nav-next" ${state.idx >= state.items.length - 1 ? "disabled" : ""}>下一个 <span class="kbd">J</span> →</button>
          <button class="mini-btn" id="undo-btn" ${lastUndo ? "" : "disabled"} title="${lastUndo ? esc("撤销: " + (lastUndo.itemSnapshot.title || lastUndo.key)) : "暂无可撤销操作"}">↩ 撤销 <span class="kbd">Z</span></button>
        </div>
      </div>

      <div class="triage-body">
        <div class="ch-header">
          <div style="min-width:0;flex:1">
            <div class="ch-title-row">
              <a class="ch-title" href="${esc(chUrl)}" target="_blank" rel="noreferrer">${esc(ch.title || key)}</a>
              <a class="mini-btn" href="${esc(chUrl)}" target="_blank" rel="noreferrer" title="快捷键 O">频道视频页 ↗</a>
            </div>
            <div class="ch-meta">
              <span>${esc(ch.handle ? "@" + ch.handle + " · " : "")}${esc(ch.channel_id || key)}</span>
              <span>相关分 <b>${Number(ch.relevance_score || 0).toFixed(1)}</b>${ch.visual_score > 0 ? ` · 视觉分 <b>${Number(ch.visual_score).toFixed(0)}</b>` : ""}</span>
              <span>视频数 ${ch.video_count_est || 0} · 中位时长 ${fmtDur(ch.recent_median_dur_sec)}</span>
              <span>订阅 ${fmtNum(ch.subscriber_count)} · 共现 ${ch.discovered_from_count || 0}</span>
            </div>
            <div class="ch-badges">${badgesHtml(ch)}</div>
          </div>

          <div class="classify-box">
            <div class="seg-group" title="按 C 快速切换类型">
              <button class="seg-btn ${ch.content_kind_guess === "conversation" ? "active-conv" : ""}" id="kind-conv">多人对话</button>
              <button class="seg-btn ${ch.content_kind_guess === "object_interaction" ? "active-obj" : ""}" id="kind-obj">物体交互</button>
            </div>
            <select id="card-lang-sel" style="font-size:12px;padding:4px 7px">
              <option value="zh" ${ch.language_guess==="zh"?"selected":""}>中文 (zh)</option>
              <option value="en" ${ch.language_guess==="en"?"selected":""}>英文 (en)</option>
              <option value="ja" ${ch.language_guess==="ja"?"selected":""}>日语 (ja)</option>
              <option value="fr" ${ch.language_guess==="fr"?"selected":""}>法语 (fr)</option>
              <option value="de" ${ch.language_guess==="de"?"selected":""}>德语 (de)</option>
              <option value="other" ${ch.language_guess==="other"?"selected":""}>其他 (other)</option>
            </select>
          </div>
        </div>

        ${notes.length ? `<div class="diag-note ${noteCls}">${esc(notes.join(" ｜ "))}</div>` : ""}

        ${visBlock}

        <div class="section-hdr">
          <span>🎞 样本视频 3 帧真实画面（点击任意帧即从该进度页内播放）</span>
          ${moreBtn}
        </div>
        <div class="sample-rows">${sampleHtml}</div>
      </div>

      <div class="decision-bar">
        <div class="decision-primary">
          <button class="btn btn-primary" id="act-approve"><span class="kbd">A</span> ✓ 批准通过</button>
          <button class="btn btn-emerald" id="act-approve-seed"><span class="kbd">E</span> ★ 批准 + 种子</button>
          <button class="btn btn-danger" id="act-reject"><span class="kbd">R</span> ✕ 排除</button>
          <button class="btn" id="act-skip"><span class="kbd">S</span> ↷ 跳过</button>
          <span style="font-size:11px;color:var(--dim);margin-left:auto">按 <span class="kbd">C</span> 切分类 · <span class="kbd">Space</span> 播放 · <span class="kbd">?</span> 全部快捷键</span>
        </div>
        <div class="decision-reasons">
          <span>带原因秒删：</span>
          ${quickReasonBtns}
        </div>
      </div>
    </div>

    <aside class="side-col">
      <div class="player-card">
        <div class="player-hdr">
          <span>▶ 页内视频预览</span>
          <label style="font-size:11px;color:var(--muted);font-weight:500;cursor:pointer;display:inline-flex;align-items:center;gap:4px">
            <input type="checkbox" id="autoplay-chk" ${state.autoplay ? "checked" : ""} /> 切频道自动播放
          </label>
        </div>
        <div class="player-stage">${playerStageHtml}</div>
        <div class="player-controls">
          ${playerControlsHtml}
          ${videoPills ? `<div class="pill-row"><span style="font-size:11px;color:var(--dim)">切样本：</span>${videoPills}</div>` : ""}
          <div style="font-size:11px;color:var(--dim)">若原视频禁播嵌入，点「↗ YouTube」即可直开</div>
        </div>
      </div>

      <div class="queue-card">
        <div style="display:flex;justify-content:space-between;align-items:center;font-size:12px;font-weight:600;color:var(--muted)">
          <span>待筛队列预览</span>
          <span>共 ${state.items.length} / ${state.total}</span>
        </div>
        <div class="queue-list">${queueHtml}</div>
      </div>
    </aside>
  </div>`;

  // Bind card controls
  document.getElementById("nav-prev").onclick = () => moveIdx(-1);
  document.getElementById("nav-next").onclick = () => moveIdx(1);
  document.getElementById("undo-btn").onclick = undoLast;
  document.getElementById("act-approve").onclick = () => decideCurrent("approve");
  document.getElementById("act-approve-seed").onclick = () => decideCurrent("approve_seed");
  document.getElementById("act-reject").onclick = () => decideCurrent("reject", "人工排除");
  document.getElementById("act-skip").onclick = () => decideCurrent("skip");
  document.getElementById("kind-conv").onclick = () => updateCurrentMeta("conversation", ch.language_guess);
  document.getElementById("kind-obj").onclick = () => updateCurrentMeta("object_interaction", ch.language_guess);
  document.getElementById("card-lang-sel").onchange = (e) => updateCurrentMeta(ch.content_kind_guess, e.target.value);
  document.getElementById("autoplay-chk").onchange = (e) => {
    state.autoplay = e.target.checked;
    if (state.autoplay && firstSample && !state.player) {
      openVideoInCardPlayer(firstSample.video_id, firstSample.title, slotStartSec(firstSample.duration_sec, 0), firstSample.duration_sec);
    }
  };
  const tm = document.getElementById("toggle-more-samples");
  if (tm) tm.onclick = () => { state.expandedSamples = !state.expandedSamples; renderCardView(); };
  const pp = document.getElementById("poster-play");
  if (pp && firstSample) pp.onclick = () => openVideoInCardPlayer(firstSample.video_id, firstSample.title, slotStartSec(firstSample.duration_sec, 0), firstSample.duration_sec);
  const cp = document.getElementById("close-player-btn");
  if (cp) cp.onclick = () => { state.player = null; renderCardView(); };

  container.querySelectorAll(".seek-btn").forEach(b => {
    b.onclick = () => {
      if (!state.player) return;
      openVideoInCardPlayer(state.player.videoId, state.player.title, Number(b.dataset.start || 0), state.player.durationSec);
    };
  });
  container.querySelectorAll(".play-sample-btn").forEach(b => {
    b.onclick = () => openVideoInCardPlayer(b.dataset.vid, b.dataset.title, Number(b.dataset.start || 0), Number(b.dataset.dur || 0));
  });
  container.querySelectorAll(".vis-tile").forEach(tile => {
    tile.onclick = () => {
      if (tile.dataset.vid) openVideoInCardPlayer(tile.dataset.vid, tile.dataset.title, Number(tile.dataset.start || 0), 0);
    };
  });
  container.querySelectorAll(".frame-box").forEach(box => {
    box.onclick = (e) => {
      if (e.target.closest(".frame-zoom")) return;
      openVideoInCardPlayer(box.dataset.vid, box.dataset.title, Number(box.dataset.start || 0), Number(box.dataset.dur || 0));
    };
  });
  container.querySelectorAll(".frame-zoom").forEach(btn => {
    btn.onclick = (e) => {
      e.stopPropagation();
      openLightbox(btn.dataset.zoom, btn.dataset.ztitle);
    };
  });
  container.querySelectorAll(".reason-btn").forEach(btn => {
    btn.onclick = () => decideCurrent("reject", btn.dataset.reason);
  });
  container.querySelectorAll(".q-item").forEach(item => {
    item.onclick = () => jumpToIdx(Number(item.dataset.qidx || 0));
  });

  preloadUpcoming();
}

function jumpToIdx(newIdx) {
  if (!state.items.length) return;
  state.idx = Math.max(0, Math.min(state.items.length - 1, newIdx));
  state.expandedSamples = false;
  state.player = null;
  if (state.autoplay) {
    const sv0 = orderedSampleVideos(state.items[state.idx])[0];
    if (sv0) state.player = { videoId: sv0.video_id, title: sv0.title, startSec: slotStartSec(sv0.duration_sec, 0), durationSec: sv0.duration_sec };
  }
  renderCardView();
}
function moveIdx(delta) {
  jumpToIdx(state.idx + delta);
}

async function updateCurrentMeta(kind, lang) {
  const ch = state.items[state.idx];
  if (!ch) return;
  ch.content_kind_guess = kind || ch.content_kind_guess;
  ch.language_guess = lang || ch.language_guess;
  renderCardView();
  try {
    await fetch("/api/review", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        keys: [ch.canonical_key],
        action: "update_meta",
        overrides: { [ch.canonical_key]: { content_kind: ch.content_kind_guess, language: ch.language_guess } },
      }),
    });
    toast(`已更新分类：${KIND_LABELS[ch.content_kind_guess] || ch.content_kind_guess} · ${LANG_LABELS[ch.language_guess] || ch.language_guess}`, 1400);
  } catch (err) {
    toast("保存分类失败");
  }
}

async function decideCurrent(action, rejectReason = "") {
  if (state.busy || !state.items.length) return;
  const ch = state.items[state.idx];
  if (!ch) return;
  const key = ch.canonical_key;
  state.busy = true;
  try {
    const res = await fetch("/api/review", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        keys: [key],
        action,
        reject_reason: rejectReason,
        overrides: { [key]: { content_kind: ch.content_kind_guess, language: ch.language_guess } },
      }),
    });
    const data = await res.json();
    if (!res.ok) { toast("操作失败: " + (data.error || res.status)); return; }

    const prev = (data.previous && data.previous[key]) || {
      state: ch.state,
      content_kind: ch.content_kind_guess,
      language: ch.language_guess,
      reject_reason: ch.reject_reason || "",
      is_seed: !!ch.is_seed,
    };
    state.undoStack.push({ key, prev, itemSnapshot: Object.assign({}, ch), prevIdx: state.idx });
    if (state.undoStack.length > 50) state.undoStack.shift();

    const newState = (action === "approve" || action === "approve_seed") ? "approved" : (action === "reject" ? "rejected" : "skipped");
    if (action === "approve" || action === "approve_seed") state.sessionTally.approve += 1;
    else if (action === "reject") state.sessionTally.reject += 1;
    else state.sessionTally.skip += 1;

    const filterState = document.getElementById("f-state").value;
    const labelMap = { approve: "✓ 已批准", approve_seed: "★ 已批准+种子", reject: `✕ 已排除${rejectReason && rejectReason !== "人工排除" ? " (" + rejectReason.replace(/^人工排除:\s*/, "") + ")" : ""}`, skip: "↷ 已跳过" };
    toast(`${labelMap[action] || action}：${ch.title || key}`, 1600);

    if (filterState && filterState !== newState) {
      state.items.splice(state.idx, 1);
      state.total = Math.max(0, state.total - 1);
      if (state.idx >= state.items.length) state.idx = Math.max(0, state.items.length - 1);
    } else {
      ch.state = newState;
      ch.reject_reason = action === "reject" ? (rejectReason || "人工排除") : (action === "skip" ? "人工跳过" : "");
      if (state.idx < state.items.length - 1) state.idx += 1;
    }

    state.expandedSamples = false;
    state.player = null;
    if (state.autoplay && state.items[state.idx]) {
      const sv0 = orderedSampleVideos(state.items[state.idx])[0];
      if (sv0) state.player = { videoId: sv0.video_id, title: sv0.title, startSec: slotStartSec(sv0.duration_sec, 0), durationSec: sv0.duration_sec };
    }
    renderCardView();
    refreshStatsQuietly();
  } finally {
    state.busy = false;
  }
}

async function undoLast() {
  if (state.busy || !state.undoStack.length) {
    toast("没有可撤销的操作");
    return;
  }
  const entry = state.undoStack.pop();
  state.busy = true;
  try {
    const res = await fetch("/api/review", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        keys: [entry.key],
        action: "restore",
        overrides: { [entry.key]: entry.prev },
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      state.undoStack.push(entry);
      toast("撤销失败: " + (data.error || res.status));
      return;
    }
    const existingIdx = state.items.findIndex(x => x.canonical_key === entry.key);
    const restored = Object.assign({}, entry.itemSnapshot, {
      state: entry.prev.state,
      content_kind_guess: entry.prev.content_kind || entry.itemSnapshot.content_kind_guess,
      language_guess: entry.prev.language || entry.itemSnapshot.language_guess,
      reject_reason: entry.prev.reject_reason || "",
      is_seed: entry.prev.is_seed ? 1 : 0,
    });
    const filterState = document.getElementById("f-state").value;
    if (existingIdx >= 0) {
      state.items[existingIdx] = restored;
      state.idx = existingIdx;
    } else if (!filterState || filterState === restored.state) {
      const insertAt = Math.max(0, Math.min(state.items.length, entry.prevIdx));
      state.items.splice(insertAt, 0, restored);
      state.total += 1;
      state.idx = insertAt;
    }
    state.player = null;
    toast(`↩ 已撤销：${restored.title || entry.key} 恢复为 ${STATE_LABELS[restored.state] || restored.state}`);
    renderCurrentView();
    refreshStatsQuietly();
  } finally {
    state.busy = false;
  }
}

async function refreshStatsQuietly() {
  try {
    const res = await fetch("/api/stats");
    if (res.ok) {
      const s = await res.json();
      renderStats(s, state.linkSaver);
    }
  } catch (_) {}
}

function updateSelCount() {
  document.getElementById("sel-count").textContent = `已选 ${state.selected.size}`;
}

function renderTableView() {
  const el = document.getElementById("list");
  const totalPages = Math.max(1, Math.ceil(state.items.length / PAGE_SIZE));
  if (state.tablePage > totalPages) state.tablePage = totalPages;
  if (state.tablePage < 1) state.tablePage = 1;
  document.getElementById("tbl-summary").textContent = state.items.length < state.total ? `已载入 ${state.items.length} / ${state.total} 条` : `共 ${state.total} 条`;
  document.getElementById("tbl-page-info").textContent = `${state.tablePage} / ${totalPages}`;
  document.getElementById("tbl-prev").disabled = state.tablePage <= 1;
  document.getElementById("tbl-next").disabled = state.tablePage >= totalPages;

  if (!state.items.length) {
    el.innerHTML = '<div class="empty">当前筛选下没有候选频道。</div>';
    return;
  }
  const start = (state.tablePage - 1) * PAGE_SIZE;
  const rows = state.items.slice(start, start + PAGE_SIZE);
  const body = rows.map((ch, relIdx) => {
    const absIdx = start + relIdx;
    const key = ch.canonical_key;
    const checked = state.selected.has(key) ? "checked" : "";
    const samples = orderedSampleVideos(ch);
    const visThumbs = Array.isArray(ch.visual_thumbs) ? ch.visual_thumbs : [];
    let thumbStrip = "";
    if (visThumbs.length) {
      thumbStrip = visThumbs.slice(0, 3).map(t => `<img class="tbl-thumb tbl-zoom" src="/thumbs/${esc(t)}" data-src="/thumbs/${esc(t)}" data-title="${esc(ch.title || key)}" loading="lazy" />`).join("");
    } else if (samples.length) {
      const sv0 = samples[0];
      thumbStrip = ["hq1", "hq2", "hq3"].map((slot, fi) =>
        `<img class="tbl-thumb tbl-play" src="${esc(ytThumbUrl(sv0.video_id, slot))}" data-vid="${esc(sv0.video_id)}" data-title="${esc(sv0.title)}" data-start="${slotStartSec(sv0.duration_sec, fi)}" data-dur="${sv0.duration_sec}" loading="lazy" onerror="this.style.display='none'" />`
      ).join("");
    }
    const sampleLis = samples.slice(0, 3).map(sv =>
      `<li><button class="mini-btn tbl-play" style="padding:1px 5px;margin-right:4px" data-vid="${esc(sv.video_id)}" data-title="${esc(sv.title)}" data-start="${slotStartSec(sv.duration_sec, 0)}" data-dur="${sv.duration_sec}">▶</button><a href="https://www.youtube.com/watch?v=${encodeURIComponent(sv.video_id)}" target="_blank" rel="noreferrer">${esc(sv.title)}</a> <span style="color:var(--dim)">(${fmtDur(sv.duration_sec)})</span></li>`
    ).join("");
    const chUrl = channelVideosUrl(ch);
    return `<tr data-key="${esc(key)}">
      <td><input type="checkbox" class="row-chk" data-key="${esc(key)}" ${checked} /></td>
      <td>
        <a href="${esc(chUrl)}" target="_blank" rel="noreferrer" style="font-weight:600;color:#e2e8f0">${esc(ch.title || key)}</a>
        <div class="subline">${esc(ch.handle ? "@" + ch.handle + " · " : "")}${esc(ch.channel_id || key)}</div>
        <div style="margin-top:4px;display:flex;gap:4px;flex-wrap:wrap">${badgesHtml(ch)}</div>
        ${ch.visual_note ? `<div class="subline" style="color:var(--muted)">${esc(ch.visual_note)}</div>` : ""}
        ${!ch.visual_note && ch.thumb_screen_note ? `<div class="subline" style="color:var(--muted)">3帧: ${esc(ch.thumb_screen_note)}</div>` : ""}
        ${ch.reject_reason ? `<div class="subline" style="color:var(--rose)">${esc(ch.reject_reason)}</div>` : ""}
      </td>
      <td>
        <select class="kind-sel" data-key="${esc(key)}" style="margin-bottom:5px;width:102px">
          <option value="conversation" ${ch.content_kind_guess==="conversation"?"selected":""}>多人对话</option>
          <option value="object_interaction" ${ch.content_kind_guess==="object_interaction"?"selected":""}>物体交互</option>
        </select><br/>
        <select class="lang-sel" data-key="${esc(key)}" style="width:102px">
          <option value="zh" ${ch.language_guess==="zh"?"selected":""}>中文 (zh)</option>
          <option value="en" ${ch.language_guess==="en"?"selected":""}>英文 (en)</option>
          <option value="ja" ${ch.language_guess==="ja"?"selected":""}>日语 (ja)</option>
          <option value="fr" ${ch.language_guess==="fr"?"selected":""}>法语 (fr)</option>
          <option value="de" ${ch.language_guess==="de"?"selected":""}>德语 (de)</option>
          <option value="other" ${ch.language_guess==="other"?"selected":""}>其他 (other)</option>
        </select>
      </td>
      <td style="white-space:nowrap">
        <b>${Number(ch.relevance_score || 0).toFixed(1)}</b> 分${ch.visual_score > 0 ? ` / 视 <b>${Number(ch.visual_score).toFixed(0)}</b>` : ""}
        <div class="subline">共现: ${ch.discovered_from_count || 0} · 订阅: ${fmtNum(ch.subscriber_count)}</div>
        <div class="subline">视频: ${ch.video_count_est || 0} · 中位: ${fmtDur(ch.recent_median_dur_sec)}</div>
      </td>
      <td>
        ${thumbStrip ? `<div class="tbl-thumbs">${thumbStrip}</div>` : ""}
        ${sampleLis ? `<ul class="samples">${sampleLis}</ul>` : '<span style="color:var(--dim)">无样本</span>'}
      </td>
      <td>
        <div class="row-actions">
          <div class="row-actions-inline">
            <button class="mini-btn ok act-btn" data-act="approve" data-key="${esc(key)}">批准</button>
            <button class="mini-btn ok act-btn" data-act="approve_seed" data-key="${esc(key)}">+种子</button>
          </div>
          <div class="row-actions-inline">
            <button class="mini-btn no act-btn" data-act="reject" data-key="${esc(key)}">排除</button>
            <button class="mini-btn act-btn" data-act="skip" data-key="${esc(key)}">跳过</button>
          </div>
          <button class="mini-btn focus-card-btn" data-absidx="${absIdx}">⚡ 进快筛</button>
        </div>
      </td>
    </tr>`;
  }).join("");
  el.innerHTML = `<table><thead><tr><th></th><th>频道 / 状态</th><th>分类修正</th><th>评分 / 指标</th><th>真实截帧 & 样本视频（点 ▶ 页内播）</th><th>操作</th></tr></thead><tbody>${body}</tbody></table>`;

  el.querySelectorAll(".row-chk").forEach(chk => {
    chk.onchange = () => {
      if (chk.checked) state.selected.add(chk.dataset.key); else state.selected.delete(chk.dataset.key);
      updateSelCount();
    };
  });
  el.querySelectorAll(".tbl-play").forEach(btn => {
    btn.onclick = () => openTablePlayerModal(btn.dataset.vid, btn.dataset.title, Number(btn.dataset.start || 0), Number(btn.dataset.dur || 0));
  });
  el.querySelectorAll(".tbl-zoom").forEach(img => {
    img.onclick = () => openLightbox(img.dataset.src, img.dataset.title);
  });
  el.querySelectorAll(".focus-card-btn").forEach(btn => {
    btn.onclick = () => {
      state.idx = Number(btn.dataset.absidx || 0);
      setMode("card");
    };
  });
  el.querySelectorAll(".act-btn").forEach(btn => {
    btn.onclick = () => {
      const k = btn.dataset.key;
      const tr = btn.closest("tr");
      const kind = tr.querySelector(".kind-sel").value;
      const lang = tr.querySelector(".lang-sel").value;
      batchReviewAction([k], btn.dataset.act, { [k]: { content_kind: kind, language: lang } });
    };
  });
}

async function batchReviewAction(keys, action, overrides) {
  const res = await fetch("/api/review", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ keys, action, overrides: overrides || {} }),
  });
  const data = await res.json();
  if (!res.ok) { toast("操作失败: " + (data.error || res.status)); return; }
  keys.forEach(k => state.selected.delete(k));
  updateSelCount();
  toast(`已处理 ${data.updated || 0} 条（${action}）`);
  load();
}

function renderCurrentView() {
  if (state.mode === "card") renderCardView();
  else renderTableView();
}

async function load() {
  const exportQs = filterQs(false);
  document.getElementById("export-btn").href = "/api/export.csv" + (exportQs ? "?" + exportQs : "");
  const res = await fetch("/api/candidates?" + filterQs(true));
  const data = await res.json();
  renderStats(data.stats, data.link_saver);
  state.items = data.items || [];
  state.total = data.total || 0;
  state.idx = 0;
  state.tablePage = 1;
  state.expandedSamples = false;
  state.player = null;
  state.selected.clear();
  updateSelCount();
  if (state.autoplay && state.mode === "card" && state.items.length) {
    const sv0 = orderedSampleVideos(state.items[0])[0];
    if (sv0) state.player = { videoId: sv0.video_id, title: sv0.title, startSec: slotStartSec(sv0.duration_sec, 0), durationSec: sv0.duration_sec };
  }
  renderCurrentView();
}

// Wire top-level controls
document.getElementById("tab-card").onclick = () => setMode("card");
document.getElementById("tab-table").onclick = () => setMode("table");
document.getElementById("help-btn").onclick = openHelpModal;
document.getElementById("modal-close").onclick = closeModal;
document.getElementById("modal").onclick = (e) => { if (e.target.id === "modal") closeModal(); };
document.querySelectorAll(".preset-btn").forEach(btn => {
  btn.onclick = () => applyPreset(btn.dataset.preset, true);
});
["f-state", "f-tier", "f-kind", "f-lang", "f-thumb", "f-visual", "f-spec", "f-source", "f-min-score"].forEach(id => {
  document.getElementById(id).addEventListener("change", () => { clearPresetHighlight(); load(); });
});
document.getElementById("refresh-btn").onclick = load;
let st = 0;
document.getElementById("search").addEventListener("input", () => { clearTimeout(st); st = setTimeout(load, 200); });

document.getElementById("sel-all").onclick = () => {
  document.querySelectorAll(".row-chk").forEach(c => { c.checked = true; state.selected.add(c.dataset.key); });
  updateSelCount();
};
document.getElementById("sel-none").onclick = () => {
  document.querySelectorAll(".row-chk").forEach(c => { c.checked = false; });
  state.selected.clear();
  updateSelCount();
};
document.getElementById("batch-approve").onclick = () => {
  if (!state.selected.size) return toast("请先勾选频道");
  batchReviewAction(Array.from(state.selected), "approve");
};
document.getElementById("batch-reject").onclick = () => {
  if (!state.selected.size) return toast("请先勾选频道");
  batchReviewAction(Array.from(state.selected), "reject");
};
document.getElementById("batch-skip").onclick = () => {
  if (!state.selected.size) return toast("请先勾选频道");
  batchReviewAction(Array.from(state.selected), "skip");
};
document.getElementById("tbl-prev").onclick = () => { state.tablePage -= 1; renderTableView(); };
document.getElementById("tbl-next").onclick = () => { state.tablePage += 1; renderTableView(); };
document.getElementById("sync-btn").onclick = async () => {
  const res = await fetch("/api/sync", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
  const data = await res.json();
  if (!res.ok) { toast("同步失败: " + (data.error || res.status), 4000); return; }
  toast(`已同步保存 ${data.saved_synced} · 排除 ${data.excluded_synced} · 留在本库(非中英) ${data.skipped_unsupported_lang}`, 4500);
  load();
};

// Keyboard shortcuts
document.addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const tag = (e.target && e.target.tagName || "").toLowerCase();
  const inField = tag === "input" || tag === "textarea" || tag === "select";
  if (e.key === "Escape") {
    if (document.getElementById("modal").classList.contains("open")) { closeModal(); return; }
    if (inField) { e.target.blur(); return; }
    if (state.player) { state.player = null; renderCardView(); return; }
    return;
  }
  if (inField) return;
  if (document.getElementById("modal").classList.contains("open")) return;

  const k = e.key.toLowerCase();
  if (k === "/") { e.preventDefault(); document.getElementById("search").focus(); return; }
  if (k === "?" || (e.shiftKey && k === "/")) { e.preventDefault(); openHelpModal(); return; }
  if (k === "v") { e.preventDefault(); setMode(state.mode === "card" ? "table" : "card"); return; }
  if (state.mode !== "card") return;

  if (k === "z") { e.preventDefault(); undoLast(); return; }
  if (!state.items.length) return;
  const ch = state.items[state.idx];

  if (k === "a") { e.preventDefault(); decideCurrent("approve"); }
  else if (k === "e") { e.preventDefault(); decideCurrent("approve_seed"); }
  else if (k === "r") { e.preventDefault(); decideCurrent("reject", "人工排除"); }
  else if (k === "s") { e.preventDefault(); decideCurrent("skip"); }
  else if (k === "q" || k === "w" || k === "d" || k === "f") {
    e.preventDefault();
    const found = QUICK_REASONS.find(x => x.key === k);
    if (found) decideCurrent("reject", found.reason);
  }
  else if (k === "j" || e.key === "ArrowDown" || e.key === "ArrowRight") { e.preventDefault(); moveIdx(1); }
  else if (k === "k" || e.key === "ArrowUp" || e.key === "ArrowLeft") { e.preventDefault(); moveIdx(-1); }
  else if (k === "c") {
    e.preventDefault();
    const nextKind = ch.content_kind_guess === "conversation" ? "object_interaction" : "conversation";
    updateCurrentMeta(nextKind, ch.language_guess);
  }
  else if (k === "o") { e.preventDefault(); window.open(channelVideosUrl(ch), "_blank", "noopener,noreferrer"); }
  else if (k === "p" || e.code === "Space") {
    e.preventDefault();
    if (state.player) {
      state.player = null;
      renderCardView();
    } else {
      const sv0 = orderedSampleVideos(ch)[0];
      if (sv0) openVideoInCardPlayer(sv0.video_id, sv0.title, slotStartSec(sv0.duration_sec, 0), sv0.duration_sec);
    }
  }
  else if (k >= "1" && k <= "5") {
    e.preventDefault();
    const sv = orderedSampleVideos(ch)[Number(k) - 1];
    if (sv) openVideoInCardPlayer(sv.video_id, sv.title, slotStartSec(sv.duration_sec, 0), sv.duration_sec);
  }
});

applyPreset("priority", true);
</script>
</body>
</html>
"""


class ReviewHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class _YouTubeThumbProxy:
    """Thread-safe anonymous i.ytimg.com thumbnail fetcher with local disk cache."""

    def __init__(
        self,
        cache_dir: Path,
        *,
        proxy: str = DEFAULT_PROXY,
        user_agent: str = DEFAULT_USER_AGENT,
        fetcher: Optional[Callable[[str, str], Optional[bytes]]] = None,
    ) -> None:
        self.cache_dir = cache_dir.resolve()
        self.proxy = str(proxy or "").strip()
        self.user_agent = user_agent or DEFAULT_USER_AGENT
        self._fetcher = fetcher
        self._tls = threading.local()

    def _session(self) -> requests.Session:
        sess = getattr(self._tls, "session", None)
        if sess is None:
            sess = requests.Session()
            adapter = HTTPAdapter(pool_connections=8, pool_maxsize=8)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            if self.proxy:
                sess.proxies = {"http": self.proxy, "https": self.proxy}
            sess.headers.update({"User-Agent": self.user_agent})
            self._tls.session = sess
        return sess

    def get_image(self, video_id: str, slot: str) -> Optional[bytes]:
        if not VIDEO_ID_SAFE_RE.match(video_id) or slot not in VALID_YT_THUMB_SLOTS:
            return None
        cache_file = self.cache_dir / f"{video_id}_{slot}.jpg"
        try:
            if cache_file.is_file() and cache_file.stat().st_size > 200:
                return cache_file.read_bytes()
        except OSError:
            pass

        data: Optional[bytes] = None
        if self._fetcher is not None:
            data = self._fetcher(video_id, slot)
        else:
            url = f"https://i.ytimg.com/vi/{video_id}/{slot}.jpg"
            try:
                resp = self._session().get(url, timeout=8.0)
                if resp.status_code == 200 and resp.content and len(resp.content) > 200:
                    data = resp.content
            except requests.RequestException:
                return None

        if not data or len(data) <= 200:
            return None
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_file = self.cache_dir / f".{video_id}_{slot}.{threading.get_ident()}.tmp"
            tmp_file.write_bytes(data)
            os.replace(tmp_file, cache_file)
        except OSError:
            pass
        return data


def _parse_filters(qs: dict[str, list[str]]) -> dict[str, Any]:
    def _num(name: str, default: float = 0.0) -> float:
        try:
            return float((qs.get(name) or [str(default)])[0] or default)
        except ValueError:
            return default

    limit_raw = (qs.get("limit") or ["500"])[0]
    try:
        limit = max(1, min(int(limit_raw), 2000))
    except ValueError:
        limit = 500

    offset_raw = (qs.get("offset") or ["0"])[0]
    try:
        offset = max(0, int(offset_raw))
    except ValueError:
        offset = 0

    source = (qs.get("source") or ["discovered"])[0].strip().lower()
    if source == "all":
        exclude_links_db, only_links_db = False, False
    elif source == "links_db":
        exclude_links_db, only_links_db = False, True
    else:
        exclude_links_db, only_links_db = True, False

    return {
        "state": (qs.get("state") or [""])[0].strip(),
        "content_kind": (qs.get("content_kind") or [""])[0].strip(),
        "language": (qs.get("language") or [""])[0].strip(),
        "spec_status": (qs.get("spec_status") or [""])[0].strip(),
        "visual_status": (qs.get("visual_status") or [""])[0].strip(),
        "thumb_status": (qs.get("thumb_status") or [""])[0].strip(),
        "quality_tier": (qs.get("quality_tier") or [""])[0].strip(),
        "min_score": _num("min_score", 0.0),
        "min_cooccur": int(_num("min_cooccur", 0)),
        "exclude_links_db": exclude_links_db,
        "only_links_db": only_links_db,
        "query": (qs.get("q") or [""])[0].strip(),
        "limit": limit,
        "offset": offset,
    }


def make_review_handler(
    db: DiscoveryDB,
    *,
    link_saver_url: str,
    thumbs_dir: Optional[Path] = None,
    yt_thumb_cache_dir: Optional[Path] = None,
    proxy: str = DEFAULT_PROXY,
    user_agent: str = DEFAULT_USER_AGENT,
    thumb_fetcher: Optional[Callable[[str, str], Optional[bytes]]] = None,
) -> type[BaseHTTPRequestHandler]:
    resolved_thumbs = (thumbs_dir or (db.db_path.parent / "visual_thumbs")).resolve()
    yt_proxy = _YouTubeThumbProxy(
        yt_thumb_cache_dir or (db.db_path.parent / "yt_thumb_cache"),
        proxy=proxy,
        user_agent=user_agent,
        fetcher=thumb_fetcher,
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, status: int, body: bytes, content_type: str, extra: Optional[dict[str, str]] = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            if not extra or "Cache-Control" not in extra:
                self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            if extra:
                for k, v in extra.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: Any) -> None:
            self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _read_json(self) -> dict[str, Any]:
            raw_len = (self.headers.get("Content-Length") or "0").strip()
            length = int(raw_len)
            if length < 0 or length > MAX_BODY_BYTES:
                raise ValueError("payload too large")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            obj = json.loads(raw.decode("utf-8") or "{}")
            if not isinstance(obj, dict):
                raise ValueError("json object required")
            return obj

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path in {"/", "/index.html"}:
                self._send(HTTPStatus.OK, HOME_PAGE.encode("utf-8"), "text/html; charset=utf-8")
                return
            if parsed.path in {"/health", "/api/health"}:
                self._send_json(HTTPStatus.OK, {"ok": True, "db": str(db.db_path)})
                return
            if parsed.path.startswith("/yt-thumb/"):
                parts = [p for p in parsed.path[len("/yt-thumb/") :].split("/") if p]
                if len(parts) != 2 or not parts[1].endswith(".jpg"):
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                    return
                vid = unquote(parts[0])
                slot = unquote(parts[1][:-4])
                img = yt_proxy.get_image(vid, slot)
                if not img:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "thumbnail unavailable"})
                    return
                self._send(HTTPStatus.OK, img, "image/jpeg", extra={"Cache-Control": "public, max-age=86400"})
                return
            if parsed.path.startswith("/thumbs/"):
                rel = unquote(parsed.path[len("/thumbs/") :]).lstrip("/")
                if not rel or ".." in rel.split("/") or not rel.endswith(".jpg"):
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                    return
                candidate = (resolved_thumbs / rel).resolve()
                try:
                    candidate.relative_to(resolved_thumbs)
                except ValueError:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden"})
                    return
                if not candidate.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                    return
                self._send(HTTPStatus.OK, candidate.read_bytes(), "image/jpeg", extra={"Cache-Control": "public, max-age=86400"})
                return
            if parsed.path == "/api/stats":
                self._send_json(HTTPStatus.OK, db.stats())
                return
            if parsed.path == "/api/candidates":
                filters = _parse_filters(qs)
                limit = filters.pop("limit")
                offset = filters.pop("offset")
                items = db.list_channels(limit=limit, offset=offset, **filters)
                total = db.count_channels(**filters)
                ok, msg = check_link_saver_health(link_saver_url, timeout=1.5)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "items": items,
                        "total": total,
                        "stats": db.stats(),
                        "link_saver": {"ok": ok, "message": msg, "sync_languages": sorted(LINK_SAVER_SYNC_LANGUAGES)},
                    },
                )
                return
            if parsed.path == "/api/export.csv":
                filters = _parse_filters(qs)
                filters.pop("limit", None)
                filters.pop("offset", None)
                csv_bytes = export_candidates_csv_bytes(db, **filters)
                ts = datetime.now().strftime("%Y%m%d_%H%M")
                self._send(
                    HTTPStatus.OK,
                    csv_bytes,
                    "text/csv; charset=utf-8",
                    extra={"Content-Disposition": f"attachment; filename=discovered_channels_{ts}.csv"},
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            try:
                payload = self._read_json()
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            if parsed.path == "/api/review":
                keys = payload.get("keys") or []
                action = str(payload.get("action") or "").strip()
                overrides = payload.get("overrides") or {}
                default_reject_reason = str(payload.get("reject_reason") or "").strip()
                valid_actions = {"approve", "approve_seed", "reject", "skip", "restore", "update_meta"}
                if not isinstance(keys, list) or action not in valid_actions:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid review payload"})
                    return
                updated = 0
                previous: dict[str, dict[str, Any]] = {}
                for key in keys:
                    ov = overrides.get(key) or {}
                    existing = db.find_channel(canonical_key=key)
                    if existing is None:
                        continue
                    previous[key] = {
                        "state": existing.get("state") or "pending_review",
                        "content_kind": existing.get("content_kind_guess") or "",
                        "language": existing.get("language_guess") or "",
                        "reject_reason": existing.get("reject_reason") or "",
                        "is_seed": bool(existing.get("is_seed")),
                    }
                    kind = str(ov.get("content_kind") or "")
                    lang = str(ov.get("language") or "")
                    if action in {"approve", "approve_seed"}:
                        row = db.set_channel_review(
                            key,
                            state="approved",
                            content_kind=kind,
                            language=lang,
                            reject_reason="",
                            is_seed=(True if action == "approve_seed" else None),
                        )
                        if row and action == "approve_seed":
                            samples = json.loads(row.get("sample_videos_json") or "[]")
                            for sv in samples[:3]:
                                vid = str(sv.get("video_id") or "")
                                if vid:
                                    db.enqueue_video(
                                        video_id=vid,
                                        channel_key=row["canonical_key"],
                                        channel_id=row.get("channel_id") or "",
                                        channel_handle=row.get("handle") or "",
                                        channel_title=row.get("title") or "",
                                        title=str(sv.get("title") or ""),
                                        duration_sec=float(sv.get("duration_sec") or 0.0),
                                        depth=0,
                                        priority=score_video_for_queue(
                                            str(sv.get("title") or ""),
                                            row.get("title") or "",
                                            hint_kind=row.get("content_kind_guess") or "",
                                            depth=0,
                                            source_type="manual",
                                        ),
                                        content_kind_hint=row.get("content_kind_guess") or "",
                                        language_hint=row.get("language_guess") or "",
                                        source_type="manual",
                                    )
                    elif action == "reject":
                        reason = str(ov.get("reject_reason") or default_reject_reason or "人工排除").strip()
                        row = db.set_channel_review(
                            key,
                            state="rejected",
                            content_kind=kind,
                            language=lang,
                            reject_reason=reason,
                        )
                    elif action == "skip":
                        row = db.set_channel_review(
                            key,
                            state="skipped",
                            content_kind=kind,
                            language=lang,
                            reject_reason="人工跳过",
                        )
                    elif action == "update_meta":
                        row = db.set_channel_review(
                            key,
                            state=str(existing.get("state") or "pending_review"),
                            content_kind=kind,
                            language=lang,
                            reject_reason=str(existing.get("reject_reason") or ""),
                        )
                    else:  # restore (undo)
                        target_state = str(ov.get("state") or "pending_review").strip()
                        if target_state not in VALID_REVIEW_STATES:
                            target_state = "pending_review"
                        row = db.set_channel_review(
                            key,
                            state=target_state,
                            content_kind=kind,
                            language=lang,
                            reject_reason=str(ov.get("reject_reason") or ""),
                            is_seed=(bool(ov["is_seed"]) if "is_seed" in ov else None),
                        )
                    if row is not None:
                        updated += 1
                self._send_json(HTTPStatus.OK, {"ok": True, "updated": updated, "previous": previous})
                return
            if parsed.path == "/api/sync":
                try:
                    summary = sync_channels_to_link_saver(db, link_saver_url)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, summary)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    return Handler


def run_review_server(
    db_path: Path,
    *,
    link_saver_url: str,
    thumbs_dir: Optional[Path] = None,
    yt_thumb_cache_dir: Optional[Path] = None,
    proxy: str = DEFAULT_PROXY,
    user_agent: str = DEFAULT_USER_AGENT,
    open_browser: bool = False,
    host: str = DEFAULT_REVIEW_HOST,
    port: int = DEFAULT_REVIEW_PORT,
) -> int:
    with DiscoveryDB(db_path) as db:
        server = ReviewHTTPServer(
            (host, port),
            make_review_handler(
                db,
                link_saver_url=link_saver_url,
                thumbs_dir=thumbs_dir,
                yt_thumb_cache_dir=yt_thumb_cache_dir,
                proxy=proxy,
                user_agent=user_agent,
            ),
        )
        url = f"http://{host}:{server.server_address[1]}/"
        print(
            f"[复核页] 已启动: {url}\n"
            f"[复核页] discovery.db={db_path}\n"
            f"[复核页] 快捷键: A批准 E批准+种子 R排除 Q/W/D/F带原因排除 S跳过 Z撤销 Space播放 J/K切换 V切表格\n"
            f"[复核页] 按 Ctrl+C 停止",
            flush=True,
        )
        if open_browser:
            threading.Timer(0.4, webbrowser.open, args=(url,)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n[复核页] 已停止", flush=True)
        finally:
            server.server_close()
    return 0
