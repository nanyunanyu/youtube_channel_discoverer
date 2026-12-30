"""Local web review UI (127.0.0.1:8768) for vetting discovered YouTube channels."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, unquote, urlparse

from .config import DEFAULT_REVIEW_HOST, DEFAULT_REVIEW_PORT, LINK_SAVER_SYNC_LANGUAGES
from .db import DiscoveryDB
from .scoring import score_video_for_queue
from .sync_client import (
    check_link_saver_health,
    export_candidates_csv_bytes,
    sync_channels_to_link_saver,
)

MAX_BODY_BYTES = 1024 * 1024

HOME_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>YouTube 频道发现与复核池</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #090d16;
    --surface: rgba(17, 24, 39, 0.88);
    --surface-2: rgba(15, 23, 42, 0.72);
    --border: rgba(148, 163, 184, 0.16);
    --border-strong: rgba(148, 163, 184, 0.28);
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
      radial-gradient(900px 420px at 10% -10%, rgba(56, 189, 248, 0.12), transparent 60%),
      radial-gradient(700px 380px at 90% -8%, rgba(16, 185, 129, 0.1), transparent 55%),
      var(--bg);
    color: var(--text);
  }
  main { max-width: 1320px; margin: 0 auto; padding: 24px 18px 64px; }
  a { color: var(--accent); text-decoration: none; }
  a:hover { text-decoration: underline; }
  .hero { display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; flex-wrap: wrap; margin-bottom: 18px; }
  .hero h1 { margin: 0 0 6px; font-size: 22px; display: flex; align-items: center; gap: 10px; }
  .subtitle { margin: 0; color: var(--muted); font-size: 13px; }
  .pill { display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; background: rgba(16, 185, 129, 0.14); border: 1px solid rgba(52, 211, 153, 0.3); color: var(--emerald); }
  .pill.warn { background: rgba(251, 191, 36, 0.12); border-color: rgba(251, 191, 36, 0.3); color: var(--amber); }
  .hero-actions { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
  .btn {
    display: inline-flex; align-items: center; gap: 6px; padding: 8px 13px; border-radius: 10px;
    font: 600 13px/1 -apple-system, BlinkMacSystemFont, sans-serif;
    border: 1px solid var(--border-strong); background: var(--surface); color: var(--text); cursor: pointer;
    text-decoration: none;
  }
  .btn:hover { background: rgba(30, 41, 59, 0.95); text-decoration: none; }
  .btn-primary { background: linear-gradient(135deg, #059669, #10b981); border-color: rgba(52, 211, 153, 0.45); color: #fff; }
  .btn-danger { background: rgba(244, 63, 94, 0.16); border-color: rgba(244, 63, 94, 0.4); color: var(--rose); }
  .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-bottom: 14px; }
  .stat { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 12px 14px; }
  .stat-label { font-size: 12px; color: var(--muted); }
  .stat-val { font-size: 22px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .stat-sub { font-size: 11px; color: var(--dim); margin-top: 2px; }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 16px 18px; margin: 14px 0; }
  .quads { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; }
  .quad-chip { padding: 4px 10px; border-radius: 999px; font-size: 12px; background: rgba(15, 23, 42, 0.7); border: 1px solid var(--border); color: var(--text); }
  .toolbar { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 12px; }
  .toolbar h2 { margin: 0; font-size: 16px; display: flex; align-items: center; gap: 8px; }
  .count-chip { font-size: 12px; font-weight: 600; color: var(--muted); background: rgba(148, 163, 184, 0.12); padding: 2px 8px; border-radius: 999px; }
  .filters { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 12px; }
  .search-input, select, input[type="number"] {
    background: var(--surface-2); border: 1px solid var(--border-strong); border-radius: 9px;
    padding: 7px 10px; color: var(--text); font: inherit; outline: none;
  }
  .search-input { width: 240px; }
  .batch-bar { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-bottom: 10px; color: var(--muted); font-size: 13px; }
  .table-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 10px 8px; border-bottom: 1px solid rgba(148, 163, 184, 0.12); vertical-align: top; }
  th { color: var(--muted); font-weight: 600; font-size: 12px; white-space: nowrap; }
  tbody tr:hover { background: rgba(30, 41, 59, 0.42); }
  .badge { display: inline-flex; align-items: center; padding: 2px 7px; border-radius: 6px; font-size: 11px; font-weight: 600; white-space: nowrap; }
  .b-pass { background: rgba(16, 185, 129, 0.16); color: var(--emerald); }
  .b-fail, .b-rejected { background: rgba(244, 63, 94, 0.16); color: var(--rose); }
  .b-pending { background: rgba(56, 189, 248, 0.15); color: var(--accent); }
  .b-approved, .b-synced { background: rgba(16, 185, 129, 0.2); color: #6ee7b7; }
  .b-conv { background: rgba(37, 99, 235, 0.22); color: #93c5fd; }
  .b-obj { background: rgba(217, 119, 6, 0.22); color: #fcd34d; }
  .b-lang { background: rgba(124, 58, 237, 0.22); color: #c4b5fd; }
  .b-warn { background: rgba(251, 191, 36, 0.18); color: var(--amber); }
  .subline { font-size: 11px; color: var(--dim); margin-top: 2px; }
  .samples { margin: 4px 0 0; padding-left: 16px; font-size: 12px; color: #cbd5e1; max-width: 420px; }
  .samples li { margin: 2px 0; }
  .samples a { color: #cbd5e1; }
  .samples a:hover { color: var(--accent); }
  .thumbs { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 4px; max-width: 460px; }
  .thumbs img { width: 146px; height: auto; border-radius: 6px; border: 1px solid var(--border); display: block; }
  .row-actions { display: flex; flex-direction: column; gap: 5px; min-width: 110px; }
  .row-actions-inline { display: flex; gap: 5px; flex-wrap: wrap; }
  .mini-btn {
    border: 1px solid var(--border-strong); background: rgba(15, 23, 42, 0.75); color: var(--text);
    border-radius: 7px; padding: 4px 8px; font-size: 11px; cursor: pointer; font-weight: 600;
  }
  .mini-btn:hover { background: rgba(30, 41, 59, 0.95); }
  .mini-btn.ok { border-color: rgba(52, 211, 153, 0.4); color: var(--emerald); }
  .mini-btn.no { border-color: rgba(244, 63, 94, 0.4); color: var(--rose); }
  .toast { position: fixed; right: 18px; bottom: 18px; padding: 10px 16px; border-radius: 10px; background: #0f172a; border: 1px solid var(--border-strong); color: var(--text); font-size: 13px; box-shadow: 0 12px 32px rgba(0,0,0,0.45); display: none; z-index: 99; }
  .empty { text-align: center; padding: 36px 12px; color: var(--dim); }
</style>
</head>
<body>
<main>
  <header class="hero">
    <div>
      <h1>
        YouTube 频道发现与复核池
        <span class="pill" id="saver-pill">检测 8767 中…</span>
      </h1>
      <p class="subtitle">独立 discovery.db（不修改 youtube_link_saver）· 全部语种留存在本库与 CSV；中/英审核通过项可一键同步到 8767</p>
    </div>
    <div class="hero-actions">
      <button class="btn btn-primary" id="sync-btn">同步已批准项到 8767</button>
      <a class="btn" id="export-btn" href="/api/export.csv">导出 CSV</a>
    </div>
  </header>

  <section class="stats" id="stats"></section>
  <section class="card" style="padding:12px 16px">
    <div style="font-size:12px;color:var(--muted)">达标候选象限分布（≥1080p / ≥24fps / 带音轨）</div>
    <div class="quads" id="quads"></div>
  </section>

  <section class="card">
    <div class="toolbar">
      <h2>候选频道列表 <span class="count-chip" id="match-count">0</span></h2>
      <input class="search-input" id="search" type="search" placeholder="搜索频道名、Handle、UC ID、视频标题…" />
    </div>
    <div class="filters">
      <select id="f-state">
        <option value="pending_review">待复核</option>
        <option value="approved">已批准（待同步/仅本库）</option>
        <option value="synced">已同步 8767</option>
        <option value="rejected">已排除/拒绝</option>
        <option value="skipped">已跳过</option>
        <option value="">全部状态</option>
      </select>
      <select id="f-kind">
        <option value="">全部类型</option>
        <option value="conversation">多人对话</option>
        <option value="object_interaction">物体交互</option>
      </select>
      <select id="f-lang">
        <option value="">全部语种</option>
        <option value="zh">中文 (zh)</option>
        <option value="en">英文 (en)</option>
        <option value="ja">日语 (ja)</option>
        <option value="fr">法语 (fr)</option>
        <option value="de">德语 (de)</option>
        <option value="other">其他 (other)</option>
      </select>
      <select id="f-spec">
        <option value="pass">规格达标 (≥1080p/24fps)</option>
        <option value="">全部规格状态</option>
        <option value="unknown">未探测</option>
        <option value="fail">不达标</option>
        <option value="error">探测失败</option>
      </select>
      <select id="f-visual">
        <option value="">全部视觉状态</option>
        <option value="pass">视觉通过 (固定+无切镜+人数达标)</option>
        <option value="borderline">视觉边缘 (仅1段)</option>
        <option value="fail">视觉未过</option>
        <option value="unknown">尚未视觉检</option>
        <option value="error">视觉探测报错</option>
      </select>
      <label style="font-size:12px;color:var(--muted)">最低分 <input id="f-min-score" type="number" min="0" max="100" value="0" style="width:68px" /></label>
      <label style="font-size:12px;color:var(--muted)">最小共现 <input id="f-min-co" type="number" min="0" max="50" value="0" style="width:64px" /></label>
      <button class="btn" id="refresh-btn">刷新</button>
    </div>
    <div class="batch-bar">
      <button class="mini-btn" id="sel-all">全选本页</button>
      <button class="mini-btn" id="sel-none">取消勾选</button>
      <span id="sel-count">已选 0</span>
      <button class="mini-btn ok" id="batch-approve">批量批准</button>
      <button class="mini-btn no" id="batch-reject">批量排除</button>
      <button class="mini-btn" id="batch-skip">批量跳过</button>
    </div>
    <div class="table-wrap" id="list"><div class="empty">加载中…</div></div>
  </section>
</main>
<div class="toast" id="toast"></div>
<script>
const KIND_LABELS = { conversation: "多人对话", object_interaction: "物体交互" };
const LANG_LABELS = { zh: "中文", en: "英文", ja: "日语", fr: "法语", de: "德语", other: "其他" };
const STATE_LABELS = { candidate: "待初筛", pending_review: "待复核", approved: "已批准", synced: "已同步", rejected: "已排除", skipped: "已跳过" };
const selected = new Set();

function esc(s) {
  return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}
function toast(msg, ms = 2800) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.style.display = "block";
  clearTimeout(window._tt);
  window._tt = setTimeout(() => { el.style.display = "none"; }, ms);
}
function fmtDur(sec) {
  const n = Math.round(Number(sec || 0));
  if (!n) return "-";
  const m = Math.floor(n / 60), s = n % 60;
  return `${m}:${String(s).padStart(2, "0")}`;
}
function filterQs(includeLimit) {
  const p = new URLSearchParams();
  const state = document.getElementById("f-state").value;
  const kind = document.getElementById("f-kind").value;
  const lang = document.getElementById("f-lang").value;
  const spec = document.getElementById("f-spec").value;
  const visual = document.getElementById("f-visual").value;
  const minScore = document.getElementById("f-min-score").value;
  const minCo = document.getElementById("f-min-co").value;
  const q = document.getElementById("search").value.trim();
  if (state) p.set("state", state);
  if (kind) p.set("content_kind", kind);
  if (lang) p.set("language", lang);
  if (spec) p.set("spec_status", spec);
  if (visual) p.set("visual_status", visual);
  if (Number(minScore) > 0) p.set("min_score", minScore);
  if (Number(minCo) > 0) p.set("min_cooccur", minCo);
  if (q) p.set("q", q);
  if (includeLimit) p.set("limit", "300");
  return p.toString();
}
function updateSelCount() {
  document.getElementById("sel-count").textContent = `已选 ${selected.size}`;
}
function renderStats(stats, saver) {
  const pill = document.getElementById("saver-pill");
  if (saver && saver.ok) {
    pill.textContent = "8767 在线（中/英可同步）";
    pill.className = "pill";
  } else {
    pill.textContent = "8767 离线（仅本库）";
    pill.className = "pill warn";
  }
  const c = (stats && stats.channels) || {};
  const v = (stats && stats.videos) || {};
  const cards = [
    ["达标待复核", c.qualified_pending || 0, `视觉通过 ${c.visual_pass || 0} · 边缘 ${c.visual_borderline || 0} · 未过 ${c.visual_fail || 0}`, "var(--emerald)"],
    ["已批准 / 已同步", `${c.approved || 0} / ${c.synced || 0}`, "等待/已完成 8767 同步", "#60a5fa"],
    ["已发现频道", c.discovered || 0, `待初筛 ${c.enrich_pending || 0} · 种子 ${c.from_links_db || 0}`, "var(--accent)"],
    ["已拒绝 / 规格未过", `${c.rejected || 0} / ${c.spec_fail || 0}`, "含低分/Shorts/低于1080p", "var(--rose)"],
    ["观看页队列", `${v.done || 0} / ${v.total || 0}`, `待扩 ${v.pending || 0} · 推荐边 ${(stats && stats.edges) || 0}`, "var(--violet)"],
  ];
  document.getElementById("stats").innerHTML = cards.map(([l, val, sub, color]) => `
    <div class="stat"><div class="stat-label">${esc(l)}</div><div class="stat-val" style="color:${color}">${esc(val)}</div><div class="stat-sub">${esc(sub)}</div></div>
  `).join("");
  const q = (stats && stats.qualified_by_kind_lang) || {};
  const chips = [];
  Object.keys(q).sort().forEach(k => {
    Object.keys(q[k]).sort().forEach(l => {
      chips.push(`<span class="quad-chip">${esc(KIND_LABELS[k] || k)} · ${esc(LANG_LABELS[l] || l)}：<b>${q[k][l]}</b></span>`);
    });
  });
  document.getElementById("quads").innerHTML = chips.length ? chips.join("") : '<span style="color:var(--dim);font-size:12px">暂无达标候选</span>';
}

async function reviewAction(keys, action, overrides) {
  const res = await fetch("/api/review", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ keys, action, overrides: overrides || {} }),
  });
  const data = await res.json();
  if (!res.ok) { toast("操作失败: " + (data.error || res.status)); return; }
  keys.forEach(k => selected.delete(k));
  updateSelCount();
  toast(`已处理 ${data.updated || 0} 条（${action}）`);
  load();
}

async function load() {
  const exportQs = filterQs(false);
  document.getElementById("export-btn").href = "/api/export.csv" + (exportQs ? "?" + exportQs : "");
  const res = await fetch("/api/candidates?" + filterQs(true));
  const data = await res.json();
  renderStats(data.stats, data.link_saver);
  const rows = data.items || [];
  document.getElementById("match-count").textContent = rows.length < data.total ? `${rows.length} / ${data.total}` : `${data.total}`;
  const el = document.getElementById("list");
  if (!rows.length) { el.innerHTML = '<div class="empty">当前筛选下没有候选频道。</div>'; return; }
  const body = rows.map(ch => {
    const key = ch.canonical_key;
    const checked = selected.has(key) ? "checked" : "";
    const samples = (ch.sample_videos || []).slice(0, 3).map(sv =>
      `<li><a href="https://www.youtube.com/watch?v=${encodeURIComponent(sv.video_id || "")}" target="_blank" rel="noreferrer">${esc(sv.title || sv.video_id)}</a> <span style="color:var(--dim)">(${fmtDur(sv.duration_sec)})</span></li>`
    ).join("");
    const specCls = ch.spec_check_status === "pass" ? "b-pass" : (ch.spec_check_status === "fail" ? "b-fail" : "b-pending");
    const specTxt = ch.spec_check_status === "pass" ? `${ch.max_height_seen}p@${Math.round(ch.max_fps_seen || 0)}` : (ch.spec_check_status || "unknown");
    const vis = ch.visual_status || "unknown";
    const visCls = vis === "pass" ? "b-pass" : (vis === "borderline" ? "b-warn" : (vis === "fail" ? "b-fail" : "b-pending"));
    const visLabel = { pass: "视觉通过", borderline: "视觉边缘", fail: "视觉未过", error: "视觉报错", unknown: "未视觉检" }[vis] || vis;
    const thumbs = (ch.visual_thumbs || []).slice(0, 3).map(t => `<a href="/thumbs/${esc(t)}" target="_blank"><img src="/thumbs/${esc(t)}" loading="lazy" /></a>`).join("");
    const stCls = ch.state === "approved" ? "b-approved" : (ch.state === "synced" ? "b-synced" : (ch.state === "rejected" ? "b-rejected" : "b-pending"));
    const nonZhEn = ch.language_guess && !["zh","en"].includes(ch.language_guess) ? `<span class="badge b-warn">仅本库/CSV</span>` : "";
    const mixed = ch.mixed_zh_en ? `<span class="badge b-warn">中英混排</span>` : "";
    return `<tr data-key="${esc(key)}">
      <td><input type="checkbox" class="row-chk" data-key="${esc(key)}" ${checked} /></td>
      <td>
        <a href="${esc(ch.canonical_url)}" target="_blank" rel="noreferrer" style="font-weight:600;color:#e2e8f0">${esc(ch.title || key)}</a>
        <div class="subline">${esc(ch.handle ? "@" + ch.handle + " · " : "")}${esc(ch.channel_id || key)}</div>
        <div style="margin-top:4px;display:flex;gap:4px;flex-wrap:wrap">
          <span class="badge ${stCls}">${esc(STATE_LABELS[ch.state] || ch.state)}</span>
          <span class="badge ${specCls}">${esc(specTxt)}</span>
          <span class="badge ${visCls}">${esc(visLabel)}</span>
          ${mixed}${nonZhEn}
        </div>
        ${ch.visual_note ? `<div class="subline" style="color:${vis==='pass'?'var(--emerald)':(vis==='borderline'?'var(--amber)':'var(--muted)')}">${esc(ch.visual_note)}</div>` : ""}
        ${!ch.visual_note && ch.thumb_screen_note ? `<div class="subline" style="color:var(--muted)">3帧: ${esc(ch.thumb_screen_note)}</div>` : ""}
        ${ch.reject_reason ? `<div class="subline" style="color:var(--rose)">${esc(ch.reject_reason)}</div>` : ""}
      </td>
      <td>
        <select class="kind-sel" data-key="${esc(key)}" style="margin-bottom:5px;width:105px;font-size:12px;padding:4px 6px">
          <option value="conversation" ${ch.content_kind_guess==="conversation"?"selected":""}>多人对话</option>
          <option value="object_interaction" ${ch.content_kind_guess==="object_interaction"?"selected":""}>物体交互</option>
        </select><br/>
        <select class="lang-sel" data-key="${esc(key)}" style="width:105px;font-size:12px;padding:4px 6px">
          <option value="zh" ${ch.language_guess==="zh"?"selected":""}>中文 (zh)</option>
          <option value="en" ${ch.language_guess==="en"?"selected":""}>英文 (en)</option>
          <option value="ja" ${ch.language_guess==="ja"?"selected":""}>日语 (ja)</option>
          <option value="fr" ${ch.language_guess==="fr"?"selected":""}>法语 (fr)</option>
          <option value="de" ${ch.language_guess==="de"?"selected":""}>德语 (de)</option>
          <option value="other" ${ch.language_guess==="other"?"selected":""}>其他 (other)</option>
        </select>
      </td>
      <td style="white-space:nowrap">
        <b>${Number(ch.relevance_score || 0).toFixed(1)}</b> 分 ${ch.visual_score > 0 ? `/ 视 <b>${Number(ch.visual_score).toFixed(0)}</b>` : ""}
        <div class="subline">共现源: ${ch.discovered_from_count || 0} · 深度: ${ch.min_depth === 99 ? "-" : ch.min_depth}</div>
        <div class="subline">视频数: ${ch.video_count_est || 0} · 中位: ${fmtDur(ch.recent_median_dur_sec)}</div>
        ${ch.visual_checked_at ? `<div class="subline">达标段: ${ch.clean_segments_count || 0} (${Math.round(ch.clean_seconds_total || 0)}s) · 切镜: ${ch.cut_count || 0} · 稳: ${Number(ch.avg_static_score || 0).toFixed(0)}</div>` : `<div class="subline">语种置信: ${ch.language_confidence || 0}</div>`}
      </td>
      <td>
        ${thumbs ? `<div class="thumbs">${thumbs}</div>` : ""}
        ${samples ? `<ul class="samples">${samples}</ul>` : '<span style="color:var(--dim)">无样本</span>'}
      </td>
      <td>
        <div class="row-actions">
          <div class="row-actions-inline">
            <button class="mini-btn ok act-btn" data-act="approve" data-key="${esc(key)}">批准</button>
            <button class="mini-btn ok act-btn" data-act="approve_seed" data-key="${esc(key)}" title="批准并将样本视频加入扩图队列">+种子</button>
          </div>
          <div class="row-actions-inline">
            <button class="mini-btn no act-btn" data-act="reject" data-key="${esc(key)}">排除</button>
            <button class="mini-btn act-btn" data-act="skip" data-key="${esc(key)}">跳过</button>
          </div>
        </div>
      </td>
    </tr>`;
  }).join("");
  el.innerHTML = `<table><thead><tr><th></th><th>频道 / 状态</th><th>分类修正</th><th>评分 / 指标</th><th>样本视频（点击核查）</th><th>操作</th></tr></thead><tbody>${body}</tbody></table>`;
  el.querySelectorAll(".row-chk").forEach(chk => {
    chk.onchange = () => {
      if (chk.checked) selected.add(chk.dataset.key); else selected.delete(chk.dataset.key);
      updateSelCount();
    };
  });
  el.querySelectorAll(".act-btn").forEach(btn => {
    btn.onclick = () => {
      const k = btn.dataset.key;
      const tr = btn.closest("tr");
      const kind = tr.querySelector(".kind-sel").value;
      const lang = tr.querySelector(".lang-sel").value;
      reviewAction([k], btn.dataset.act, { [k]: { content_kind: kind, language: lang } });
    };
  });
}

document.getElementById("sel-all").onclick = () => {
  document.querySelectorAll(".row-chk").forEach(c => { c.checked = true; selected.add(c.dataset.key); });
  updateSelCount();
};
document.getElementById("sel-none").onclick = () => {
  document.querySelectorAll(".row-chk").forEach(c => { c.checked = false; });
  selected.clear();
  updateSelCount();
};
document.getElementById("batch-approve").onclick = () => {
  if (!selected.size) return toast("请先勾选频道");
  reviewAction(Array.from(selected), "approve");
};
document.getElementById("batch-reject").onclick = () => {
  if (!selected.size) return toast("请先勾选频道");
  reviewAction(Array.from(selected), "reject");
};
document.getElementById("batch-skip").onclick = () => {
  if (!selected.size) return toast("请先勾选频道");
  reviewAction(Array.from(selected), "skip");
};
document.getElementById("sync-btn").onclick = async () => {
  const res = await fetch("/api/sync", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
  const data = await res.json();
  if (!res.ok) { toast("同步失败: " + (data.error || res.status), 4000); return; }
  toast(`已同步保存 ${data.saved_synced} · 排除 ${data.excluded_synced} · 留在本库(非中英) ${data.skipped_unsupported_lang}`, 4500);
  load();
};
["f-state","f-kind","f-lang","f-spec","f-visual","f-min-score","f-min-co"].forEach(id => {
  document.getElementById(id).addEventListener("change", load);
});
document.getElementById("refresh-btn").onclick = load;
let st = 0;
document.getElementById("search").addEventListener("input", () => { clearTimeout(st); st = setTimeout(load, 180); });
load();
</script>
</body>
</html>
"""


class ReviewHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _parse_filters(qs: dict[str, list[str]]) -> dict[str, Any]:
    def _num(name: str, default: float = 0.0) -> float:
        try:
            return float((qs.get(name) or [str(default)])[0] or default)
        except ValueError:
            return default

    limit_raw = (qs.get("limit") or ["300"])[0]
    try:
        limit = max(1, min(int(limit_raw), 2000))
    except ValueError:
        limit = 300

    return {
        "state": (qs.get("state") or [""])[0].strip(),
        "content_kind": (qs.get("content_kind") or [""])[0].strip(),
        "language": (qs.get("language") or [""])[0].strip(),
        "spec_status": (qs.get("spec_status") or [""])[0].strip(),
        "visual_status": (qs.get("visual_status") or [""])[0].strip(),
        "min_score": _num("min_score", 0.0),
        "min_cooccur": int(_num("min_cooccur", 0)),
        "query": (qs.get("q") or [""])[0].strip(),
        "limit": limit,
    }


def make_review_handler(
    db: DiscoveryDB,
    *,
    link_saver_url: str,
    thumbs_dir: Optional[Path] = None,
) -> type[BaseHTTPRequestHandler]:
    resolved_thumbs = (thumbs_dir or (db.db_path.parent / "visual_thumbs")).resolve()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, status: int, body: bytes, content_type: str, extra: Optional[dict[str, str]] = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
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
                self._send(HTTPStatus.OK, candidate.read_bytes(), "image/jpeg")
                return
            if parsed.path == "/api/stats":
                self._send_json(HTTPStatus.OK, db.stats())
                return
            if parsed.path == "/api/candidates":
                filters = _parse_filters(qs)
                limit = filters.pop("limit")
                items = db.list_channels(exclude_links_db=True, limit=limit, **filters)
                total = db.count_channels(exclude_links_db=True, **filters)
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
                csv_bytes = export_candidates_csv_bytes(db, exclude_links_db=True, **filters)
                self._send(
                    HTTPStatus.OK,
                    csv_bytes,
                    "text/csv; charset=utf-8",
                    extra={"Content-Disposition": "attachment; filename=discovered_channels.csv"},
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
                if not isinstance(keys, list) or action not in {"approve", "approve_seed", "reject", "skip"}:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid review payload"})
                    return
                updated = 0
                for key in keys:
                    ov = overrides.get(key) or {}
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
                        row = db.set_channel_review(
                            key,
                            state="rejected",
                            content_kind=kind,
                            language=lang,
                            reject_reason="人工排除",
                        )
                    else:
                        row = db.set_channel_review(key, state="skipped", content_kind=kind, language=lang, reject_reason="人工跳过")
                    if row is not None:
                        updated += 1
                self._send_json(HTTPStatus.OK, {"ok": True, "updated": updated})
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
    host: str = DEFAULT_REVIEW_HOST,
    port: int = DEFAULT_REVIEW_PORT,
) -> int:
    with DiscoveryDB(db_path) as db:
        server = ReviewHTTPServer(
            (host, port),
            make_review_handler(db, link_saver_url=link_saver_url, thumbs_dir=thumbs_dir),
        )
        url = f"http://{host}:{server.server_address[1]}/"
        print(f"[复核页] 已启动: {url}\n[复核页] discovery.db={db_path}\n[复核页] 按 Ctrl+C 停止", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n[复核页] 已停止", flush=True)
        finally:
            server.server_close()
    return 0
