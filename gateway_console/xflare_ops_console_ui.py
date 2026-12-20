# SPDX-License-Identifier: Apache-2.0
"""HTML/CSS/JS templates for XFlare Ops Console (4+4 Dual-TP4 Cluster & Sticky Gateway)."""

from __future__ import annotations

_ESC_TABLE = str.maketrans({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
    "`": "&#96;",
})


def esc_html(value: object) -> str:
    """HTML/attribute context escaper matching the frontend JS `esc()` helper."""
    if value is None:
        return ""
    return str(value).translate(_ESC_TABLE)


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>XFlare Ops Console · 4+4 (TP4+TP4) 集群管理</title>
<style>
  :root {
    --bg: #f1f5f9;
    --card: #ffffff;
    --card-2: #f8fafc;
    --border: #dbe3ee;
    --text: #0f172a;
    --muted: #475569;
    --accent: #2563eb;
    --accent-soft: #eff6ff;
    --accent-border: #93c5fd;
    --emerald: #059669;
    --emerald-bg: #ecfdf5;
    --emerald-text: #047857;
    --danger: #dc2626;
    --danger-bg: #fef2f2;
    --warn: #d97706;
    --term-bg: #0f172a;
    --term-text: #e2e8f0;
    --shadow: 0 2px 14px rgba(15, 23, 42, 0.06);
    --font-sans: "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
    --font-mono: "Cascadia Mono", "JetBrains Mono", "SFMono-Regular", Consolas, "Liberation Mono", monospace;
  }
  [data-theme="dark"] {
    --bg: #0b1120;
    --card: #111827;
    --card-2: #1a2436;
    --border: rgba(148,163,184,0.18);
    --text: #f8fafc;
    --muted: #cbd5e1;
    --accent: #60a5fa;
    --accent-soft: rgba(59,130,246,0.18);
    --accent-border: rgba(96,165,250,0.55);
    --emerald: #34d399;
    --emerald-bg: rgba(16,185,129,0.16);
    --emerald-text: #6ee7b7;
    --danger: #f87171;
    --danger-bg: rgba(248,113,113,0.14);
    --warn: #fbbf24;
    --term-bg: #060911;
    --term-text: #e2e8f0;
    --shadow: 0 8px 28px rgba(0, 0, 0, 0.4);
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: var(--font-sans);
    font-size: 14px;
    line-height: 1.6;
    -webkit-font-smoothing: antialiased;
    min-height: 100vh;
  }
  .topbar {
    position: sticky; top: 0; z-index: 30;
    background: var(--card);
    border-bottom: 1px solid var(--border);
    padding: 10px 22px;
    display: flex; align-items: center; justify-content: space-between; gap: 16px;
    flex-wrap: wrap;
  }
  .brand-row { display: flex; align-items: center; gap: 18px; flex-wrap: wrap; }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 15px; }
  .logo-badge {
    width: 30px; height: 30px; border-radius: 9px;
    background: linear-gradient(135deg, #4f46e5, #2563eb);
    color: #fff; font-weight: 800; font-size: 11px;
    display: grid; place-items: center; letter-spacing: -0.03em;
  }
  .tabs { display: flex; align-items: center; gap: 4px; flex-wrap: wrap; }
  .tab-btn {
    border: none; background: transparent; color: var(--muted);
    padding: 7px 14px; border-radius: 9px; font-weight: 600; font-size: 13px;
    font-family: var(--font-sans); cursor: pointer; transition: all .15s;
  }
  .tab-btn:hover { color: var(--text); background: var(--card-2); }
  .tab-btn.active { background: var(--accent-soft); color: var(--accent); }
  .top-right { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .pill {
    display: inline-flex; align-items: center; gap: 7px;
    padding: 5px 12px; border-radius: 999px; font-size: 12px; font-weight: 600;
    border: 1px solid var(--border); background: var(--card-2); color: var(--muted);
  }
  .pill.online { background: var(--emerald-bg); border-color: rgba(16,185,129,0.28); color: var(--emerald-text); }
  .pill.starting { background: var(--accent-soft); border-color: var(--accent-border); color: var(--accent); }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); flex-shrink: 0; }
  .pill.online .dot { background: var(--emerald); box-shadow: 0 0 0 3px rgba(16,185,129,0.2); }
  .pill.starting .dot { background: var(--accent); animation: pulse 1.2s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: .35; } }
  .theme-btn {
    border: 1px solid var(--border); background: var(--card); color: var(--text);
    padding: 5px 12px; border-radius: 999px; font-size: 12px; font-weight: 600;
    font-family: var(--font-sans); cursor: pointer;
  }
  .theme-btn:hover { border-color: var(--accent-border); color: var(--accent); }

  .wrap { max-width: 1560px; margin: 20px auto; padding: 0 22px 44px; }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }

  .console-shell {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 18px; box-shadow: var(--shadow); overflow: hidden;
  }
  .shell-head {
    padding: 18px 24px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
  }
  .shell-title-wrap { display: flex; align-items: center; gap: 14px; }
  .hex-badge {
    width: 42px; height: 42px; border-radius: 12px;
    background: var(--accent-soft); border: 1px solid var(--accent-border);
    display: grid; place-items: center; color: var(--accent); font-weight: 800; font-size: 16px;
    flex-shrink: 0;
  }
  .shell-title { font-weight: 800; font-size: 17px; letter-spacing: 0.01em; }
  .shell-title span { font-weight: 600; color: var(--muted); font-size: 12.5px; margin-left: 6px; letter-spacing: 0.06em; }
  .shell-sub { color: var(--muted); font-size: 13px; margin-top: 2px; }

  .grid-3 {
    display: grid;
    grid-template-columns: 355px 1.25fr 1fr;
    gap: 0;
  }
  @media (max-width: 1180px) { .grid-3 { grid-template-columns: 1fr; } }
  .col { padding: 20px 22px; border-right: 1px solid var(--border); }
  .col:last-child { border-right: none; }
  @media (max-width: 1180px) { .col { border-right: none; border-bottom: 1px solid var(--border); } .col:last-child { border-bottom: none; } }

  .sec-kicker {
    display: flex; align-items: center; gap: 8px;
    font-size: 14px; font-weight: 800; letter-spacing: 0.02em; color: var(--text);
    margin-bottom: 6px;
  }
  .sec-kicker::before { content: ""; width: 4px; height: 15px; border-radius: 2px; background: var(--accent); flex-shrink: 0; }
  .sec-hint { font-size: 13px; color: var(--muted); margin-bottom: 14px; }

  .model-card {
    border: 1.5px solid var(--border); border-radius: 14px;
    padding: 14px 15px; margin-bottom: 12px; cursor: pointer;
    background: var(--card); transition: all .15s;
  }
  .model-card:hover { border-color: var(--accent-border); }
  .model-card.selected { border-color: var(--accent); background: var(--accent-soft); box-shadow: 0 0 0 2px rgba(37,99,235,0.10); }
  .model-card.running { border-color: var(--emerald); }
  .model-card.selected.running { border-color: var(--accent); box-shadow: 0 0 0 2px rgba(16,185,129,0.22); }
  .mc-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 5px; }
  .mc-code { font-size: 11.5px; font-weight: 700; color: var(--accent); font-variant-numeric: tabular-nums; line-height: 1.35; }
  .mc-run {
    flex-shrink: 0; font-size: 10.5px; font-weight: 800; padding: 2px 8px; border-radius: 999px;
    background: var(--emerald-bg); color: var(--emerald-text); border: 1px solid rgba(16,185,129,0.35);
  }
  .mc-run.loading { background: var(--accent-soft); color: var(--accent); border-color: var(--accent-border); }
  .mc-name { font-weight: 800; font-size: 14.5px; color: var(--text); margin-bottom: 8px; line-height: 1.35; }
  .mc-stat {
    font-size: 12px; color: var(--muted); display: flex; align-items: baseline; gap: 7px;
    font-variant-numeric: tabular-nums; line-height: 1.45; margin-top: 4px;
  }
  .mc-stat b {
    flex-shrink: 0; font-size: 10.5px; font-weight: 800; padding: 1px 5px; border-radius: 5px;
    background: var(--card-2); border: 1px solid var(--border); color: var(--text); min-width: 34px; text-align: center;
  }
  .mc-stat span { color: var(--text); font-weight: 600; }

  .rt-box {
    border: 1px solid var(--border); border-radius: 14px;
    padding: 13px 15px; background: var(--card-2); margin-top: 4px;
  }
  .rt-head {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    font-size: 12px; font-weight: 800; color: var(--text); margin-bottom: 8px;
  }
  .rt-badge {
    font-size: 11px; font-weight: 800; padding: 1px 8px; border-radius: 999px;
    color: var(--muted); background: var(--card); border: 1px solid var(--border);
  }
  .rt-badge.ok { color: var(--emerald-text); background: var(--emerald-bg); border-color: rgba(16,185,129,0.35); }
  .rt-row {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    font-size: 12px; color: var(--muted); margin-top: 6px; font-variant-numeric: tabular-nums;
  }
  .rt-row strong { color: var(--text); font-weight: 700; font-family: var(--font-mono); font-size: 11.5px; }

  .param-head { margin-bottom: 16px; padding-bottom: 12px; border-bottom: 1px solid var(--border); }
  .param-title { font-size: 18px; font-weight: 800; color: var(--text); margin-bottom: 5px; line-height: 1.35; }
  .param-arch { font-size: 13px; color: var(--muted); line-height: 1.55; }
  .param-hw { font-size: 12.5px; font-weight: 700; color: var(--accent); margin-top: 5px; }

  .param-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px 16px; margin-bottom: 16px; }
  @media (max-width: 680px) { .param-grid { grid-template-columns: 1fr; } }
  .field label { display: block; font-size: 13px; font-weight: 700; color: var(--text); margin-bottom: 6px; }
  .field select, .field input[type="text"] {
    width: 100%; padding: 9px 12px; border-radius: 10px;
    border: 1.5px solid var(--border); background: var(--card); color: var(--text);
    font-family: var(--font-sans); font-size: 13px; font-weight: 600; outline: none;
  }
  .field select { cursor: pointer; }
  .field select:focus, .field input[type="text"]:focus { border-color: var(--accent); }
  .key-badge-master {
    display: inline-block; font-size: 11px; font-weight: 800; padding: 2px 8px; border-radius: 999px;
    background: var(--emerald-bg); color: var(--emerald-text); border: 1px solid rgba(16,185,129,0.35); margin-left: 6px;
  }
  .key-badge-sub {
    display: inline-block; font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 999px;
    background: var(--accent-soft); color: var(--accent); border: 1px solid var(--accent-border); margin-left: 6px;
  }
  .key-badge-exp {
    display: inline-block; font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 999px;
    background: var(--danger-bg); color: var(--danger); border: 1px solid rgba(239,68,68,0.35); margin-left: 6px;
  }
  .key-banner {
    display: none; margin: 12px 0; padding: 12px 14px; border-radius: 12px;
    background: var(--emerald-bg); border: 1px solid rgba(16,185,129,0.4); color: var(--text);
  }
  .key-banner.show { display: block; }
  .btn-sm { padding: 5px 11px; font-size: 12px; border-radius: 8px; }
  .field.changed select { border-color: var(--accent); background: var(--accent-soft); }
  .diff-tag { font-size: 11.5px; color: var(--accent); font-weight: 700; margin-top: 4px; }

  .notes-box {
    background: var(--card-2); border: 1px solid var(--border); border-radius: 12px;
    padding: 12px 15px; font-size: 13px; color: var(--muted); margin-bottom: 16px; line-height: 1.7;
  }
  .notes-box ul { margin: 0; padding-left: 18px; }
  .notes-box li { margin: 3px 0; }
  .notes-box .warn-txt { color: var(--warn); font-weight: 700; }

  .btn-row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .btn {
    padding: 9px 18px; border-radius: 10px; font-weight: 700; font-size: 13.5px; font-family: var(--font-sans);
    cursor: pointer; border: 1.5px solid var(--border); background: var(--card); color: var(--text);
    transition: all .15s;
  }
  .btn:hover { filter: brightness(0.97); }
  .btn:disabled { opacity: .5; cursor: not-allowed; }
  .btn-primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  .btn-danger { border-color: rgba(239,68,68,0.45); color: var(--danger); background: var(--danger-bg); }
  .action-msg { margin-top: 10px; font-size: 12.5px; font-weight: 600; color: var(--accent); min-height: 18px; }
  .action-msg.err { color: var(--danger); }

  .tele-top { display: flex; align-items: center; gap: 18px; margin-bottom: 16px; }
  .ring-wrap { position: relative; width: 120px; height: 120px; flex-shrink: 0; }
  .ring-wrap svg { width: 120px; height: 120px; transform: rotate(-90deg); }
  .ring-center { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; }
  .ring-big { font-size: 22px; font-weight: 900; font-variant-numeric: tabular-nums; }
  .ring-sub { font-size: 11px; font-weight: 700; color: var(--muted); letter-spacing: 0.08em; }
  .tele-side { flex: 1; min-width: 0; }
  .stages { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }
  .st-pill {
    padding: 4px 10px; border-radius: 8px; font-size: 12px; font-weight: 700;
    border: 1px solid var(--border); background: var(--card-2); color: var(--muted);
  }
  .st-pill.done, .st-pill.active { background: var(--accent-soft); border-color: var(--accent-border); color: var(--accent); }
  .st-pill.active-ok { background: var(--emerald-bg); border-color: rgba(16,185,129,0.4); color: var(--emerald-text); }

  .kpi-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 9px; }
  .kpi-box { border: 1px solid var(--border); background: var(--card-2); border-radius: 11px; padding: 10px 12px; }
  .kpi-lbl { font-size: 11.5px; font-weight: 700; color: var(--muted); }
  .kpi-val { font-size: 18px; font-weight: 800; font-variant-numeric: tabular-nums; color: var(--text); margin-top: 3px; }

  .hbm-bar-line {
    font-size: 13px; font-weight: 600; color: var(--text); display: flex; justify-content: space-between;
    gap: 8px; flex-wrap: wrap; margin: 14px 0 7px; font-variant-numeric: tabular-nums;
  }
  .bar-track { height: 8px; border-radius: 999px; background: var(--border); overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #10b981, #34d399); transition: width .35s; }

  .ep-row {
    margin: 14px 0 10px; display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;
    font-size: 12.5px; font-weight: 600; color: var(--muted);
  }
  .ep-tag {
    padding: 3px 9px; border-radius: 7px; border: 1px solid var(--border);
    background: var(--card-2); color: var(--text); font-weight: 700; font-size: 12px;
  }
  .term-box {
    background: var(--term-bg); color: var(--term-text);
    border-radius: 12px; padding: 12px 14px; height: 220px; overflow-y: auto;
    font-family: var(--font-mono); font-size: 12px; line-height: 1.5; white-space: pre-wrap; word-break: break-all;
  }
  .foot-caption { margin-top: 14px; font-size: 13px; color: var(--muted); padding-left: 4px; }

  .card-panel {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 16px; padding: 20px 22px; box-shadow: var(--shadow); margin-bottom: 18px;
  }
  .stat-grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 14px 0; }
  @media (max-width: 900px) { .stat-grid-4 { grid-template-columns: repeat(2, 1fr); } }
  .stat-grid-5 { display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 12px; margin: 14px 0; }
  .stat-grid-6 { display: grid; grid-template-columns: repeat(6, 1fr); gap: 11px; margin: 14px 0; }
  @media (max-width: 1280px) { .stat-grid-6 { grid-template-columns: repeat(3, 1fr); } }
  @media (max-width: 720px) { .stat-grid-6 { grid-template-columns: repeat(2, 1fr); } }
  .mon-badge { display:inline-flex; align-items:center; gap:5px; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:800; margin-left:6px; background:var(--card-2); border:1px solid var(--border); color:var(--muted); }
  .mon-badge.hot { background:var(--emerald-bg); border-color:rgba(16,185,129,0.4); color:var(--emerald-text); }
  .mon-badge.warn { background:var(--danger-bg); border-color:rgba(239,68,68,0.45); color:var(--danger); }
  .seg-track { height:12px; border-radius:999px; background:var(--border); overflow:hidden; display:flex; margin:8px 0 6px; }
  .seg-active { background:#2563eb; height:100%; transition:width .35s; }
  .seg-cached { background:#10b981; height:100%; transition:width .35s; }
  .gpu-mini-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:9px; margin-top:10px; }
  @media (max-width: 960px) { .gpu-mini-grid { grid-template-columns:repeat(2,1fr); } }
  .gpu-mini { border:1px solid var(--border); background:var(--card-2); border-radius:10px; padding:9px 10px; font-variant-numeric:tabular-nums; }
  .gpu-mini-top { display:flex; justify-content:space-between; font-size:12px; font-weight:800; margin-bottom:4px; }
  .gpu-mini-meta { display:flex; justify-content:space-between; font-size:11px; color:var(--muted); margin-top:4px; font-family:var(--font-mono); }
  .depth-row { display:grid; grid-template-columns:56px 1fr 110px; align-items:center; gap:10px; margin:6px 0; font-size:12px; font-variant-numeric:tabular-nums; }
  .chart-wrap { border:1px solid var(--border); background:var(--card-2); border-radius:12px; padding:12px 14px; }
  .chart-head { display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:6px; font-size:12.5px; font-weight:700; }
  .chart-leg { display:flex; gap:12px; font-size:11.5px; color:var(--muted); font-weight:600; flex-wrap:wrap; }
  .chart-leg i { display:inline-block; width:10px; height:3px; border-radius:2px; vertical-align:middle; margin-right:5px; }
  .kv-meta-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:8px; margin-top:10px; }
  @media (max-width: 720px) { .kv-meta-grid { grid-template-columns:repeat(2,1fr); } }
  .kv-meta { border:1px solid var(--border); background:var(--card); border-radius:9px; padding:8px 10px; }
  .kv-meta .k { font-size:11px; color:var(--muted); font-weight:700; }
  .kv-meta .v { font-size:14.5px; font-weight:800; font-family:var(--font-mono); margin-top:2px; }
  .stat-tile { border: 1px solid var(--border); background: var(--card-2); border-radius: 12px; padding: 14px 16px; }
  .stat-tile .lbl { font-size: 12.5px; font-weight: 700; color: var(--muted); }
  .stat-tile .val { font-size: 20px; font-weight: 800; font-variant-numeric: tabular-nums; color: var(--text); margin-top: 5px; }
  .stat-tile .sub { font-size: 12px; color: var(--muted); margin-top: 3px; }

  table { width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }
  th, td { padding: 9px 11px; text-align: left; border-bottom: 1px solid var(--border); }
  th { font-size: 12px; font-weight: 700; color: var(--muted); background: var(--card-2); }
  td.mono, th.mono { font-family: var(--font-mono); font-size: 12px; }
  .table-wrap { overflow-x: auto; border: 1px solid var(--border); border-radius: 12px; }
  .code-snip {
    background: var(--term-bg); color: #e2e8f0; padding: 14px 16px; border-radius: 11px;
    font-family: var(--font-mono); font-size: 12.5px; line-height: 1.55; overflow-x: auto; white-space: pre;
  }
  .form-inline { display: flex; gap: 12px; flex-wrap: wrap; align-items: end; margin: 12px 0; }
  .form-inline .field { min-width: 150px; }
  .field-copy { display: flex; gap: 8px; align-items: center; }
  .field-copy code {
    flex: 1; padding: 8px 11px; border-radius: 9px; border: 1px solid var(--border);
    background: var(--card-2); font-family: var(--font-mono); font-size: 13px; overflow-wrap: anywhere;
  }
  .kv-2col { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; margin-top: 10px; }
  @media (max-width: 820px) { .kv-2col { grid-template-columns: 1fr; } }
  .mtx-table { width: 100%; border-collapse: separate; border-spacing: 0; font-variant-numeric: tabular-nums; }
  .mtx-table th { padding: 10px 10px; font-size: 12px; font-weight: 800; color: var(--text); background: var(--card-2); border-bottom: 2px solid var(--border); border-right: 1px solid var(--border); white-space: nowrap; }
  .mtx-table td { padding: 8px 10px; border-bottom: 1px solid var(--border); border-right: 1px solid var(--border); white-space: nowrap; font-family: var(--font-mono); font-size: 11.5px; }
  .mtx-table td.win { background: var(--emerald-bg); color: var(--emerald-text); font-weight: 700; }
  .mtx-table td:first-child, .mtx-table th:first-child { position: sticky; left: 0; z-index: 2; font-weight: 800; background: var(--card-2); border-right: 2px solid var(--border); }

  .ho-path-bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 10px; }
  .ho-path-pill { display: inline-flex; align-items: center; gap: 6px; padding: 5px 10px; border-radius: 8px; background: var(--card-2); border: 1px solid var(--border); font-family: var(--font-mono); font-size: 12px; color: var(--text); word-break: break-all; }
  .ho-path-tag { font-family: var(--font-sans); font-size: 11px; font-weight: 700; color: var(--accent); }
  .ho-file-bar { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
  .ho-file-pill { border: 1px solid var(--border); background: var(--card-2); color: var(--text); padding: 5px 11px; border-radius: 8px; font-size: 12.5px; font-weight: 600; cursor: pointer; font-family: var(--font-sans); }
  .ho-file-pill.active { background: var(--accent-soft); border-color: var(--accent-border); color: var(--accent); }
  .ho-layout { display: grid; grid-template-columns: 230px minmax(0, 1fr); gap: 18px; align-items: start; }
  @media (max-width: 960px) { .ho-layout { grid-template-columns: 1fr; } }
  .ho-toc { position: sticky; top: 72px; max-height: calc(100vh - 110px); overflow-y: auto; padding: 12px; border-radius: 12px; background: var(--card-2); border: 1px solid var(--border); font-size: 12.5px; line-height: 1.5; }
  .ho-toc-title { font-size: 11px; font-weight: 700; letter-spacing: .06em; color: var(--muted); margin-bottom: 8px; text-transform: uppercase; }
  .ho-toc a { display: block; padding: 4px 6px; border-radius: 6px; color: var(--text); text-decoration: none; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .ho-toc a:hover { background: var(--accent-soft); color: var(--accent); }
  .ho-toc a.lvl-3 { padding-left: 16px; font-size: 12px; color: var(--muted); }
  .ho-md { font-size: 14px; line-height: 1.72; color: var(--text); min-width: 0; }
  .ho-md h1 { font-size: 22px; margin: 0 0 12px; padding-bottom: 8px; border-bottom: 1px solid var(--border); }
  .ho-md h2 { font-size: 17px; margin: 24px 0 10px; padding-bottom: 6px; border-bottom: 1px solid var(--border); }
  .ho-md h3 { font-size: 14.5px; margin: 16px 0 8px; color: var(--accent); }
  .ho-md p { margin: 8px 0; }
  .ho-md ul, .ho-md ol { margin: 8px 0 10px; padding-left: 22px; }
  .ho-md code { font-family: var(--font-mono); font-size: 12.5px; padding: 1px 5px; border-radius: 5px; background: var(--card-2); border: 1px solid var(--border); }
  .ho-md pre { margin: 10px 0; padding: 12px 14px; border-radius: 10px; overflow-x: auto; background: var(--term-bg); color: var(--term-text); font-family: var(--font-mono); font-size: 12px; line-height: 1.55; }
  .ho-md pre code { background: transparent; border: 0; padding: 0; color: inherit; }
  .ho-md blockquote { margin: 10px 0; padding: 8px 12px; border-left: 3px solid var(--accent); background: var(--card-2); border-radius: 0 8px 8px 0; color: var(--muted); }
  .ho-md table { width: 100%; border-collapse: collapse; margin: 10px 0 14px; font-size: 12.5px; }
  .ho-md th, .ho-md td { border: 1px solid var(--border); padding: 6px 9px; text-align: left; }
  .ho-md th { background: var(--card-2); font-weight: 700; }
</style>
</head>
<body>
<header class="topbar">
  <div class="brand-row">
    <div class="brand">
      <div class="logo-badge">XF</div>
      <span>XFlare Ops Console</span>
    </div>
    <nav class="tabs">
      <button class="tab-btn active" data-tab="launchpad">启动台</button>
      <button class="tab-btn" data-tab="monitor">实时吞吐 / 排队 <span id="nav-mon-badge" class="mon-badge">0</span></button>
      <button class="tab-btn" data-tab="bench">API 测速 &amp; 成绩表</button>
      <button class="tab-btn" data-tab="proxy">:8000 粘滞网关</button>
      <button class="tab-btn" data-tab="server">服务器信息</button>
      <button class="tab-btn" data-tab="e2e">E2E 冒烟</button>
      <button class="tab-btn" data-tab="handover">报告与文档</button>
    </nav>
  </div>
  <div class="top-right">
    <div id="top-status-pill" class="pill"><span class="dot"></span><span id="top-status-text">检测中…</span></div>
    <button id="theme-toggle" class="theme-btn" type="button">切换深色</button>
    <button id="btn-logout" class="theme-btn" type="button" title="退出控制台会话">退出</button>
  </div>
</header>

<main class="wrap">
  <!-- TAB 1: LAUNCHPAD -->
  <section id="tab-launchpad" class="tab-pane active">
    <div class="console-shell">
      <div class="shell-head">
        <div class="shell-title-wrap">
          <div class="hex-badge">XF</div>
          <div>
            <div class="shell-title">XFLARE <span>OPS CONSOLE · 4+4 CLUSTER</span></div>
            <div class="shell-sub">8×RTX PRO 5000 72GB · 双路 EPYC 9K65 (2.2 TiB DDR5) · 4+4 (TP4+TP4) 双 NUMA 隔离集群（统一 :8000 粘滞入口）</div>
          </div>
        </div>
        <div id="head-status-pill" class="pill"><span class="dot"></span><span id="head-status-text">检测中…</span></div>
      </div>

      <div class="grid-3">
        <!-- LEFT: LAUNCH CARDS + :8000 ROUTER STATUS -->
        <div class="col">
          <div class="sec-kicker">MODELS · 启动模式卡片</div>
          <div class="sec-hint">点击卡片查看参数并一键切换（自动安全互斥管理）</div>
          <div id="model-cards-container"></div>

          <div class="rt-box">
            <div class="rt-head">
              <span>:8000 生产路由 &amp; 粘滞状态</span>
              <span id="rt-badge" class="rt-badge">检测中</span>
            </div>
            <div class="rt-row"><span>健康后端端口</span><strong id="rt-ports">--</strong></div>
            <div class="rt-row"><span>多轮粘滞命中率</span><strong id="rt-sticky">--</strong></div>
            <div class="rt-row"><span>LRU 缓存 / 在途请求</span><strong id="rt-lru">--</strong></div>
            <div class="rt-row"><span>长上下文硬粘滞阈值</span><strong id="rt-exempt">--</strong></div>
            <div class="rt-row"><span>鉴权 (router.key)</span><strong id="rt-auth">--</strong></div>
          </div>
        </div>

        <!-- MIDDLE: LAUNCH PARAMETERS -->
        <div class="col">
          <div class="sec-kicker">LAUNCH PARAMETERS · 启动参数</div>
          <div class="param-head">
            <div id="p-title" class="param-title">-</div>
            <div id="p-arch" class="param-arch">-</div>
            <div id="p-hw" class="param-hw">-</div>
          </div>
          <div id="param-grid" class="param-grid"></div>
          <div id="notes-box" class="notes-box"></div>
          <div class="btn-row">
            <button id="btn-launch" class="btn btn-primary" type="button">启动 · 拉起该模式</button>
            <button id="btn-abort" class="btn btn-danger" type="button">停止 · ABORT</button>
            <button id="btn-reset" class="btn" type="button">恢复实测默认</button>
          </div>
          <div id="action-msg" class="action-msg"></div>
        </div>

        <!-- RIGHT: TELEMETRY -->
        <div class="col">
          <div class="sec-kicker">TELEMETRY · 实时运行状态</div>
          <div class="tele-top">
            <div class="ring-wrap">
              <svg viewBox="0 0 120 120">
                <circle cx="60" cy="60" r="50" fill="none" stroke="var(--border)" stroke-width="9"></circle>
                <circle id="ring-arc" cx="60" cy="60" r="50" fill="none" stroke="var(--emerald)" stroke-width="9"
                        stroke-linecap="round" stroke-dasharray="314.16" stroke-dashoffset="314.16"></circle>
              </svg>
              <div class="ring-center">
                <div id="ring-big" class="ring-big">--</div>
                <div id="ring-sub" class="ring-sub">OFFLINE</div>
              </div>
            </div>
            <div class="tele-side">
              <div id="stage-pills" class="stages"></div>
              <div class="kpi-row">
                <div class="kpi-box"><div class="kpi-lbl">纯显存 KV</div><div id="kpi-kv" class="kpi-val">--</div></div>
                <div class="kpi-box"><div class="kpi-lbl">接受长度</div><div id="kpi-acc" class="kpi-val">--</div></div>
                <div class="kpi-box"><div class="kpi-lbl">在途请求</div><div id="kpi-run" class="kpi-val">0</div></div>
              </div>
            </div>
          </div>

          <div class="hbm-bar-line">
            <span id="hbm-summary">NVIDIA RTX PRO 5000 ×8 · 显存 -- / 573.6 GiB</span>
            <span id="hbm-pwr">利用率 --% · -- W</span>
          </div>
          <div class="bar-track"><div id="hbm-fill" class="bar-fill" style="width:0%"></div></div>

          <div class="ep-row">
            <span id="ep-text">http://127.0.0.1:8000/v1 · DeepSeek-V4.1-Flash-1214</span>
            <span id="ep-tag" class="ep-tag">DS4.1</span>
          </div>
          <div id="load-meta" style="font-size:12px;color:var(--muted);margin-bottom:8px;">检测运行状态…</div>
          <div id="term-box" class="term-box">等待引擎日志…</div>
        </div>
      </div>
    </div>
    <div class="foot-caption">
      零中断接管模式：控制台启动不打断在跑的 4+4 实例与 :8000 网关；统一对外模型名 DeepSeek-V4.1-Flash，:8000 使用 router.key 多 Key 热加载鉴权。
    </div>
  </section>

  <!-- TAB 1.5: LIVE THROUGHPUT & QUEUE MONITOR -->
  <section id="tab-monitor" class="tab-pane">
    <div class="card-panel">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;">
        <div>
          <div class="sec-kicker" style="margin-bottom:4px;">实时吞吐与排队监控（2s 连续采集 · 自动 JSONL 落盘记录）</div>
          <div id="mon-sub" class="sec-hint" style="margin-bottom:0;">等待采样数据…</div>
        </div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <span id="mon-live-pill" class="pill online"><span class="dot"></span><span id="mon-live-text">LIVE · 2s</span></span>
          <button id="btn-mon-pause" class="btn" type="button">暂停刷新</button>
          <button id="btn-mon-reset" class="btn" type="button">清空峰值与曲线</button>
          <a id="btn-mon-dl" class="btn btn-primary" href="/api/monitor/export" style="text-decoration:none;display:inline-flex;align-items:center;">下载 JSONL 记录</a>
        </div>
      </div>
      <div id="mon-hero-kpis" class="stat-grid-6"></div>
      <div class="kv-2col">
        <div class="chart-wrap">
          <div class="chart-head">
            <span>实时吞吐曲线（近 6 分钟 · 双轴）</span>
            <div class="chart-leg">
              <span><i style="background:#2563eb"></i>Decode tok/s (左轴)</span>
              <span><i style="background:#10b981"></i>Prefill tok/s (右轴)</span>
            </div>
          </div>
          <div id="mon-chart-tps"></div>
        </div>
        <div class="chart-wrap">
          <div class="chart-head">
            <span>实时并发 / 排队 &amp; 显存 KV 水位</span>
            <div class="chart-leg">
              <span><i style="background:#2563eb"></i>推理中 Active</span>
              <span><i style="background:#ef4444"></i>排队 Pending</span>
              <span><i style="background:#8b5cf6"></i>显存 KV % (右轴)</span>
            </div>
          </div>
          <div id="mon-chart-queue"></div>
        </div>
      </div>
    </div>

    <div class="card-panel">
      <div class="sec-kicker">排队与双 NUMA 实例实时分布（实例 A :30001 NUMA 0 · 实例 B :30002 NUMA 1）</div>
      <div class="sec-hint">若「排队 (Pending)」持续 &gt; 0 或「抢占驱逐」上升，表示已打满并发槽位或 KV 容量。</div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>实例节点</th><th>状态</th><th class="mono">推理中 / 槽位</th><th class="mono">排队 Pending</th>
              <th class="mono">HTTP / 路由在途</th><th class="mono">实时 Decode</th><th class="mono">实时 Prefill</th>
              <th class="mono">单流速率</th><th class="mono">接受 / 步耗</th><th class="mono">显存 KV</th>
              <th class="mono">完成 / 失败 / 抢占</th>
            </tr>
          </thead>
          <tbody id="mon-nodes-tbody"></tbody>
        </table>
      </div>
      <div id="mon-lifecycle-grid" class="kv-meta-grid" style="margin-top:12px;"></div>
    </div>

    <div class="kv-2col">
      <div class="card-panel" style="margin-bottom:0;">
        <div class="sec-kicker">显存 KV 水位 &amp; ZKV1 Host DDR5 二级缓存</div>
        <div style="display:flex;justify-content:space-between;font-size:12.5px;font-weight:700;margin-top:8px;">
          <span id="mon-kv-lbl">纯显存 KV 池</span>
          <span id="mon-kv-pct" class="mono">--%</span>
        </div>
        <div class="seg-track">
          <div id="mon-kv-seg-active" class="seg-active" style="width:0%"></div>
          <div id="mon-kv-seg-snap" style="background:#8b5cf6;height:100%;width:0%;transition:width .3s"></div>
          <div id="mon-kv-seg-cached" class="seg-cached" style="width:0%"></div>
        </div>
        <div style="display:flex;gap:14px;font-size:11.5px;color:var(--muted);flex-wrap:wrap;">
          <span>■ 蓝色：活跃请求 KV</span><span style="color:#a78bfa">■ 紫色：前缀快照页 KV</span><span>■ 绿色：普通缓存 KV</span><span>■ 灰底：剩余空闲</span>
        </div>
        <div id="mon-zkv1-grid" class="kv-meta-grid"></div>
      </div>

      <div class="card-panel" style="margin-bottom:0;">
        <div class="sec-kicker">DSpark 投机深度接受率 (Depth 1–7) &amp; 8 卡实时载荷</div>
        <div id="mon-depth-bars" style="margin-top:6px;"></div>
        <div id="mon-gpu-grid" class="gpu-mini-grid"></div>
      </div>
    </div>
  </section>

  <!-- TAB 2: API BENCH & 48-CELL COMPARISON -->
  <section id="tab-bench" class="tab-pane">
    <div class="card-panel">
      <div class="sec-kicker">API 测速 · 实时在线流式基准 (:8000)</div>
      <div class="sec-hint">通过生产 :8000 网关（自动带 router.key）向当前在线模式发起流式并发测速。</div>
      <div class="form-inline">
        <div class="field">
          <label>并发数</label>
          <select id="b-conc">
            <option value="1">×1（单流延迟）</option>
            <option value="2">×2</option>
            <option value="4">×4</option>
            <option value="8">×8</option>
            <option value="16">×16（高并发）</option>
          </select>
        </div>
        <div class="field">
          <label>输入长度（字符）</label>
          <select id="b-pchars">
            <option value="256" selected>短上下文 (~256 字)</option>
            <option value="4096">中上下文 (~4K 字)</option>
            <option value="16384">长上下文 (~16K 字)</option>
          </select>
        </div>
        <div class="field">
          <label>生成长度</label>
          <select id="b-maxtok">
            <option value="128" selected>128 tokens</option>
            <option value="256">256 tokens</option>
            <option value="512">512 tokens</option>
          </select>
        </div>
        <button id="btn-run-bench" class="btn btn-primary" type="button">开始测速</button>
      </div>
      <div id="bench-kpis" class="stat-grid-4"></div>
      <div id="bench-preview" class="term-box" style="height:105px;">点击「开始测速」对 :8000 生产网关发起实时流式基准测试…</div>
    </div>

    <div class="card-panel">
      <div class="sec-kicker">DeepSeek-V4.1-Flash-1214 实测成绩总表（TP1 / TP2 / TP4 / 4+4）与本机 TP2 20 格明细</div>
      <div id="ds41-matrix-sub" class="sec-hint">加载实测矩阵数据…</div>
      <div id="ds41-matrix-wrap" class="table-wrap"></div>
    </div>

    <div class="card-panel">
      <div class="sec-kicker">本机硬件与实测关键基线（8×RTX PRO 5000 72GB + 双路 EPYC 9K65）</div>
      <div id="hw-roofline-table" class="table-wrap"></div>
    </div>
  </section>

  <!-- TAB 3: :8000 STICKY ROUTER -->
  <section id="tab-proxy" class="tab-pane">
    <div class="card-panel">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;">
        <div>
          <div class="sec-kicker">:8000 生产路由网关 (standalone_4x2_router.py)</div>
          <div class="sec-hint">XFlare 4+4 双 TP4 集群启用多轮 BLAKE2b 前缀粘滞路由 + 最少并发均衡转发至 [:30001, :30002]，支持 router.key 多 Key 零重启热加载。</div>
        </div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <button id="btn-proxy-restart" class="btn btn-primary" type="button">仅重启 :8000 路由（不动显卡）</button>
          <button id="btn-proxy-refresh" class="btn" type="button">刷新状态</button>
        </div>
      </div>
      <div class="stat-grid-5">
        <div class="stat-tile"><div class="lbl">:8000 路由器</div><div id="pa-proxy-state" class="val" style="font-size:19px;">检测中</div></div>
        <div class="stat-tile"><div id="pa-backend-lbl" class="lbl">推理后端</div><div id="pa-backend-state" class="val" style="font-size:19px;">检测中</div></div>
        <div class="stat-tile"><div class="lbl">粘滞命中率</div><div id="pa-sticky-rate" class="val" style="font-size:19px;">—</div></div>
        <div class="stat-tile"><div class="lbl">命中 / 未命中</div><div id="pa-hits-misses" class="val" style="font-size:19px;">—</div></div>
        <div class="stat-tile"><div class="lbl">LRU 槽 / 在途</div><div id="pa-lru-inf" class="val" style="font-size:19px;">—</div></div>
      </div>
    </div>

    <div class="card-panel">
      <div class="sec-kicker">API Key 管理（主 Key 锁定不可删除 · 测试 Key 热加载即时生效）</div>
      <div class="sec-hint">创建的测试 Key 自动写入 <code>router.key.keys.json</code>，:8000 网关热加载即时生效、删除即刻吊销（无需重启网关或显卡）；系统主 Key（<code>router.key</code>）永久受保护，禁止删除。</div>
      <div class="form-inline" style="margin-bottom:10px;">
        <div class="field" style="min-width:220px;flex:1;">
          <label>测试 Key 备注名（留空自动生成）</label>
          <input id="k-name" type="text" maxlength="40" placeholder="例如：压测临时Key / 客户端联调" />
        </div>
        <div class="field" style="min-width:130px;">
          <label>有效期</label>
          <select id="k-days">
            <option value="0" selected>永久有效</option>
            <option value="1">1 天</option>
            <option value="7">7 天</option>
            <option value="30">30 天</option>
            <option value="90">90 天</option>
          </select>
        </div>
        <button id="btn-create-key" class="btn btn-primary" type="button">+ 创建测试 Key</button>
      </div>
      <div id="key-action-msg" class="action-msg" style="margin-top:0;margin-bottom:8px;"></div>
      <div id="key-created-banner" class="key-banner">
        <div style="font-size:12.5px;font-weight:800;color:var(--emerald-text);margin-bottom:6px;" id="key-created-title">已创建测试 Key（立即生效）</div>
        <div class="field-copy">
          <code id="key-created-val" style="word-break:break-all;"></code>
          <button id="btn-copy-new-key" type="button" class="btn btn-sm btn-primary">复制 Key</button>
          <button id="btn-copy-new-curl" type="button" class="btn btn-sm">复制 curl</button>
        </div>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>名称 / 类型</th>
              <th class="mono">Key 掩码</th>
              <th class="mono">创建时间</th>
              <th class="mono">有效期 / 状态</th>
              <th>操作</th>
            </tr>
          </thead>
          <tbody id="proxy-keys-tbody"></tbody>
        </table>
      </div>
    </div>

    <div class="card-panel">
      <div class="sec-kicker">客户端接入信息</div>
      <div class="kv-2col">
        <div class="field">
          <label>OpenAI Base URL</label>
          <div class="field-copy"><code id="pa-base-url">http://127.0.0.1:8000/v1</code><button type="button" class="btn" data-copy-el="pa-base-url">复制</button></div>
        </div>
        <div class="field">
          <label>模型名</label>
          <div class="field-copy"><code id="pa-model-name">DeepSeek-V4.1-Flash-1214</code><button type="button" class="btn" data-copy-el="pa-model-name">复制</button></div>
        </div>
      </div>
      <div class="kv-2col" style="margin-top:12px;">
        <div class="field">
          <label id="pa-rkey-lbl">生产 API Key（router.key）</label>
          <div class="field-copy"><code id="pa-rkey-mask">加载中…</code><button id="btn-copy-rkey" type="button" class="btn">复制完整 Key</button></div>
        </div>
        <div class="field">
          <label>当前活跃后端</label>
          <div class="field-copy"><code id="pa-active-mode">检测中…</code></div>
        </div>
      </div>
      <div id="proxy-sdk-box" class="code-snip" style="margin-top:12px;"></div>
    </div>
  </section>

  <!-- TAB 4: SERVER INFO -->
  <section id="tab-server" class="tab-pane">
    <div class="card-panel">
      <div class="sec-kicker">8× NVIDIA RTX PRO 5000 72GB BLACKWELL · 实时硬件遥测</div>
      <div class="sec-hint">数据来源：nvidia-smi · NUMA 0 (GPU 0–3 / 4+4 实例 A) / NUMA 1 (GPU 4–7 / 4+4 实例 B)</div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>GPU</th><th>NUMA 分组</th><th>型号</th><th class="mono">显存占用 (GiB)</th><th class="mono">利用率</th><th class="mono">功耗</th><th class="mono">温度</th><th class="mono">PCIe</th></tr></thead>
          <tbody id="srv-gpu-tbody"></tbody>
        </table>
      </div>
    </div>
    <div class="card-panel">
      <div class="sec-kicker">主机 CPU / NUMA 内存 / 4+4 集群路径</div>
      <div id="srv-host-grid" class="stat-grid-4"></div>
      <div id="srv-toolchain" class="table-wrap" style="margin-bottom:14px;"></div>
      <div class="kv-2col">
        <div>
          <div style="font-size:12.5px;font-weight:700;margin-bottom:6px;color:var(--muted);">存储 RAID 0 &amp; 活跃 tmux 会话</div>
          <div id="srv-disk-tmux" class="term-box" style="height:200px;">加载中…</div>
        </div>
        <div>
          <div style="font-size:12.5px;font-weight:700;margin-bottom:6px;color:var(--muted);">双路 EPYC 9K65 NUMA 拓扑</div>
          <div id="srv-numa" class="term-box" style="height:200px;">加载中…</div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 5: E2E SMOKE -->
  <section id="tab-e2e" class="tab-pane">
    <div class="card-panel">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
        <div>
          <div class="sec-kicker">DS4.1-1214 端到端冒烟测试工作台（直连 :8000 生产网关）</div>
          <div class="sec-hint" style="margin-bottom:0;">一键验证 /health、/v1/models、数学推理、两轮前缀粘滞路由命中与长文本 Needle 召回。</div>
        </div>
        <div id="e2e-btn-bar" style="display:flex;gap:6px;flex-wrap:wrap;">
          <button class="btn btn-primary" data-e2e-suite="all" type="button">▶ 运行全套 E2E</button>
          <button class="btn" data-e2e-suite="math" type="button">推理验收</button>
          <button class="btn" data-e2e-suite="sticky" type="button">两轮粘滞路由</button>
          <button class="btn" data-e2e-suite="niah" type="button">NIAH 召回</button>
        </div>
      </div>
      <div id="e2e-results" style="margin-top:14px;"></div>
    </div>
  </section>

  <!-- TAB 6: HANDOVER DOC -->
  <section id="tab-handover" class="tab-pane">
    <div class="card-panel">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;">
        <div>
          <div class="sec-kicker">XFlare DS4.1 测速报告与工程文档</div>
          <div id="ho-meta" class="sec-hint" style="margin-bottom:0;">正在从服务器读取文档目录…</div>
        </div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <button id="btn-ho-copy" class="btn" type="button">复制服务器路径</button>
          <a id="btn-ho-dl" class="btn btn-primary" href="/api/handover/download" style="text-decoration:none;display:inline-flex;align-items:center;">下载 .md</a>
          <button id="btn-ho-refresh" class="btn" type="button">刷新</button>
        </div>
      </div>
      <div id="ho-paths" class="ho-path-bar"></div>
      <div id="ho-files" class="ho-file-bar"></div>
      <div id="ho-msg" style="margin-top:6px;font-size:12px;color:var(--accent);font-weight:600;"></div>
    </div>
    <div class="card-panel">
      <div class="ho-layout">
        <aside id="ho-toc" class="ho-toc"><div class="ho-toc-title">目录导航</div></aside>
        <article id="ho-body" class="ho-md">正在加载文档内容…</article>
      </div>
    </div>
  </section>
</main>

<script>
let STATE = null;
let SELECTED_CARD = 'ds41-4x2';
let USER_PICKED = false;
let LOCAL_OPTS = {};
let CURRENT_HO_FILE = '';
let CURRENT_HO_PATH = '';
let ROUTER_KEY_CACHE = '';
let MON_PAUSED = false;

const esc = s => String(s ?? '').replace(/[&<>"'`]/g, c => ({
  '&': '&amp;',
  '<': '&lt;',
  '>': '&gt;',
  '"': '&quot;',
  "'": '&#39;',
  '`': '&#96;',
}[c]));
const fmtN = n => Number(n || 0).toLocaleString('zh-CN');

function formatHostForUrl(h) {
  const host = String(h || '127.0.0.1').trim() || '127.0.0.1';
  return (host.includes(':') && !host.startsWith('[')) ? `[${host}]` : host;
}

function resolveProxyBaseUrl(d) {
  const host = formatHostForUrl(window.location.hostname || '127.0.0.1');
  const port = (d && d.port) || 8000;
  const raw = String((d && d.base_url) || '').trim();
  if (raw && /^https?:\/\//i.test(raw)) {
    try {
      const u = new URL(raw);
      if (u.hostname && u.hostname !== '0.0.0.0' && u.hostname !== '127.0.0.1' && u.hostname !== 'localhost') {
        return raw.replace(/\/+$/, '');
      }
    } catch (_e) {}
  }
  return `http://${host}:${port}/v1`;
}

async function api(url, opts) {
  const r = await fetch(url, Object.assign({ cache: 'no-store' }, opts || {}));
  if (r.status === 401) { location.reload(); throw new Error('Unauthorized'); }
  return await r.json();
}

async function writeClip(val) {
  try { await navigator.clipboard.writeText(val); }
  catch (_e) {
    const t = document.createElement('textarea');
    t.value = val; t.style.position = 'fixed'; t.style.opacity = '0';
    document.body.appendChild(t); t.select(); document.execCommand('copy'); t.remove();
  }
}

document.querySelectorAll('[data-copy-el]').forEach(btn => {
  btn.onclick = async () => {
    const el = document.getElementById(btn.dataset.copyEl);
    if (!el) return;
    await writeClip(el.textContent.trim());
    const old = btn.textContent; btn.textContent = '已复制';
    setTimeout(() => { btn.textContent = old; }, 1200);
  };
});

const themeBtn = document.getElementById('theme-toggle');
function applyTheme(t) {
  document.documentElement.setAttribute('data-theme', t);
  themeBtn.textContent = t === 'dark' ? '切换浅色' : '切换深色';
  localStorage.setItem('xf_ds41_theme', t);
}
applyTheme(localStorage.getItem('xf_ds41_theme') || 'light');
themeBtn.onclick = () => applyTheme(document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark');
document.getElementById('btn-logout').onclick = async () => {
  await fetch('/auth/logout', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: '{}',
  });
  location.reload();
};

document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById('tab-' + btn.dataset.tab).classList.add('active');
    if (btn.dataset.tab === 'monitor') refreshMonitor();
    if (btn.dataset.tab === 'bench') refreshBench();
    if (btn.dataset.tab === 'proxy') refreshProxy();
    if (btn.dataset.tab === 'server') refreshServer();
    if (btn.dataset.tab === 'e2e') refreshE2E();
    if (btn.dataset.tab === 'handover') refreshHandover();
  };
});

function fmtUptime(sec) {
  const s = Math.floor(Number(sec || 0));
  const m = Math.floor(s / 60), rem = s % 60;
  return String(m).padStart(2, '0') + ':' + String(rem).padStart(2, '0');
}
function setActionMsg(text, isErr = false) {
  const el = document.getElementById('action-msg');
  el.textContent = text || '';
  el.classList.toggle('err', !!isErr);
}
function getSelectedCardObj() {
  if (!STATE || !STATE.cards || !STATE.cards.length) return null;
  return STATE.cards.find(x => x.id === SELECTED_CARD) || STATE.cards[0];
}
function getCardById(id) {
  if (!STATE || !STATE.cards) return null;
  return STATE.cards.find(x => x.id === id) || null;
}

function renderCards() {
  if (!STATE || !STATE.cards || !STATE.cards.length) return;
  const box = document.getElementById('model-cards-container');
  box.innerHTML = STATE.cards.map(c => {
    const isSel = c.id === SELECTED_CARD;
    const isRun = STATE.running_card === c.id;
    const isLoad = STATE.loading_card === c.id;
    let badge = '';
    if (isRun) badge = '<span class="mc-run">RUNNING</span>';
    else if (isLoad) badge = '<span class="mc-run loading">LOADING</span>';
    return `
      <div class="model-card ${isSel ? 'selected' : ''} ${isRun ? 'running' : ''}" data-card-id="${esc(c.id)}" title="${esc(c.arch)}">
        <div class="mc-top">
          <span class="mc-code">${esc(c.code)}</span>
          ${badge}
        </div>
        <div class="mc-name">${esc(c.title)}</div>
        <div class="mc-stat"><b>DEC</b><span>${esc(c.dec_summary)}</span></div>
        <div class="mc-stat"><b>PRE</b><span>${esc(c.pre_summary)}</span></div>
      </div>`;
  }).join('');

  box.querySelectorAll('.model-card').forEach(el => {
    el.onclick = async () => {
      const cid = el.dataset.cardId;
      SELECTED_CARD = cid;
      USER_PICKED = true;
      renderCards();
      renderParams();
      try {
        await api('/api/card/select', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ card_id: cid }),
        });
      } catch (_e) {}
    };
  });
}

function renderParams() {
  const c = getSelectedCardObj();
  if (!c) return;
  if (!LOCAL_OPTS[c.id]) LOCAL_OPTS[c.id] = Object.assign({}, (STATE.options && STATE.options[c.id]) || {});
  document.getElementById('p-title').textContent = c.title;
  document.getElementById('p-arch').textContent = c.arch;
  document.getElementById('p-hw').textContent = c.hw;

  const grid = document.getElementById('param-grid');
  grid.innerHTML = '';
  let diffCount = 0;
  (c.options || []).forEach(opt => {
    const val = String(LOCAL_OPTS[c.id][opt.key] ?? opt.default);
    const changed = val !== String(opt.default);
    if (changed) diffCount++;
    const f = document.createElement('div');
    f.className = 'field' + (changed ? ' changed' : '');
    const optsHtml = (opt.choices || []).map(ch => {
      const cv = String(ch.value);
      return `<option value="${esc(cv)}" ${cv === val ? 'selected' : ''}>${esc(ch.label)}</option>`;
    }).join('');
    f.innerHTML = `<label>${esc(opt.label)}</label><select data-key="${esc(opt.key)}">${optsHtml}</select>` +
      (changed ? '<div class="diff-tag">已改动 · 非默认推荐</div>' : '');
    f.querySelector('select').onchange = async (e) => {
      LOCAL_OPTS[c.id][opt.key] = e.target.value;
      renderParams();
      try {
        await api('/api/card/options', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ card_id: c.id, options: LOCAL_OPTS[c.id] }),
        });
        setActionMsg('参数已保存（点击下方启动/切换生效）');
      } catch (err) {
        setActionMsg('保存参数失败: ' + err.message, true);
      }
    };
    grid.appendChild(f);
  });

  const noteItems = (c.notes || []).map(n => `<li>${esc(n)}</li>`);
  if (diffCount > 0) noteItems.push(`<li><span class="warn-txt">当前有 ${diffCount} 项参数不同于默认推荐档位</span></li>`);
  document.getElementById('notes-box').innerHTML = `<ul>${noteItems.join('')}</ul>`;

  const btn = document.getElementById('btn-launch');
  if (STATE.running_card === c.id) {
    btn.textContent = `重启 · ${c.tag}（应用参数）`;
  } else if (STATE.running_card && STATE.running_card !== c.id) {
    btn.textContent = `切换并拉起 · ${c.tag}`;
  } else if (STATE.loading_card === c.id) {
    btn.textContent = `拉起中 · ${c.tag}…`;
  } else {
    btn.textContent = `启动 · ${c.tag}`;
  }
}

function renderTelemetry() {
  if (!STATE) return;
  const rc = getCardById(STATE.running_card) || getCardById(STATE.loading_card) || getSelectedCardObj();
  const isOnline = !!STATE.backend_ready;
  const isBooting = !!STATE.backend_alive && !isOnline;

  const topPill = document.getElementById('top-status-pill');
  const topText = document.getElementById('top-status-text');
  const headPill = document.getElementById('head-status-pill');
  const headText = document.getElementById('head-status-text');
  const cls = isOnline ? 'pill online' : (isBooting ? 'pill starting' : 'pill');
  topPill.className = cls;
  headPill.className = cls;

  if (isOnline && rc) {
    topText.textContent = `${rc.tag} · ONLINE :${STATE.proxy_port}`;
    headText.textContent = `ONLINE · ${rc.title} · ${fmtUptime(STATE.uptime_s)}`;
  } else if (isBooting && rc) {
    topText.textContent = `${rc.tag} · LOADING`;
    headText.textContent = `LOADING · ${STATE.stage_msg}`;
  } else {
    topText.textContent = `离线 · :${STATE.proxy_port} ${STATE.proxy_ready ? 'ON' : 'OFF'}`;
    headText.textContent = `OFFLINE · 8×RTX PRO 5000 空闲`;
  }

  const rs = STATE.router_summary || {};
  const rb = document.getElementById('rt-badge');
  rb.textContent = rs.online ? (rs.backend_online ? 'ONLINE' : '等待后端') : 'OFFLINE';
  rb.className = 'rt-badge' + (rs.online && rs.backend_online ? ' ok' : '');
  document.getElementById('rt-ports').textContent = (rs.healthy_ports && rs.healthy_ports.length) ? rs.healthy_ports.join(', ') : '无';
  document.getElementById('rt-sticky').textContent = `${rs.sticky_hit_rate_pct ?? 0}% (${rs.hits ?? 0}H / ${rs.misses ?? 0}M)`;
  document.getElementById('rt-lru').textContent = `${fmtN(rs.lru_size)} / ${rs.inflight ?? 0} req`;
  document.getElementById('rt-exempt').textContent = rs.skew_exempt_tokens ? `${fmtN(rs.skew_exempt_tokens)} tok` : '关闭';
  document.getElementById('rt-auth').textContent = rs.auth_enabled ? '已启用 (Bearer)' : '未启用';

  const arc = document.getElementById('ring-arc');
  const circ = 314.16;
  let pct = 0, ringBig = 'OFF', ringSub = 'IDLE', ringColor = 'var(--border)';
  if (isOnline) { pct = 100; ringBig = rc ? rc.tag.split('-')[0] : 'ON'; ringSub = 'READY'; ringColor = 'var(--emerald)'; }
  else if (isBooting) { pct = 48; ringBig = 'BOOT'; ringSub = 'LOADING'; ringColor = 'var(--accent)'; }
  arc.style.strokeDashoffset = String(circ * (1 - pct / 100));
  arc.style.stroke = ringColor;
  document.getElementById('ring-big').textContent = ringBig;
  document.getElementById('ring-sub').textContent = ringSub;

  document.getElementById('stage-pills').innerHTML = (STATE.stages || []).map(s =>
    `<span class="st-pill ${esc(s.state)}">${esc(s.name)}</span>`
  ).join('');

  const m = STATE.metrics || {};
  const liveDec = m.live_decode_tps;
  document.getElementById('kpi-kv').textContent = (liveDec && liveDec > 0.5) ? `${liveDec} t/s` : (m.total_kv_m != null ? `${m.total_kv_m}M` : '--');
  document.getElementById('kpi-acc').textContent = m.avg_accept != null ? `${m.avg_accept}` : '--';
  const pend = Number(m.pending || 0);
  const inf = Number(m.inflight || 0);
  document.getElementById('kpi-run').textContent = pend > 0 ? `${inf} (+${pend}排)` : String(inf);
  const nb = document.getElementById('nav-mon-badge');
  if (nb) {
    nb.textContent = pend > 0 ? `${inf} / ${pend}排` : String(inf);
    nb.className = 'mon-badge' + (pend > 0 ? ' warn' : (inf > 0 ? ' hot' : ''));
  }

  const gpus = STATE.gpus || [];
  let usedMib = 0, totMib = 0, utilSum = 0, pwrSum = 0;
  gpus.forEach(g => { usedMib += Number(g.mem_used_mib || 0); totMib += Number(g.mem_total_mib || 0); utilSum += Number(g.util_pct || 0); pwrSum += Number(g.power_w || 0); });
  const usedGib = (usedMib / 1024).toFixed(1);
  const totGib = totMib > 0 ? (totMib / 1024).toFixed(1) : '573.6';
  const ratio = totMib > 0 ? Math.min(100, (usedMib / totMib) * 100) : 0;
  const avgUtil = gpus.length ? Math.round(utilSum / gpus.length) : 0;
  document.getElementById('hbm-summary').textContent = `NVIDIA RTX PRO 5000 ×${gpus.length || 8} · 显存 ${usedGib} / ${totGib} GiB`;
  document.getElementById('hbm-pwr').textContent = `利用率 ${avgUtil}% · ${Math.round(pwrSum)} W`;
  document.getElementById('hbm-fill').style.width = ratio.toFixed(1) + '%';

  const host = formatHostForUrl(window.location.hostname || '127.0.0.1');
  document.getElementById('ep-text').textContent = `http://${host}:${STATE.proxy_port}/v1 · DeepSeek-V4.1-Flash-1214`;
  document.getElementById('ep-tag').textContent = rc ? rc.tag : 'DS4.1';
  document.getElementById('load-meta').textContent = STATE.stage_msg || '等待启动…';

  if (STATE.last_error) setActionMsg(STATE.last_error, true);

  const term = document.getElementById('term-box');
  const logTxt = (STATE.logs || []).join('\n') || '等待引擎日志…';
  const atBottom = term.scrollHeight - term.scrollTop - term.clientHeight < 40;
  term.textContent = logTxt;
  if (atBottom) term.scrollTop = term.scrollHeight;
}

async function refreshLaunchpad() {
  try {
    const st = await api('/api/launchpad');
    STATE = st;
    if (!USER_PICKED) {
      SELECTED_CARD = st.running_card || st.loading_card || st.active_card || (st.cards && st.cards[0] && st.cards[0].id) || 'ds41-4x2';
    }
    (st.cards || []).forEach(c => {
      if (!LOCAL_OPTS[c.id]) LOCAL_OPTS[c.id] = Object.assign({}, (st.options && st.options[c.id]) || {});
    });
    renderCards();
    renderParams();
    renderTelemetry();
  } catch (e) { console.error(e); }
}

document.getElementById('btn-launch').onclick = async () => {
  const c = getSelectedCardObj();
  if (!c) return;
  if (STATE && STATE.running_card && STATE.running_card !== c.id) {
    const runningObj = getCardById(STATE.running_card);
    if (!confirm(`当前「${runningObj ? runningObj.title : STATE.running_card}」正在运行。\n确认停止当前模式并切换到「${c.title}」吗？`)) return;
  } else if (STATE && STATE.running_card === c.id) {
    if (!confirm(`确认重启「${c.title}」以应用当前参数吗？（重启期间 :8000 会中断约 2–3 分钟）`)) return;
  }
  setActionMsg(`正在保存参数并启动 ${c.title}…`);
  try {
    if (LOCAL_OPTS[c.id]) {
      await api('/api/card/options', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ card_id: c.id, options: LOCAL_OPTS[c.id] }),
      });
    }
    const res = await api('/api/backend/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ card_id: c.id }),
    });
    if (!res.ok) setActionMsg(res.error || '启动被阻止', true);
    else setActionMsg(`已发送切换/启动指令 (${c.tag})，请观察右侧遥测与日志（预计 ~2.5–3.5 分钟就绪）`);
    await refreshLaunchpad();
  } catch (e) { setActionMsg('启动失败: ' + e.message, true); }
};

document.getElementById('btn-abort').onclick = async () => {
  if (!confirm('确认停止当前正在运行的推理后端与 :8000 路由？')) return;
  setActionMsg('正在优雅停止推理后端…');
  await api('/api/backend/stop', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
  setActionMsg('已发送停止指令');
  await refreshLaunchpad();
};

document.getElementById('btn-reset').onclick = async () => {
  const c = getSelectedCardObj();
  if (!c) return;
  await api('/api/card/reset', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ card_id: c.id }),
  });
  delete LOCAL_OPTS[c.id];
  setActionMsg(`已恢复「${c.tag}」默认推荐参数`);
  await refreshLaunchpad();
};

// TAB 1.5: LIVE THROUGHPUT & QUEUE MONITOR
function renderDualLineSvg(hist, s1, s2, s3) {
  const W = 620, H = 195, pl = 48, pr = 46, pt = 14, pb = 24;
  const cw = W - pl - pr, ch = H - pt - pb;
  if (!hist || hist.length < 2) {
    return `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}"><text x="${W/2}" y="${H/2}" text-anchor="middle" fill="var(--muted)" font-size="12">等待采集至少 2 个采样点…</text></svg>`;
  }
  const n = hist.length;
  const v1 = hist.map(p => Number(p[s1.key] || 0));
  const v2 = hist.map(p => Number(p[s2.key] || 0));
  const v3 = s3 ? hist.map(p => Number(p[s3.key] || 0)) : null;
  const maxL = s1.fixedMax || Math.max(s1.minMax || 10, ...v1, ...(s2.sameAxis ? v2 : [])) * 1.15;
  const maxR = s3 ? (s3.fixedMax || 100) : (s2.sameAxis ? maxL : Math.max(s2.minMax || 100, ...v2) * 1.15);
  const xAt = i => pl + (i / (n - 1)) * cw;
  const yL = v => pt + ch - Math.min(1, v / maxL) * ch;
  const yR = v => pt + ch - Math.min(1, v / maxR) * ch;
  const pathOf = (arr, yFn) => arr.map((v, i) => `${i === 0 ? 'M' : 'L'}${xAt(i).toFixed(1)},${yFn(v).toFixed(1)}`).join(' ');
  const areaOf = (arr, yFn) => pathOf(arr, yFn) + ` L${xAt(n-1).toFixed(1)},${(pt+ch).toFixed(1)} L${xAt(0).toFixed(1)},${(pt+ch).toFixed(1)} Z`;

  let out = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" style="display:block;font-family:var(--font-mono)">`;
  [0, 0.25, 0.5, 0.75, 1].forEach(f => {
    const y = pt + ch * (1 - f);
    out += `<line x1="${pl}" y1="${y.toFixed(1)}" x2="${W-pr}" y2="${y.toFixed(1)}" stroke="var(--border)" stroke-dasharray="2,3"/>`;
    const lv = maxL * f;
    out += `<text x="${pl-5}" y="${(y+3.5).toFixed(1)}" text-anchor="end" fill="${s1.color}" font-size="9.5">${lv >= 1000 ? (lv/1000).toFixed(1)+'k' : Math.round(lv)}</text>`;
    const rv = maxR * f;
    const rCol = s3 ? s3.color : s2.color;
    out += `<text x="${W-pr+5}" y="${(y+3.5).toFixed(1)}" text-anchor="start" fill="${rCol}" font-size="9.5">${s3 ? Math.round(rv)+'%' : (rv >= 1000 ? (rv/1000).toFixed(1)+'k' : Math.round(rv))}</text>`;
  });
  out += `<path d="${areaOf(v1, yL)}" fill="${s1.color}" fill-opacity="0.10"/>`;
  out += `<path d="${pathOf(v1, yL)}" fill="none" stroke="${s1.color}" stroke-width="2.2"/>`;
  out += `<path d="${pathOf(v2, s2.sameAxis ? yL : yR)}" fill="none" stroke="${s2.color}" stroke-width="2"/>`;
  if (s3 && v3) {
    out += `<path d="${pathOf(v3, yR)}" fill="none" stroke="${s3.color}" stroke-width="1.6" stroke-dasharray="4,3"/>`;
  }
  const idxs = [0, Math.floor((n - 1) / 2), n - 1];
  idxs.forEach(i => {
    out += `<text x="${xAt(i).toFixed(1)}" y="${H-6}" text-anchor="middle" fill="var(--muted)" font-size="9.5">${esc(hist[i].label || '')}</text>`;
  });
  out += `</svg>`;
  return out;
}

async function refreshMonitor() {
  if (MON_PAUSED) return;
  try {
    const d = await api('/api/monitor');
    const lv = d.live || {}, pk = d.peaks || {}, q = d.queue || {}, kv = d.kv || {}, z = d.zkv1 || {}, rec = d.recording || {};
    const nb = document.getElementById('nav-mon-badge');
    if (nb) {
      nb.textContent = q.pending > 0 ? `${q.active} / ${q.pending}排` : String(q.active || 0);
      nb.className = 'mon-badge' + (q.pending > 0 ? ' warn' : (q.active > 0 ? ' hot' : ''));
    }
    const mins = ((rec.points || 0) * (rec.interval_s || 2) / 60).toFixed(1);
    document.getElementById('mon-sub').textContent =
      `当前模式：${d.running_label || 'OFFLINE'} · 采样时间 ${d.timestamp || '—'} · 已自动落盘 ${fmtN(rec.points || 0)} 点（约 ${mins} 分钟）→ ${rec.path || ''}`;

    const pendStyle = q.pending > 0 ? 'color:var(--danger);' : 'color:var(--emerald-text);';
    const preStyle = q.preemptions > 0 ? 'color:var(--danger);font-weight:800;' : '';
    document.getElementById('mon-hero-kpis').innerHTML = [
      ['实时 Decode 吞吐', `${fmtN(lv.decode_tps)} tok/s`, `峰值 ${fmtN(pk.decode_tps)} · 近1分 ${fmtN(lv.decode_1m_tps)} · 单流 ${lv.per_req_tps || 0}`, ''],
      ['实时 Prefill 吞吐', `${fmtN(lv.prefill_tps)} tok/s`, `峰值 ${fmtN(pk.prefill_tps)} · 缓存复用 ${fmtN(lv.reused_tps)} t/s`, ''],
      ['正在推理 / 排队', `${q.active || 0} / ${q.pending || 0} 排`, `槽位 ${q.active || 0}/${q.total_slots || 0} · 空闲 ${q.free_slots || 0} · 峰排 ${Math.round(pk.pending_reqs || 0)}`, pendStyle],
      ['DSpark 接受 / 步耗', lv.live_accept != null ? `${lv.live_accept} tok` : '—', `步耗 ${lv.step_ms != null ? lv.step_ms + ' ms' : '—'} · 前缀命中 ${lv.cache_hit_pct ?? 0}%`, ''],
      ['纯显存 KV 水位', `${kv.used_pct ?? 0}%`, `活跃 ${kv.active_m ?? 0}M · 快照 ${kv.snap_m ?? 0}M · 缓存 ${kv.cached_m ?? 0}M / ${kv.total_m ?? 0}M`, ''],
      ['8 卡功耗 / 利用率', `${Math.round(lv.gpu_power_w || 0)} W`, `峰 ${Math.round(pk.power_w || 0)}W · 均 ${lv.gpu_util_pct ?? 0}% · 最高 ${lv.gpu_max_temp_c ?? 0}°C`, ''],
    ].map(([l, v, sub, st]) =>
      `<div class="stat-tile"><div class="lbl">${esc(l)}</div><div class="val" style="font-size:18px;${st}">${esc(v)}</div><div class="sub">${esc(sub)}</div></div>`
    ).join('');

    const hist = d.history || [];
    document.getElementById('mon-chart-tps').innerHTML = renderDualLineSvg(
      hist,
      { key: 'decode_tps', color: '#2563eb', minMax: 100 },
      { key: 'prefill_tps', color: '#10b981', minMax: 2000 },
      null
    );
    document.getElementById('mon-chart-queue').innerHTML = renderDualLineSvg(
      hist,
      { key: 'active', color: '#2563eb', minMax: 4 },
      { key: 'pending', color: '#ef4444', sameAxis: true },
      { key: 'kv_used_pct', color: '#8b5cf6', fixedMax: 100 }
    );

    const nodes = d.nodes || [];
    document.getElementById('mon-nodes-tbody').innerHTML = nodes.length ? nodes.map(n => {
      if (!n.online) return `<tr><td><strong>${esc(n.label)}</strong></td><td style="color:var(--danger);font-weight:700;">离线</td><td colspan="9">—</td></tr>`;
      const pCls = n.pending > 0 ? 'color:var(--danger);font-weight:800;' : 'color:var(--emerald-text);';
      const prCls = (n.failed > 0 || n.preemptions > 0) ? 'color:var(--danger);font-weight:700;' : '';
      return `<tr>
        <td><strong>${esc(n.label)}</strong></td>
        <td style="color:var(--emerald-text);font-weight:700;">ONLINE</td>
        <td class="mono"><strong>${n.active}</strong> / ${n.max_slots} (空${n.free_slots})</td>
        <td class="mono" style="${pCls}">${n.pending}</td>
        <td class="mono">${n.http_inflight} / ${n.router_inflight}</td>
        <td class="mono" style="color:var(--accent);font-weight:700;">${fmtN(n.decode_tps)} t/s</td>
        <td class="mono">${fmtN(n.prefill_tps)} t/s</td>
        <td class="mono">${n.per_req_tps} t/s</td>
        <td class="mono">${n.live_accept ?? '—'} / ${n.step_ms != null ? n.step_ms + 'ms' : '—'}</td>
        <td class="mono">${n.kv_used_pct}% (活${n.kv_active_m}+快${n.kv_snap_m ?? 0}+缓${n.kv_cached_m}/${n.kv_total_m}M)</td>
        <td class="mono" style="${prCls}">${fmtN(n.completed)} / ${n.failed} / ${n.preemptions}</td>
      </tr>`;
    }).join('') : '<tr><td colspan="11" style="text-align:center;color:var(--muted);">当前无在线推理节点</td></tr>';

    document.getElementById('mon-lifecycle-grid').innerHTML = [
      ['接纳 / 完成 / 取消', `${fmtN(q.admitted)} / ${fmtN(q.completed)} / ${fmtN(q.cancelled)}`],
      ['失败 / 抢占驱逐 / 截断', `${q.failed || 0} / ${q.preemptions || 0} / ${q.budget_cuts || 0}`],
      ['累计生成 Output', `${fmtN(q.gen_tokens_total)} tok`],
      ['累计冷预填 Prefill', `${fmtN(q.prefill_tokens_total)} tok`],
      ['累计前缀缓存复用', `${fmtN(q.reused_tokens_total)} tok`],
      [':8000 粘滞 / 回退 / 视觉图', `${q.router_sticky_pct ?? 0}% (${q.router_hits || 0}H/${q.router_misses || 0}M) · 回退${q.router_overload_fallbacks || 0} · 图${q.images_decoded || 0}`],
    ].map(([k, v]) => `<div class="kv-meta"><div class="k">${esc(k)}</div><div class="v" style="${k.includes('抢占') ? preStyle : ''}">${esc(v)}</div></div>`).join('');

    document.getElementById('mon-kv-lbl').textContent = `纯显存 KV 池（总 ${kv.total_m ?? 0}M · 快照槽 ${fmtN(kv.snap_used || 0)}/${fmtN(kv.snap_cap || 0)} · 驱逐 ${kv.snap_evictions || 0}）`;
    document.getElementById('mon-kv-pct').textContent = `${kv.used_pct ?? 0}%`;
    const _aPct = Math.min(100, kv.active_pct || 0);
    const _sPct = Math.min(100 - _aPct, kv.snap_pct || 0);
    const _cPct = Math.min(100 - _aPct - _sPct, kv.cached_pct || 0);
    document.getElementById('mon-kv-seg-active').style.width = `${_aPct}%`;
    const _snapEl = document.getElementById('mon-kv-seg-snap');
    if (_snapEl) _snapEl.style.width = `${_sPct}%`;
    document.getElementById('mon-kv-seg-cached').style.width = `${_cPct}%`;

    document.getElementById('mon-zkv1-grid').innerHTML = [
      ['ZKV1 内存占用 / 槽位', `${z.mem_gib ?? 0} GiB · ${fmtN(z.slots_used || 0)}/${fmtN(z.slots_total || 0)}`],
      ['ZKV1 无损压缩比 / CRC错', `${z.ratio != null ? z.ratio + '×' : '—'} · 错 ${z.crc_fails || 0}`],
      ['卸载检查点 / 总流量', `${fmtN(z.stored_total || 0)} 次 · ${z.bytes_out_gib ?? 0} GiB`],
      ['DDR5 回载命中 / 总回载', `${fmtN(z.dram_restores || 0)} 次 (${fmtN(z.hits_total || 0)}H) · ${z.bytes_in_gib ?? 0} GiB`],
      ['卸载 / 回载带宽', `出 ${z.out_gbps ?? 0} GB/s · 入 ${z.in_gbps ?? 0} GB/s`],
      ['后台队列 (出在途 / 入等待)', `${z.outbound_inflight || 0} / ${z.inbound_waiting || 0}`],
    ].map(([k, v]) => `<div class="kv-meta"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div></div>`).join('');

    const depths = d.spec_depth || [];
    document.getElementById('mon-depth-bars').innerHTML = depths.length ? depths.map(x => `
      <div class="depth-row">
        <strong>Depth ${x.depth}</strong>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, x.rate_pct)}%"></div></div>
        <span class="mono" style="text-align:right;">${x.rate_pct}% (${fmtN(x.accepted)}/${fmtN(x.offered)})</span>
      </div>`).join('') : '<div class="sec-hint" style="margin:4px 0 8px;">暂无投机采样数据</div>';

    document.getElementById('mon-gpu-grid').innerHTML = (d.gpus || []).map(g => `
      <div class="gpu-mini">
        <div class="gpu-mini-top"><span>GPU #${g.index} <small style="color:var(--muted);font-weight:600;">N${g.index < 4 ? 0 : 1}</small></span><span>${Math.round(g.util_pct)}%</span></div>
        <div class="bar-track" style="height:6px;"><div class="bar-fill" style="width:${Math.min(100, g.util_pct)}%"></div></div>
        <div class="gpu-mini-meta"><span>${(g.mem_used_mib/1024).toFixed(1)}G</span><span>${Math.round(g.power_w)}W</span><span>${Math.round(g.temp_c)}°C</span></div>
      </div>`).join('');
  } catch (e) { console.error(e); }
}

document.getElementById('btn-mon-pause').onclick = () => {
  MON_PAUSED = !MON_PAUSED;
  document.getElementById('btn-mon-pause').textContent = MON_PAUSED ? '继续刷新' : '暂停刷新';
  document.getElementById('mon-live-text').textContent = MON_PAUSED ? 'PAUSED' : 'LIVE · 2s';
  document.getElementById('mon-live-pill').className = 'pill ' + (MON_PAUSED ? '' : 'online');
  if (!MON_PAUSED) refreshMonitor();
};
document.getElementById('btn-mon-reset').onclick = async () => {
  await api('/api/monitor/reset', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
  refreshMonitor();
};

// TAB 2: BENCH & 48-CELL COMPARISON
async function refreshBench() {
  try {
    const d = await api('/api/bench');
    const last = d.state.last;
    document.getElementById('bench-kpis').innerHTML = [
      ['测速状态', d.state.running ? '运行中…' : (last ? `${last.ok_count}/${last.total_count} 成功` : '就绪'), '流式端到端'],
      ['平均 TTFT', last && last.avg_ttft_s != null ? `${last.avg_ttft_s} s` : '—', '首 token 延迟'],
      ['单流 Decode', last ? `${last.mean_decode_tps} tok/s` : '—', '每路平均速率'],
      ['并发聚合吞吐', last ? `${last.agg_tps} tok/s` : '—', '整机总输出速率'],
    ].map(([l, v, sub]) => `<div class="stat-tile"><div class="lbl">${esc(l)}</div><div class="val">${esc(v)}</div><div class="sub">${esc(sub)}</div></div>`).join('');
    if (last) document.getElementById('bench-preview').textContent = `[${last.timestamp}] C=${last.concurrency} max_tok=${last.max_tokens}\n${last.preview || ''}`;

    const mx = d.matrix || {};
    document.getElementById('ds41-matrix-sub').textContent = `${mx.model || ''} · ${mx.note || ''}`;
    let html = `<table class="mtx-table"><thead><tr><th>测试维度</th><th>TP1 (1×GPU)</th><th>TP2 (2×GPU · 本机实测)</th><th>TP4 (4×GPU)</th><th>TP4+4 (8×GPU 双实例)</th></tr></thead><tbody>`;
    (mx.summary_rows || []).forEach(r => {
      html += `<tr><td><strong>${esc(r.metric)}</strong></td><td class="mono">${esc(r.tp1)}</td><td class="mono win">${esc(r.tp2)}</td><td class="mono">${esc(r.tp4)}</td><td class="mono">${esc(r.c4x2)}</td></tr>`;
    });
    html += '</tbody></table>';
    if (mx.tp2_cells && Object.keys(mx.tp2_cells).length) {
      html += `<div class="sec-hint" style="margin:14px 0 6px;">本机 TP2 旗舰版 (S=114 · 10.84M KV + 200G ZKV1) 全 20 格明细（格式：冷预填 / D_ov tok/s）：</div>`;
      html += `<table class="mtx-table"><thead><tr><th>上下文 \\ 并发</th>`;
      (mx.tp2_concs || []).forEach(c => { html += `<th>C=${c}</th>`; });
      html += '</tr></thead><tbody>';
      (mx.tp2_contexts || []).forEach(ctx => {
        html += `<tr><td><strong>${esc(ctx)}</strong></td>`;
        (mx.tp2_concs || []).forEach(c => {
          const cell = mx.tp2_cells[`${ctx}x${c}`];
          html += cell ? `<td class="mono">${Number(cell.p).toLocaleString()} / <strong>${cell.d_ov.toFixed(1)}</strong></td>` : `<td>—</td>`;
        });
        html += '</tr>';
      });
      html += '</tbody></table>';
    }
    document.getElementById('ds41-matrix-wrap').innerHTML = html;

    document.getElementById('hw-roofline-table').innerHTML = `<table>
      <thead><tr><th>硬件子系统 / 实测项目</th><th>本机实测指标</th><th>工程含义与参考说明</th></tr></thead>
      <tbody>${(d.hardware.metrics || []).map(m =>
        `<tr><td><strong>${esc(m.item)}</strong></td><td class="mono" style="color:var(--accent);font-weight:700;">${esc(m.measured)}</td><td>${esc(m.note)}</td></tr>`
      ).join('')}</tbody></table>`;
  } catch (e) { console.error(e); }
}

document.getElementById('btn-run-bench').onclick = async () => {
  const res = await api('/api/bench/run', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      concurrency: Number(document.getElementById('b-conc').value),
      max_tokens: Number(document.getElementById('b-maxtok').value),
      prompt_chars: Number(document.getElementById('b-pchars').value),
    }),
  });
  if (!res.ok) alert(res.error || '启动失败');
  setTimeout(refreshBench, 900);
};

// TAB 3: :8000 ROUTER
let PROXY_KEYS_MAP = {};
let LAST_CREATED_KEY = '';
let LAST_BASE_URL = 'http://127.0.0.1:8000/v1';
let LAST_MODEL_NAME = 'DeepSeek-V4.1-Flash-1214';

function fmtTs(ts) {
  const n = Number(ts || 0);
  if (!n) return '系统内置';
  const d = new Date(n * 1000);
  const pad = v => String(v).padStart(2, '0');
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

function setKeyMsg(text, isErr = false) {
  const el = document.getElementById('key-action-msg');
  if (!el) return;
  el.textContent = text || '';
  el.classList.toggle('err', !!isErr);
}

function renderProxyKeys(keys) {
  PROXY_KEYS_MAP = {};
  const now = Date.now() / 1000;
  const tbody = document.getElementById('proxy-keys-tbody');
  if (!tbody) return;
  tbody.innerHTML = (keys || []).map(k => {
    if (k.key) PROXY_KEYS_MAP[k.id] = k.key;
    const isMaster = !!k.master || k.id === 'master';
    const exp = Number(k.expires_at || 0);
    const expired = exp > 0 && now >= exp;
    const badge = isMaster
      ? '<span class="key-badge-master">主 Key · 不可删</span>'
      : (expired ? '<span class="key-badge-exp">已过期</span>' : '<span class="key-badge-sub">测试 Key</span>');
    const expText = isMaster ? '永久（主 Key）' : (exp > 0 ? fmtTs(exp) : '永久有效');
    const delBtn = isMaster
      ? '<button type="button" class="btn btn-sm" disabled title="系统主 Key 受保护，不可删除">🔒 受保护</button>'
      : `<button type="button" class="btn btn-sm btn-danger" data-action="delete-key" data-key-id="${esc(k.id)}" data-key-name="${esc(k.name)}">删除</button>`;
    return `<tr>
      <td><strong>${esc(k.name)}</strong>${badge}</td>
      <td class="mono">${esc(k.masked_key)}</td>
      <td class="mono">${esc(fmtTs(k.created_at))}</td>
      <td class="mono" style="${expired ? 'color:var(--danger);font-weight:700;' : ''}">${esc(expText)}</td>
      <td style="display:flex;gap:6px;flex-wrap:wrap;">
        <button type="button" class="btn btn-sm" data-action="copy-key" data-key-id="${esc(k.id)}">复制 Key</button>
        ${delBtn}
      </td>
    </tr>`;
  }).join('');
}

document.getElementById('proxy-keys-tbody').addEventListener('click', (ev) => {
  const btn = ev.target.closest('button[data-action]');
  if (!btn) return;
  if (btn.dataset.action === 'copy-key') {
    copyProxyKey(btn.dataset.keyId, btn);
  } else if (btn.dataset.action === 'delete-key') {
    deleteProxyKey(btn.dataset.keyId, btn.dataset.keyName);
  }
});

async function copyProxyKey(kid, btn) {
  const val = PROXY_KEYS_MAP[kid];
  if (!val) return;
  await writeClip(val);
  if (btn) {
    const old = btn.textContent;
    btn.textContent = '已复制';
    setTimeout(() => { btn.textContent = old; }, 1200);
  }
}

async function deleteProxyKey(kid, name) {
  if (kid === 'master') {
    setKeyMsg('系统主 Key 不能删除', true);
    return;
  }
  if (!confirm(`确认删除测试 Key「${name}」吗？删除后 :8000 网关将立即吊销该 Key。`)) return;
  try {
    const res = await api('/api/proxy/keys/delete', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id: kid }),
    });
    if (!res.ok) {
      setKeyMsg(res.error || '删除失败', true);
      return;
    }
    setKeyMsg(`已删除测试 Key「${name}」（:8000 网关已立即失效）`);
    renderProxyKeys(res.keys || []);
    refreshProxy();
  } catch (e) {
    setKeyMsg('删除失败: ' + e.message, true);
  }
}

async function refreshProxy() {
  try {
    const d = await api('/api/proxy');
    const p = d.proxy || {};
    ROUTER_KEY_CACHE = d.router_key || '';
    const ps = document.getElementById('pa-proxy-state');
    ps.textContent = p.online ? '在线' : '离线';
    ps.style.color = p.online ? 'var(--emerald)' : 'var(--danger)';
    document.getElementById('pa-backend-lbl').textContent = `推理后端 · ${p.backend || '无'}`;
    const bs = document.getElementById('pa-backend-state');
    bs.textContent = p.backend_healthy ? '在线' : '离线';
    bs.style.color = p.backend_healthy ? 'var(--emerald)' : 'var(--danger)';
    document.getElementById('pa-sticky-rate').textContent = `${p.sticky_hit_rate_pct ?? 0}%`;
    document.getElementById('pa-hits-misses').textContent = `${p.hits ?? 0} / ${p.misses ?? 0}`;
    document.getElementById('pa-lru-inf').textContent = `${fmtN(p.lru_size)} / ${p.inflight ?? 0}`;
    const baseUrl = resolveProxyBaseUrl(d);
    LAST_BASE_URL = baseUrl;
    LAST_MODEL_NAME = d.model || 'DeepSeek-V4.1-Flash-1214';
    document.getElementById('pa-base-url').textContent = baseUrl;
    document.getElementById('pa-model-name').textContent = LAST_MODEL_NAME;
    if (p.router_key_file) {
      document.getElementById('pa-rkey-lbl').textContent = `生产 API Key（${p.router_key_file}）`;
    }
    document.getElementById('pa-rkey-mask').textContent = p.router_key_masked || '未配置';
    document.getElementById('pa-active-mode').textContent = `${d.running_card || 'OFFLINE'} (${p.backend || '—'})`;
    renderProxyKeys(d.keys || []);
    document.getElementById('proxy-sdk-box').textContent =
`curl -s ${baseUrl}/chat/completions \\
  -H "Authorization: Bearer <router.key>" \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "${LAST_MODEL_NAME}",
    "messages": [{"role": "user", "content": "Hello DeepSeek-V4.1-Flash-1214!"}],
    "stream": true
  }'`;
  } catch (e) { console.error(e); }
}

document.getElementById('btn-create-key').onclick = async () => {
  const nameInput = document.getElementById('k-name');
  const daysSelect = document.getElementById('k-days');
  const btn = document.getElementById('btn-create-key');
  btn.disabled = true;
  try {
    const res = await api('/api/proxy/keys/create', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: nameInput.value.trim(), days: Number(daysSelect.value || 0) }),
    });
    if (!res.ok) {
      setKeyMsg(res.error || '创建失败', true);
      return;
    }
    const c = res.created || {};
    LAST_CREATED_KEY = c.key || '';
    nameInput.value = '';
    document.getElementById('key-created-title').textContent = `已创建测试 Key「${c.name || ''}」（:8000 即刻可用）`;
    document.getElementById('key-created-val').textContent = LAST_CREATED_KEY;
    document.getElementById('key-created-banner').classList.add('show');
    setKeyMsg(`已创建测试 Key「${c.name || ''}」`);
    renderProxyKeys(res.keys || []);
    refreshProxy();
  } catch (e) {
    setKeyMsg('创建失败: ' + e.message, true);
  } finally {
    btn.disabled = false;
  }
};

document.getElementById('btn-copy-new-key').onclick = async () => {
  if (!LAST_CREATED_KEY) return;
  await writeClip(LAST_CREATED_KEY);
  const b = document.getElementById('btn-copy-new-key');
  b.textContent = '已复制';
  setTimeout(() => { b.textContent = '复制 Key'; }, 1200);
};

document.getElementById('btn-copy-new-curl').onclick = async () => {
  if (!LAST_CREATED_KEY) return;
  const cmd = `curl -s ${LAST_BASE_URL}/chat/completions -H "Authorization: Bearer ${LAST_CREATED_KEY}" -H "Content-Type: application/json" -d '{"model":"${LAST_MODEL_NAME}","messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'`;
  await writeClip(cmd);
  const b = document.getElementById('btn-copy-new-curl');
  b.textContent = '已复制 curl';
  setTimeout(() => { b.textContent = '复制 curl'; }, 1200);
};

document.getElementById('btn-copy-rkey').onclick = async () => {
  if (!ROUTER_KEY_CACHE) return;
  await writeClip(ROUTER_KEY_CACHE);
  const b = document.getElementById('btn-copy-rkey');
  b.textContent = '已复制';
  setTimeout(() => { b.textContent = '复制完整 Key'; }, 1400);
};
document.getElementById('btn-proxy-restart').onclick = async () => {
  if (!confirm('确认仅重启 :8000 路由器？（不会重启底层 GPU 推理进程）')) return;
  await api('/api/proxy/restart', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
  refreshProxy();
};
document.getElementById('btn-proxy-refresh').onclick = refreshProxy;

// TAB 4: SERVER INFO
async function refreshServer() {
  try {
    const d = await api('/api/server');
    document.getElementById('srv-gpu-tbody').innerHTML = (d.gpus || []).map(g => {
      const grp = g.index < 4 ? 'NUMA 0 (4+4 实例 A)' : 'NUMA 1 (4+4 实例 B)';
      return `<tr>
        <td><strong>GPU #${g.index}</strong></td><td>${grp}</td><td>${esc(g.name)}</td>
        <td class="mono">${(g.mem_used_mib / 1024).toFixed(2)} / ${(g.mem_total_mib / 1024).toFixed(2)}</td>
        <td class="mono">${g.util_pct}%</td><td class="mono">${g.power_w.toFixed(0)} / ${g.power_cap_w.toFixed(0)} W</td>
        <td class="mono">${g.temp_c}°C</td><td class="mono">${esc(g.pcie)}</td></tr>`;
    }).join('');
    document.getElementById('srv-host-grid').innerHTML = [
      ['主机名', d.hostname || '—', 'Ubuntu 24.04 LTS'],
      ['DDR5 内存总量', d.mem_total || '—', `可用 ${d.mem_available || '—'}`],
      ['静态 HugePages', String(d.hugepages_total ?? '0'), '必须保持 0（使用 2MiB THP）'],
      ['系统运行负载', (d.uptime || '').split('load average:')[1]?.trim() || '—', '2×EPYC 9K65 384C/768T'],
    ].map(([l, v, s]) => `<div class="stat-tile"><div class="lbl">${esc(l)}</div><div class="val" style="font-size:17px;">${esc(v)}</div><div class="sub">${esc(s)}</div></div>`).join('');
    const tc = d.toolchain || {};
    document.getElementById('srv-toolchain').innerHTML = `<table>
      <thead><tr><th>组件</th><th>路径 / 版本</th></tr></thead>
      <tbody>
        <tr><td><strong>1n 专家池 / TP4 20.5M Core</strong></td><td class="mono">${esc(tc.flare_bin)} · ${esc(tc.tp8_core)}</td></tr>
        <tr><td><strong>XFlare 二进制 / TP4 12M 极速 Core</strong></td><td class="mono">${esc(tc.xflare_bin)} · ${esc(tc.xf_4x2_core)}</td></tr>
        <tr><td><strong>:8000 粘滞路由脚本</strong></td><td class="mono">${esc(tc.router_script)}</td></tr>
        <tr><td><strong>Rust 工具链</strong></td><td class="mono">${esc(tc.rustc)}</td></tr>
      </tbody></table>`;
    document.getElementById('srv-disk-tmux').textContent = `=== df -h ===\n${d.df}\n\n=== /proc/mdstat ===\n${d.mdstat}\n\n=== tmux ls ===\n${d.tmux || '(none)'}`;
    document.getElementById('srv-numa').textContent = d.numa || '';
  } catch (e) { console.error(e); }
}

// TAB 5: E2E
async function refreshE2E() {
  try {
    const d = await api('/api/e2e');
    const e2e = d.e2e || {};
    const last = e2e.last;
    if (e2e.running) {
      document.getElementById('e2e-results').innerHTML = '<span class="pill starting"><span class="dot"></span>端到端测试套件执行中…</span>';
    } else if (last) {
      document.getElementById('e2e-results').innerHTML =
        `<div class="sec-hint" style="margin-bottom:8px;">[${esc(last.timestamp)}] 通过 ${last.passed} / ${last.total}</div>
        <div class="table-wrap"><table>
          <thead><tr><th>用例</th><th>结果</th><th class="mono">耗时</th><th>返回摘要</th></tr></thead>
          <tbody>${(last.cases || []).map(c =>
            `<tr><td><strong>${esc(c.name)}</strong></td><td>${c.ok ? '<span style="color:var(--emerald-text);font-weight:700;">PASS</span>' : '<span style="color:var(--danger);font-weight:700;">FAIL</span>'}</td><td class="mono">${esc(c.elapsed_s)}s</td><td class="mono" style="font-size:11.5px;word-break:break-all;">${esc(c.detail)}</td></tr>`
          ).join('')}</tbody></table></div>`;
    } else {
      document.getElementById('e2e-results').innerHTML = '<div class="sec-hint">点击上方按钮对 :8000 在线服务执行端到端验收测试。</div>';
    }
  } catch (e) { console.error(e); }
}
async function runE2E(suite) {
  await api('/api/e2e/run', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ suite }) });
  refreshE2E();
  setTimeout(refreshE2E, 2000);
}
document.getElementById('e2e-btn-bar').addEventListener('click', (ev) => {
  const btn = ev.target.closest('button[data-e2e-suite]');
  if (!btn) return;
  runE2E(btn.dataset.e2eSuite);
});

// TAB 6: DOCS
function fmtInlineMd(s) {
  let out = esc(s);
  out = out.replace(/&#96;([^&]*)&#96;/g, '<code>$1</code>');
  out = out.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  out = out.replace(/\[([^\]]+)\]\((https?:\/\/[^)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  return out;
}
function renderMarkdown(md) {
  const lines = String(md || '').replace(/\r\n/g, '\n').split('\n');
  let html = ''; const toc = [];
  let inCode = false, codeBuf = [], inUl = false, inOl = false, inTable = false, tableRows = [];
  const flushList = () => { if (inUl) { html += '</ul>'; inUl = false; } if (inOl) { html += '</ol>'; inOl = false; } };
  const flushTable = () => {
    if (!inTable) return;
    if (tableRows.length >= 2) {
      const hdr = tableRows[0], body = tableRows.slice(2);
      html += '<div class="table-wrap"><table><thead><tr>' + hdr.map(c => '<th>' + fmtInlineMd(c) + '</th>').join('') +
        '</tr></thead><tbody>' + body.map(r => '<tr>' + r.map(c => '<td>' + fmtInlineMd(c) + '</td>').join('') + '</tr>').join('') + '</tbody></table></div>';
    }
    tableRows = []; inTable = false;
  };
  for (const ln of lines) {
    if (ln.trim().startsWith('```')) { flushList(); flushTable(); if (!inCode) { inCode = true; codeBuf = []; } else { html += '<pre><code>' + esc(codeBuf.join('\n')) + '</code></pre>'; inCode = false; } continue; }
    if (inCode) { codeBuf.push(ln); continue; }
    if (ln.trim().startsWith('|') && ln.trim().endsWith('|')) { flushList(); inTable = true; tableRows.push(ln.trim().slice(1, -1).split('|').map(x => x.trim())); continue; }
    else if (inTable) { flushTable(); }
    const hm = ln.match(/^(#{1,3})\s+(.*)$/);
    if (hm) { flushList(); const lvl = hm[1].length, text = hm[2].trim(), id = 'ho-sec-' + toc.length; if (lvl >= 2) toc.push({ id, lvl, text }); html += `<h${lvl} id="${id}">${fmtInlineMd(text)}</h${lvl}>`; continue; }
    if (/^---+$/.test(ln.trim())) { flushList(); html += '<hr style="border:0;border-top:1px solid var(--border);margin:14px 0;">'; continue; }
    if (ln.trim().startsWith('> ')) { flushList(); html += '<blockquote>' + fmtInlineMd(ln.trim().slice(2)) + '</blockquote>'; continue; }
    const um = ln.match(/^\s*[-*]\s+(.*)$/);
    if (um) { if (inOl) { html += '</ol>'; inOl = false; } if (!inUl) { html += '<ul>'; inUl = true; } html += '<li>' + fmtInlineMd(um[1]) + '</li>'; continue; }
    const om = ln.match(/^\s*\d+\.\s+(.*)$/);
    if (om) { if (inUl) { html += '</ul>'; inUl = false; } if (!inOl) { html += '<ol>'; inOl = true; } html += '<li>' + fmtInlineMd(om[1]) + '</li>'; continue; }
    if (!ln.trim()) { flushList(); continue; }
    flushList(); html += '<p>' + fmtInlineMd(ln) + '</p>';
  }
  flushList(); flushTable();
  if (inCode) html += '<pre><code>' + esc(codeBuf.join('\n')) + '</code></pre>';
  return { html, toc };
}

async function refreshHandover(fname = null) {
  try {
    const q = fname ? '?file=' + encodeURIComponent(fname) : (CURRENT_HO_FILE ? '?file=' + encodeURIComponent(CURRENT_HO_FILE) : '');
    const d = await api('/api/handover' + q);
    if (!d.exists) { document.getElementById('ho-body').textContent = '暂无 Markdown 文档。'; return; }
    CURRENT_HO_FILE = d.selected; CURRENT_HO_PATH = d.path;
    document.getElementById('ho-meta').textContent = `服务器实时读取 · ${(Number(d.size_bytes || 0) / 1024).toFixed(1)} KB · 最后更新 ${d.updated_at || '-'}`;
    document.getElementById('ho-paths').innerHTML = `<span class="ho-path-pill"><span class="ho-path-tag">服务器路径</span>${esc(d.path)}</span>`;
    document.getElementById('btn-ho-dl').href = '/api/handover/download?file=' + encodeURIComponent(d.selected);
    document.getElementById('ho-files').innerHTML = (d.files || []).map(f =>
      `<button type="button" class="ho-file-pill ${f.name === d.selected ? 'active' : ''}" data-doc-name="${esc(f.name)}">${esc(f.name)}</button>`
    ).join('');
    const parsed = renderMarkdown(d.content || '');
    document.getElementById('ho-body').innerHTML = parsed.html;
    document.getElementById('ho-toc').innerHTML = '<div class="ho-toc-title">目录导航</div>' + parsed.toc.map(t =>
      `<a href="#${t.id}" class="lvl-${t.lvl}" title="${esc(t.text)}">${esc(t.text)}</a>`
    ).join('');
  } catch (e) { console.error(e); }
}
document.getElementById('ho-files').addEventListener('click', (ev) => {
  const btn = ev.target.closest('button[data-doc-name]');
  if (!btn) return;
  refreshHandover(btn.dataset.docName);
});
document.getElementById('btn-ho-copy').onclick = async () => {
  await writeClip(CURRENT_HO_PATH);
  document.getElementById('ho-msg').textContent = '已复制服务器路径';
  setTimeout(() => { document.getElementById('ho-msg').textContent = ''; }, 1800);
};
document.getElementById('btn-ho-refresh').onclick = () => refreshHandover();

refreshLaunchpad();
setInterval(() => {
  if (document.getElementById('tab-monitor').classList.contains('active')) refreshMonitor();
}, 2000);
setInterval(() => {
  if (document.getElementById('tab-launchpad').classList.contains('active')) refreshLaunchpad();
  if (document.getElementById('tab-bench').classList.contains('active')) refreshBench();
  if (document.getElementById('tab-e2e').classList.contains('active')) refreshE2E();
}, 4000);
</script>
</body>
</html>
"""


LOGIN_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>XFlare Ops Console · 鉴权登录</title>
<style>
  :root {
    --bg: #f1f5f9; --card: #ffffff; --border: #dbe3ee; --text: #0f172a; --muted: #475569;
    --accent: #2563eb; --danger: #dc2626; --shadow: 0 12px 32px rgba(15, 23, 42, 0.08);
    --font-sans: "PingFang SC", "Microsoft YaHei UI", "Segoe UI", -apple-system, sans-serif;
    --font-mono: "Cascadia Mono", "JetBrains Mono", Consolas, monospace;
  }
  [data-theme="dark"] {
    --bg: #0b1120; --card: #111827; --border: rgba(148,163,184,0.2); --text: #f8fafc; --muted: #94a3b8;
    --accent: #3b82f6; --danger: #f87171; --shadow: 0 20px 50px rgba(0, 0, 0, 0.45);
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { min-height: 100vh; display: flex; align-items: center; justify-content: center; padding: 20px; background: var(--bg); color: var(--text); font-family: var(--font-sans); }
  .box { width: 100%; max-width: 420px; background: var(--card); border: 1px solid var(--border); border-radius: 18px; padding: 28px 26px; box-shadow: var(--shadow); }
  .brand { display: flex; align-items: center; gap: 11px; margin-bottom: 12px; }
  .logo { width: 34px; height: 34px; border-radius: 10px; background: linear-gradient(135deg, #4f46e5, #2563eb); color: #fff; font-weight: 800; font-size: 12px; display: grid; place-items: center; }
  h1 { font-size: 18px; font-weight: 800; }
  p { margin-bottom: 18px; color: var(--muted); font-size: 13px; line-height: 1.55; }
  input { width: 100%; padding: 10px 12px; border: 1.5px solid var(--border); border-radius: 10px; background: var(--card); color: var(--text); font-family: var(--font-mono); font-size: 13.5px; outline: none; }
  input:focus { border-color: var(--accent); }
  button { margin-top: 14px; width: 100%; padding: 10px; border: 0; border-radius: 10px; background: var(--accent); color: #fff; font-weight: 700; font-size: 14px; cursor: pointer; font-family: var(--font-sans); }
  button:hover { filter: brightness(0.95); }
  .err { margin-top: 10px; color: var(--danger); font-size: 12.5px; font-weight: 600; min-height: 18px; }
</style>
</head>
<body>
<div class="box">
  <div class="brand">
    <div class="logo">XF</div>
    <h1>XFlare Ops Console</h1>
  </div>
  <p>控制台默认仅监听本机回环（127.0.0.1:8100，请通过 SSH 隧道加密访问）。请输入鉴权码（Console Auth Token）以继续。</p>
  <form id="f">
    <input id="tok" type="password" placeholder="输入鉴权码 xfc_..." autocomplete="current-password" autofocus required>
    <button type="submit">验证并进入控制台</button>
    <div id="err" class="err"></div>
  </form>
</div>
<script>
document.documentElement.setAttribute('data-theme', localStorage.getItem('xf_ds41_theme') || 'light');
document.getElementById('f').onsubmit = async (e) => {
  e.preventDefault();
  const err = document.getElementById('err');
  err.textContent = '';
  const r = await fetch('/auth/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ token: document.getElementById('tok').value.trim() }),
  });
  const d = await r.json().catch(() => ({}));
  if (r.ok && d.ok) { location.href = '/'; }
  else { err.textContent = d.error || '鉴权码错误，请重试'; }
};
</script>
</body>
</html>
"""
