"""RoboDaily：每天从 arXiv（cs.RO 全量 + cs.CV/LG/AI 关键词）和 HF Daily Papers 里挑 10 篇具身智能论文。

流程（每步结果缓存在 data/daily/<date>/，可中断续跑）：
1. fetch   —— arXiv RSS（当天公布的 new + cross-list，不含 replace）+ HF daily papers（近 3 天，取 upvotes）
2. triage  —— 只看标题和摘要：相关性（core / adjacent / diffusion / off）、标签、初筛兴趣分 1–10
3. deep    —— 初筛前 DEEP_N 篇下载 PDF：抽作者单位、实验证据、开源情况、新意/重要性/证据三项 1–5 分和入选理由；
              tldr 生成"问题 / 方法 / 结果"三句（带数字核对）；figure 抽 Figure 1，figscore 给主图打分
4. rank    —— 总分 100 = 研究质量 50 + 真机 5 + 开源 10 + 团队 ≤10（config/labs.yaml）+ HF 热度 20 + 主图 5
5. render  —— site/<date>/index.html，site/index.html 是最新一期

用法：python -m robodaily run [--url URL]；只重新生成页面：python -m robodaily render [DATE]
遵守 arXiv 规范：RSS/PDF 请求间隔 3 秒；只为打分下载前 DEEP_N 篇 PDF，不对外分发 PDF。
"""
from __future__ import annotations

import html
import json
import math
import re
import shutil
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date as Date, datetime, timedelta
from email.utils import parsedate_to_datetime

import requests
import yaml

from .common import CONFIG, DATA, ROOT, SITE, UA, append_jsonl, chat, figure_path, llm_base, pdf_path, read_jsonl

LABS = CONFIG / "labs.yaml"
CATS = ["cs.RO", "cs.CV", "cs.LG", "cs.AI"]
DEEP_N = 36
# 应急：3090 不在时用服务器 CPU 上的模型跑精简版（精读 22 篇、不做两两比较），约 7-8 小时（14 篇时约 5-6 小时，模拟只能选中完整流程前 10 里的 6.2 篇，22 篇时 7.0 篇）
import os as _os
LITE = _os.environ.get("ROBODAILY_LITE") == "1"
if LITE:
    DEEP_N = 22
TOP_N = 10
MIN_NEW = 20  # 去重后新候选少于这个数就不出刊（周末、假期）
TEAM_CAP = 10   # 2026-12-15 起：15 → 10（热度升到 20、主图降到 5，总分仍为 100）
PI_PTS = 10
MAX_DIFFUSION = 2  # 前 10 里纯生成模型（非机器人）的论文最多几篇

EMB_RE = re.compile(
    r"\b(robot\w*|embodied|manipulat\w+|grasp\w*|locomotion|humanoid\w*|quadruped\w*|legged|dexterous|"
    r"vision[- ]language[- ]action|VLAs?|visuomotor|imitation learning|teleoperat\w+|sim-to-real|sim2real|"
    r"world models?|mobile manipulation|diffusion polic\w+|action chunk\w*|bimanual|end[- ]effector|gripper\w*|"
    r"autonomous driving|navigation)\b", re.IGNORECASE)

TAGS = ["VLA", "manipulation", "dexterous", "humanoid", "locomotion", "navigation", "world model", "diffusion policy",
        "RL", "imitation learning", "sim2real", "dataset", "benchmark", "3D perception", "LLM agent", "driving",
        "video generation", "diffusion", "safety", "robot hardware", "HRI", "survey"]


_chat = chat
_append = append_jsonl


# ---------------------------------------------------------------- utils
def _pmap(fn, items, workers=2):
    with ThreadPoolExecutor(workers) as ex:
        yield from ex.map(fn, items)


# ---------------------------------------------------------------- 1. fetch
def _rss(cat: str):
    r = requests.get(f"https://rss.arxiv.org/rss/{cat}", headers=UA, timeout=60)
    r.raise_for_status()
    root = ET.fromstring(r.content)
    ch = root.find("channel")
    day = parsedate_to_datetime(ch.find("pubDate").text).date().isoformat()
    dc = "{http://purl.org/dc/elements/1.1/}creator"
    items = []
    for it in ch.findall("item"):
        desc = it.find("description").text or ""
        m = re.match(r"arXiv:(\S+?)v\d+\s+Announce Type:\s*(\S+)\s*Abstract:\s*(.*)", desc, re.S)
        if not m:
            continue
        aid, kind, abstract = m.groups()
        items.append(dict(id=aid, kind=kind, title=" ".join(it.find("title").text.split()),
                          abstract=" ".join(abstract.split()),
                          authors=[a.strip() for a in (it.find(dc).text or "").split(",") if a.strip()],
                          cats=[c.text for c in it.findall("category")]))
    return day, items


def _hf(day: str):
    r = requests.get("https://huggingface.co/api/daily_papers", params={"date": day, "limit": 100}, headers=UA, timeout=60)
    r.raise_for_status()
    return r.json()


def fetch() -> tuple[str, list[dict]]:
    """返回 (arXiv 公布日期, 候选列表)。"""
    found, day = {}, None
    for cat in CATS:
        d, items = _rss(cat)
        day = day or d
        for it in items:
            if it["kind"] not in ("new", "cross") or it["id"] in found:
                continue
            if cat == "cs.RO" or "cs.RO" in it["cats"] or EMB_RE.search(it["title"] + " " + it["abstract"]):
                found[it["id"]] = dict(it, src=["arxiv"])
        time.sleep(3)
    # HF：当天和前两天的 daily papers（arXiv 周五公布的论文，HF 上常在周四/周五出现）
    d0 = Date.fromisoformat(day)
    for k in range(3):
        for x in _hf((d0 - timedelta(days=k)).isoformat()):
            p = x["paper"]
            hf = dict(hf_upvotes=p.get("upvotes", 0), github=p.get("githubRepo"), project=p.get("projectPage"),
                      hf_org=(x.get("organization") or {}).get("fullname") or (x.get("organization") or {}).get("name"))
            if p["id"] in found:
                found[p["id"]].update(hf)
                found[p["id"]]["src"].append("hf")
            elif k == 0:  # 只有当天 HF 上的、RSS 没覆盖到的（如 cs.CL）才作为新候选
                found[p["id"]] = dict(id=p["id"], title=" ".join(p["title"].split()), abstract=" ".join(p["summary"].split()),
                                      authors=[a["name"] for a in p.get("authors", [])], cats=[], src=["hf"], **hf)
        time.sleep(1)
    return day, list(found.values())


# ---------------------------------------------------------------- 2. triage
TRIAGE_PROMPT = """You screen new arXiv papers for a daily digest read by embodied-AI / robot-learning researchers.

Title: {title}
Abstract: {abstract}

Return JSON:
- relevance: "core" (robot learning, manipulation, locomotion, navigation, VLA, embodied agents, world models for robots/agents, sim2real, robot datasets or benchmarks, robot hardware),
  "adjacent" (autonomous driving, 3D/video world models or scene understanding aimed at embodied use, human motion/interaction data usable by robots),
  "diffusion" (diffusion / flow-matching generative modeling methods without a robotics use), or "off" (anything else).
- tags: 1-3 tags from {tags} naming what the paper is centrally about (not every topic it touches; "robot hardware" only for papers whose contribution is a physical robot, sensor or mechanism).
- interest: 1-10, how much a robot-learning researcher would want to read this today. Typical solid paper = 4; incremental or narrow = 2-3;
  clear new idea with strong results or an important model/dataset release = 7-8; 9-10 only for likely field-defining work. Judge substance, not hype words.
- reason: at most 20 words explaining the interest score."""

TRIAGE_SCHEMA = {"type": "object", "properties": {
    "relevance": {"type": "string", "enum": ["core", "adjacent", "diffusion", "off"]},
    "tags": {"type": "array", "items": {"type": "string", "enum": TAGS}, "maxItems": 4},
    "interest": {"type": "integer", "minimum": 1, "maximum": 10},
    "reason": {"type": "string", "maxLength": 200}}, "required": ["relevance", "tags", "interest", "reason"]}


def triage(cands: list[dict], url: str, path) -> dict:
    done = {r["id"]: r for r in read_jsonl(path)}
    todo = [c for c in cands if c["id"] not in done]
    print(f"[robodaily] triage {len(todo)} ({len(done)} cached)", flush=True)

    def job(c):
        try:
            return c, _chat(url, TRIAGE_PROMPT.format(title=c["title"], abstract=c["abstract"][:2500], tags=", ".join(TAGS)),
                            TRIAGE_SCHEMA, 300)
        except Exception as e:  # noqa: BLE001
            print(f"  triage fail {c['id']}: {str(e)[:100]}", flush=True)
            return c, None

    for i, (c, r) in enumerate(_pmap(job, todo), 1):
        if r:
            r["tags"] = list(dict.fromkeys(r["tags"]))
            done[c["id"]] = {"id": c["id"], **r}
            _append(path, done[c["id"]])
            if i % 20 == 0:
                print(f"  triage {i}/{len(todo)}", flush=True)
    return done


# ---------------------------------------------------------------- team
_labs = None


def _load_labs():
    global _labs
    if _labs is None:
        y = yaml.safe_load(LABS.read_text())
        _labs = ([(o["name"], re.compile(o["re"], re.I), o["pts"]) for o in y["orgs"]],
                 [(p["name"], re.compile(p["aff"], re.I) if p.get("aff") else None) for p in y["pis"]])
    return _labs


def team(authors: list[str], affs: list[str], hf_org: str | None = None) -> tuple[int, list[str]]:
    orgs, pis = _load_labs()
    aff_text = " ; ".join(affs + ([hf_org] if hf_org else []))
    hits, best = [], 0
    for name, rx, pts in orgs:
        if rx.search(aff_text):
            hits.append(name)
            best = max(best, pts)
    names = {a.lower() for a in authors}
    for name, aff in pis:
        if name.lower() in names and (aff is None or aff.search(aff_text)):
            hits.append(name)
            best = max(best, PI_PTS)
    return min(best, TEAM_CAP), hits


# ---------------------------------------------------------------- 3. deep
REVIEW_PROMPT = """You are an experienced robot-learning reviewer writing a daily digest. Assess this new arXiv paper from its first pages.

Title: {title}
Authors: {authors}

First-page header (authors and affiliations):
{front}

Paper text (abstract and introduction):
{text}

Return JSON:
- affiliations: the distinct institutions of the authors as short names (e.g. "Stanford University", "NVIDIA"), at most 8, only as printed above.
- real_robot: true only if the paper reports experiments on physical robots.
- evidence: at most 30 words: what the experiments cover (tasks, robots, sim vs real, baselines).
- code: "released" if a code/model/data link is given, "promised" if release is announced without a link, otherwise "none".
- novelty, significance, evidence_strength: each an object {{"reason": <=25 words, "score": 1-5}}.
  Calibrate against the whole field: 3 = typical accepted-paper level; 4 = clearly above average; 5 = rare (top ~5%). Use 1-2 freely for weak or incremental work.
  novelty = how new the core idea is; significance = how much it could change what others build or measure;
  evidence_strength = breadth and rigor of experiments (real robots, many tasks, strong baselines, ablations) as described in the text.
- why_en: one sentence (<=25 words) stating the single most useful takeaway: what is new and what it achieves, concrete.
  Do not use meta phrases ("this paper", "worth reading", "researchers should", "novel", "valuable") - just the takeaway.
- why_zh: the same takeaway in natural Chinese (<=40 characters). Do not start with "该工作/该论文/本文/提出了" and do not end with "值得…参考/阅读"; do not use "新颖"; keep method names in English."""

S15 = {"type": "object", "properties": {"reason": {"type": "string", "maxLength": 200},
                                        "score": {"type": "integer", "minimum": 1, "maximum": 5}}, "required": ["reason", "score"]}
REVIEW_SCHEMA = {"type": "object", "properties": {
    "affiliations": {"type": "array", "items": {"type": "string", "maxLength": 80}, "maxItems": 8},
    "real_robot": {"type": "boolean"}, "evidence": {"type": "string", "maxLength": 300},
    "code": {"type": "string", "enum": ["released", "promised", "none"]},
    "novelty": S15, "significance": S15, "evidence_strength": S15,
    "why_zh": {"type": "string", "maxLength": 120}, "why_en": {"type": "string", "maxLength": 240}},
    "required": ["affiliations", "real_robot", "evidence", "code", "novelty", "significance", "evidence_strength", "why_zh", "why_en"]}


def _pdf(aid: str):
    p = pdf_path(aid)
    if not p.exists():
        r = requests.get(f"https://arxiv.org/pdf/{aid}", headers=UA, timeout=120)
        r.raise_for_status()
        if not r.content.startswith(b"%PDF"):
            raise ValueError("not a pdf")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(r.content)
        time.sleep(3)
    return p


def _front(p) -> str:
    import pymupdf
    with pymupdf.open(p) as d:
        t = d[0].get_text()
    t = " ".join(t.split())
    m = re.search(r"\b(Abstract|ABSTRACT)\b", t)
    return t[:m.start()][:2500] if m and m.start() > 50 else t[:1500]


def _figure(aid: str, p, title: str, url: str) -> dict:
    from .figscore import score_figure
    from .figure import extract_one
    dst = figure_path(aid)
    pix, info = extract_one(str(p), loose=True)
    if pix is None:
        return {"fig_status": info["status"]}
    dst.parent.mkdir(parents=True, exist_ok=True)
    pix.save(str(dst))
    out = {"fig_status": "ok", "fig_caption": info.get("caption"), "fig_w": info["width"], "fig_h": info["height"]}
    try:
        out["fig_score"] = score_figure(dst, title, url)
    except Exception as e:  # noqa: BLE001
        print(f"  fig score fail {aid}: {str(e)[:80]}", flush=True)
    return out


def _fix_why(rev: dict, src_text: str, url: str) -> dict:
    """入选理由里出现原文前几页没有的数字（模型凭记忆或臆造）时，让模型去掉这些数字重写。"""
    from .tldr import unsupported
    for _ in range(2):
        bad = unsupported(rev["why_en"] + " " + rev["why_zh"], src_text)
        if not bad:
            return rev
        sch = {"type": "object", "properties": {"why_en": {"type": "string", "maxLength": 240},
                                                "why_zh": {"type": "string", "maxLength": 120}}, "required": ["why_en", "why_zh"]}
        rev.update(_chat(url, f"Rewrite these two sentences so they keep the same takeaway but do not contain the numbers "
                              f"{', '.join(sorted(bad))} (they are not supported by the paper text). Keep other content.\n"
                              f"why_en: {rev['why_en']}\nwhy_zh: {rev['why_zh']}\nReturn JSON {{\"why_en\": ..., \"why_zh\": ...}}.",
                         sch, 300, 0.0))
    if unsupported(rev["why_en"] + " " + rev["why_zh"], src_text):
        rev["why_unchecked"] = True
    return rev


def deep(picks: list[dict], url: str, path) -> dict:
    from . import tldr
    done = {r["id"]: r for r in read_jsonl(path)}
    todo = [c for c in picks if c["id"] not in done]
    print(f"[robodaily] deep {len(todo)} ({len(done)} cached)", flush=True)
    pdfs = {}
    for c in todo:  # 先顺序下载（遵守 3 秒间隔），再并行跑模型
        try:
            pdfs[c["id"]] = _pdf(c["id"])
        except Exception as e:  # noqa: BLE001
            print(f"  pdf fail {c['id']}: {str(e)[:80]}", flush=True)

    def job(c):
        p = pdfs.get(c["id"])
        if not p:
            return c, None
        t0 = time.time()
        try:
            text = tldr.paper_text(p)
            rev = _chat(url, REVIEW_PROMPT.format(title=c["title"], authors=", ".join(c["authors"][:30]),
                                                  front=_front(p), text=text), REVIEW_SCHEMA, 1200)
            rev = _fix_why(rev, text + " " + c["title"] + " " + c["abstract"], url)
            fig = _figure(c["id"], p, c["title"], url)
            tl = tldr.summarize(c["title"], fig.get("fig_caption") or "", text, url)
            return c, {"id": c["id"], **rev, **fig, "tldr": tl, "secs": round(time.time() - t0, 1)}
        except Exception as e:  # noqa: BLE001
            print(f"  deep fail {c['id']}: {str(e)[:120]}", flush=True)
            return c, None

    for i, (c, r) in enumerate(_pmap(job, todo), 1):
        if r:
            done[c["id"]] = r
            _append(path, r)
            print(f"  deep [{i}/{len(todo)}] {c['id']} {r['secs']}s N{r['novelty']['score']} S{r['significance']['score']} "
                  f"E{r['evidence_strength']['score']} {c['title'][:60]}", flush=True)
    return done


# ---------------------------------------------------------------- 4. rank
HEAT_MAX = 20.0  # 2026-12-15 起：10 → 20


HEAT_FLOOR = 5    # 2026-12-16 起：5 票及以下不给分，热度只奖励真正被很多人投票的论文


def heat(up: int) -> float:
    """HF 票数 → 0–HEAT_MAX：5 票及以下 0 分，之后按对数增长，20 票约一半，64 票及以上满分。"""
    if not up or up <= HEAT_FLOOR:
        return 0.0
    return round(min(HEAT_MAX, HEAT_MAX * math.log2(up / HEAT_FLOOR) / math.log2(64 / HEAT_FLOOR)), 1)


def pre_score(c, t) -> float:
    tm, _ = team(c["authors"], [], c.get("hf_org"))
    return t["interest"] * 6 + tm + heat(c.get("hf_upvotes", 0)) + (4 if t["relevance"] == "core" else 0)


def final_score(c, t, d, pct: float | None = None) -> dict:
    """pct = 该论文在同期两两比较里的百分位（0–1）。有它时，研究质量 = 一半来自 1–5 分评审、一半来自两两比较。"""
    q = sum((d[k]["score"] - 1) / 4 * w for k, w in (("novelty", 15), ("significance", 15), ("evidence_strength", 20)))
    if pct is not None:
        q = q / 2 + 25 * pct
    tm, hits = team(c["authors"], d["affiliations"], c.get("hf_org"))
    has_code = d["code"] == "released" or bool(c.get("github"))
    parts = {"quality": round(q, 1), "robot": 5.0 if d["real_robot"] else 0.0,
             "open": 10.0 if has_code else (5.0 if d["code"] == "promised" else 0.0),
             "team": float(tm), "heat": heat(c.get("hf_upvotes", 0)),
             "figure": round(d["fig_score"] / 20, 1) if d.get("fig_score") is not None else 2.5}  # 主图 0–5
    return {"parts": parts, "total": round(sum(parts.values()), 1), "team_hits": hits,
            **({"pct": round(pct, 3)} if pct is not None else {})}


# ---------------------------------------------------------------- 5. render
def _e(s) -> str:
    return html.escape(str(s or ""), quote=True)


def _img(aid: str, outdir) -> str | None:
    from PIL import Image
    src = figure_path(aid)
    if not src.exists():
        return None
    (outdir / "img").mkdir(parents=True, exist_ok=True)
    im = Image.open(src).convert("RGB")
    im.thumbnail((1400, 1400))
    im.save(outdir / "img" / f"{aid}.jpg", quality=85)
    return f"img/{aid}.jpg"


REPO = "qzhou711/robodaily"
GH_ICON = ('<svg viewBox="0 0 16 16" width="15" height="15" aria-hidden="true" fill="currentColor"><path d="M8 0C3.58 0 0 '
           '3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94'
           '-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-'
           '3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53'
           '-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07'
           '-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>')
# GitHub Star 按钮（与 RoboFig 同款）：网站不能替用户点 Star，按钮直达仓库页并显示 Star 数
STAR_CSS = (".star{display:inline-flex;align-items:center;gap:6px;padding:3px 10px;border:1px solid #d9d9d3;border-radius:8px;"
            "background:#fff;color:#1c1c1c!important;text-decoration:none!important;font-size:13px;font-weight:600;line-height:20px}"
            ".star:hover{border-color:#e3b341;background:#fffbea}.star svg{width:15px;height:15px}"
            ".star b{font-weight:600;padding-left:7px;border-left:1px solid #e3e3de;color:#555}")
# 静态站没有后端：先显示生成页面时的数字，再由浏览器直接问 GitHub（每个浏览器最多每小时一次）
STAR_JS = """<script>addEventListener('DOMContentLoaded',()=>{const els=document.querySelectorAll('.star b');if(!els.length)return;
const show=n=>els.forEach(e=>{e.textContent=n>=1000?(n/1000).toFixed(1)+'k':n;e.hidden=false});
const c=JSON.parse(localStorage.getItem('rd_stars')||'null');if(c)show(c.n);if(c&&Date.now()-c.t<3600e3)return;
fetch('https://api.github.com/repos/__REPO__').then(r=>r.ok?r.json():null).then(j=>{if(j&&j.stargazers_count!=null){
localStorage.setItem('rd_stars',JSON.stringify({t:Date.now(),n:j.stargazers_count}));show(j.stargazers_count)}}).catch(()=>{})})</script>"""


# 深色模式：默认跟随系统，点按钮切换后记在 localStorage（rd_theme）。主题写在 <html data-theme> 上：
# body 的 class 留给语言切换用。这段放在 <head> 里先执行，深色用户不会先看到一闪的白页；没有脚本时是浅色。
THEME_HEAD = ("<script>(function(){var t;try{t=localStorage.getItem('rd_theme')}catch(e){}"
              "if(t!=='dark'&&t!=='light')t=matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light';"
              "document.documentElement.dataset.theme=t})()</script>")
THEME_BTN = ('<button id="theme" type="button" aria-pressed="false" aria-label="Dark mode" title="深色模式 / Dark mode">'
             '<svg class="moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" '
             'stroke-linejoin="round" aria-hidden="true"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>'
             '<svg class="sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" '
             'aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2'
             'M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg></button>')
# 浅色时显示月亮（点了变深色），深色时显示太阳。Star 按钮的深色样式用 :where()，不压过日报页玻璃按钮的规则；只用于屏幕，打印是浅色
THEME_CSS = ("#theme{display:inline-flex;align-items:center;justify-content:center;color:var(--ink)}"
             "#theme svg{width:16px;height:16px;display:block}#theme .sun,[data-theme=dark] #theme .moon{display:none}"
             "[data-theme=dark] #theme .sun{display:block}"
             "@media screen{:where([data-theme=dark]) .star{background:#21262d;border-color:#30363d;color:#e6edf3!important}"
             ":where([data-theme=dark]) .star:hover{border-color:#bb8009;background:#2d2615}"
             ":where([data-theme=dark]) .star b{border-left-color:#30363d;color:#9198a1}}")
THEME_JS = """<script>(function(){var r=document.documentElement,b=document.getElementById('theme');if(!b)return;
function sync(){b.setAttribute('aria-pressed',r.dataset.theme==='dark'?'true':'false')}
function saved(){try{return localStorage.getItem('rd_theme')}catch(e){return null}}
sync();b.onclick=function(){r.dataset.theme=r.dataset.theme==='dark'?'light':'dark';try{localStorage.setItem('rd_theme',r.dataset.theme)}catch(e){}sync()};
var m=matchMedia('(prefers-color-scheme: dark)'),f=function(e){if(!saved()){r.dataset.theme=e.matches?'dark':'light';sync()}};
if(m.addEventListener)m.addEventListener('change',f);else if(m.addListener)m.addListener(f);})()</script>"""
THEME_PARTS = {"{{THEME_HEAD}}": THEME_HEAD, "{{THEME_BTN}}": THEME_BTN, "{{THEME_CSS}}": THEME_CSS, "{{THEME_JS}}": THEME_JS}


def _stars() -> int | None:
    try:
        r = requests.get(f"https://api.github.com/repos/{REPO}", headers=UA, timeout=10)
        return r.json().get("stargazers_count") if r.ok else None
    except Exception:  # noqa: BLE001
        return None


def _star_parts() -> dict:
    n = _stars()
    b = f"<b>{n}</b>" if n is not None else "<b hidden></b>"
    a = f'<a class="star" href="https://github.com/{REPO}" target="_blank" rel="noopener" title="Star on GitHub">{GH_ICON}'
    return {"{{STAR}}": f"{a}<span>Star</span>{b}</a>", "{{STAR_BIG}}": f"{a}<span>Star on GitHub</span>{b}</a>",
            "{{STAR_CSS}}": STAR_CSS, "{{STAR_JS}}": STAR_JS.replace("__REPO__", REPO)}


def _fill(text: str, parts: dict) -> str:
    for k, v in parts.items():
        text = text.replace(k, v)
    return text


# 中文和英文、数字相接处加一个空格（"至90.6%" → "至 90.6%"）。模型写的中文 96% 的地方没加；
# 浏览器的 text-autospace 只有较新的 Chrome / Safari 支持，安卓上的微信、小红书内置浏览器往往不支持，会挤在一起。
_CJK = "[\u2e80-\u2fdf\u3040-\u30ff\u3100-\u312f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]"
_SP1 = re.compile(f"({_CJK})([A-Za-z0-9])")
_SP2 = re.compile(f"([A-Za-z0-9%\u2030\u00b0\u00d7])({_CJK})")


# 卡片上的机构只放缩写，全称放在 <abbr title> 里（悬停 / 长按可见）。对照表 config/aff_short.yaml；
# 表里没有的去掉 Inc. / Ltd. 等后缀后照原样显示，较长的记到 data/aff_unmapped.txt，定期补表。
AFF_FILE = CONFIG / "aff_short.yaml"
AFF_UNMAPPED = DATA / "aff_unmapped.txt"
_AFF_MAP: dict | None = None
_AFF_SUFFIX = re.compile(r",?\s+(Inc\.?|Ltd\.?|Co\., Ltd\.?|AG|GmbH|LLC|Corp\.?)$")
_AFF_PAREN = re.compile(r"\s\(([A-Z][A-Za-z0-9&.-]{1,11})\)$")


def aff_short(a: str) -> str:
    global _AFF_MAP
    if _AFF_MAP is None:
        raw = yaml.safe_load(AFF_FILE.read_text()) if AFF_FILE.exists() else None
        _AFF_MAP = {str(k).strip().lower(): str(v).strip() for k, v in (raw or {}).items()}
    a = (a or "").strip()
    if a.lower() in _AFF_MAP:
        return _AFF_MAP[a.lower()]
    m = _AFF_PAREN.search(a)  # "German Aerospace Center (DLR)" → DLR；"HKUST (GZ)" 这种前面已是缩写的不动
    if m and len(a[:m.start()]) > 16 and " " in a[:m.start()]:
        return m[1]
    s = _AFF_SUFFIX.sub("", a)
    if len(s) > 22:
        seen = set(AFF_UNMAPPED.read_text().splitlines()) if AFF_UNMAPPED.exists() else set()
        if a not in seen:
            with AFF_UNMAPPED.open("a") as f:
                f.write(a + "\n")
    return s


def _aff_html(affs: list[str], hit) -> str:
    out: dict[str, list] = {}   # 缩写 -> [全称们, 是否命中团队名单]；同一篇里两个写法缩成同一个缩写时只显示一次
    for a in affs:
        k = aff_short(a)
        e = out.setdefault(k, [[], False])
        e[0].append(a); e[1] = e[1] or hit(a)
    parts = []
    for k, (full, h) in out.items():
        t = " / ".join(dict.fromkeys(f for f in full if f != k))
        s = f'<abbr title="{_e(t)}">{_e(k)}</abbr>' if t else _e(k)
        parts.append(f'<span class=hit>{s}</span>' if h else s)
    return " · ".join(parts)


def _zh(t: str) -> str:
    return _SP2.sub(r"\1 \2", _SP1.sub(r"\1 \2", t or ""))


def render(day: str, rows: list[dict], more: list[dict], stats: dict, week: str | None = None) -> None:
    """day = 期号日期；week（如 2026-W50）不为空时生成周刊 site/weekly/<week>/。"""
    tpl = (ROOT / "robodaily" / "templates" / "daily.html").read_text()
    key = f"weekly/{week}" if week else day
    outdir = SITE / key
    outdir.mkdir(parents=True, exist_ok=True)
    LAB = {"quality": ("研究质量", "Quality", 50), "robot": ("真机", "Real robot", 5), "open": ("开源", "Open", 10),
           "team": ("团队", "Team", TEAM_CAP), "heat": ("热度", "Heat", HEAT_MAX), "figure": ("主图", "Figure", 5)}
    from .similar import related
    rel = related([r["c"]["id"] for r in rows], day if not week else "")
    cards = []
    for i, r in enumerate(rows, 1):
        c, d, s = r["c"], r["d"], r["s"]
        tl = d["tldr"]
        img = _img(c["id"], outdir)
        bars = "".join(f'<div class=bar title="{_e(LAB[k][1])}"><span class=bl><b lang=zh>{LAB[k][0]}</b><b lang=en>{LAB[k][1]}</b></span>'
                       f'<i><u style="width:{v / LAB[k][2] * 100:.0f}%"></u></i><span class=bv>{v:.1f}</span></div>'
                       for k, v in s["parts"].items())
        links = [f'<a href="https://arxiv.org/abs/{c["id"]}">arXiv</a>', f'<a href="https://arxiv.org/pdf/{c["id"]}">PDF</a>']
        if c.get("github"):
            links.append(f'<a href="{_e(c["github"])}">Code</a>')
        if c.get("project"):
            links.append(f'<a href="{_e(c["project"])}">Project</a>')
        if "hf" in c["src"]:
            links.append(f'<a href="https://huggingface.co/papers/{c["id"]}">HF ▲{c.get("hf_upvotes", 0)}</a>')
        affs = d["affiliations"]  # REVIEW_SCHEMA 已限制最多 8 个
        authors = ", ".join(c["authors"][:6]) + (" et al." if len(c["authors"]) > 6 else "")
        orgs, _ = _load_labs()
        hit = lambda a: any(rx.search(a) for _, rx, _ in orgs)  # noqa: E731
        cards.append(f"""<article class=card id="p{i}">
<div class=head><div class=rk>{i:02d}</div><div class=ht>
<h2><a href="https://arxiv.org/abs/{c['id']}">{_e(c['title'])}</a></h2>
<div class=au>{_e(authors)}</div>
<div class=af>{_aff_html(affs, hit)}</div>
<div class=tags>{''.join(f'<span>{_e(t)}</span>' for t in r['t']['tags'])}</div>
</div><div class=tot><b>{s['total']:.0f}</b><small>/100</small></div></div>
<p class=why><span lang=zh>{_e(_zh(d['why_zh']))}</span><span lang=en>{_e(d['why_en'])}</span></p>
{f'<figure><img loading=lazy src="{img}" alt="Figure 1"></figure>' if img else ''}
<ol class=tl lang=zh><li><b>问题</b>{_e(_zh(tl['problem_zh']))}</li><li><b>方法</b>{_e(_zh(tl['idea_zh']))}</li><li><b>结果</b>{_e(_zh(tl['result_zh']))}</li></ol>
<ol class=tl lang=en><li><b>Problem</b>{_e(tl['problem'])}</li><li><b>Idea</b>{_e(tl['idea'])}</li><li><b>Result</b>{_e(tl['result'])}</li></ol>
<div class=foot><div class=bars>{bars}</div><div class=links>{' '.join(links)}</div></div>
{_rel_html(rel.get(c["id"]))}</article>""")
    more_html = "".join(f'<li><a href="https://arxiv.org/abs/{m["c"]["id"]}">{_e(m["c"]["title"])}</a> <small>{m["s"]["total"]:.0f}</small></li>'
                        for m in more)
    topics = " · ".join(f"{_e(k)} ×{v}" for k, v in stats["topics"])
    if week:
        y, w = week.split("-W")
        h1z, h1e = f"{y} 年第 {int(w)} 周 · 本周 10 篇", f"Top 10 of the week · {week}"
        title = f"RoboDaily · {week} · 每周具身智能论文精选"
        sz = (f"本周 {stats['n_days']} 期日报共 {stats['n_all']} 篇入选论文，重新两两比较后选出 10 篇"
              f"（{stats['range']}）。热门方向：")
        se = f"{stats['n_all']} papers from {stats['n_days']} daily issues ({stats['range']}), re-ranked head to head. Hot topics: "
    else:
        h1z, h1e = f"{int(day[:4])} 年 {int(day[5:7])} 月 {int(day[8:])} 日 · 今日 10 篇", f"Top 10 · {day}"
        title = f"RoboDaily · {day} · 每日具身智能论文精选"
        sz = f"arXiv 本期公布 {stats['n_all']} 篇候选 → {stats['n_rel']} 篇与具身相关 → 精读 {stats['n_deep']} 篇 → 精选 10 篇。热门方向："
        se = f"{stats['n_all']} candidates → {stats['n_rel']} embodied-relevant → {stats['n_deep']} read in depth → top 10. Hot topics: "
    page = (tpl.replace("{{TITLE}}", title).replace("{{PATH}}", key).replace("{{DAY}}", day)
               .replace("{{H1_ZH}}", h1z).replace("{{H1_EN}}", h1e)
               .replace("{{STATS_ZH}}", sz).replace("{{STATS_EN}}", se).replace("{{TOPICS}}", topics)
               .replace("{{CARDS}}", "\n".join(cards)).replace("{{MORE}}", more_html)
               .replace("{{ARCHIVE}}", _archive(key)))
    star = {**_star_parts(), **THEME_PARTS}
    page = _fill(page, star)
    (outdir / "index.html").write_text(page)
    (SITE / "about.html").write_text(_fill((ROOT / "robodaily" / "templates" / "about.html").read_text(), star))
    write_archive()
    (SITE / "search.html").write_text(_fill((ROOT / "robodaily" / "templates" / "search.html").read_text(), star))
    if not week:
        try:
            from .similar import write_search
            write_search()
        except Exception as e:  # noqa: BLE001
            print(f"[similar] search index skipped: {str(e)[:100]}", flush=True)
    og = ROOT / "docs" / "images" / "og.jpg"   # 分享卡片图
    if og.exists():
        shutil.copyfile(og, SITE / "og.jpg")
    # 首页 = 最新一期（相对路径改到子目录）
    latest = max(p.name for p in SITE.iterdir() if p.is_dir() and re.match(r"\d{4}-\d\d-\d\d$", p.name))
    if latest == day and not week:
        idx = page.replace('src="img/', f'src="{day}/img/').replace(
            f'<link rel="canonical" href="https://daily.leanrobo.com/{day}/">', '<link rel="canonical" href="https://daily.leanrobo.com/">')
        (SITE / "index.html").write_text(idx)
    print(f"[robodaily] wrote {outdir / 'index.html'}", flush=True)


def _rel_html(items) -> str:
    if not items:
        return ""
    li = "".join(f'<li><a href="{_e(x["url"])}">{_e(x["title"])}</a> <small>{x["day"][5:]}</small></li>' for x in items)
    return f'<div class=rel><b lang=zh>往期相关</b><b lang=en>Related from past issues</b><ul>{li}</ul></div>'


def write_archive() -> None:
    """site/archive.json + archive.js：所有页面（包括旧页面）用脚本读它，日期栏总是完整的。"""
    days = sorted((p.name for p in SITE.iterdir() if p.is_dir() and re.match(r"\d{4}-\d\d-\d\d$", p.name)), reverse=True)
    wk = SITE / "weekly"
    weeks = sorted((p.name for p in wk.iterdir() if p.is_dir()), reverse=True) if wk.exists() else []
    (SITE / "archive.json").write_text(json.dumps({"days": days, "weeks": weeks}))
    # 给搜索引擎的页面清单（图片不在里面，也不让收录）
    B = "https://daily.leanrobo.com/"
    urls = [(B, days[0] if days else None), (B + "search.html", None), (B + "about.html", None)]
    urls += [(f"{B}weekly/{w}/", None) for w in weeks] + [(f"{B}{d}/", d) for d in days]
    (SITE / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + "".join(f"<url><loc>{u}</loc>" + (f"<lastmod>{m}</lastmod>" if m else "") + "</url>\n" for u, m in urls)
        + "</urlset>\n")
    shutil.copyfile(ROOT / "robodaily" / "templates" / "archive.js", SITE / "archive.js")
    shutil.copyfile(ROOT / "robodaily" / "templates" / "badge.svg", SITE / "badge.svg")  # README 用的作者徽章
    # 字体放在本站（不连 Google Fonts，国内打开不卡）：标题用 Roboto Serif + 思源宋体子集，正文英文 Inter。均为 OFL 授权
    shutil.copytree(ROOT / "robodaily" / "static" / "fonts", SITE / "fonts", dirs_exist_ok=True)


def _archive(key: str) -> str:
    days = sorted((p.name for p in SITE.iterdir() if p.is_dir() and re.match(r"\d{4}-\d\d-\d\d$", p.name)), reverse=True)
    wk = SITE / "weekly"
    weeks = sorted((p.name for p in wk.iterdir() if p.is_dir()), reverse=True) if wk.exists() else []
    cur = lambda k: " class=cur" if k == key else ""  # noqa: E731
    out = ""
    if weeks:
        out += ('<span lang="zh">周刊</span><span lang="en">Weekly</span> '
                + " ".join(f'<a href="/weekly/{w}/"{cur("weekly/" + w)}>{w[5:]}</a>' for w in weeks[:8]) + " <span>·</span> ")
    return out + " ".join(f'<a href="/{d}/"{cur(d)}>{d[5:]}</a>' for d in days[:30])


# ---------------------------------------------------------------- main
def run(url: str | None = None) -> None:
    import fcntl
    lock = open(DATA / ".run.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:      # 回补正在跑：等它做完当前这一期（回补每期之间会释放锁）
        print("[robodaily] waiting for a backfill run to release the lock", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
    url = llm_base(url)
    if not url:
        raise SystemExit("[robodaily] 模型服务不在线")
    day, cands = fetch()
    # arXiv 的 RSS 有时晚更新（周日晚常到美东零点），偶尔整晚推迟：当晚应有公布、RSS 里却没有 arXiv 论文时，每 20 分钟重试，最多 4 小时
    from zoneinfo import ZoneInfo
    # RSS 还停在已经出过刊的那一天，也算没更新（arXiv 推迟公布时会这样）
    published = lambda d: (DATA / d / "final.json").exists()  # noqa: E731
    no_arxiv = lambda d, cs: published(d) or not any("arxiv" in c["src"] for c in cs)  # noqa: E731  HF 的论文不算
    if no_arxiv(day, cands) and datetime.now(ZoneInfo("America/New_York")).weekday() in (6, 0, 1, 2, 3):
        for _ in range(12):
            print("[robodaily] arXiv RSS not updated yet, retry in 20 min", flush=True)
            time.sleep(1200)
            day, cands = fetch()
            if not no_arxiv(day, cands):
                break
    # 已经发布过的一期不再重跑：否则之后新出现的 HF 论文会被并进那一期，改掉已发布的排名
    if published(day):
        print(f"[robodaily] {day} already published, no new issue", flush=True)
        from . import weekly
        weekly.maybe_run(url)
        return
    # 重试之后仍然没有 arXiv 论文（假期，或推迟超过 4 小时）：不能只用 HF 的论文出刊。
    # 否则会写下 final.json，等 arXiv 真正公布后，重跑和回补都会把这一期当成"已发布"跳过
    if no_arxiv(day, cands):
        print(f"[robodaily] {day}: no arXiv papers in the feed, no issue today", flush=True)
        from . import weekly
        weekly.maybe_run(url)
        return
    if not process(day, cands, url):
        # 周六早上（北京时间）没有新的一期：顺便出上一周的周刊
        from . import weekly
        weekly.maybe_run(url)


def _seen_before(day: str) -> set:
    """往期（日期早于 day）已经出现过的论文。"""
    seen = set()
    for p in DATA.iterdir():
        if re.match(r"\d{4}-\d\d-\d\d$", p.name) and p.name < day and (p / "candidates.json").exists():
            seen |= {c["id"] for c in json.loads((p / "candidates.json").read_text())}
    return seen


def process(day: str, cands: list[dict], url: str) -> bool:
    """一期的完整流程：去重 → 初筛 → 精读 → 两两比较 → 生成页面。没有足够新论文时返回 False。"""
    # 周末/假期 arXiv 不公布新论文，RSS 仍返回上一批（日期却会变）：去掉往期出现过的论文，太少就不出刊
    seen = _seen_before(day)
    n0 = len(cands)
    cands = [c for c in cands if c["id"] not in seen]
    if len(cands) < MIN_NEW:
        print(f"[robodaily] {day}: {len(cands)} new of {n0} candidates (< {MIN_NEW}), no issue today", flush=True)
        return False
    wd = DATA / day
    wd.mkdir(parents=True, exist_ok=True)
    (wd / "candidates.json").write_text(json.dumps(cands, ensure_ascii=False, indent=0))
    print(f"[robodaily] {day}: {len(cands)} candidates", flush=True)
    tri = triage(cands, url, wd / "triage.jsonl")
    # 模型掉线时初筛/精读会整批失败：宁可不出刊，也不要发布一期空的（失败的不缓存，重跑即可续上）
    if len(tri) < 0.8 * len(cands):
        raise RuntimeError(f"triage: only {len(tri)}/{len(cands)} succeeded (model server down?), not publishing")
    rel =[c for c in cands if c["id"] in tri and (tri[c["id"]]["relevance"] in ("core", "adjacent")
                                                   or (tri[c["id"]]["relevance"] == "diffusion" and "hf" in c["src"]))]
    rel.sort(key=lambda c: -pre_score(c, tri[c["id"]]))
    dp = deep(rel[:DEEP_N], url, wd / "deep.jsonl")
    if len(dp) < 0.8 * min(len(rel), DEEP_N):
        raise RuntimeError(f"deep: only {len(dp)}/{min(len(rel), DEEP_N)} succeeded (model server down?), not publishing")
    if not LITE:
        compare_day(day, cands, dp, url)
    build(day, cands, tri, dp, len(rel))
    return True


def compare_day(day: str, cands: list[dict], dp: dict, url: str) -> None:
    """同期精读过的论文两两比较（结果缓存在 data/<day>/pairs.jsonl）。"""
    from .rank import compare_all
    byid = {c["id"]: c for c in cands}
    items = {aid: (byid[aid], d) for aid, d in dp.items() if aid in byid}
    compare_all(items, day, DATA / day / "pairs.jsonl", url)


def day_pct(day: str, ids: list[str]) -> dict:
    from .rank import bradley_terry, percentiles
    votes = read_jsonl(DATA / day / "pairs.jsonl")
    if not votes:
        return {}
    return percentiles(bradley_terry(ids, votes))


def build(day: str, cands: list[dict], tri: dict, dp: dict, n_rel: int) -> None:
    """排名并生成页面（只用缓存，不调模型）。"""
    wd = DATA / day
    byid = {c["id"]: c for c in cands}
    rel_tags = [t for c in cands if c["id"] in tri for t in tri[c["id"]]["tags"]
                if tri[c["id"]]["relevance"] in ("core", "adjacent") or (tri[c["id"]]["relevance"] == "diffusion" and "hf" in c["src"])]
    ranked = []
    pct = day_pct(day, [a for a in dp if a in byid and a in tri])
    for aid, d in dp.items():
        if aid in byid and aid in tri:
            ranked.append({"c": byid[aid], "t": tri[aid], "d": d, "s": final_score(byid[aid], tri[aid], d, pct.get(aid))})
    ranked.sort(key=lambda r: -r["s"]["total"])
    top, more, ndiff = [], [], 0
    for r in ranked:
        is_diff = r["t"]["relevance"] == "diffusion"
        if len(top) < TOP_N and not (is_diff and ndiff >= MAX_DIFFUSION):
            top.append(r)
            ndiff += is_diff
        else:
            more.append(r)
    from collections import Counter
    tc = Counter(rel_tags)
    stats = {"n_all": len(cands), "n_rel": n_rel, "n_deep": len(dp), "topics": tc.most_common(6)}
    (wd / "final.json").write_text(json.dumps({"day": day, "stats": stats, "top": top, "more": more[:10]},
                                              ensure_ascii=False, indent=1))
    render(day, top, more[:10], stats)


def rebuild(day: str | None = None) -> None:
    day = day or max(p.name for p in DATA.iterdir() if re.match(r"\d{4}-\d\d-\d\d$", p.name))
    wd = DATA / day
    cands = json.loads((wd / "candidates.json").read_text())
    tri = {r["id"]: r for r in read_jsonl(wd / "triage.jsonl")}
    dp = {r["id"]: r for r in read_jsonl(wd / "deep.jsonl")}
    n_rel = sum(1 for c in cands if c["id"] in tri and (tri[c["id"]]["relevance"] in ("core", "adjacent")
                                                       or (tri[c["id"]]["relevance"] == "diffusion" and "hf" in c["src"])))
    build(day, cands, tri, dp, n_rel)


def compare_existing(day: str, url: str | None = None) -> None:
    url = llm_base(url)
    if not url:
        raise SystemExit("[robodaily] 模型服务不在线")
    wd = DATA / day
    cands = json.loads((wd / "candidates.json").read_text())
    dp = {r["id"]: r for r in read_jsonl(wd / "deep.jsonl")}
    compare_day(day, cands, dp, url)
    rebuild(day)


# ---------------------------------------------------------------- backfill
ARXIV_API = "http://export.arxiv.org/api/query"


def _prev_weekday(d: Date) -> Date:
    d -= timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def window(day: str) -> tuple[str, str]:
    """某个公布日（周一到周五）对应的提交时间窗口（UTC，arXiv 截稿是美东 14:00）。
    例：周四公布的是 周二 14:00 – 周三 14:00 提交的；周一公布的是 上周四 14:00 – 周五 14:00 提交的。
    冬令时美东 = UTC-5（夏令时 UTC-4）；节假日不单独处理，回补的期号是近似的。"""
    d = Date.fromisoformat(day)
    end = _prev_weekday(d)
    start = _prev_weekday(end)
    off = 18 if 3 < end.month < 11 or (end.month == 11 and end.day < 2) or (end.month == 3 and end.day >= 9) else 19
    return f"{start:%Y%m%d}{off:02d}00", f"{end:%Y%m%d}{off:02d}00"


def _api_list(cat: str, t0: str, t1: str) -> list[dict]:
    ns = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
    out, start = [], 0
    while True:
        r = requests.get(ARXIV_API, params={"search_query": f"cat:{cat} AND submittedDate:[{t0} TO {t1}]",
                                            "start": start, "max_results": 1000, "sortBy": "submittedDate",
                                            "sortOrder": "ascending"}, headers=UA, timeout=120)
        for wait in (60, 180, 600):          # 429 / 503：arXiv 让我们慢一点，按它的意思等
            if r.status_code not in (429, 503):
                break
            print(f"[backfill] arXiv {r.status_code}, waiting {wait}s", flush=True)
            time.sleep(wait)
            r = requests.get(r.url, headers=UA, timeout=120)
        r.raise_for_status()
        time.sleep(5)
        root = ET.fromstring(r.content)
        ents = root.findall("a:entry", ns)
        for e in ents:
            aid = re.sub(r"v\d+$", "", e.find("a:id", ns).text.rsplit("/abs/", 1)[-1])
            prim = e.find("x:primary_category", ns).get("term")
            out.append(dict(id=aid, kind="new" if prim == cat else "cross",
                            title=" ".join(e.find("a:title", ns).text.split()),
                            abstract=" ".join(e.find("a:summary", ns).text.split()),
                            authors=[a.find("a:name", ns).text for a in e.findall("a:author", ns)],
                            cats=[c.get("term") for c in e.findall("a:category", ns)], primary=prim))
        total = int(root.find("{http://a9.com/-/spec/opensearch/1.1/}totalResults").text or 0)
        start += len(ents)
        if not ents or start >= total:
            return out


def fetch_hist(day: str) -> list[dict]:
    """回补用：按提交时间窗口从 arXiv API 取某个公布日的论文（筛选规则与 fetch() 相同），再并上当天的 HF daily papers。"""
    t0, t1 = window(day)
    found = {}
    for cat in CATS:
        for it in _api_list(cat, t0, t1):
            if it["id"] in found:
                continue
            if cat == "cs.RO" or "cs.RO" in it["cats"] or EMB_RE.search(it["title"] + " " + it["abstract"]):
                found[it["id"]] = dict(it, kind="new" if it["primary"] in CATS else "cross", src=["arxiv"])
    d0 = Date.fromisoformat(day)
    for k in range(3):
        for x in _hf((d0 - timedelta(days=k)).isoformat()):
            p = x["paper"]
            hf = dict(hf_upvotes=p.get("upvotes", 0), github=p.get("githubRepo"), project=p.get("projectPage"),
                      hf_org=(x.get("organization") or {}).get("fullname") or (x.get("organization") or {}).get("name"))
            if p["id"] in found:
                found[p["id"]].update(hf)
                if "hf" not in found[p["id"]]["src"]:
                    found[p["id"]]["src"].append("hf")
            elif k == 0:
                found[p["id"]] = dict(id=p["id"], title=" ".join(p["title"].split()), abstract=" ".join(p["summary"].split()),
                                      authors=[a["name"] for a in p.get("authors", [])], cats=[], src=["hf"], **hf)
        time.sleep(1)
    return list(found.values())


def backfill(start: str, end: str, url: str | None = None) -> None:
    """按日期顺序回补 [start, end] 之间的工作日（已有 final.json 的跳过）。"""
    import fcntl
    lock = open(DATA / ".run.lock", "w")
    url = llm_base(url)
    if not url:
        raise SystemExit("[robodaily] 模型服务不在线")
    d, last = Date.fromisoformat(start), Date.fromisoformat(end)
    while d <= last:
        day = d.isoformat()
        d += timedelta(days=1)
        if Date.fromisoformat(day).weekday() >= 5 or (DATA / day / "final.json").exists():
            continue
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc)
        if now.hour == 1 and now.minute >= 45:    # 给每天 02:00 UTC 的定时任务让路
            time.sleep((60 - now.minute + 20) * 60)
        fcntl.flock(lock, fcntl.LOCK_EX)          # 不和每天的定时任务同时跑；每期之间释放
        try:
            t = time.time()
            cands = fetch_hist(day)
            print(f"[backfill] {day}: window {window(day)} -> {len(cands)} candidates", flush=True)
            process(day, cands, url)
            print(f"[backfill] {day} done in {(time.time() - t) / 60:.1f} min", flush=True)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
