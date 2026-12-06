#!/usr/bin/env python3
"""
ask.py - 离线问答路由：对 index.json 的分级提问（query.py 的产品面）
====================================================================
第一阶段（integrated_pipeline + index.py）把长视频编译成低成本索引；
本模块在索引之上做分级问答，全程不调 VLM（cost.vlm_calls 恒为 0）：

  L0 证据直答  ASR/OCR 文本与运动段按相关性打分，高分命中直接给证据
               （原文 + 时间区间 + 来源 + 分数），不回源、不采样。
  L1 候选区间  分数未达直答线但有相关条目时，按分数排序产出候选区间，
               供调用方决定是否回源精看。
  L2 回源密采样 给了原视频且有候选区间时，复用 query.run_focused_pipeline
               对候选区间 2× 密度重跑，focused 帧数计入成本报告。

无命中时 answered_at_level=None、evidence 为空——只报证据，不编答案。
打分复用 reconcile.py 的字符 2-gram 思路：问题词面覆盖率（子串命中）
+ 问题 2-gram 在条目中的召回率，加权求和。
"""

import argparse
import json
import os
import re
import sys

from .query import _merge_ranges, run_focused_pipeline
from .reconcile import _bigrams

#: L0 直答阈值 / L1 候选阈值（分数定义见 _score_text，0-1）
L0_MIN_SCORE = 0.4
L1_MIN_SCORE = 0.15

#: 提问词（中英）——不计入检索词面，避免“什么时候/在哪”类词污染打分
_STOP_TERMS = {
    "什么", "时候", "怎么", "为什", "什么时", "哪里", "哪儿", "如何",
    "what", "when", "where", "which", "who", "whom", "how", "why",
    "did", "does", "the", "is", "are", "was", "were", "in", "of", "to",
    "a", "an", "at", "on", "for",
}

#: 运动类意图词——命中时运动段可作为证据参与打分
_MOTION_INTENT = ("运动", "移动", "大幅", "剧烈",
                  "motion", "movement", "moving")

_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_CJK_RE = re.compile(r"[一-鿿]+")


def _tokenize(question):
    """问题分词：英文按词、中文按字符 2-gram（短句整词），去提问词与重复。"""
    terms = []
    for w in _WORD_RE.findall(question or ""):
        w = w.lower()
        if len(w) >= 2:
            terms.append(w)
    for run in _CJK_RE.findall(question or ""):
        if len(run) <= 2:
            terms.append(run)
        else:
            terms.extend(run[i:i + 2] for i in range(len(run) - 1))
    seen, out = set(), []
    for t in terms:
        if t not in _STOP_TERMS and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _score_text(question_bigrams, terms, text):
    """条目相关性（0-1）：0.6 × 词面子串覆盖率 + 0.4 × 问题 2-gram 召回率。"""
    if not text:
        return 0.0
    low = text.lower()
    if terms:
        hits = sum(1 for t in terms if t in low)
        term_cov = hits / len(terms)
    else:
        term_cov = 0.0
    if question_bigrams:
        text_bigrams = _bigrams(text)
        bigram_recall = len(question_bigrams & text_bigrams) / len(question_bigrams)
    else:
        bigram_recall = 0.0
    return round(0.6 * term_cov + 0.4 * bigram_recall, 4)


def _score_index(index, question):
    """对 index 的 asr/ocr 条目逐条打分，返回按分数降序的 evidence 候选列表。"""
    terms = _tokenize(question)
    q_bigrams = _bigrams(question or "")
    scored = []
    for seg in index.get("asr", []):
        s = _score_text(q_bigrams, terms, seg.get("text", ""))
        if s > 0:
            scored.append({
                "source": "asr",
                "text": seg.get("text", ""),
                "start": float(seg.get("t", 0.0)),
                "end": float(seg.get("end_t", seg.get("t", 0.0))),
                "score": s,
            })
    for item in index.get("ocr", []):
        s = _score_text(q_bigrams, terms, item.get("text", ""))
        if s > 0:
            t = float(item.get("t", 0.0))
            scored.append({
                "source": "ocr",
                "text": item.get("text", ""),
                "start": t,
                "end": t,
                "score": s,
            })
    scored.sort(key=lambda e: (-e["score"], e["start"]))
    return scored


def _motion_evidence(index, question, max_evidence):
    """运动意图问题：按 max_ratio 相对强度取最强的运动段作证据。"""
    q = (question or "").lower()
    if not any(k in q for k in _MOTION_INTENT):
        return []
    segs = [s for s in index.get("motion_segments", []) if s.get("max_ratio")]
    if not segs:
        return []
    peak = max(float(s["max_ratio"]) for s in segs)
    if peak <= 0:
        return []
    out = []
    for s in sorted(segs, key=lambda s: -float(s["max_ratio"])):
        rel = round(float(s["max_ratio"]) / peak, 4)
        if rel < 0.5:
            break
        out.append({
            "source": "motion",
            "text": f"运动段 max_ratio={s['max_ratio']}",
            "start": float(s.get("start", 0.0)),
            "end": float(s.get("end", s.get("start", 0.0))),
            "score": rel,
            "max_ratio": s["max_ratio"],
        })
        if len(out) >= max_evidence:
            break
    return out


def _ranges_from_evidence(evidence):
    """evidence 时间区间合并（复用 query._merge_ranges），带区间内最高分。"""
    if not evidence:
        return []
    pairs = [(e["start"], e["end"]) for e in evidence]
    merged = _merge_ranges(pairs)
    out = []
    for start, end in merged:
        best = max(e["score"] for e in evidence
                   if e["start"] <= end and e["end"] >= start)
        out.append({"start": start, "end": end, "score": best})
    return out


def ask_video(index, question, video_path=None, max_evidence=5, config=None):
    """对离线索引提问（分级路由 L0/L1/L2，零 VLM）。

    index: index.py 产出的 index dict（asr/ocr/attention_windows/
           keyframes/motion_segments）。
    video_path: 给出且文件存在、且 L1 有候选区间时才触发 L2 回源。
    返回 {"question", "answered_at_level", "evidence", "ranges", "cost"}，
    L2 触发时另带 "focused"（run_focused_pipeline 的原始返回）。
    """
    levels_tried = ["L0"]
    scored = _score_index(index, question)
    motion = _motion_evidence(index, question, max_evidence)

    # ---- L0：高分文本命中，或运动意图下的强运动段 ----
    l0 = [e for e in scored if e["score"] >= L0_MIN_SCORE]
    if l0 or motion:
        evidence = sorted(l0 + motion,
                          key=lambda e: (-e["score"], e["start"]))[:max_evidence]
        return {
            "question": question,
            "answered_at_level": "L0",
            "evidence": evidence,
            "ranges": _ranges_from_evidence(evidence),
            "cost": {"vlm_calls": 0, "levels_tried": levels_tried,
                     "focused_frames": 0},
        }

    # ---- L1：次优命中 → 按分数排序的候选区间 ----
    levels_tried.append("L1")
    l1 = [e for e in scored if e["score"] >= L1_MIN_SCORE]
    ranges = _ranges_from_evidence(l1)
    if not ranges:
        return {
            "question": question,
            "answered_at_level": None,
            "evidence": [],
            "ranges": [],
            "cost": {"vlm_calls": 0, "levels_tried": levels_tried,
                     "focused_frames": 0},
        }
    evidence = l1[:max_evidence]
    result = {
        "question": question,
        "answered_at_level": "L1",
        "evidence": evidence,
        "ranges": ranges,
        "cost": {"vlm_calls": 0, "levels_tried": levels_tried,
                 "focused_frames": 0},
    }

    # ---- L2：有原视频则回源密采样候选区间 ----
    if video_path and os.path.exists(video_path):
        levels_tried.append("L2")
        focused = run_focused_pipeline(
            video_path, None,
            [(r["start"], r["end"]) for r in ranges], config)
        result["focused"] = focused
        result["answered_at_level"] = "L2"
        result["cost"]["focused_frames"] = sum(
            len(f.get("keyframes", [])) for f in focused)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m vus.ask",
        description="对离线索引提问：分级路由 L0 直答 / L1 候选区间 / L2 回源（零 VLM）")
    parser.add_argument("index", help="index.json 路径（index.py 产物）")
    parser.add_argument("question", help="问题（自然语言，中英文均可）")
    parser.add_argument("--video", default=None,
                        help="原视频路径（给出且有候选区间时触发 L2 回源密采样）")
    parser.add_argument("--max-evidence", type=int, default=5,
                        help="最多返回的证据条数（默认 5）")
    args = parser.parse_args(argv)

    with open(args.index, encoding="utf-8") as f:
        index = json.load(f)
    result = ask_video(index, args.question, video_path=args.video,
                       max_evidence=args.max_evidence)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
