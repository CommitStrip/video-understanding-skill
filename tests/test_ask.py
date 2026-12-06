"""离线问答路由（vus.ask）单元测试：手工 index，不依赖视频与模型。

L2 回源用 monkeypatch 替换 run_focused_pipeline，避免真实视频解码。
"""
import json

import vus.ask as ask_mod
from vus.ask import ask_video


def _make_index(asr=None, ocr=None, attention=None, motion=None):
    return {
        "asr": asr or [],
        "ocr": ocr or [],
        "attention_windows": attention or [],
        "keyframes": [],
        "motion_segments": motion or [],
    }


# ==================== L0 证据直答 ====================

def test_l0_hit_english_asr():
    index = _make_index(asr=[
        {"t": 100.0, "end_t": 108.0,
         "text": "Now let me explain the attention mechanism in detail"},
        {"t": 200.0, "end_t": 205.0, "text": "Let us take a short break"},
    ])
    res = ask_video(index, "When does the teacher explain the attention mechanism?")
    assert res["answered_at_level"] == "L0"
    assert res["evidence"][0]["source"] == "asr"
    assert res["evidence"][0]["start"] == 100.0
    assert "attention mechanism" in res["evidence"][0]["text"]
    assert res["evidence"][0]["score"] >= ask_mod.L0_MIN_SCORE
    assert res["ranges"] and res["ranges"][0]["start"] <= 100.0
    assert res["cost"] == {"vlm_calls": 0, "levels_tried": ["L0"],
                           "focused_frames": 0}


def test_l0_hit_chinese_asr():
    index = _make_index(asr=[
        {"t": 60.0, "end_t": 66.0, "text": "这一节我们讲注意力机制的原理"},
        {"t": 300.0, "end_t": 305.0, "text": "下课前布置一下作业"},
    ])
    res = ask_video(index, "注意力机制是什么时候讲的？")
    assert res["answered_at_level"] == "L0"
    assert res["evidence"][0]["start"] == 60.0
    assert "注意力机制" in res["evidence"][0]["text"]
    assert res["cost"]["vlm_calls"] == 0


def test_l0_hit_ocr():
    index = _make_index(ocr=[{"t": 42.0, "text": "期末考试安排 FINAL EXAM"}])
    res = ask_video(index, "期末考试在第几周？")
    assert res["answered_at_level"] == "L0"
    assert res["evidence"][0]["source"] == "ocr"
    assert res["evidence"][0]["start"] == 42.0


def test_l0_motion_intent_uses_strongest_segment():
    index = _make_index(motion=[
        {"start": 10.0, "end": 14.0, "max_ratio": 0.01},
        {"start": 90.0, "end": 99.0, "max_ratio": 0.08},
        {"start": 150.0, "end": 153.0, "max_ratio": 0.02},
    ])
    res = ask_video(index, "什么时候运动最剧烈？")
    assert res["answered_at_level"] == "L0"
    assert res["evidence"][0]["source"] == "motion"
    assert res["evidence"][0]["start"] == 90.0
    assert res["evidence"][0]["score"] == 1.0  # 相对最强段
    assert res["cost"]["vlm_calls"] == 0


# ==================== L1 候选区间 ====================

def test_l1_partial_match_returns_ranked_ranges():
    index = _make_index(asr=[
        {"t": 500.0, "end_t": 512.0, "text": "长江的水文特征主要体现在流量上"},
    ])
    res = ask_video(index, "长江的流量变化有什么规律？")
    assert res["answered_at_level"] == "L1"
    assert res["evidence"] and res["evidence"][0]["start"] == 500.0
    assert ask_mod.L1_MIN_SCORE <= res["evidence"][0]["score"] < ask_mod.L0_MIN_SCORE
    assert res["ranges"] == [{"start": 500.0, "end": 512.0,
                              "score": res["evidence"][0]["score"]}]
    assert res["cost"]["levels_tried"] == ["L0", "L1"]
    assert res["cost"]["focused_frames"] == 0


# ==================== L2 回源（monkeypatch） ====================

def test_l2_focused_pipeline_via_monkeypatch(tmp_path, monkeypatch):
    index = _make_index(asr=[
        {"t": 500.0, "end_t": 512.0, "text": "长江的水文特征主要体现在流量上"},
    ])
    video = tmp_path / "fake.mp4"
    video.write_bytes(b"not a real video")  # 只需存在，解码被假函数替代

    calls = {}

    def fake_focused(video_path, output_dir, ranges, config=None):
        calls["ranges"] = ranges
        return [{"range": [500.0, 512.0],
                 "keyframes": [{"t": 501.0}, {"t": 505.0}, {"t": 511.0}],
                 "motion_segments": []}]

    monkeypatch.setattr(ask_mod, "run_focused_pipeline", fake_focused)
    res = ask_video(index, "长江的流量变化有什么规律？", video_path=str(video))
    assert res["answered_at_level"] == "L2"
    assert calls["ranges"] == [(500.0, 512.0)]
    assert res["cost"]["focused_frames"] == 3
    assert res["cost"]["levels_tried"] == ["L0", "L1", "L2"]
    assert res["cost"]["vlm_calls"] == 0
    assert res["focused"][0]["keyframes"][0]["t"] == 501.0


def test_l2_skipped_without_existing_video():
    index = _make_index(asr=[
        {"t": 500.0, "end_t": 512.0, "text": "长江的水文特征主要体现在流量上"},
    ])
    res = ask_video(index, "长江的流量变化有什么规律？",
                    video_path="/nonexistent/nope.mp4")
    assert res["answered_at_level"] == "L1"  # 文件不存在不触发回源
    assert "focused" not in res


# ==================== 无命中 ====================

def test_no_hit_returns_none_level():
    index = _make_index(asr=[
        {"t": 0.0, "end_t": 5.0, "text": "今天我们做红烧肉，先热锅倒油"},
    ])
    res = ask_video(index, "量子纠缠的贝尔不等式怎么验证？")
    assert res["answered_at_level"] is None
    assert res["evidence"] == []
    assert res["ranges"] == []
    assert res["cost"]["vlm_calls"] == 0
    assert res["cost"]["levels_tried"] == ["L0", "L1"]


def test_empty_index_no_hit():
    res = ask_video(_make_index(), "anything at all?")
    assert res["answered_at_level"] is None
    assert res["evidence"] == []


# ==================== CLI ====================

def test_cli_outputs_json(tmp_path, capsys):
    index = _make_index(asr=[
        {"t": 100.0, "end_t": 108.0,
         "text": "Now let me explain the attention mechanism in detail"},
    ])
    p = tmp_path / "index.json"
    p.write_text(json.dumps(index), encoding="utf-8")
    rc = ask_mod.main([str(p), "When does the teacher explain the attention mechanism?"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["answered_at_level"] == "L0"
    assert out["question"].startswith("When does the teacher")
