"""提交紀錄工具的完整流程（RESULTS.md §15.9）。

2026-10-07 這支模組被一次「切片替換」誤刪了 12 個函式，而 `predict.py` 吞掉了例外——
提交檔照樣產生，卻既沒登記也沒改名，沒有任何訊息。這裡把介面與流程釘住。
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import submissions as S  # noqa: E402


def _setup(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "LOG", str(tmp_path / "docs" / "s.csv"))
    monkeypatch.setattr(S, "DOC", str(tmp_path / "docs" / "S.md"))
    monkeypatch.setattr(S, "SUB_DIR", str(tmp_path / "subs"))
    monkeypatch.setattr(S, "cv_info", lambda v, gate=None: {"gate_version": "t", "cv_score": "0.7000"})


def _write(tmp_path, name, n):
    p = tmp_path / name
    p.write_text(json.dumps({"test/IR/image/test_001.jpg": [
        {"label": "hotspot", "points": [[0, 0], [n, 0], [n, 1]], "reason": "x"}]}), encoding="utf-8")
    return str(p)


def test_public_interface_is_complete():
    for name in ("record", "set_lb", "render", "show", "git_head", "git_dirty", "cv_info",
                 "env_info", "output_stats", "data_fingerprint", "id_filename"):
        assert callable(getattr(S, name, None)), name


def test_record_renames_to_id_and_dedups(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    a = S.record(_write(tmp_path, "_pending_a.json", 1), "v", commit="abc")
    b = S.record(_write(tmp_path, "_pending_b.json", 2), "v", commit="abc")
    assert (a, b) == ("S001", "S002")
    assert os.path.exists(tmp_path / "subs" / "s001.json")
    assert os.path.exists(tmp_path / "subs" / "s002.json")
    assert not os.path.exists(tmp_path / "_pending_a.json")
    # 同一份內容再登記一次 → 回傳既有編號，不另開
    again = S.record(_write(tmp_path, "_pending_c.json", 1), "v", commit="abc")
    assert again == "S001"


def test_leaderboard_breakdown_reaches_the_document(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    rid = S.record(_write(tmp_path, "_p.json", 1), "v", commit="abc")
    S.set_lb(rid, 0.1382067, tiou=0.19743, text=0.0, crack=0.0, hotspot=0.0, panel=0.59231, rank="54/56")
    doc = open(S.DOC, encoding="utf-8").read()
    assert "0.1382067" in doc and "0.59231" in doc and "54/56" in doc and "s001.json" in doc
