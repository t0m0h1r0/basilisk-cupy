"""The user's instruction 30 item 3: the merge condition. The fixture is the REAL #498 comments (gh api output), where C's
OK named an older head (645bf25) and E's OK the merged head (2a0d7a1): the checker must refuse it."""

import copy
import importlib.util
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
spec = importlib.util.spec_from_file_location("mc", os.path.join(ROOT, "tools", "ops", "merge_check.py"))
MC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MC)
FX = json.load(open(os.path.join(ROOT, "tests", "fixtures", "pr498_comments.json"), encoding="utf-8"))


def test_real_498_is_refused_for_a_stale_c_ok():
    ok, reasons = MC.decide(FX["head_sha"], FX["comments"])
    assert not ok
    assert any(r.startswith("C：") and "645bf25" in r for r in reasons)
    assert not any(r.startswith("E：") for r in reasons)


def test_accepts_when_both_name_the_head():
    cs = copy.deepcopy(FX["comments"])
    cs.append({"user": {"login": "x"}, "created_at": "2026-12-02T13:50:00Z",
               "body": "【C 監修】#498（head `2a0d7a1`）の確認：**判定：OK**。"})
    ok, reasons = MC.decide(FX["head_sha"], cs)
    assert ok, reasons


def test_refuses_a_later_ng_and_a_missing_reviewer():
    cs = copy.deepcopy(FX["comments"]) + [{"user": {"login": "x"}, "created_at": "2026-12-02T13:50:00Z",
                                           "body": "【C 監修】#498（head `2a0d7a1`）：**判定：OK**。"},
                                          {"user": {"login": "x"}, "created_at": "2026-12-02T13:55:00Z",
                                           "body": "【E 品質保証】#498（head `2a0d7a1`）：**要修正**（重要 1）"}]
    ok, reasons = MC.decide(FX["head_sha"], cs)
    assert not ok and any(r.startswith("E：") and "OK でない" in r for r in reasons)
    ok, reasons = MC.decide(FX["head_sha"], [c for c in cs if not c["body"].startswith("【E")])
    assert not ok and any(r.startswith("E：") and "無い" in r for r in reasons)


def test_a_push_after_the_ok_is_refused():
    """The OKs name 2a0d7a1; a new head (a push after the review) must be refused."""
    cs = copy.deepcopy(FX["comments"]) + [{"user": {"login": "x"}, "created_at": "2026-12-02T13:50:00Z",
                                           "body": "【C 監修】#498（head `2a0d7a1`）：**判定：OK**。"}]
    ok, reasons = MC.decide("0123456789abcdef0123456789abcdef01234567", cs)
    assert not ok and len(reasons) == 2
