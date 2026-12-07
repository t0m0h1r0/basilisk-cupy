"""#422 B record 15, line 25 / 34: merge_check's gate-only acceptance and the gate-change impact section, and
prototypes/runkit.CaseStore (per-case records for long runs)."""

import hashlib
import importlib.util
import json
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("merge_check_g", os.path.join(HERE, "..", "tools", "ops", "merge_check.py"))
MC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MC)

GATE_CODE = b"# the gate's code\nSCOPE = 'x'\n"
SHA_NEW = hashlib.sha256(GATE_CODE).hexdigest()


def out(sha, head, msha="a" * 64, cls="CCD から導いた作用素"):
    return {"space_operator_class": cls, "status": "OK", "need": cls, "gate_sha256": sha, "head": head,
            "reason": "r", "space_scope": "s",
            "space_ops": [{"op": "prototypes.x:f", "args": [64], "symbol": cls, "match": "m", "module_sha": msha,
                           "table": "OK"}]}


OP_FILE = b"def f():\n    return 1\n"
OP_SHA = hashlib.sha256(OP_FILE).hexdigest()
OLD = out("0" * 64, "1" * 40)
NEW = out(SHA_NEW, "2" * 40, msha=OP_SHA)
PATH = "docs/figures/x_gate.json"
AHEAD = {"status": "ahead", "behind_by": 0, "files": [PATH]}
HEADF = {"prototypes/x.py": OP_FILE}


_DEF = object()


def go(cmp_=_DEF, old=OLD, new=NEW, head_files=None, cmp_head=lambda ran: {"status": "ahead", "behind_by": 0}):
    hf = dict(HEADF if head_files is None else head_files)
    hf[PATH] = enc(new)
    return MC.gate_only_reasons(AHEAD if cmp_ is _DEF else cmp_, fetcher({PATH: enc(old)}), fetcher(hf),
                                fetcher({MC.GATE_CODE: GATE_CODE}), cmp_head)


def fetcher(files):
    return lambda p: files.get(p)


def enc(o):
    return json.dumps(o).encode()


def test_gate_same():
    assert MC.gate_same(OLD, NEW)
    o = NEW["space_ops"][0]
    for k, v in (("op", "prototypes.y:g"), ("args", [32]), ("match", "other"), ("table", "hash が表と違う")):
        assert not MC.gate_same(OLD, dict(NEW, space_ops=[dict(o, **{k: v})])), k
    assert not MC.gate_same(OLD, dict(NEW, extra=1))                            # an extra key in the new output
    assert not MC.gate_same(dict(OLD, extra=1), NEW)
    assert MC.GATE_FREE == ("gate_sha256", "head", "reason", "space_scope") and MC.OP_FREE == ("module_sha",)
    assert not MC.gate_same(OLD, dict(NEW, space_operator_class="CCD"))
    assert not MC.gate_same(OLD, dict(NEW, status="INVALID"))
    ops = [dict(NEW["space_ops"][0], symbol="CCD")]
    assert not MC.gate_same(OLD, dict(NEW, space_ops=ops))
    assert not MC.gate_same(OLD, dict(NEW, space_ops=[]))


def test_gate_only_accepts_a_regeneration():
    assert go() == []
    assert go(cmp_head=lambda ran: {"status": "identical", "behind_by": 0}) == []


@pytest.mark.parametrize("kw,why", [
    (dict(new=dict(OLD, gate_sha256=SHA_NEW)), "出し直していない"),                         # E's S1: a copy
    (dict(new=out(SHA_NEW, "2" * 40, msha="f" * 64)), "module_sha"),                       # E's S2
    (dict(head_files={}), "作用素のファイル"),
    (dict(new=out(SHA_NEW, "2" * 39, msha=OP_SHA)), "40 桁"),
    (dict(cmp_head=lambda ran: {"status": "diverged", "behind_by": 2}), "祖先でない"),
    (dict(cmp_head=lambda ran: None), "比べが読めない"),
])
def test_gate_only_needs_a_regeneration(kw, why):
    r = go(**kw)
    assert r and any(why in x for x in r), r


@pytest.mark.parametrize("cmp_,old,new,why", [
    ({"status": "ahead", "behind_by": 0, "files": [PATH, "prototypes/x.py"]}, OLD, NEW, "門の出力の他"),
    ({"status": "diverged", "behind_by": 1, "files": [PATH]}, OLD, NEW, "子孫でない"),
    (None, OLD, NEW, "比べが読めない"),
    ({"status": "ahead", "behind_by": 0, "files": []}, OLD, NEW, "無いか"),
    ({"status": "ahead", "behind_by": 0, "files": [PATH]}, OLD, dict(NEW, gate_sha256="9" * 64), "main と違う"),
    ({"status": "ahead", "behind_by": 0, "files": [PATH]}, OLD, dict(NEW, status="INVALID"), "OK でない"),
    ({"status": "ahead", "behind_by": 0, "files": [PATH]}, OLD, dict(NEW, need="CCD"), "判定が"),
    ({"status": "ahead", "behind_by": 0, "files": ["docs/notes/a.md"]}, OLD, NEW, "門の出力の他"),
])
def test_gate_only_refuses(cmp_, old, new, why):
    r = go(cmp_, old, new)
    assert r and any(why in x for x in r), r


def test_gate_only_refuses_a_cut_list():
    """GitHub's compare lists at most COMPARE_MAX files: a full list may hide other files."""
    files = ["docs/figures/g%03d_gate.json" % i for i in range(MC.COMPARE_MAX)]
    r = go({"status": "ahead", "behind_by": 0, "files": files})
    assert r and "多すぎる" in r[0]


@pytest.mark.parametrize("new,why", [
    ({k: v for k, v in NEW.items() if k != "status"}, "門の答えでない"),
    (None, "無い"),
])
def test_gate_only_reasons_not_exceptions(new, why):
    hf = dict(HEADF)
    if new is not None:
        hf[PATH] = enc(new)
    r = MC.gate_only_reasons(AHEAD, fetcher({PATH: enc(OLD)}), fetcher(hf), fetcher({MC.GATE_CODE: GATE_CODE}),
                             lambda ran: {"status": "ahead", "behind_by": 0})
    assert r and any(why in x for x in r), r
    r = MC.gate_only_reasons(AHEAD, fetcher({}), fetcher(dict(HEADF, **{PATH: enc(NEW)})),
                             fetcher({MC.GATE_CODE: GATE_CODE}), lambda ran: {"status": "ahead", "behind_by": 0})
    assert r and any("OK の head の門の出力が無い" in x for x in r), r


def comments(head7):
    base = {"author_association": "OWNER", "created_at": "2026-12-07T00:00:00Z"}
    return [dict(base, body="【C 監査】#1 head `%s`：判定：OK" % head7),
            dict(base, body="【E 品質保証】#1 head `%s`：判定：OK" % head7)]


def test_decide_any_named_hash():
    """The first line may name several hashes (an output's SHA-256 too): one older head with the gate's outputs
    only since is enough."""
    base = {"author_association": "OWNER", "created_at": "2026-12-07T00:00:00Z"}
    cs = [dict(base, body="【C 監査】#1 head `abcdef1` 出力 `0123456789abcdef`：判定：OK"),
          dict(base, body="【E 品質保証】#1 head `abcdef1`：判定：OK")]
    ok, r = MC.decide("c" * 40, cs, gate_only=lambda h: [] if h.startswith("abcdef1") else ["no"])
    assert ok, r


def test_decide_with_gate_only():
    head = "c" * 40
    ok, r = MC.decide(head, comments("abcdef1"))
    assert not ok and len(r) == 2                              # the older head without the callback
    ok, r = MC.decide(head, comments("abcdef1"), gate_only=lambda h: [])
    assert ok, r
    ok, r = MC.decide(head, comments("abcdef1"), gate_only=lambda h: ["no"])
    assert not ok


def test_regen_line_holds_for_the_older_output():
    """_gate_reasons: C's 門の再生成 named the older output; with old_fetch (gate-only accepted) it still counts."""
    head = "2" * 40
    raw_old, raw_new = enc(OLD), enc(NEW)
    f = {"門の出力": PATH, "門の名札": NEW["need"], "門の範囲": "s",
         "門の再生成": "`python -m prototypes.opclass s.json x out.json` head `1111111` 出力 `%s`"
                     % hashlib.sha256(raw_old).hexdigest()[:16]}
    code = b"SCOPE = 's'\n"
    obj_new = dict(NEW, gate_sha256=hashlib.sha256(code).hexdigest())
    fe = fetcher({PATH: enc(obj_new)})
    fm = fetcher({MC.GATE_CODE: code})
    r = MC._gate_reasons(f, fe, fm, head, [], None)
    assert any("門の再生成" in x or "再生成した" in x for x in r)
    r2 = MC._gate_reasons(f, fe, fm, head, [], None, old_fetch=fetcher({PATH: raw_old}))
    assert not any("門の再生成" in x or "再生成した" in x for x in r2), r2
    other_old = enc(dict(OLD, reason="another run"))           # the older output is not the one C regenerated
    r3 = MC._gate_reasons(f, fe, fm, head, [], None, old_fetch=fetcher({PATH: other_old}))
    assert any("再生成した" in x for x in r3)
    f4 = dict(f, 門の再生成=f["門の再生成"].replace("1111111", "3333333"))   # C's line names another run's head
    r4 = MC._gate_reasons(f4, fe, fm, head, [], None, old_fetch=fetcher({PATH: raw_old}))
    assert any("門の再生成の head" in x for x in r4)
    old_cls = enc(dict(OLD, space_operator_class="CCD", need="CCD"))   # the older output said another class
    f5 = dict(f, 門の再生成=f["門の再生成"].replace(hashlib.sha256(raw_old).hexdigest()[:16],
                                                     hashlib.sha256(old_cls).hexdigest()[:16]))
    r5 = MC._gate_reasons(f5, fe, fm, head, [], None, old_fetch=fetcher({PATH: old_cls}))
    assert any("再生成した" in x for x in r5)


def test_impact_listed():
    files = [{"filename": MC.GATE_CODE}]
    others = {5: [{"filename": "docs/figures/a_gate.json"}], 6: [{"filename": "prototypes/x.py"}],
              7: [{"filename": "docs/figures/b_gate_d2.json"}, {"filename": "docs/figures/b.json"}]}
    of = lambda m: others.get(int(m), [])                      # noqa: E731
    rows = MC.gate_impact(9, [5, 6, 7, 9], of)
    assert rows == [(5, ["docs/figures/a_gate.json"]), (7, ["docs/figures/b_gate_d2.json"])]
    sec = MC.impact_section(rows)
    assert sec.startswith(MC.IMPACT_HEAD) and "#5" in sec and "#7" in sec
    assert MC.impact_listed(files, "本文\n" + sec, 9, [5, 6, 7], of) == []
    assert MC.impact_listed(files, "本文", 9, [5, 6, 7], of)                       # no section
    r = MC.impact_listed(files, MC.IMPACT_HEAD + "\n- #5\n", 9, [5, 6, 7], of)
    assert r and "#7" in r[0]
    r = MC.impact_listed(files, MC.IMPACT_HEAD + "\n- #57\n- #7\n", 9, [5, 7], of)    # #57 is not #5
    assert r and "#5" in r[0]
    assert MC.impact_listed([{"filename": "prototypes/x.py"}], "", 9, [5], of) == []    # not a gate PR
    assert MC.impact_section([]) == MC.IMPACT_HEAD + "\n- なし"
    assert MC.impact_listed(files, "本文だけ", 9, [6], of)                       # the section even with no PR hit
    assert MC.impact_listed(files, MC.IMPACT_HEAD + "\n- なし", 9, [6], of) == []
    r = MC.impact_listed(files, MC.IMPACT_HEAD + "\n- #5\n\n## 次の節\n- #7\n", 9, [5, 7], of)   # the section ends
    assert r and "#7" in r[0]
    assert MC.gate_impact(5, [5, 7], of) == [(7, ["docs/figures/b_gate_d2.json"])]          # not itself


# ---------------------------------------------------------------- runkit
def test_casestore(tmp_path):
    import sys
    sys.path.insert(0, os.path.join(HERE, ".."))
    from prototypes.runkit import CaseStore
    d = tmp_path / "runs"
    s = CaseStore(str(d), "c1")
    s.put("a_1", {"x": 1})
    assert s.has("a_1") and not s.has("b_2") and s.get("a_1") == {"x": 1}
    assert s.load_all(["a_1", "b_2"]) == {"a_1": {"x": 1}} and s.read_back == 0
    with pytest.raises(RuntimeError):
        CaseStore(str(d), "c1")                                 # not empty, no resume
    with pytest.raises(RuntimeError):
        CaseStore(str(d), "c2", resume=True)                    # other code
    s2 = CaseStore(str(d), "c1", resume=True)
    assert s2.load_all(["a_1"]) == {"a_1": {"x": 1}} and s2.read_back == 1
    with pytest.raises(ValueError):
        s2.put("../x", {})
    (d / "zz.json").write_text(json.dumps({"key": "zz", "code_sha": "c2", "record": {}}))
    with pytest.raises(RuntimeError):
        s2.get("zz")                                            # a record of other code is not read
    names = sorted(os.listdir(d))
    assert not any(n.endswith(".tmp") for n in names)
    e = tmp_path / "nomanifest"
    e.mkdir()
    (e / "a.json").write_text("{}")
    with pytest.raises(RuntimeError, match="without"):
        CaseStore(str(e), "c1", resume=True)
    f = tmp_path / "settings"
    CaseStore(str(f), "c1", settings={"n": [16, 24]}).put("x", 1)
    with pytest.raises(RuntimeError, match="settings"):
        CaseStore(str(f), "c1", resume=True, settings={"n": [16, 32]})
    assert CaseStore(str(f), "c1", resume=True, settings={"n": [16, 24]}).get("x") == 1
