"""The user's instruction 30 item 3 (#180; A implements; C and E's review of #501 applied): the merge condition checked by
the machine. decide(head_sha, comments) -> (ok, reasons). Per reviewer C (【C …) and E (【E …):
  counted   only comments by the repository's people (author_association OWNER, MEMBER or COLLABORATOR); anyone can
            write "【C 監修】…判定：OK" on a public repository.
  verdict   (F 7348017470: the format is fixed) read from the FIRST LINE only: the word right after the first "判定：" (bold
            marks and spaces between are allowed). OK, optionally closing "**", then the end, "（", "(" or "。" -> OK ("、…", "ではない", a backtick: UNREAD);
            要修正・不成立・NG・差し戻し・保留・取り下げ -> NG; anything else ("OK ではない", "PC の期待の語は…", no
            "判定：" on the first line) -> UNREAD, which counts as NOT OK (fail-closed).
            A comment is a verdict comment if its body has the word 判定 or a 7+ hex hash anywhere; others (hand-offs)
            are skipped. So a 判定：要修正 on the second line makes an UNREAD verdict, never lets an older OK stand.
  latest    the latest verdict comment of each reviewer must be OK and must name the head on its first line (the short
            hash, 7+ hex characters, a prefix of the head sha).
The format (docs/operations.md §8): first line `【C 監修】#N … head `abc1234` …：**判定：OK**` (or 判定：要修正), the
head's 7 characters on the same line. Lines not in this format are not counted as OK (the safe side).
deleted   (#422 F 7348101871, the counter-measure of #501's overwrite) every file that EXISTED on the base and loses lines in
            the PR (GitHub's pulls/N/files: status != "added" and deletions > 0) must be listed by path below a heading
            "## 既にある行の削除" in the PR body; otherwise the merge is refused. `python tools/ops/merge_check.py --list N`
            prints that section to paste.
identity  (#422 記録 12 の対策 (3)、ユーザーの指示その 57。C 7449578649、E 7449625663、F の決定 7449585946)
            C's latest OK verdict must carry `方式の同一性：<同一|等価|比較|基準|該当なし>`.
            該当なし: if the PR changes basilisk_cupy/・prototypes/・cases/ *.py, C's line needs `理由：…` and E's latest
            OK needs the words 該当なしの理由を確かめた. Otherwise nothing is checked (C's word).
            Otherwise C's verdict needs `要る類：` (one of CLASSES, the gate's values), `門の名札：`, `門の出力：<path>.json
            [#<key>.<key>]` (opclass.gate_output's record at the head), `門の再生成：`<命令>` head `<7>` 出力 `<16>``
            (C ran the gate again: the head and the first 16 hex of the output file's SHA-256) and `引用：<path>::<名>`
            (the functions C read; 名 may be Class.method); 等価 also needs `証明：`. The tool checks at the PR's head:
            each cited file exists and defines the name; the output has GATE_KEYS, status OK, class == need == 門の名札,
            head (the commit the gate ran at) is the PR's head or an ancestor after which only the output file and docs/
            changed (compare), gate_sha256 == SHA-256 of GATE_CODE on main, 門の範囲 == the gate's SCOPE on main; C's
            門の再生成 names that same commit; every citation is an operator the gate
            judged (space_ops op == <module>:<名>, module_sha == SHA-256 of the cited file); the output file's bytes' SHA-256
            starts with C's 16 hex; 同一 needs 要る類 == 門の名札. Conflicting lines or fields are refused. Paths with
            ? # % & .. or a leading / are refused before gh is called. A file the contents API does not return (> 1 MB)
            is reported as unreadable. Limits: the tool ties C's citation to the gate's operators; whether a function is
            CCD is the gate's symbol check (periodic, uniform) and C's reading (walls, interfaces: E's M11). 要る類 is
            C's word, not yet read from the plan row (next step). The command in 門の再生成 is C's word: only the 16 hex
            of the output bind it (C 7449814196 minor 3). The gate writes its output in a fixed form (sort_keys, indent).
Usage: python tools/ops/merge_check.py <pr-number>  -> prints JSON with the FULL head sha it checked; exit 0 iff ok.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import subprocess
import sys

# The research repository by name (#145 7692740596 item 3, the renaming's stage 0 (c)): the old and the new name of
# the same repository, chosen by RESEARCH_REPO (default: the new name from stage 2 on). Any third name stops the tool
# (exit 64): the name never decides which reviews a PR needs. Remove the old name only after stage 2 (see the PR).
RESEARCH_REPOS = ("t0m0h1r0/basilisk-cupy", "t0m0h1r0/ccd-two-phase")


def research_repo(env=None):
    name = (os.environ if env is None else env).get("RESEARCH_REPO", RESEARCH_REPOS[1])   # stage 2: the new name
    if name not in RESEARCH_REPOS:
        sys.stderr.write("研究のリポジトリの名が許す物でない：%r（許す：%s）\n" % (name, ", ".join(RESEARCH_REPOS)))
        raise SystemExit(64)
    return "repos/" + name


REPO = research_repo()
REVIEWERS = {"C": "【C", "E": "【E"}
PEOPLE = {"OWNER", "MEMBER", "COLLABORATOR"}
JUDGE = re.compile(r"判定[：:][\s*]*(.*)")
HEX = re.compile(r"(?<![0-9a-fA-F])[0-9a-f]{7,40}(?![0-9a-fA-F])")
OK_RE = re.compile(r"^OK(?:\*\*)?\s*(?:$|[（(。])")   # C (#501, harness #137): not 、 * ` or a word after OK
NG_RE = re.compile(r"^(要修正|不成立|NG|差し戻し|保留|取り下げ)")


def counted(c):
    return c.get("author_association") in PEOPLE


def verdict(body):
    """'OK' | 'NG' | 'UNREAD' | None (not a verdict comment)."""
    if "判定" not in body and not HEX.search(body):
        return None
    first = body.lstrip().split("\n", 1)[0]
    m = JUDGE.search(first)
    if not m:
        return "UNREAD"
    w = m.group(1)
    if OK_RE.match(w):
        return "OK"
    if NG_RE.match(w):
        return "NG"
    return "UNREAD"


def names_head(body, head_sha):
    first = body.lstrip().split("\n", 1)[0]
    return any(head_sha.lower().startswith(h) for h in HEX.findall(first.lower()))


# harness #144 の場所の規則（F：研究の側にも同じ規則。ai-research-harness の tools/ops/verdict.py の PATH_RULES を写した）。
# 上から順に、最初に当たった行を使う。"C"・"E"＝その担当、"C,E"＝両方、"C|E"＝どちらか 1 人の OK で足りる（ただし、もう一方が
# 判定を書いていれば、その最新も OK であること）。当たらない場所は両方。ラベル needs:・本文の「要る監修：」は、担当を足すだけ。
# 1 行目は F（#520）の足し：外部の調べのノートは C 1 人。"*" を含む行は fnmatch、他は場所の頭の一致。
PATH_RULES = (
    ("docs/notes/*_external_survey*.md", "C"),
    # C #522 7693150589 2: the files that decide the reviews and the merge are C and E (one role alone must not rewrite
    # the rules that decide which reviews are needed)
    ("tools/ops/merge_check.py", "C,E"), ("tools/ops/merge_pr.sh", "C,E"), ("tools/ops/post_checked.sh", "C,E"),
    ("tools/ops/hooks/", "C,E"), ("tests/test_merge_check.py", "C,E"), ("docs/operations.md", "C,E"),
    ("basilisk_cupy/", "C"),
    ("design/", "C"), ("docs/checks/", "C"), ("tools/derive_", "C"),
    (".github/", "E"), ("tools/ops/", "E"), ("tests/", "E"),
    ("docs/notes/", "C,E"), ("docs/figures/", "C,E"),
    ("docs/development.md", "C|E"), ("README.md", "C|E"),
)
BODY_NEED = re.compile(r"^\s*要る監修\s*[：:]\s*(.+)$", re.M)


def _hit(path, pat):
    """A glob (with "*"), a prefix (a rule ending in "/" -- a directory -- or "_" -- a name prefix such as
    tools/derive_), or else one file, matched exactly (C #522 7693150589 1: README.md.evil is not README.md)."""
    import fnmatch
    if "*" in pat:
        return fnmatch.fnmatchcase(path, pat)
    if pat.endswith(("/", "_")):
        return path.startswith(pat)
    return path == pat


def rule_for(path):
    for pat, need in PATH_RULES:
        if _hit(path, pat):
            return need
    return "C,E"


def required(files=None, extra=()):
    """The slots of the reviews needed ("C", "E", "C|E"). files unknown -> both. extra (labels, body) only adds."""
    slots = set()
    for f in (files or [""]):
        need = rule_for(f) if files else "C,E"
        slots |= set(need.split(",")) if "|" not in need else {need}
    slots |= {x for x in extra if x in REVIEWERS}
    if "C" in slots and "E" in slots:
        slots.discard("C|E")
    return [x for x in ("C", "E", "C|E") if x in slots]


FILES_MAX = 3000                       # GitHub lists at most about 3000 files of a PR (C #522 7693150589 3)


def rule_files(entries):
    """The changed paths for the place rules, or None (= both C and E) when the list may be cut."""
    return None if len(entries) >= FILES_MAX else changed_paths(entries)


def changed_paths(entries):
    """The changed files; a rename counts its old place too (harness #144, E's important 1)."""
    out = []
    for e in entries:
        out.append(e["filename"])
        if e.get("previous_filename"):
            out.append(e["previous_filename"])
    return out


def extra_from(labels, body):
    out = [l.split(":", 1)[1].upper() for l in labels if l.startswith("needs:")]
    for m in BODY_NEED.finditer(body or ""):
        out += [x for x in ("C", "E") if x in m.group(1)]
    return tuple(x for x in out if x in REVIEWERS)


def one(head_sha, comments, who, gate_only=None):
    """(good, reason): who's latest verdict comment is an OK naming the head (or, with gate_only, an older head
    when the only change since is the gate's outputs written again: gate_only_reasons, from main)."""
    prefix = REVIEWERS[who]
    mine = [c for c in comments if c.get("body", "").lstrip().startswith(prefix) and counted(c)
            and verdict(c["body"]) is not None]
    if not mine:
        return False, "%s：判定のコメントが無い" % who
    last = max(mine, key=lambda c: c["created_at"])
    v = verdict(last["body"])
    if v != "OK":
        return False, "%s：最新の判定（%s）が OK でない（%s）" % (who, last["created_at"], "読めない" if v == "UNREAD" else "NG")
    if not names_head(last["body"], head_sha):
        first = last["body"].lstrip().split("\n", 1)[0].lower()
        if gate_only is not None and any(not gate_only(h) for h in HEX.findall(first)):
            return True, ""                  # the change since the named head is the gate's outputs only
        return False, ("%s：最新の OK（%s）の 1 行目が今の head %s を名指していない（名指し：%s）"
                       % (who, last["created_at"], head_sha[:7], ", ".join(sorted(h[:7] for h in HEX.findall(first))) or "なし"))
    return True, ""


GATE_OUT = re.compile(r"^docs/figures/[A-Za-z0-9_.-]*gate[A-Za-z0-9_.-]*\.json$")   # the gate's output files
GATE_FREE = ("gate_sha256", "head", "reason", "space_scope")       # keys a re-run of the gate may change (#422 B 15-25)
OP_FREE = ("module_sha",)


def gate_same(old, new):
    """Two gate outputs that say the same thing: every key but GATE_FREE equal, and the operators the same but for
    OP_FREE (a re-run of the gate at another commit or with another gate code)."""
    if not (isinstance(old, dict) and isinstance(new, dict)):
        return False
    keys = set(old) | set(new)
    if any(old.get(k) != new.get(k) for k in keys - set(GATE_FREE) - {"space_ops"}):
        return False
    a, b = old.get("space_ops"), new.get("space_ops")
    if not (isinstance(a, list) and isinstance(b, list)) or len(a) != len(b):
        return False
    strip = lambda o: {k: v for k, v in o.items() if k not in OP_FREE} if isinstance(o, dict) else o   # noqa: E731
    return all(strip(x) == strip(y) for x, y in zip(a, b))


def op_path(op):
    """module:qualname -> the module's file path (prototypes.g1.x:f -> prototypes/g1/x.py)."""
    mod = str(op).split(":", 1)[0]
    return mod.replace(".", "/") + ".py" if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", mod) else None


def gate_only_reasons(compare_old, fetch_old, fetch_head, fetch_main, compare_head=None):
    """[] when the PR's head differs from an OK'd older head ONLY by the gate's outputs written again (#422 B record 15,
    line 25: a regeneration after the gate's code changed on main needs no new OK): the older head is an ancestor,
    every changed file is a gate output (GATE_OUT), present at both, the gate's answer (GATE_KEYS), status OK, its
    gate_sha256 = SHA-256 of the gate's code on main, and the same verdict as at the older head (gate_same); and
    (E #592 7470889248 important) the output was written again: every operator's module_sha is the SHA-256 of its
    file at the head, and the commit the gate ran at (its "head") is new (not the older output's) and an ancestor of
    (or) the PR's head (compare_head). Limit: an output edited by hand to look so is not told apart without running
    the gate again (the record is not authenticated: prototypes/opclass's note). Otherwise the reasons (the OK then
    has to name the head as before)."""
    c = compare_old
    if c is None:
        return ["比べが読めない"]
    if c.get("status") != "ahead" or c.get("behind_by") != 0:
        return ["OK の head の子孫でない（%s）" % c.get("status")]
    files = c.get("files") or []
    if not files or len(files) >= COMPARE_MAX:
        return ["変わったファイルが無いか、多すぎる"]
    other = [x for x in files if not GATE_OUT.match(x)]
    if other:
        return ["門の出力の他が変わった：%s" % ", ".join(sorted(other)[:5])]
    code, why = _read(fetch_main, GATE_CODE, "門のコード（main）")
    if why:
        return [why]
    r = []
    for path in files:
        a, wa = _read(fetch_old, path, "OK の head の門の出力")
        b, wb = _read(fetch_head, path, "今の head の門の出力")
        if wa or wb:
            r.append(wa or wb)
            continue
        try:
            oa, ob = json.loads(a.decode("utf-8")), json.loads(b.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            r.append("%s が JSON として読めない" % path)
            continue
        if not (isinstance(ob, dict) and all(k in ob for k in GATE_KEYS)):
            r.append("%s が門の答えでない" % path)
        elif ob["status"] != "OK" or ob["gate_sha256"] != _sha(code):
            r.append("%s：門の答えが OK でないか、門のコードが main と違う" % path)
        elif not gate_same(oa, ob):
            r.append("%s：門の判定が OK の head の物と違う" % path)
        else:
            r += _regenerated(path, oa, ob, fetch_head, compare_head)
    return r


def _regenerated(path, oa, ob, fetch_head, compare_head):
    """The output was written again at a new commit of this PR, with the head's operator files."""
    r = []
    ran = str(ob.get("head", ""))
    if not re.fullmatch(r"[0-9a-f]{40}", ran):
        return ["%s：門を走らせたコミットが 40 桁の hash でない" % path]
    if ran == str(oa.get("head", "")):
        r.append("%s：門を走らせたコミットが古い出力と同じ（出し直していない）" % path)
    c = compare_head(ran) if compare_head else None
    if c is None:
        r.append("%s：門を走らせたコミットと PR の head の比べが読めない" % path)
    elif c.get("status") not in ("ahead", "identical") or c.get("behind_by") != 0:
        r.append("%s：門を走らせたコミットが PR の head の祖先でない（%s）" % (path, c.get("status")))
    for o in ob.get("space_ops") or []:
        fp = op_path(o.get("op")) if isinstance(o, dict) else None
        b, why = _read(fetch_head, fp, "作用素のファイル（head）") if fp else (None, "作用素の名が読めない")
        if why:
            r.append("%s：%s" % (path, why))
        elif o.get("module_sha") != _sha(b):
            r.append("%s：作用素 %s の module_sha が、head のファイルの SHA-256 と違う" % (path, o.get("op")))
    return r


def decide(head_sha, comments, files=None, extra=(), gate_only=None):
    """The reviews the changed places need (required: harness #144's rules), each by one(); gate_only(older_sha) ->
    reasons: an OK naming an older head counts when the only change since is the gate's outputs written again
    (gate_only_reasons)."""
    reasons = []
    for slot in required(files, extra):
        if slot == "C|E":
            res = {w: one(head_sha, comments, w) for w in ("C", "E")}
            spoke = {w: r for w, r in res.items() if not r[1].endswith("判定のコメントが無い")}
            if not (any(g for g, _ in res.values()) and all(g for g, _ in spoke.values())):
                reasons.append("C か E（どちらか 1 人）：通さない（" + "／".join(r for _, r in res.values() if r) + "）")
            continue
        good, why = one(head_sha, comments, slot, gate_only)
        if not good:
            reasons.append(why)
    return not reasons, reasons


IDENT = re.compile(r"方式の同一性[：:]\s*(同一|等価|比較|基準|該当なし)")
FIELD = re.compile(r"^\s*[-*]?\s*(要る類|門の名札|門の出力|門の再生成|門の範囲|引用|証明|理由)[：:]\s*(.+?)\s*$", re.M)
CLASSES = ("CCD", "CCD の消去形", "CCD から導いた作用素", "CD", "基準")   # the gate's own values (#542; T6: #145 B 7454244860, #567)
NAME = r"[A-Za-z_][A-Za-z0-9_]*"
CITE = re.compile(r"^`?([A-Za-z0-9_./-]+\.py)::(%s(?:\.%s)*)`?$" % (NAME, NAME))
SAFE_PATH = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_./-]*$")      # no ? # % & or a leading / (E 7449625663 important 1)
OUTPUT = re.compile(r"^`?([A-Za-z0-9_][A-Za-z0-9_./-]*\.json)(?:#([A-Za-z0-9_.]+))?`?$")      # <path>[#<key>.<key>]
REGEN = re.compile(r"`([^`]+)`.*?head\s*`?([0-9a-f]{7,40})`?.*?出力\s*`?([0-9a-f]{16})\b")
GATE_CODE = "prototypes/opclass.py"                # the gate's code; its SHA-256 on main must be in the output
GATE_KEYS = ("space_operator_class", "status", "need", "gate_sha256", "head", "space_ops")   # opclass.gate_output (#542)
def gate_scope(source):
    """The gate's SCOPE (C 7449814196 minor 2), read from the gate's code by its syntax tree, not by a pattern (C: #551
    wrote it over 2 lines in parentheses). Safe side (E 7452105109): SCOPE must be bound exactly once in the whole module,
    and that one binding must be a top-level ``SCOPE = <str>`` (or annotated) whose value is str literals, adjacent or
    joined by +. Anything else (bytes, -, f-strings, names, two bindings) is None.
    Bindings counted (C 7452165591 minor 1, E 7452168385): a Name stored or deleted (assignments of every form, augmented,
    in if/for/with/functions, tuple targets, chains, walrus, del); def/class names; import names (``as`` first, else the
    first part of the dotted name) and ``from x import *``; ``except ... as``; match captures (``as``, ``*rest``,
    ``**rest``); ``global``/``nonlocal`` naming SCOPE; and the str literal "SCOPE" itself (``globals()["SCOPE"]``,
    ``setattr(mod, "SCOPE", ...)``). Not counted: a name built at run time (``"SC" + "OPE"``, exec of built text); the
    gate is main's code checked by C and E and its SHA-256 is matched with the output, so that is the remaining limit."""
    import ast

    def value(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            a, b = value(node.left), value(node.right)
            return None if a is None or b is None else a + b
        return None
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    def others(n):
        """Names bound by a node that is not an ast.Name ("*" may bind any name)."""
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return [n.name]
        if isinstance(n, ast.alias):
            return [n.asname or n.name.split(".")[0]]
        if isinstance(n, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
            return [n.name] if n.name else []
        if isinstance(n, ast.MatchMapping):
            return [n.rest] if n.rest else []
        if isinstance(n, (ast.Global, ast.Nonlocal)):
            return list(n.names)
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value == "SCOPE":
            return ["SCOPE"]
        return []
    binds = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "SCOPE"
             and isinstance(n.ctx, (ast.Store, ast.Del))]
    if len(binds) != 1 or any(x in ("SCOPE", "*") for n in ast.walk(tree) for x in others(n)):
        return None
    for st in tree.body:
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and st.targets[0] is binds[0]:
            return value(st.value)
        if isinstance(st, ast.AnnAssign) and st.target is binds[0] and st.value is not None:
            return value(st.value)
    return None


COMPARE_MAX = 300                                  # GitHub's compare lists at most 300 files: more is unreadable
OPERATOR_FILE = re.compile(r"^(basilisk_cupy|prototypes|cases)/.*\.py$")
E_NA = "該当なしの理由を確かめた"
TOO_BIG = "TOO_BIG"                               # fetch() result for a file the contents API does not return (> 1 MB)


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _read(fetch, path, what):
    """(bytes, reason): reason is None when the file was read."""
    if not SAFE_PATH.match(path) or ".." in path.split("/"):
        return None, "%sのパスが不正：%s" % (what, path)
    b = fetch(path)
    if b is TOO_BIG:
        return None, "%sが読めない（1 MB を超え、contents API が中身を返さない）：%s" % (what, path)
    if b is None:
        return None, "%sが無い：%s" % (what, path)
    return b, None


def _gate_reasons(f, fetch, fetch_main, head, cited, compare, old_fetch=None):
    m = OUTPUT.match(f["門の出力"])
    if not m:
        return ["C：門の出力の形が違う（<path>.json[#<鍵>.<鍵>]）：%s" % f["門の出力"]]
    raw, why = _read(fetch, m.group(1), "門の出力（head）")
    if why:
        return ["C：" + why]
    try:
        obj = json.loads(raw.decode("utf-8"))
        for k in (m.group(2) or "").split(".") if m.group(2) else []:
            obj = obj[k]
    except (ValueError, UnicodeDecodeError, KeyError, TypeError):
        return ["C：門の出力が JSON として読めないか、%s の鍵が無い" % (m.group(2) or "最上位")]
    if not isinstance(obj, dict) or not all(k in obj for k in GATE_KEYS):
        return ["C：門の出力に %s の欄が無い（門の道具 opclass.gate_output の答えでない）" % "・".join(GATE_KEYS)]
    r = []
    if obj["status"] != "OK":
        r.append("C：門の答えが OK でない（%s）" % obj["status"])
    if obj["space_operator_class"] != f["門の名札"]:
        r.append("C：門の名札（%s）が、門の出力の答え（%s）と違う" % (f["門の名札"], obj["space_operator_class"]))
    if obj["need"] != f["門の名札"]:
        r.append("C：門を走らせた要る類（need：%s）が、門の名札（%s）と違う" % (obj["need"], f["門の名札"]))
    ran = str(obj["head"])
    if not re.fullmatch(r"[0-9a-f]{40}", ran):
        r.append("C：門の出力の head が 40 桁の hash でない")
    elif ran != head:                         # F 7449821192 / C 7449814196 important 1: the output is committed after the run
        c = compare(ran) if compare else None
        if c is None:
            r.append("C：門を走らせたコミット %s と PR の head の比べが読めない" % ran[:7])
        elif c.get("status") != "ahead" or c.get("behind_by") != 0:
            r.append("C：PR の head が、門を走らせたコミット %s の子孫でない（%s）" % (ran[:7], c.get("status")))
        elif len(c.get("files") or []) >= COMPARE_MAX:
            r.append("C：門を走らせたコミットの後の変更が多すぎて読めない（%d 件以上）" % COMPARE_MAX)
        else:
            other = sorted(x for x in c.get("files") or [] if x != m.group(1) and not x.startswith("docs/"))
            if other:
                r.append("C：門を走らせたコミット %s の後に、門の出力と docs/ の他が変わった：%s" % (ran[:7], ", ".join(other[:5])))
    b, why = _read(fetch_main, GATE_CODE, "門のコード（main）")
    if why:
        r.append("C：" + why)
    else:
        if _sha(b) != obj["gate_sha256"]:
            r.append("C：門のコード %s の SHA-256 が main と違う（出力 %s、main %s）"
                     % (GATE_CODE, str(obj["gate_sha256"])[:16], _sha(b)[:16]))
        scope = gate_scope(b.decode("utf-8", "replace"))
        if scope is None:
            r.append("C：main の門のコードに SCOPE が無い（文字列の定数の代入）")
        elif f.get("門の範囲") != scope:
            r.append("C：「門の範囲：」が、門の SCOPE（%s）と違うか無い" % scope)
    ops = {o.get("op"): o for o in obj["space_ops"] if isinstance(o, dict)} if isinstance(obj["space_ops"], list) else {}
    for c, sha in cited:                      # E 7449625663 important 2: the cited function is an operator the gate judged
        path, name = CITE.match(c).groups()
        op = "%s:%s" % (path[:-3].replace("/", "."), name)
        if op not in ops:
            r.append("C：引用 %s が、門の判定した作用素（space_ops）に無い（%s）" % (c, op))
        elif ops[op].get("module_sha") != sha:
            r.append("C：引用 %s のファイルの SHA-256 が、門の判定した作用素の物と違う" % c)
    g = REGEN.search(f["門の再生成"])
    if not g:
        r.append("C：門の再生成の形が違う（`<命令>` head `<7 字>` 出力 `<SHA-256 の先頭 16 字>`）")
    else:
        rr = []
        if not ran.startswith(g.group(2)):
            rr.append("C：門の再生成の head（%s）が、門の出力の head（門を走らせたコミット）と違う" % g.group(2))
        if g.group(3) != _sha(raw)[:16]:
            rr.append("C：C が再生成した門の出力（%s）が、PR の門の出力（%s）と違う" % (g.group(3), _sha(raw)[:16]))
        if rr and old_fetch is not None:      # the OK named an older head and only the gate's outputs changed since:
            ob, _w = _read(old_fetch, m.group(1), "OK の head の門の出力")      # C's line holds for the older output
            try:
                oo = json.loads(ob.decode("utf-8")) if ob else None
                for k in (m.group(2) or "").split(".") if m.group(2) else []:
                    oo = oo[k]
            except (ValueError, UnicodeDecodeError, KeyError, TypeError):
                oo = None
            if (ob is not None and isinstance(oo, dict) and str(oo.get("head", "")).startswith(g.group(2))
                    and g.group(3) == _sha(ob)[:16] and gate_same(oo, obj)):
                rr = []
        r += rr
    return r


def identity_reasons(body, fetch, head="", fetch_main=None, changed=(), e_body="", compare=None, old_fetch=None):
    """Reasons (empty = ok) for C's latest OK verdict. fetch(path) / fetch_main(path) -> bytes at the PR head / on
    main, None if absent, TOO_BIG if unreadable. changed: the PR's file paths. e_body: E's latest OK verdict.
    compare(base) -> {status, behind_by, files} of base...head (GitHub's compare), or None if unreadable."""
    kinds = set(IDENT.findall(body or ""))
    if not kinds:
        return ["C：最新の OK に「方式の同一性：（同一|等価|比較|基準|該当なし）」の行が無い"]
    if len(kinds) > 1:
        return ["C：方式の同一性の行が食い違う（%s）" % "・".join(sorted(kinds))]
    kind = kinds.pop()
    f, r = {}, []
    for k, v in FIELD.findall(body):
        v = v.strip().strip("`") if k != "門の再生成" else v.strip()
        if f.setdefault(k, v) != v:
            r.append("C：「%s：」の行が食い違う" % k)
    if kind == "該当なし":
        ops = sorted(p for p in changed if OPERATOR_FILE.match(p))
        if ops:                                   # F 7449585946 (C's item 4): an operator file changes
            if "理由" not in f:
                r.append("C：作用素のファイル（%s）を変える PR で、該当なしに「理由：」の行が無い" % ops[0])
            if E_NA not in (e_body or ""):
                r.append("E：作用素のファイルを変える PR で、最新の OK に「%s」の行が無い" % E_NA)
        return r
    for k in ("要る類", "門の名札", "門の出力", "門の再生成", "引用"):
        if k not in f:
            r.append("C：方式の同一性が%sなのに「%s：」の行が無い" % (kind, k))
    if r:
        return r
    if f["要る類"] not in CLASSES:
        r.append("C：要る類が門の類（%s）に無い：%s" % ("・".join(CLASSES), f["要る類"]))
    cites = [c.strip() for c in re.split(r"[,、]", f["引用"]) if c.strip()]
    if not cites:
        r.append("C：引用が空")
    cited = []
    for c in cites:
        cm = CITE.match(c)
        if not cm:
            r.append("C：引用の形が違う（<path>::<名>）：%s" % c)
            continue
        b, why = _read(fetch, cm.group(1), "引用のファイル（head）")
        if why:
            r.append("C：" + why)
        else:
            last = cm.group(2).split(".")[-1]
            if not re.search(r"^\s*(def|class)\s+%s\b|^%s\s*=" % (re.escape(last), re.escape(last)),
                             b.decode("utf-8", "replace"), re.M):
                r.append("C：引用の名が、そのファイルに定義されていない：%s" % c)
            else:
                cited.append((c, _sha(b)))
    r += _gate_reasons(f, fetch, fetch_main or (lambda p: None), head, cited, compare, old_fetch)
    if kind == "同一" and f["要る類"] != f["門の名札"]:
        r.append("C：方式の同一性が同一なのに、要る類（%s）と門の名札（%s）が違う" % (f["要る類"], f["門の名札"]))
    if kind == "等価" and "証明" not in f:
        r.append("C：方式の同一性が等価なのに「証明：」の行が無い")
    return r


def latest_ok(comments, who):
    """The latest verdict comment of reviewer who ('C' / 'E') if it is OK, else None."""
    mine = [c for c in comments if c.get("body", "").lstrip().startswith(REVIEWERS[who]) and counted(c)
            and verdict(c["body"]) is not None]
    if not mine:
        return None
    last = max(mine, key=lambda c: c["created_at"])
    return last if verdict(last["body"]) == "OK" else None


def latest_c_ok(comments):
    return latest_ok(comments, "C")


DEL_HEAD = "## 既にある行の削除"


def removed_existing(files):
    return [(f["filename"], f["deletions"]) for f in files if f.get("status") != "added" and f.get("deletions", 0) > 0]


def deletions_listed(files, body):
    """Reasons (empty = ok): files of the base that lose lines and are not listed under DEL_HEAD in the PR body."""
    body = body or ""
    i = body.find(DEL_HEAD)
    sec = body[i + len(DEL_HEAD):].split("\n## ", 1)[0] if i >= 0 else ""
    miss = [p for p, _ in removed_existing(files) if p not in sec]
    return ["PR の本文の「%s」に無い、既にあるファイルの行の削除：%s" % (DEL_HEAD[3:], ", ".join(miss))] if miss else []


def section(files):
    rows = removed_existing(files)
    return DEL_HEAD + "\n" + ("\n".join("- `%s` −%d 行" % r for r in rows) if rows else "- なし")


PAGE, MAX_PAGES = 100, 100             # one constant for the request and the stop (E #522 7355358207)


def _get_all(path):
    """Every page (per_page=PAGE&page=N: --paginate can stop after the first page). The request's per_page and the
    "last page" test read the same PAGE (two separate 100s let per_page=99 stop after the first page unseen)."""
    out, page = [], 1
    while True:
        sep = "&" if "?" in path else "?"
        got = json.loads(subprocess.check_output(["gh", "api", "%s%sper_page=%d&page=%d" % (path, sep, PAGE, page)]))
        out += got
        if len(got) < PAGE:
            return out
        page += 1
        if page > MAX_PAGES:                             # a page that never shrinks: refuse rather than loop
            raise RuntimeError("more than %d pages: %s" % (MAX_PAGES, path))


def _files(n):
    return _get_all("%s/pulls/%s/files" % (REPO, n))


def _fetch_at(ref):
    """fetch(path) -> the file's bytes at ref, None if absent, TOO_BIG if the contents API gives no content."""
    def fetch(path):
        if not SAFE_PATH.match(path) or ".." in path.split("/"):
            return None
        p = subprocess.run(["gh", "api", "%s/contents/%s?ref=%s" % (REPO, path, ref), "--jq",
                            "{content: .content, encoding: .encoding, size: .size}"], capture_output=True, text=True)
        if p.returncode != 0:
            return None
        try:
            d = json.loads(p.stdout)
            if d.get("encoding") != "base64" or (not d.get("content") and d.get("size")):
                return TOO_BIG
            return base64.b64decode(d.get("content") or "")
        except (ValueError, AttributeError):
            return None
    return fetch


def _compare_to(head):
    def compare(base):
        if not re.fullmatch(r"[0-9a-f]{40}", base):
            return None
        p = subprocess.run(["gh", "api", "%s/compare/%s...%s" % (REPO, base, head), "--jq",
                            "{status: .status, behind_by: .behind_by, files: [.files[]? | .filename, (.previous_filename // empty)]}"],
                           capture_output=True, text=True)
        try:
            return json.loads(p.stdout) if p.returncode == 0 else None
        except ValueError:
            return None
    return compare


def _full_sha(h):
    p = subprocess.run(["gh", "api", "%s/commits/%s" % (REPO, h), "--jq", ".sha"], capture_output=True, text=True)
    s = p.stdout.strip()
    return s if p.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", s) else None


IMPACT_HEAD = "## 門の変更が効く PR"


def _open_prs():
    out = subprocess.check_output(["gh", "api", "--paginate", "%s/pulls?state=open&per_page=100" % REPO, "--jq",
                                   ".[].number"], text=True)
    return [int(x) for x in out.split()]


def gate_impact(n, open_prs, files_of):
    """The open PRs (not n) holding a gate output (GATE_OUT): after a change of the gate's code their outputs name
    the old gate_sha256 and must be written again (#422 B record 15, line 25: tell before, not after)."""
    out = []
    for m in open_prs:
        if int(m) == int(n):
            continue
        gates = sorted(f["filename"] for f in files_of(m) if GATE_OUT.match(f["filename"]))
        if gates:
            out.append((int(m), gates))
    return out


def impact_section(rows):
    return IMPACT_HEAD + "\n" + ("\n".join("- #%d：%s" % (m, "、".join("`%s`" % g for g in gs)) for m, gs in rows)
                                  if rows else "- なし")


def impact_listed(files, body, n, open_prs=None, files_of=None):
    """A PR changing the gate's code lists, in its body under IMPACT_HEAD, every open PR whose gate outputs it makes
    stale (so they are told before the merge, not after)."""
    if not any(f["filename"] == GATE_CODE for f in files):
        return []
    if open_prs is None:
        open_prs = _open_prs()
    rows = gate_impact(n, open_prs, files_of or _files)
    body = body or ""
    i = body.find(IMPACT_HEAD)
    if i < 0:
        return ["門のコードを変える PR の本文に「%s」が無い（merge_check.py --impact %s で作る）" % (IMPACT_HEAD[3:], n)]
    sec = body[i + len(IMPACT_HEAD):].split("\n## ", 1)[0]
    miss = [m for m, _ in rows if not re.search(r"#%d(?!\d)" % m, sec)]
    return ["「%s」に無い開いた PR：%s" % (IMPACT_HEAD[3:], ", ".join("#%d" % m for m in miss))] if miss else []


def main(argv):
    if argv[0] == "--list":
        print(section(_files(argv[1])))
        return 0
    if argv[0] == "--impact":
        opens = _open_prs()
        print(impact_section(gate_impact(argv[1], opens, _files)))
        return 0
    n = argv[0]
    pr = json.loads(subprocess.check_output(["gh", "api", "%s/pulls/%s" % (REPO, n), "--jq",
                                             "{sha: .head.sha, body: .body, labels: [.labels[].name]}"]))
    head = pr["sha"]
    comments = _get_all("%s/issues/%s/comments" % (REPO, n))
    entries = _files(n)
    files = rule_files(entries)
    extra = extra_from(pr.get("labels") or [], pr.get("body"))
    accepted = {}

    def gate_only(h):                         # an OK naming an older head h: the gate's outputs only since?
        full = _full_sha(h)
        if full is None:
            return ["head %s が読めない" % h]
        r = gate_only_reasons(_compare_to(head)(full), _fetch_at(full), _fetch_at(head), _fetch_at("main"),
                              _compare_to(head))
        if not r:
            accepted[h] = full
        return r
    ok, reasons = decide(head, comments, files, extra, gate_only)
    c_ok, e_ok = latest_ok(comments, "C"), latest_ok(comments, "E")
    if c_ok is not None:                      # C's OK exists: its identity line is checked against the head
        first = c_ok["body"].lstrip().split("\n", 1)[0].lower()
        old = next((accepted[h] for h in HEX.findall(first) if h in accepted), None)
        reasons += identity_reasons(c_ok["body"], _fetch_at(head), head, _fetch_at("main"),
                                    [x["filename"] for x in entries], (e_ok or {}).get("body", ""), _compare_to(head),
                                    _fetch_at(old) if old else None)
    reasons += deletions_listed(entries, pr["body"])
    reasons += impact_listed(entries, pr["body"], n)
    ok = not reasons
    print(json.dumps({"pr": n, "head": head, "ok": ok, "required": required(files, extra), "reasons": reasons},
                     ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
