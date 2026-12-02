"""D の自己検証の台本の雛形（#422 の F の対策：7355901870 の 3〔道具の行が通らなければ、読む行を流さない〕、7356524317〔感度の行〕。機械で順を強いる）。

使い方（順 46 からの新しい台本は、この形で書く）
    from _template import entry              # 同じフォルダに在る時。別の場所からは importlib で読む
    def tools():  ...  return ok             # ok：{"T1": True, ..., "S1 感度": True}。道具の行を流して、当たり外れの辞書を返す
    def main():   ...                        # 読む行（見込みを固定した後に流す）
    if __name__ == "__main__":
        entry(tools, main)                   # `--tools`：道具の行だけ（外れ・感度の行なしは、終了の値 1）。引数なし：道具の行が全て当たりの時だけ、読む行
決まり
  - 読む行の入口を、`entry`（古い台本は `run_gated`）の外に置かない（`main()` を直接呼ぶ口を作らない）。
  - 道具の行は 3 種類を入れる：(i) 答えの分かっている行（道具が正しいか）、(ii) **感度の行**（鍵の名に「感度」を入れる。確かめたい効果を、わざと入れた場合に、
    その配置・その読む量で、読みが測りうる大きさで変わること。効果が見えない配置の読みは「読めない」）、(iii) 読む行の全ての組を最も小さい正しい大きさで流す「通し」。
    `entry` は、鍵の名に「感度」を含む行が 1 つも無ければ、読む行を流さない。
  - 界面の近くの次数は、相ごとの相対の誤差で、界面のセルの中の位置を格子に依らず固定して読む（順 45 の食い違いの元）。
  - 値を文書に引く時は、記録のファイルと鍵（どの行・どの量か）を併記する（7355901870 の対策 1）。
  - **試作の配置・設定（どの流れ・どの界面・どのパラメタか）を文書に書く時も、台本・事例のファイルと行（式）を併記する**（#422 の F の 7358206177。開いて読んでいないなら「未確認」と書く）。
  - `run_gated` は、感度の行の決まりより前の台本（順 40〜42・45）のために残す。新しい台本では使わない。
  - **見込みと線は、道具の行の結果を見る前に固定して push する**（#422 の F の 7358777743 の (a)）。新しい台本は `entry2(tools, main, PRED, __file__)` を使う：
    台本のファイルが、コミット済みで、遠隔の枝に在る時だけ、道具の行も読む行も流れる（流した後に見込みを書き足すと、ファイルが変わるので、次は push するまで流れない）。
  - **各線に、大きさの見積もりを併記する**（同 (b)）。`PRED = {"名前": {"線": "…", "見積もり": "式か、既にある記録の値（ファイルと鍵）"}}`。見積もりの無い線が在れば、`entry2` は流さない。
  - 欠けを持つと分かっている形は、見込みの表に入れない。入れる時は、対照（負の対照）と明記する（同 (3)）。
  - `entry` は、この決まりより前の台本（順 46〜50・53）のために残す。新しい台本では使わない。
確かめ：`python _template.py --selftest`（道具の行が外れ・空・辞書でない・感度の行が無い・見込みの表や見積もりが無い・push していない時に、読む行が呼ばれず、終了の値が 1 になること。全てそろった時だけ呼ばれること）。
"""

from __future__ import annotations

import sys

SENS = "感度"


def _verdict(ok, need_sensitivity):
    if not (isinstance(ok, dict) and len(ok) > 0):
        return False, "道具の行が辞書を返していない（か、空）"
    if not all(v is True or v == 1 for v in ok.values()):
        return False, "外れ：%s" % "・".join(str(k) for k, v in ok.items() if not (v is True or v == 1))
    if need_sensitivity and not any(SENS in str(k) for k in ok):
        return False, "感度の行（鍵の名に「感度」）が無い"
    return True, ""


def run_gated(tools, reading):
    """古い台本の口。道具の行（tools）が全て当たりの時だけ、読む行（reading）を流す。そうでなければ、終了の値 1 で止まる。"""
    good, why = _verdict(tools(), need_sensitivity=False)
    if not good:
        print("道具の行が通っていないので、読む行は流さない（%s）" % why)
        sys.exit(1)
    return reading()


def entry(tools, reading):
    """新しい台本の口。`--tools`：道具の行だけ。引数なし：道具の行が全て当たりで、感度の行が在る時だけ、読む行を流す。"""
    good, why = _verdict(tools(), need_sensitivity=True)
    if not good:
        print("道具の行が通っていない（%s）%s" % (why, "" if "--tools" in sys.argv else "ので、読む行は流さない"))
        sys.exit(1)
    if "--tools" in sys.argv:
        sys.exit(0)
    return reading()


def _pushed(path):
    """台本のファイルが、作業の木で変わっておらず、その最後のコミットが遠隔の枝に在るか。戻り値：(真偽, 理由)。"""
    import os
    import subprocess
    d = os.path.dirname(os.path.abspath(path))

    def git(*a):
        return subprocess.run(("git",) + a, cwd=d, capture_output=True, text=True)
    r = git("status", "--porcelain", "--", os.path.basename(path))
    if r.returncode != 0:
        return False, "git で確かめられない"
    if r.stdout.strip():
        return False, "台本が、コミットされていない変更を持つ"
    c = git("log", "-1", "--format=%H", "--", os.path.basename(path)).stdout.strip()
    if not c:
        return False, "台本が、コミットされていない"
    if not git("branch", "-r", "--contains", c).stdout.strip():
        return False, "台本の最後のコミットが、遠隔の枝に無い（push していない）"
    return True, ""


def entry2(tools, reading, predictions, script, pushed_check=_pushed):
    """順 54 からの口。見込み（線 + 見積もり）が台本に書かれ、台本が push 済みの時だけ、道具の行・読む行を流す。その後は `entry` と同じ。"""
    bad = None
    if not (isinstance(predictions, dict) and len(predictions) > 0):
        bad = "見込みの表（PRED）が無い"
    else:
        for k, v in predictions.items():
            if not (isinstance(v, dict) and str(v.get("線", "")).strip() and str(v.get("見積もり", "")).strip()):
                bad = "線か、大きさの見積もりが無い：%s" % k
                break
    if bad is None:
        okp, why = pushed_check(script)
        if not okp:
            bad = why
    if bad is not None:
        print("流さない（%s）。見込みと線を固定して push してから。" % bad)
        sys.exit(1)
    return entry(tools, reading)


def _selftest():
    called = []
    cases = (("古い口・外れが 1 つ", run_gated, lambda: {"T1": True, "T2": False}, False), ("古い口・空", run_gated, lambda: {}, False),
             ("古い口・辞書でない", run_gated, lambda: None, False), ("古い口・全て当たり", run_gated, lambda: {"T1": True, "T2": True}, True),
             ("新しい口・外れが 1 つ", entry, lambda: {"T1": True, "S1 感度": False}, False), ("新しい口・感度の行が無い", entry, lambda: {"T1": True, "T2": True}, False),
             ("新しい口・空", entry, lambda: {}, False), ("新しい口・全て当たり（感度の行つき）", entry, lambda: {"T1": True, "S1 感度": True}, True))
    P_ok = {"Q1": {"線": "[1.8, 2.2]", "見積もり": "対の次数 2"}}
    yes, no = (lambda p: (True, "")), (lambda p: (False, "push していない"))
    all_ok = lambda: {"T1": True, "S1 感度": True}                      # noqa: E731
    e2 = lambda pred, chk: (lambda tl, rd: entry2(tl, rd, pred, "x.py", pushed_check=chk))   # noqa: E731
    cases = cases + (("順 54 からの口・見込みの表が無い", e2(None, yes), all_ok, False), ("順 54 からの口・見積もりが無い", e2({"Q1": {"線": "[1.8, 2.2]"}}, yes), all_ok, False),
                     ("順 54 からの口・push していない", e2(P_ok, no), all_ok, False), ("順 54 からの口・そろっている", e2(P_ok, yes), all_ok, True))
    good = True
    for name, fn, tl, expect in cases:
        called.clear()
        code = 0
        try:
            fn(tl, lambda: called.append(1))
        except SystemExit as e:
            code = e.code
        ran = bool(called)
        ok = (ran == expect) and ((code == 0) == expect)
        good = good and ok
        print("  %s：読む行が流れた = %s、終了の値 = %s  %s" % (name, ran, code, "当たり" if ok else "外れ"))
    print("門の確かめ：%s" % ("当たり" if good else "外れ"))
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
