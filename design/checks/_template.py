"""D の自己検証の台本の雛形（#422 の F の 7355901870 の対策 3：道具の行が通らなければ、読む行を流さない。機械で順を強いる）。

使い方（新しい台本は、この形で書く）
    from _template import run_gated          # 同じフォルダに在る時。別の場所からは importlib で読む
    def tools():  ...  return ok             # ok：{"T1": True, ...}。道具の行（答えの分かっている行・通し）を流して、当たり外れの辞書を返す
    def main():   ...                        # 読む行（見込みを固定した後に流す）
    if __name__ == "__main__":
        if "--tools" in sys.argv:
            sys.exit(0 if all(tools().values()) else 1)     # 道具の行だけ。外れが在れば、終了の値を 1 にする
        else:
            run_gated(tools, main)           # 読む行は、必ず道具の行を先に流し、全て当たりの時だけ流れる
決まり
  - 読む行の入口を、`run_gated` の外に置かない（`main()` を直接呼ぶ口を作らない）。
  - 道具の行には、読む行の全ての組を最も小さい正しい大きさで流す「通し」を入れる。
  - 値を文書に引く時は、記録のファイルと鍵（どの行・どの量か）を併記する（同じコメントの対策 1）。
確かめ：`python _template.py --selftest`（道具の行が外れ・空・辞書でない時に、読む行が呼ばれず、終了の値が 1 になること。全て当たりの時だけ呼ばれること）。
"""

from __future__ import annotations

import sys


def run_gated(tools, reading):
    """道具の行（tools）が全て当たりの時だけ、読む行（reading）を流す。そうでなければ、終了の値 1 で止まる。"""
    ok = tools()
    if not (isinstance(ok, dict) and len(ok) > 0 and all(v is True or v == 1 for v in ok.values())):
        print("道具の行が通っていないので、読む行は流さない（%s）" % (ok if isinstance(ok, dict) else "道具の行が辞書を返していない"))
        sys.exit(1)
    return reading()


def _selftest():
    called = []
    cases = (("外れが 1 つ", lambda: {"T1": True, "T2": False}, False), ("空", lambda: {}, False), ("辞書でない", lambda: None, False),
             ("全て当たり", lambda: {"T1": True, "T2": True}, True))
    good = True
    for name, tl, expect in cases:
        called.clear()
        code = 0
        try:
            run_gated(tl, lambda: called.append(1))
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
