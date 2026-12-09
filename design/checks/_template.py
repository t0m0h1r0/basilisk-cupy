"""D の自己検証の台本の雛形（1 つのファイル）。#422 の F の対策を、機械で強いる形にまとめた物：
7355901870 の 3（道具の行が通らなければ読む行を流さない）、7356524317（感度の行）、7358206177（試作の配置・設定の出所の併記）、
7358777743（見込みと線を道具の結果より前に push、線の大きさの見積もり）、7359458967（読みごとの感度の行、比べる時刻が特別でない確かめ、push の直前に別の命令で PR の状態）。

使い方（次の順からの新しい台本は、この形で書く）
    from _template import entry3
    PRED = {"名前": {"線": "…",                       # 当たり外れを決める線
                    "見積もり": "…",                  # 線の大きさの見積もり（式か、既にある記録のファイルと鍵）
                    "感度": "S1 感度",                # **この読みを覆う感度の行の鍵**（tools() が返す辞書の鍵。効果を入れた時に、この読む量が変わる事を見る行）
                    "時刻": "…"}}                     # **比べる時刻が特別でない確かめ**（下の「比べる時刻」）。時間発展でない読みは「該当しない：理由」
    def tools():  ...  return ok                      # {"T1": True, ..., "S1 感度": True}
    def main():   ...                                 # 読む行
    if __name__ == "__main__":
        entry3(tools, main, PRED, __file__)           # `--tools`：道具の行だけ。引数なし：読む行
  entry3 が流す条件（1 つでも欠ければ、道具の行も読む行も流さず、終了の値 1）：
    (a) 台本のファイルが、コミット済みで、遠隔の枝に在る（見込みと線を、道具の行の結果より前に push）。
    (b) PRED の全ての線に「見積もり」「感度」「時刻」が書かれている。
    (c) 道具の行が全て当たり。(d) PRED の「感度」が指す鍵が、道具の行の辞書に在り、名に「感度」を含み、当たり。
**1 回の起動に、1 種類の行（#422 の F の対策 7366611650〔12-03、順 42・64・76 の再発〕。次の台本からは `entry4`）**
    entry4(tools, main, {"local": main_local, ...}, PRED, __file__)     # main は {見込みの名: 当たり外れ} を返す
    python 台本.py --tools            # 道具の行だけ
    python 台本.py --read             # 読む行だけ（道具の行が通った時）。終わると、外れの数を手元の印に書く
    python design/checks/_template.py --ack 台本.py <外れの数>   # 読む行の結果を読んだ後に、別の命令で。数が印と合わなければ終了の値 1
    python 台本.py --measure local    # 測るだけの行を 1 つ。読む行の後は、上の --ack が無ければ流さない
  行の種類（--tools・--read・--measure）を 2 つ以上渡す・1 つも渡さない時は、何も流さず、終了の値 2。**読む行と測るだけの行を、1 つの命令につながない**（つないでも、--ack が無いので流れない）。
**退化の場合の語と、道具の行の長さの根拠（#422 の F の対策 7367227572〔12-03、順 79 の線・順 81 の道具の行〕。次の台本からは `entry5`）**
    PRED の各行に 5 つ目の欄 "退化"：線が比・差・符号で書かれている時、**分母が 0・両方が 0・無限・符号の反転の場合に、当たり・外れのどちらと読むか**（無ければ「該当しない：理由」）。空なら流さない。
    TOOLS = {"T1": {"長さ": "…"}, "S1 感度": {"長さ": "…"}}：道具の行ごとに、**答えに届くまでの長さ（ステップの数・反復の数・刻み）の根拠を 1 句**（時間発展でない行は「該当しない：理由」）。
    tools() が返す鍵の全てに、空でない "長さ" が無ければ、読む行も測るだけの行も流さない。
    entry5(tools, main, {"名前": 測るだけの関数}, PRED, TOOLS, __file__)   # 起動の引数は entry4 と同じ
**丸めの床（#422 の F の対策〔12-06、順 91 の次数の線の件〕。次の台本からは `entry6`）**
    PRED の各行に 6 つ目の欄 "床"：その線で読む量のうち、**最も小さくなる物の大きさ ÷ 最も厳しい組（最も細かい格子・最も高い次数・最も大きい密度比）での丸めの大きさ**を、数で書く
    （例：6 次の誤差 7e-14 ÷ 丸め 1e-16 = 700 → `"床": 700`）。丸めに掛からない読み（代数の等式・数え上げ）は `"床": "該当しない：理由"`。
    数が 10 未満なら、流さない（読む量が丸めに埋もれる：格子・刻み・読む点を選び直す）。「退化」の欄に「〜以下なら読めない」と書く時は、その閾も、この見積もりから決める。
    entry6(tools, main, {"名前": 測るだけの関数}, PRED, TOOLS, __file__)   # 起動の引数は entry4・entry5 と同じ
**最小の組（#422 の F の対策〔12-06、数え上げの見込みが 3 回外れた件：順 94 の 2 回・順 100〕。次の台本からは `entry7`）**
    PRED の各行に 7 つ目の欄 "最小"。**数え上げ（未知数と条件の数）から「解ける・解けない・届く次数」を言う見込み**は、固定の前に、最も小さい組を実際に解いて、
    その結果を書く：`"最小": {"組": "どの組か（例：d = 1・r = 2）", "結果": "解ける" か "解けない", "残差": 数}`。
    数え上げに依らない見込みは `"最小": "該当しない：理由"`。欄が無い・組や結果が空・結果の語が違う・残差が数でない時は、流さない。
    （最小の組を解く計算は、見込みの固定の前に流してよい：道具の行と同じ扱い。その計算の式・台本の場所を「組」に書く。）
    entry7(tools, main, {"名前": 測るだけの関数}, PRED, TOOLS, __file__)   # 起動の引数は entry4〜entry6 と同じ
**型ごとの最小の組（#422 の F の対策 7452535984〔12-06、順 110：帯の型で確かめた見積もりを、角の型に当てて外した件〕。次の見積もりからは `entry8`）**
    PRED の各行に 8 つ目の欄 "型"：その見込み（式・見積もり・数え上げ）を**当てる配置の型**の並び（1 つ以上。例：["帯", "角の三角形"]、["界面が格子にそろう", "斜め"]）。
    "最小" は、**型ごと**に書く：`"最小": {"帯": {...}, "角の三角形": {...}}`。型ごとの中身は、次のどれか：
      数え上げ：`{"組": "…", "結果": "解ける" か "解けない", "残差": 数}`（entry7 と同じ）
      見積もり：`{"組": "…", "値": 数, "式": 数}`（その型の最小の組で、実際に出した値と、見積もりの式の値）
      `"該当しない：理由"`（その型で最小の組を出さない理由。**「ほかの型で確かめたから」は理由にならない**：書いたら、その型には見積もりを当てない）
    型の欄が無い・空、最小の鍵が型の並びと合わない、型ごとの中身が上のどれでもない時は、流さない。台本の無い見積もり（文書だけ）でも、同じ表を文書に書く。
    entry8(tools, main, {"名前": 測るだけの関数}, PRED, TOOLS, __file__)   # 起動の引数は entry4〜entry7 と同じ
**最小の組が動かした軸（#422 の D 7455886638・F の許し〔12-06、#557 の件の Q2：位相 1/4 の最小の組だけから、4 つの位相に見積もりを当てて外した〕。次の台本からは `entry9`）**
    PRED の各行に欄 "軸"：その見込みの線が言及する組の軸と、線が覆う値。`{"比": [10, 1e3], "位相": [0.125, 0.25, 0.375, 0.5], "格子": [528, 656, 784]}`（1 つ以上）。
    欄 "型の軸"（無くてもよい）：型そのものが分けている軸の名の並び（例：型が「比 10」「比 1e3」なら ["比"]）。この軸は、型ごとの最小の組では動かなくてよい。
    "最小" の、型ごとの中身（数え上げ・見積もりの形）に欄 "軸の値"：その最小の組が実際に取った値。`{"位相": [0.25], "格子": [272, 400]}`。
    **線が 2 つ以上の値を覆う軸（型の軸を除く）は、どの型の最小の組でも、2 つ以上の違う値を取っていなければ、流さない**（動かしていない軸に、見積もりを当てない）。
    理由の文での逃げ道は無い：最小の組を足すか、線の軸の値を、確かめた 1 つに狭める。型ごとの中身が理由つきの「該当しない」（恒等式など）の型は、entry8 のまま。
    **名で書く軸（値が全て文字列：壁の種類・模型・解き方など）は、線の値の全てを、最小の組が取っていなければ、流さない**（#422 の D の記録〔#518 の 78.5 節の K3 の件〕：粘着壁の模型の値から、
    滑る壁の本の線を置いた件。値が 1 つの軸でも見る。数の軸〔格子など〕は、これまでどおり「2 つ以上動かしたか」だけ）。ほかの担当の本への見込みは、
    その本の配置（壁の種類・解き方・ノルム）を、名で書く軸として「軸」に入れる。
    entry9(tools, main, {"名前": 測るだけの関数}, PRED, TOOLS, __file__)   # 起動の引数は entry4〜entry8 と同じ
**比べの成立：界面の位相（#422 の F の対策〔12-06、位相の不一致の再発：順 94・順 102〕）**
    次数を格子の列から読む台本は、道具の行に `phases_match(格子の並び, 界面の法線〔整数〕, 格子 → 界面の位置の並び)` を入れる（1 次元は法線 `(1,)`）。
    界面の物理の式から、各格子で切られた区間の切片の集合を出して比べる。集合が違う格子の列の傾きは、次数として読まない（値だけ記録）。
push の手順（別の命令 2 つ。2 つ目は、1 つ目から 120 秒以内でなければ push しない）
    python design/checks/_template.py --pr-state <PR の番号>            # PR の状態を取って、手元の印に書く（OPEN でなければ終了の値 1）
    python design/checks/_template.py --push <枝の名前> <PR の番号>     # 印が新しく OPEN の時だけ git push する
決まり（機械で強いていない分。台本を書く時に守る）
  - 読む行の入口を、entry3（古い台本は entry2・entry・run_gated）の外に置かない。
  - 道具の行は 3 種類：(i) 答えの分かっている行、(ii) 感度の行（**読む量ごとに 1 つ**。確かめたい効果を、わざと入れた場合に、その配置・その読む量で、読みが測りうる大きさで変わる事）、
    (iii) 読む行の全ての組を最も小さい正しい大きさで流す「通し」。
  - **比べる時刻**：時間発展の読みは、(1) 終わりの時刻が全ての本で同じ、(2) 界面の切れ始め（面・中心を通る時刻）がステップの境に合うか・合わないか（位置 ÷ クーラン数が整数か）、
    (3) **終わりの時刻に、界面がセルの面の上に在るか**、を本ごとに表にし、面の上の例と、面からずれた例の両方を入れる（下の `time_phase_table`）。どちらの値を引いたかを、文に書く。
  - **判定・許容の大きさを、丸めと比べる**（#422 の F の対策〔12-02、順 57 の道具の行の件〕。順 57 の道具の行で、順 53〜55 の模型の「帯の集合」の判定 `|Δρ| ≤ 1e-12 |ρ|` が、密度比 1000 で丸め〔1e-13〕に負けていたのを見つけた）：
    台本の中の「等しい・一様・0」の判定は、(1) 比べる量の丸めの大きさ（量の大きさ × 1e-16 × 割る数。格子・密度比の最も厳しい組で）を、許容の 1/100 以下に、(2) 見分けたい最小の変化を、許容の 100 倍以上に、の 2 つを式で書き、
    道具の行に「判定が替わる回数 = 幾何から数えた回数」の形の行を 1 つ入れる。許容は、小さい側の量（軽い相の密度など）に比例させない（無次元の量〔体積率など〕で比べる）。
  - **上界・下界を言う時は、前提を外した組で反例を 1 つ探す**（#422 の F の対策〔12-03、#518 の 29 節への C の指摘の件〕。2 項の模型から出した値 `(4 − R)/R` を、一般の「上界」と書いた）：
    「〜以下・〜以上・必ず・上界・下界」と書く前に、(1) その式を出した時の前提（項の数・次数・符号・配置）を、語の隣に書く、(2) 前提を 1 つずつ外した組（同じ節に在るほかの例を含む）に式を当てて、破れる例を探す、
    (3) 破れたら、破れない形（前提つきの値と、前提なしで言える限りの 2 つ）に書き直す。台本では、反例を探した組を道具の行か表に 1 行残す。
  - 界面の近くの次数は、相ごと・領域ごとの相対の誤差で、界面のセルの中の位置を 3 通り以上、格子 4 つ以上で読む。
  - **出所の併記（値・配置・作用素の形）**：値を文書に引く時は、記録のファイルと鍵を併記する。**試作の配置・設定だけでなく、作用素の形についての主張**（どの段が、どの量を、どの時刻・どの界面の状態で受け持つか。例：力がどの段に、古い・新しいどちらの界面で入るか／ある波・ある項が、どの段の固有値に当たるか）**も、台本・コードのファイルと行（式）を併記する**。
    開いて読んでいないなら「未確認」と書き、模型の行に、物理の現象の名（毛管波・重力波など）を付けない（#422 の F の対策〔12-03、順 72 の 31.6 節の件〕：連成の段の固有値が虚の行を、力の入り方のコードを読まずに「毛管波・重力波の型」と書いた）。
  - **対応の表に、読んだ関数の条件の分岐を 1 行ずつ**（#422 の F の対策 7366611650 の 1・3〔順 73 の F1、順 76 の事象の位相〕）：模型と実装の対応の表には、読んだ関数の
    場合分け（成分を 0 にする・値が無い時の代わりの値・新しい値だけを使う、など）を、行の番号つきで 1 行ずつ載せ、各行に「式に入れた」か「前提（外れる配置）」かを書く。
    模型の事象（セルが切れる時刻など）の位相は、置く前に、コードで確かめる。
  - 欠けを持つと分かっている形は、見込みの表に入れない。入れる時は、対照と明記する。
  - 外れたら、先に事実を記録してコミットし、その後で切り分ける。3 本続けて外れたら、その順を止める。
  - `entry2`・`entry`・`run_gated` は、前の台本（順 40〜56）のために残す。新しい台本では使わない。
確かめ：`python _template.py --selftest`（欠けの在る例で読む行が呼ばれず、終了の値が 1 になる事。全てそろった時だけ呼ばれる事）。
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


def entry3(tools, reading, predictions, script, pushed_check=_pushed):
    """次の順からの口。entry2 の条件に、読みごとの感度の行と、比べる時刻の欄を足した物。"""
    bad = None
    if not (isinstance(predictions, dict) and len(predictions) > 0):
        bad = "見込みの表（PRED）が無い"
    else:
        for k, v in predictions.items():
            miss = [f for f in ("線", "見積もり", "感度", "時刻") if not (isinstance(v, dict) and str(v.get(f, "")).strip())]
            if miss:
                bad = "%s に %s が無い" % (k, "・".join(miss))
                break
    if bad is None:
        okp, why = pushed_check(script)
        if not okp:
            bad = why
    if bad is not None:
        print("流さない（%s）。見込みと線を固定して push してから。" % bad)
        sys.exit(1)
    ok = tools()
    good, why = _verdict(ok, need_sensitivity=True)
    if good:
        for k, v in predictions.items():
            key = v["感度"]
            if not (SENS in key and key in ok and (ok[key] is True or ok[key] == 1)):
                good, why = False, "%s の感度の行「%s」が、道具の行に無いか、外れ" % (k, key)
                break
    if not good:
        print("道具の行が通っていない（%s）%s" % (why, "" if "--tools" in sys.argv else "ので、読む行は流さない"))
        sys.exit(1)
    if "--tools" in sys.argv:
        sys.exit(0)
    return reading()


KINDS = ("--tools", "--read", "--measure")


def _read_stamp(script, stamp_dir=None):
    import os
    d = stamp_dir or os.path.dirname(_stamp_path("x"))
    b = os.path.basename(script)
    return os.path.join(d, "d_read_%s" % b), os.path.join(d, "d_ack_%s" % b)


def _ack(script, n, stamp_dir=None):
    """読む行の結果を読んだ印。外れの数が、読む行が書いた印と合う時だけ書く。"""
    import os
    rs, ak = _read_stamp(script, stamp_dir)
    if not os.path.exists(rs):
        print("印を書かない（%s の読む行の印が無い）" % os.path.basename(script))
        sys.exit(1)
    miss = open(rs).read().split()[0]
    if str(n) != miss:
        print("印を書かない（外れの数が、読む行の記録と合わない）。読む行の結果を読んでから。")
        sys.exit(1)
    with open(ak, "w") as f:
        f.write(miss)
    print("読む行の結果を読んだ印を書いた（外れ %s 本）。止める決まり（続けて外れた数）に当たらない事を確かめてから、測るだけの行へ。" % miss)


def entry4(tools, reading, measures, predictions, script, pushed_check=_pushed, argv=None, stamp_dir=None):
    """1 回の起動に、1 種類の行。reading は {見込みの名: 当たり外れ} を返す。measures：{名前: 関数}（測るだけの行）。"""
    import os
    argv = sys.argv[1:] if argv is None else list(argv)
    kinds = [a for a in argv if a in KINDS]
    if len(kinds) != 1:
        print("流さない（行の種類を、--tools・--read・--measure <名前> のうち 1 つだけ渡す。渡された数：%d）" % len(kinds))
        sys.exit(2)
    kind = kinds[0]
    rs, ak = _read_stamp(script, stamp_dir)
    name = None
    if kind == "--measure":
        i = argv.index("--measure")
        name = argv[i + 1] if i + 1 < len(argv) else None
        if name not in (measures or {}):
            print("流さない（測るだけの行の名前が無い：%s）" % name)
            sys.exit(2)
        if os.path.exists(rs) and not (os.path.exists(ak) and os.path.getmtime(ak) >= os.path.getmtime(rs)):
            print("流さない（読む行の後に、結果を読んだ印が無い：別の命令で `_template.py --ack %s <外れの数>`）" % os.path.basename(script))
            sys.exit(1)
    saved = sys.argv
    sys.argv = [saved[0]] + (["--tools"] if kind == "--tools" else [])
    try:
        if kind == "--tools":
            entry3(tools, lambda: None, predictions, script, pushed_check)
        elif kind == "--read":
            out = entry3(tools, reading, predictions, script, pushed_check)
            if not (isinstance(out, dict) and set(out) == set(predictions)):
                print("読む行が、見込みごとの当たり外れの辞書を返していない（印を書かない）")
                sys.exit(1)
            miss = sum(1 for v in out.values() if not (v is True or v == 1))
            with open(rs, "w") as f:
                f.write("%d\n" % miss)
            if os.path.exists(ak):
                os.remove(ak)
            print("読む行：見込み %d 本、外れ %d 本。" % (len(out), miss))
            return out
        else:
            return entry3(tools, measures[name], predictions, script, pushed_check)
    finally:
        sys.argv = saved


def entry5(tools, reading, measures, predictions, tool_notes, script, pushed_check=_pushed, argv=None, stamp_dir=None):
    """entry4 に、見込みの「退化」の欄と、道具の行ごとの「長さ」の根拠の欄を足した物。"""
    bad = None
    if isinstance(predictions, dict):
        for k, v in predictions.items():
            if not (isinstance(v, dict) and str(v.get("退化", "")).strip()):
                bad = "%s に 退化 が無い（分母 0・両方 0 などの時の読み方。無ければ「該当しない：理由」）" % k
                break
    if bad is None and not isinstance(tool_notes, dict):
        bad = "道具の行の長さの根拠の表（TOOLS）が無い"
    if bad is not None:
        print("流さない（%s）。" % bad)
        sys.exit(1)

    def tools_checked():
        ok = tools()
        if isinstance(ok, dict):
            miss = [str(k) for k in ok if not (isinstance(tool_notes.get(k), dict) and str(tool_notes[k].get("長さ", "")).strip())]
            if miss:
                print("道具の行に、長さの根拠が無い：%s" % "・".join(miss))
                return dict(ok, **{"長さの根拠": False})
        return ok
    return entry4(tools_checked, reading, measures, predictions, script, pushed_check, argv, stamp_dir)


def entry6(tools, reading, measures, predictions, tool_notes, script, pushed_check=_pushed, argv=None, stamp_dir=None):
    """entry5 に、見込みの「床」の欄（読む量の最小 ÷ 最も厳しい組の丸め。10 未満なら流さない）を足した物。"""
    bad = None
    if isinstance(predictions, dict):
        for k, v in predictions.items():
            fl = v.get("床", "") if isinstance(v, dict) else ""
            if isinstance(fl, (int, float)) and not isinstance(fl, bool):
                if not (fl >= 10):
                    bad = "%s の 床 が 10 未満（%g）：読む量が丸めに埋もれる" % (k, fl)
                    break
            elif not (isinstance(fl, str) and fl.strip().startswith("該当しない") and len(fl.strip()) > len("該当しない：")):
                bad = "%s に 床 が無い（読む量の最小 ÷ 最も厳しい組の丸め を数で。無ければ「該当しない：理由」）" % k
                break
    if bad is not None:
        print("流さない（%s）。" % bad)
        sys.exit(1)
    return entry5(tools, reading, measures, predictions, tool_notes, script, pushed_check, argv, stamp_dir)


def entry7(tools, reading, measures, predictions, tool_notes, script, pushed_check=_pushed, argv=None, stamp_dir=None):
    """entry6 に、見込みの「最小」の欄（数え上げの見込みは、最小の組を実際に解いた結果を書く。無ければ流さない）を足した物。"""
    bad = None
    if isinstance(predictions, dict):
        for k, v in predictions.items():
            m = v.get("最小", None) if isinstance(v, dict) else None
            if isinstance(m, str):
                if not (m.strip().startswith("該当しない") and len(m.strip()) > len("該当しない：")):
                    bad = "%s の 最小 が、理由の無い文字列" % k
            elif isinstance(m, dict):
                r = m.get("残差", None)
                if not (isinstance(m.get("組", None), str) and m["組"].strip()):
                    bad = "%s の 最小 に、組 が無い" % k
                elif m.get("結果", None) not in ("解ける", "解けない"):
                    bad = "%s の 最小 の 結果 が「解ける」「解けない」でない" % k
                elif not (isinstance(r, (int, float)) and not isinstance(r, bool)):
                    bad = "%s の 最小 の 残差 が数でない" % k
            else:
                bad = "%s に 最小 が無い（数え上げの見込みは、最小の組を実際に解いた結果を。数え上げでなければ「該当しない：理由」）" % k
            if bad is not None:
                break
    if bad is not None:
        print("流さない（%s）。" % bad)
        sys.exit(1)
    return entry6(tools, reading, measures, predictions, tool_notes, script, pushed_check, argv, stamp_dir)


def _minimal_ok(m):
    """型ごとの「最小」の中身が、数え上げ・見積もり・理由つきの「該当しない」のどれかか。"""
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)          # noqa: E731
    if isinstance(m, str):
        return m.strip().startswith("該当しない") and len(m.strip()) > len("該当しない：")
    if not (isinstance(m, dict) and isinstance(m.get("組", None), str) and m["組"].strip()):
        return False
    if "結果" in m:
        return m["結果"] in ("解ける", "解けない") and num(m.get("残差", None))
    return num(m.get("値", None)) and num(m.get("式", None))


def entry8(tools, reading, measures, predictions, tool_notes, script, pushed_check=_pushed, argv=None, stamp_dir=None):
    """entry7 の「最小」を、見込みを当てる配置の型ごとに求める物（欄「型」を足す）。型ごとに、最小の組を実際に出した結果か、理由つきの「該当しない」。"""
    bad = None
    if isinstance(predictions, dict):
        for k, v in predictions.items():
            types = v.get("型", None) if isinstance(v, dict) else None
            m = v.get("最小", None) if isinstance(v, dict) else None
            if not (isinstance(types, (list, tuple)) and len(types) >= 1 and all(isinstance(t, str) and t.strip() for t in types)):
                bad = "%s に 型 が無い（見込みを当てる配置の型を、1 つ以上）" % k
            elif not (isinstance(m, dict) and set(m) == set(types)):
                bad = "%s の 最小 が、型ごとになっていない（鍵が 型 の並びと合わない）" % k
            else:
                for t in types:
                    if not _minimal_ok(m[t]):
                        bad = "%s の 最小 の、型「%s」の中身が、数え上げ・見積もり・理由つきの「該当しない」のどれでもない" % (k, t)
                        break
            if bad is not None:
                break
    if bad is not None:
        print("流さない（%s）。" % bad)
        sys.exit(1)
    return entry6(tools, reading, measures, predictions, tool_notes, script, pushed_check, argv, stamp_dir)


def _axes_bad(k, v):
    """entry9 の欄の確かめ。悪い所が在れば、その文。無ければ None。"""
    vals = lambda x: isinstance(x, (list, tuple)) and len(x) >= 1          # noqa: E731
    distinct = lambda x: len({repr(t) for t in x})                         # noqa: E731
    axes = v.get("軸", None)
    if not (isinstance(axes, dict) and len(axes) >= 1 and all(isinstance(a, str) and a.strip() and vals(x) for a, x in axes.items())):
        return "%s に 軸 が無い（線が言及する軸と、覆う値の並びを、1 つ以上）" % k
    taxes = v.get("型の軸", [])
    if not (isinstance(taxes, (list, tuple)) and all(a in axes for a in taxes)):
        return "%s の 型の軸 が、軸 の名の並びでない" % k
    need = [a for a, x in axes.items() if distinct(x) >= 2 and a not in taxes]
    for t, m in v["最小"].items():
        if isinstance(m, str):
            continue                                                       # 理由つきの「該当しない」（entry8 が中身を見る）
        av = m.get("軸の値", None)
        if not (isinstance(av, dict) and all(a in axes and vals(x) for a, x in av.items())):
            return "%s の 最小 の、型「%s」に 軸の値 が無い（最小の組が取った値を、軸ごとに。軸 の名だけ）" % (k, t)
        for a in need:
            if distinct(av.get(a, [])) < 2:
                return ("%s：線は軸「%s」の %d つの値を覆うが、型「%s」の最小の組は、その軸を動かしていない（取った値 %s）。"
                        "最小の組を足すか、線の軸の値を狭める" % (k, a, distinct(axes[a]), t, list(av.get(a, []))))
        for a, x in axes.items():                                          # 名で書く軸：線の値の全てを、最小の組が取っている事
            if a in taxes or not all(isinstance(v_, str) for v_ in x):
                continue
            miss = [v_ for v_ in x if v_ not in list(av.get(a, []))]
            if miss:
                return ("%s：線は軸「%s」の値 %s を言うが、型「%s」の最小の組は、その値を取っていない（取った値 %s）。"
                        "その配置の最小の組を足すか、線からその値を外す" % (k, a, miss, t, list(av.get(a, []))))
    return None


def entry9(tools, reading, measures, predictions, tool_notes, script, pushed_check=_pushed, argv=None, stamp_dir=None):
    """entry8 に、「最小の組が動かした軸」の確かめを足した物：線が 2 つ以上の値を覆う軸を、最小の組が動かしていなければ、流さない。"""
    bad = None
    if isinstance(predictions, dict):
        for k, v in predictions.items():
            if isinstance(v, dict) and isinstance(v.get("最小", None), dict):
                bad = _axes_bad(k, v)
                if bad is not None:
                    break
    if bad is not None:
        print("流さない（%s）。" % bad)
        sys.exit(1)
    return entry8(tools, reading, measures, predictions, tool_notes, script, pushed_check, argv, stamp_dir)


def _fixed_bad(k, v):
    """entry10 の欄「固定」の確かめ。悪い所が在れば、その文。無ければ None。"""
    f = v.get("固定", None) if isinstance(v, dict) else None
    if isinstance(f, str):
        return None if (f.startswith("無い：") and len(f.strip()) >= 8) else "%s の 固定 が、理由つきの「無い：…」でない" % k
    if isinstance(f, dict) and len(f) >= 1 and all(isinstance(a, str) and a.strip() and isinstance(x, (str, int, float)) and str(x).strip() for a, x in f.items()):
        return None
    return "%s に 固定 が無い（模型・生成器が固定している量〔線が振っていない前提：配置の並び・領域の長さ・位置など〕を、名と値で 1 つ以上。無ければ「無い：理由」）" % k


def entry10(tools, reading, measures, predictions, tool_notes, script, pushed_check=_pushed, argv=None, stamp_dir=None):
    """entry9 に、欄「固定」を足した物（#422 の D の記録 7459286304・F の許し〔12-06、順 121：1 つの生成器の幾何で見えた境を、一般の条件の形で書いた〕）。
    PRED の各行に欄 "固定"：その見込みの線が前提にしている、**模型・生成器が固定している量**（線が振っていない物）を、名と値で：
      `"固定": {"平らな部分の長さ": "X に同じ", "線の長さ": "4X（周期）"}`。無ければ `"固定": "無い：理由"`。欄が無い・空・理由が無い時は、流さない。
    「固定」に量が在る見込みは、読む行の後に、その並びを印字する（結果を文書へ写す時に、範囲が付いて来る）。
    固定した量を振らせる事は、門では決められない（どの量が効くかは問題ごと）：書かせて、結果の隣に出す所まで。"""
    bad = None
    if isinstance(predictions, dict):
        for k, v in predictions.items():
            bad = _fixed_bad(k, v)
            if bad is not None:
                break
    if bad is not None:
        print("流さない（%s）。" % bad)
        sys.exit(1)

    def reading10():
        res = reading()
        for k, v in predictions.items():
            if isinstance(v.get("固定", None), dict):
                print("〔固定〕%s：%s" % (k[:48], "、".join("%s = %s" % (a, x) for a, x in v["固定"].items())))
        return res
    return entry9(tools, reading10, measures, predictions, tool_notes, script, pushed_check, argv, stamp_dir)


def cut_phase_sets(N, normal, offsets):
    """界面 `n·x = z_k`（mod 1。n は整数のベクトル、格子は単位の区間を N 等分、節点は格子の点）が、各軸の向きの線の区間を切る時の、
    切片（区間の中の位置 a ∈ [0, 1)）の集合を、軸ごとに返す：{軸: 並べた切片の並び}。1 次元は normal = (1,)。
    軸 d の線の上では z は 1 区間で n_d/N 進む。節点の z は (1/N) の整数倍なので、切片は `frac((z_k N − m)/n_d)`（m は整数）の形で、有限個。"""
    import math
    out = {}
    for d, nd in enumerate(normal):
        if nd == 0:
            continue
        others = [abs(v) for e, v in enumerate(normal) if e != d]
        g = abs(nd)
        for v in others:
            g = math.gcd(g, v)
        vals = set()
        for z in offsets:
            for m in range(0, abs(nd), g):
                a = ((z * N - m) / nd) % 1.0
                vals.add(round(a, 9) % 1.0)
        out[d] = sorted(vals)
    return out


def phases_match(grids, normal, offsets_of, tol=1e-7, show=True):
    """比べる格子どうしで、切片の集合が同じか（#422 の F の対策 7451120923：T5 を、次元と界面の形に依らない形に）。
    offsets_of：格子 N → 界面の位置 z_k の並び（格子に依らない位置なら、同じ並びを返す関数）。戻り値：全ての格子で集合が同じなら True。"""
    sets = {N: cut_phase_sets(N, normal, offsets_of(N)) for N in grids}
    ref = sets[grids[0]]
    same = True
    for N in grids[1:]:
        for d in ref:
            a, b = ref[d], sets[N].get(d, [])
            if len(a) != len(b) or any(min(abs(x - y), 1 - abs(x - y)) > tol for x, y in zip(a, b)):
                same = False
    if show:
        for N in grids:
            print("  切片の集合 N = %d：%s" % (N, " ｜ ".join("軸 %d：%s" % (d, "・".join("%.4f" % v for v in vs)) for d, vs in sets[N].items())))
    return same


def time_phase_table(rows, tol=1e-9):
    """比べる時刻の表。rows：(名前, 界面の始めの位置〔セルの単位〕, 1 ステップに進む距離〔セルの単位 = クーラン数〕, ステップの数) の並び。
    戻り値：{名前: {"切れ始めがステップの境": 真偽, "終わりが面の上": 真偽, "終わりの位置の端数": 値}}。印字もする。"""
    import math
    out = {}
    for name, a, c, n in rows:
        r = (math.ceil(a - tol) - a) / c if c > 0 else float("nan")       # 次の面までのステップの数
        on_step = abs(r - round(r)) <= 1e-6
        end = a + c * n
        frac = end - math.floor(end + tol)
        on_face = frac <= 1e-6 or frac >= 1.0 - 1e-6
        out[name] = {"切れ始めがステップの境": bool(on_step), "終わりが面の上": bool(on_face), "終わりの位置の端数": float(frac)}
        print("  比べる時刻 %s：切れ始めがステップの境 = %s、終わりが面の上 = %s（端数 %.3f）" % (name, on_step, on_face, frac))
    return out


def _stamp_path(pr):
    import os
    import subprocess
    g = subprocess.run(("git", "rev-parse", "--absolute-git-dir"), cwd=os.path.dirname(os.path.abspath(__file__)), capture_output=True, text=True).stdout.strip()
    return os.path.join(g, "d_pr_state_%s" % pr)


def _pr_state(pr):
    import subprocess
    import time
    r = subprocess.run(("gh", "pr", "view", str(pr), "--json", "state", "--jq", ".state"), capture_output=True, text=True)
    state = r.stdout.strip()
    with open(_stamp_path(pr), "w") as f:
        f.write("%s %f\n" % (state, time.time()))
    print("PR #%s の状態：%s" % (pr, state or "取れない"))
    sys.exit(0 if state == "OPEN" else 1)


ABSENCE = ("形は無い", "道は無い", "方法は無い", "候補は無い")


def _absence_bad(lines):
    """「〜は無い」（存在の否定）を言う行のうち、探した範囲を書いていない物（#422 の D の記録：#518 の 76.5 節の「消す形は無い」）。
    取り消し線（~~）の中だけに在る行は数えない。"""
    import re
    out = []
    for ln in lines:
        bare = re.sub(r"~~.*?~~", "", ln)
        if any(p in bare for p in ABSENCE) and "探した範囲" not in bare:
            out.append(ln)
    return out


CITE_NEG = ("立たない", "できない", "両立しない", "消せない", "不可能", "成り立たない")       # G の確かめ（#482 7525366875 の (ア)）：元の見出しの語は「できない」だった


def _cite_bad(lines):
    """不可能性・制約の命題を**引く**行の確かめ（#422 の F 7525172855・D の #482 7525306545：#518 の 117.2 節で、命題 108-1 を、設定〔切られた区間が 2 点・抵抗の形〕を
    当て直さずに、案 A′ の帯に当てた）。「立たない・できない・両立しない・消せない・不可能・成り立たない」か「無い（…命題 N…）」と、命題・補題・定理・系の番号が同じ行に在る時、その行に「設定：」（引いた命題の設定）と、
    「当たる」か「当たらない」（いまの対象が、その設定を満たすか）が無ければ、数える。取り消し線（~~）の中だけに在る行は数えない。
    **見ない事（E の #482 7525471572 の Minor 2）**：書いた設定・当てはめの中身が正しいか（「設定：なし。当たる」でも通る）。当てはめを書かせる所までで、
    正しさは、監修の側の照らし（#422 7525320560）に残る。"""
    import re
    out = []
    for ln in lines:
        bare = re.sub(r"~~.*?~~", "", ln)
        neg = any(w in bare for w in CITE_NEG) or re.search(r"無い（[^）]*(命題|補題|定理|系)\s*[0-9A-Za-z]", bare)
        if neg and re.search(r"(命題|補題|定理|系)\s*[0-9A-Za-z]+(-[0-9]+)?", bare):
            if "設定：" not in bare or not ("当たる" in bare or "当たらない" in bare):
                out.append(ln)
    return out


PLACE_SIDE = ("重い", "軽い", "満ち")


def _place_bad(lines):
    """場所の読み（添字・列のずれ `j = …` が、重い側か・軽い側か・満ちる列か）を言う行のうち、**台本の配置の印字**を名指していない物
    （#422 の F 7535008971・D の #482 7534995908：#518 の 129.5 節で、`march` の戻り値が 1 セル戻した座標である事を、その台本を開かずに、別の台本の注の行から読み、列の読みが 1 つずれた。
    「台本の行を引く」決まりは、引いた行が、その量を返す関数の行かどうかまでは見ない）。その行に「印字」（測るだけの行・道具の行が出した、配置の印字）が無ければ、数える。
    取り消し線（~~）の中だけに在る行は数えない。**見ない事**：印字の中身が、その読みと合っているか（合わせるのは、書く側と、監修の照らし）。"""
    import re
    out = []
    for ln in lines:
        bare = re.sub(r"~~.*?~~", "", ln)
        if re.search(r"(j\s*[=＝]\s*[−\-+]?\s*\d|添字)", bare) and any(w in bare for w in PLACE_SIDE) and "印字" not in bare:
            out.append(ln)
    return out


def _ref_bad(k, v, tool_notes):
    """entry11 の欄「参照」の確かめ。悪い所が在れば、その文。無ければ None。"""
    r = v.get("参照", None) if isinstance(v, dict) else None
    if isinstance(r, str):
        return None if (r.startswith("無い：") and len(r.strip()) >= 8) else "%s の 参照 が、理由つきの「無い：…」でない" % k
    if not (isinstance(r, dict) and isinstance(r.get("道具", None), str) and isinstance(r.get("範囲", None), dict)):
        return ("%s に 参照 が無い（読む量が、参照の解・収束させた助変数〔小区間の数・細かい刻み・細かい格子〕との差なら、"
                "それが足りる事を見た道具の行の鍵と、その行が流した軸の値を。参照を使わなければ「無い：理由」）" % k)
    key = r["道具"]
    if "参照" not in key or not (isinstance(tool_notes, dict) and key in tool_notes):
        return "%s の 参照 の 道具「%s」が、TOOLS の鍵でないか、名に「参照」を含まない" % (k, key)
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)      # noqa: E731
    for a, x in (v.get("軸", None) or {}).items():
        if not (isinstance(x, (list, tuple)) and len(x) >= 1 and all(num(t) for t in x)):
            continue
        got = r["範囲"].get(a, None)
        if not (isinstance(got, (list, tuple)) and all(num(t) for t in got)):
            return "%s の 参照 の 範囲 に、軸「%s」が無い（参照が足りる事を見た道具の行が、その軸で流した値を）" % (k, a)
        for end in (min(x), max(x)):
            if not any(abs(float(t) - float(end)) <= 1e-12 * max(1.0, abs(float(end))) for t in got):
                return ("%s：線は軸「%s」の %g まで覆うが、参照が足りる事を見た道具の行「%s」は、その値で流していない（流した値 %s）。"
                        "道具の行を、線の端の値で流すか、線を狭める" % (k, a, end, key, list(got)))
    return None


def entry11(tools, reading, measures, predictions, tool_notes, script, pushed_check=_pushed, argv=None, stamp_dir=None):
    """entry10 に、欄「参照」を足した物（#422 の D の記録〔12-07、順 133 の見込み Y1：参照の小区間 64 が足りる事を、密度比 100 だけで見て、線を密度比 1e4 まで当てた〕）。
    PRED の各行に欄 "参照"：その読む量が、**参照の解・収束させた助変数**（細かい刻み・細かい格子・小区間の数など）との差なら、
      `"参照": {"道具": "K3 参照", "範囲": {"密度比": [1e3, 1e4]}}`：道具の行の鍵（TOOLS に在り、名に「参照」を含む）と、**その行が流した、軸ごとの値**。
      **線の数の軸（欄「軸」）のそれぞれについて、線の値の最小と最大が、「範囲」に入っていなければ、流さない**（参照が足りる事を、線の端で見ていない）。
      参照を使わない読みは `"参照": "無い：理由"`。欄が無い・理由が無い時は、流さない。
    門が見るのは、書いた事（鍵と値）まで：道具の行が、その値で本当に流したか・読む量そのもので見たかは、D の手順（道具の行の印字に、流した値を出す）。"""
    bad = None
    if isinstance(predictions, dict):
        for k, v in predictions.items():
            bad = _ref_bad(k, v, tool_notes)
            if bad is not None:
                break
    if bad is not None:
        print("流さない（%s）。" % bad)
        sys.exit(1)
    return entry10(tools, reading, measures, predictions, tool_notes, script, pushed_check, argv, stamp_dir)


def _cut_bad(k, v, tool_notes):
    """entry12 の欄「切り方」の確かめ。悪い所が在れば、その文。無ければ None。"""
    c = v.get("切り方", None) if isinstance(v, dict) else None
    if isinstance(c, str):
        return None if (c.startswith("無い：") and len(c.strip()) >= 8) else "%s の 切り方 が、理由つきの「無い：…」でない" % k
    if not (isinstance(c, dict) and isinstance(c.get("道具", None), str) and str(c.get("境", "")).strip()):
        return ("%s に 切り方 が無い（読みが、量を置き場所・範囲の境で切って読むなら、その境と、「境までの分 ÷ 全体」が 1 の近くである事を見た道具の行の鍵を。"
                "切らない読みは「無い：理由」）" % k)
    key = c["道具"]
    if "切り方" not in key or not (isinstance(tool_notes, dict) and key in tool_notes):
        return "%s の 切り方 の 道具「%s」が、TOOLS の鍵でないか、名に「切り方」を含まない" % (k, key)
    return None


def entry12(tools, reading, measures, predictions, tool_notes, script, pushed_check=_pushed, argv=None, stamp_dir=None):
    """entry11 に、欄「切り方」を足した物（#422 の D の記録〔12-07、順 145：塊の端を「端から 6 面」と決めて成分を分けたが、交代する並びを途中で切っていて、固定した読みが「読めない」になった〕）。
    PRED の各行に欄 "切り方"：その読みが、量を**置き場所・範囲の境で切って**読む時（端から k 面・界面から d 以内・波数 k まで、など）：
      `"切り方": {"境": "塊の端＝端から 12 面", "道具": "K4 切り方"}`：境の中身と、**「境までの分 ÷ 全体」が 1 の近くである事（境が、切る物を覆う事）を見た道具の行**の鍵（TOOLS に在り、名に「切り方」を含む）。
      切らない読みは `"切り方": "無い：理由"`。欄が無い・理由が無い・鍵が無い時は、流さない。
    門が見るのは、書いた事まで：道具の行が、その境で本当に覆う事を見たかは、D の手順（道具の行の印字に、境と割合を出す）。"""
    bad = None
    if isinstance(predictions, dict):
        for k, v in predictions.items():
            bad = _cut_bad(k, v, tool_notes)
            if bad is not None:
                break
    if bad is not None:
        print("流さない（%s）。" % bad)
        sys.exit(1)
    return entry11(tools, reading, measures, predictions, tool_notes, script, pushed_check, argv, stamp_dir)


DOCPRED = ("式に入れただけ", "式に数を入れただけ")


def rlab(Cs, d, fmt="%.2f"):
    """逐次の差 d（`d[j]` ＝ 刻み `Cs[j]` と `Cs[j+1]` の解の差）の比を、**刻みの 3 つ組の札つき**で印字する文字列。
    並びから手で数を抜く時に、どの刻みの比かを取り違えない為（#518 の 88.2 節の誤り）。新しい台本は、比の並びをこれで印字する。"""
    def nm(c):
        return "1/%d" % int(round(1.0 / c)) if c < 1 and abs(1.0 / c - round(1.0 / c)) < 1e-9 else "%g" % c
    assert len(d) == len(Cs) - 1, "逐次の差の数は、刻みの数 − 1"
    return "・".join("(%s→%s→%s) %s" % (nm(Cs[j]), nm(Cs[j + 1]), nm(Cs[j + 2]), fmt % (d[j] / d[j + 1])) for j in range(len(d) - 1))


def _docpred_bad(lines):
    """文書だけの見込みの数（台本の出力を名指していない物）を足す行（#422 の D の記録：#518 の 76.4 節の `E_s`・`E_t`〔順 120 で、0.873 倍・0.53 倍の誤りと分かった〕）。
    止める行：(A) 見出し（`##`〜`#####`）に「見込み」が在り（「仮定つきの見込み」は除く）、その行に「台本：」も「数は無い」も無い物。
              (B) 「式に入れただけ」「式に数を入れただけ」が在り、その行に「台本：」も「写す数ではない」も無い物。
              (C) 「模型の値」が在り、その行に「台本：」も「写す数ではない」も無い物（#518 の 88.2 節：台本の比の並びから手で抜いた 2 つが、刻み 1 つ分ずれていた）。
              (D) 「（見込み：」（文の中に置いた、ほかの担当の記録の読みへの見込み）が在り、その行に「台本：」も「台本で確かめていない」も無い物
                  （#518 の 74.6 節：「`Σ 右辺 ÷ Σ|右辺|` を記録する（見込み：傾き 2）」を、製造解で 1 度も値にせずに書いた。`f` の跳びと `∂_n f` の跳びの取り違えと、
                  製造解の対称の見落としで、根拠が誤りだった。A の台本の `PRED` に写った）。
    取り消し線（~~）の中だけに在る行は数えない。"""
    import re
    out = []
    for ln in lines:
        bare = re.sub(r"~~.*?~~", "", ln)
        head = re.match(r"^#{2,5}\s", bare) is not None
        a = head and "見込み" in bare.replace("仮定つきの見込み", "") and "台本：" not in bare and "数は無い" not in bare
        b = any(p in bare for p in DOCPRED) and "台本：" not in bare and "写す数ではない" not in bare
        c = "模型の値" in bare and "台本：" not in bare and "写す数ではない" not in bare
        d = "（見込み：" in bare and "台本：" not in bare and "台本で確かめていない" not in bare
        if a or b or c or d:
            out.append(ln)
    return out


def _push(branch, pr, window=120.0):
    import os
    import subprocess
    import time
    here = os.path.dirname(os.path.abspath(__file__))
    d = subprocess.run(("git", "diff", "--unified=0", "origin/%s..HEAD" % branch, "--", "design/*.md", ":(top)design/*.md"), cwd=here, capture_output=True, text=True)
    added = [ln[1:] for ln in d.stdout.split("\n") if ln.startswith("+") and not ln.startswith("+++")]
    bad = _absence_bad(added)
    if bad:
        print("push しない（足した行に、探した範囲の無い「〜は無い」が %d 行）。行に「探した範囲：<開いた節・PR>」を書くか、語を直す：" % len(bad))
        for ln in bad[:5]:
            print("  " + ln[:160])
        sys.exit(1)
    bad = _docpred_bad(added)
    if bad:
        print("push しない（足した行に、台本を名指していない見込みの数が %d 行）。見込みの節の見出しに「台本：<design/checks の台本>」を書いて、数を台本の出力にする"
              "（数の無い堅い行だけなら「数は無い」、ほかの担当が写さない数なら「写す数ではない」）：" % len(bad))
        for ln in bad[:5]:
            print("  " + ln[:160])
        sys.exit(1)
    bad = _cite_bad(added)
    if bad:
        print("push しない（足した行に、設定を当てていない「立たない・できない・両立しない・消せない・無い（命題・補題・定理・系 N）」が %d 行）。その行に「設定：<引いた命題の設定の全ての項>」と、"
              "いまの対象がそれを満たすか（「当たる」「当たらない」）を書く：" % len(bad))
        for ln in bad[:5]:
            print("  " + ln[:160])
        sys.exit(1)
    bad = _place_bad(added)
    if bad:
        print("push しない（足した行に、配置の印字を名指していない、場所の読み〔添字・`j = …` と、重い・軽い・満ちる〕が %d 行）。その量を返す台本に、配置の印字（どの添字が重いか、など）を出させ、"
              "行に「印字」として名指す：" % len(bad))
        for ln in bad[:5]:
            print("  " + ln[:160])
        sys.exit(1)
    try:
        state, t = open(_stamp_path(pr)).read().split()
        age = time.time() - float(t)
    except (OSError, ValueError):
        state, age = "", 1e9
    if state != "OPEN" or age > window:
        print("push しない（PR #%s の状態の確かめが、無いか・古いか・OPEN でない：状態 %s、%.0f 秒前）。先に --pr-state を、別の命令で。" % (pr, state or "無し", age))
        sys.exit(1)
    os.remove(_stamp_path(pr))                                           # 1 回の確かめで、push は 1 回だけ
    r = subprocess.run(("git", "push", "origin", branch), cwd=os.path.dirname(os.path.abspath(__file__)))
    if r.returncode == 0:                                                # --report が読む印：push の終了の値が 0 だった head
        hd = subprocess.run(("git", "rev-parse", "HEAD"), cwd=here, capture_output=True, text=True).stdout.strip()
        with open(_stamp_path("pushed_" + branch.replace("/", "_")), "w") as f:
            f.write(hd)
    sys.exit(r.returncode)


def _report_bad(local, pushed, remote, body, dirty, anywhere=False):
    """報告を投稿してよいかの確かめ（#422 の D の記録〔12-07、順 145 の報告：push が確かめで止まったのに、同じ命令の続きで投稿し、新しい節の無い head を書いた〕）。
    悪い所が在れば、その文。無ければ None。"""
    import re
    if not local or pushed != local:
        return "手元の head（%s）が、最後に成功した push の head（%s）でない：push が止まったか、push の後にコミットした" % (local[:7], (pushed or "無し")[:7])
    if remote != local:
        return "push 先の head（%s）が、手元の head（%s）と一致しない" % ((remote or "無し")[:7], local[:7])
    if dirty:
        return "design/ に、コミットしていない変更が在る"
    hs = re.findall(r"head `([0-9a-f]{7,40})`", body)
    if anywhere:                                                         # PR の本文（節ごとに、その時の head が並ぶ）：いまの head が、どこかに在る事
        if not any(local.startswith(h) for h in hs):
            return "本文に、push 先の head（%s）を名指す「head `…`」が無い" % local[:7]
        return None
    if not hs or not local.startswith(hs[0]):
        return "本文の最初の「head `…`」が、push 先の head（%s）でない（書いた値：%s）" % (local[:7], hs[0] if hs else "無い")
    return None


def _report(branch, issue, path, leak_cmd, kind):
    """`--report <枝> <Issue・PR の番号> <本文.md> [--pr-body] -- <漏えいの検査の命令 …>`：
    push の終了の値が 0 だった head ＝ 手元の head ＝ push 先の head で、本文の最初の head がその値（`--pr-body` は、本文のどこかにその値）の時だけ、漏えいの検査（命令の末尾に本文の場所を足して流す：終了の値 0）を通して、投稿する。
    漏えいの検査の命令は、呼ぶ側が渡す（公開のリポジトリに、内部の場所を書かない）。`--pr-body` は、コメントではなく本文の置き換え。"""
    import os
    import subprocess
    here = os.path.dirname(os.path.abspath(__file__))
    run = lambda *a: subprocess.run(a, cwd=here, capture_output=True, text=True).stdout.strip()   # noqa: E731
    local = run("git", "rev-parse", "HEAD")
    try:
        pushed = open(_stamp_path("pushed_" + branch.replace("/", "_"))).read().strip()
    except OSError:
        pushed = ""
    remote = run("git", "ls-remote", "origin", "refs/heads/" + branch).split("\t")[0].strip()
    dirty = bool(run("git", "status", "--porcelain", "--", ":(top)design"))
    bad = _report_bad(local, pushed, remote, open(path, encoding="utf-8").read(), dirty, anywhere=(kind == "body"))
    if bad is None and not leak_cmd:
        bad = "漏えいの検査の命令が無い（`--` の後ろに）"
    if bad is not None:
        print("投稿しない（%s）。" % bad)
        sys.exit(1)
    lk = subprocess.run(tuple(leak_cmd) + (path,), stdout=subprocess.DEVNULL)
    if lk.returncode != 0:
        print("投稿しない（漏えいの検査が通らない：終了の値 %d）。" % lk.returncode)
        sys.exit(1)
    verb = ("issue", "edit", str(issue)) if kind == "body" else ("issue", "comment", str(issue))
    r = subprocess.run(("gh",) + verb + ("-R", "t0m0h1r0/basilisk-cupy", "--body-file", path))
    sys.exit(r.returncode)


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
    P3 = {"Q1": {"線": "[1.8, 2.2]", "見積もり": "対の次数 2", "感度": "S1 感度", "時刻": "該当しない：定常の問題"}}
    e3 = lambda pred, chk: (lambda tl, rd: entry3(tl, rd, pred, "x.py", pushed_check=chk))   # noqa: E731
    P3_no_time = {"Q1": {k: v for k, v in P3["Q1"].items() if k != "時刻"}}
    P3_bad_key = {"Q1": dict(P3["Q1"], 感度="S9 感度")}
    cases = cases + (("次の順からの口・時刻の欄が無い", e3(P3_no_time, yes), all_ok, False), ("次の順からの口・感度の行の鍵が道具の行に無い", e3(P3_bad_key, yes), all_ok, False),
                     ("次の順からの口・感度の行が外れ", e3(P3, yes), lambda: {"T1": True, "S1 感度": False}, False),
                     ("次の順からの口・push していない", e3(P3, no), all_ok, False), ("次の順からの口・そろっている", e3(P3, yes), all_ok, True))
    tp = time_phase_table((("a", 0.3, 0.1, 37), ("b", 0.0, 0.1, 37), ("c", 0.13, 0.1, 37)))
    good = (tp["a"]["終わりが面の上"] and tp["a"]["切れ始めがステップの境"] and not tp["b"]["終わりが面の上"] and not tp["c"]["切れ始めがステップの境"])
    print("  比べる時刻の表（順 55 の 3 例）：%s" % ("当たり" if good else "外れ"))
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
    # entry4：1 回の起動に 1 種類の行
    import shutil
    import tempfile
    td = tempfile.mkdtemp()
    try:
        log = []
        rd = lambda: (log.append("read"), {"Q1": False})[1]              # noqa: E731
        ms = {"m": lambda: log.append("measure")}

        def run4(av):
            log.clear()
            code = 0
            try:
                entry4(all_ok, rd, ms, P3, "x.py", pushed_check=yes, argv=av, stamp_dir=td)
            except SystemExit as e:
                code = e.code
            return list(log), code
        rows4 = (("種類を渡さない", [], [], 2), ("種類を 2 つ", ["--read", "--measure", "m"], [], 2), ("道具の行だけ", ["--tools"], [], 0),
                 ("読む行の前の、測るだけの行", ["--measure", "m"], ["measure"], 0), ("読む行", ["--read"], ["read"], 0),
                 ("読む行の後、印なしの測るだけの行", ["--measure", "m"], [], 1))
        for nm, av, want, wcode in rows4:
            got, code = run4(av)
            ok = got == want and (code or 0) == wcode
            good = good and ok
            print("  entry4・%s：流れた行 = %s、終了の値 = %s  %s" % (nm, got, code, "当たり" if ok else "外れ"))
        c1 = 0
        try:
            _ack("x.py", 0, td)                                           # 外れの数が合わない（記録は 1）
        except SystemExit as e:
            c1 = e.code
        got1, code1 = run4(["--measure", "m"])
        _ack("x.py", 1, td)
        got2, code2 = run4(["--measure", "m"])
        ok = c1 == 1 and got1 == [] and code1 == 1 and got2 == ["measure"] and (code2 or 0) == 0
        good = good and ok
        print("  entry4・印：数が合わない時は書かない（終了の値 %s）、合う時だけ測るだけの行が流れる（%s）  %s" % (c1, got2, "当たり" if ok else "外れ"))
        # entry5：退化の欄と、道具の行の長さの根拠
        P5 = {"Q1": dict(P3["Q1"], 退化="両方 0 の時は当たり（比を作らない）")}
        N5 = {"T1": {"長さ": "該当しない：代数"}, "S1 感度": {"長さ": "200 ステップ：減る側の成分が 1e-17 になる長さ"}}

        def run5(pred, notes, av):
            log.clear()
            code = 0
            try:
                entry5(all_ok, rd, ms, pred, notes, "y.py", pushed_check=yes, argv=av, stamp_dir=td)
            except SystemExit as e:
                code = e.code
            return list(log), code
        rows5 = (("退化の欄が無い", P3, N5, ["--read"], [], 1), ("道具の行の長さの根拠が 1 つ無い", P5, {"T1": {"長さ": "該当しない：代数"}}, ["--read"], [], 1),
                 ("長さの根拠の表が無い", P5, None, ["--read"], [], 1), ("そろっている", P5, N5, ["--read"], ["read"], 0))
        for nm, pr, nt, av, want, wcode in rows5:
            got, code = run5(pr, nt, av)
            ok = got == want and (code or 0) == wcode
            good = good and ok
            print("  entry5・%s：流れた行 = %s、終了の値 = %s  %s" % (nm, got, code, "当たり" if ok else "外れ"))
        # entry6：丸めの床
        def run6(pred, av):
            log.clear()
            code = 0
            try:
                entry6(all_ok, rd, ms, pred, N5, "z.py", pushed_check=yes, argv=av, stamp_dir=td)
            except SystemExit as e:
                code = e.code
            return list(log), code
        P6a = {"Q1": dict(P5["Q1"], 床=700)}
        P6b = {"Q1": dict(P5["Q1"], 床=3)}
        P6c = {"Q1": dict(P5["Q1"], 床="該当しない：代数の等式")}
        rows6 = (("床の欄が無い", P5, [], 1), ("床が 10 未満", P6b, [], 1), ("床が 10 以上", P6a, ["read"], 0), ("床は該当しない（理由つき）", P6c, ["read"], 0),
                 ("床が「該当しない」だけ（理由なし）", {"Q1": dict(P5["Q1"], 床="該当しない：")}, [], 1))
        for nm, pr, want, wcode in rows6:
            got, code = run6(pr, ["--read"])
            ok = got == want and (code or 0) == wcode
            good = good and ok
            print("  entry6・%s：流れた行 = %s、終了の値 = %s  %s" % (nm, got, code, "当たり" if ok else "外れ"))
        # 切片の集合（位相）の照らし
        z1 = lambda N: [5.2 / 16.0]                      # noqa: E731
        rowsP = (("1 次元・格子 96・176（(q − 1)a が整数）", (96, 176), (1,), z1, True),
                 ("1 次元・格子 32・48（位相が違う）", (32, 48), (1,), lambda N: [0.2637], False),
                 ("2 次元 (1, 2)・格子 96・176", (96, 176), (1, 2), z1, True),
                 ("2 次元 (1, 2)・格子 32・48・64（位置を固定）", (32, 48, 64), (1, 2), lambda N: [0.2637], False),
                 ("1 次元・格子ごとに位相 0.5 に置き直す", (32, 64), (1,), lambda N: [(round(0.25 * N) + 0.5) / N], True))
        for nm, gr, nv, of, want in rowsP:
            got = phases_match(gr, nv, of, show=False)
            ok = got == want
            good = good and ok
            print("  phases_match・%s：%s  %s" % (nm, got, "当たり" if ok else "外れ"))
        # entry7：最小の組
        def run7(pred, av):
            log.clear()
            code = 0
            try:
                entry7(all_ok, rd, ms, pred, N5, "w.py", pushed_check=yes, argv=av, stamp_dir=td)
            except SystemExit as e:
                code = e.code
            return list(log), code
        base7 = dict(P6a["Q1"])
        rows7 = (("最小の欄が無い", {"Q1": base7}, [], 1),
                 ("最小が、理由の無い「該当しない」", {"Q1": dict(base7, 最小="該当しない：")}, [], 1),
                 ("最小に組が無い", {"Q1": dict(base7, 最小={"結果": "解ける", "残差": 0.0})}, [], 1),
                 ("最小の結果の語が違う", {"Q1": dict(base7, 最小={"組": "d = 1・r = 2", "結果": "たぶん解ける", "残差": 0.0})}, [], 1),
                 ("最小の残差が数でない", {"Q1": dict(base7, 最小={"組": "d = 1・r = 2", "結果": "解けない", "残差": "大"})}, [], 1),
                 ("最小がそろっている", {"Q1": dict(base7, 最小={"組": "d = 1・r = 2", "結果": "解けない", "残差": 12.0})}, ["read"], 0),
                 ("最小は該当しない（理由つき）", {"Q1": dict(base7, 最小="該当しない：数え上げでない")}, ["read"], 0))
        for nm, pr, want, wcode in rows7:
            got, code = run7(pr, ["--read"])
            ok = got == want and (code or 0) == wcode
            good = good and ok
            print("  entry7・%s：流れた行 = %s、終了の値 = %s  %s" % (nm, got, code, "当たり" if ok else "外れ"))
        # entry8：型ごとの最小の組
        def run8(pred, av):
            log.clear()
            code = 0
            try:
                entry8(all_ok, rd, ms, pred, N5, "w.py", pushed_check=yes, argv=av, stamp_dir=td)
            except SystemExit as e:
                code = e.code
            return list(log), code
        est = {"組": "ε = 0.1・比 10", "値": 20.0, "式": 19.0}
        rows8 = (("型の欄が無い", {"Q1": dict(base7, 最小={"帯": est})}, [], 1),
                 ("最小が型ごとでない（文字列だけ）", {"Q1": dict(base7, 型=["帯", "角"], 最小="該当しない：数え上げでない")}, [], 1),
                 ("型が 2 つで、最小が 1 つの型だけ（帯で確かめて角に当てる）", {"Q1": dict(base7, 型=["帯", "角"], 最小={"帯": est})}, [], 1),
                 ("型ごとの中身が欠ける（式が無い）", {"Q1": dict(base7, 型=["帯", "角"], 最小={"帯": est, "角": {"組": "δ = 0.1", "値": 3.0}})}, [], 1),
                 ("型ごとの「該当しない」に理由が無い", {"Q1": dict(base7, 型=["帯", "角"], 最小={"帯": est, "角": "該当しない："})}, [], 1),
                 ("型ごとにそろっている（見積もり 2 つ）", {"Q1": dict(base7, 型=["帯", "角"], 最小={"帯": est, "角": {"組": "δ = 0.1", "値": 3.0, "式": 2.5}})}, ["read"], 0),
                 ("数え上げと、理由つきの該当しないの組", {"Q1": dict(base7, 型=["1 次元", "2 次元"], 最小={"1 次元": {"組": "d = 1", "結果": "解ける", "残差": 0.0}, "2 次元": "該当しない：この見込みは 2 次元に当てない（範囲に書いた）"})}, ["read"], 0))
        for nm, pr, want, wcode in rows8:
            got, code = run8(pr, ["--read"])
            ok = got == want and (code or 0) == wcode
            good = good and ok
            print("  entry8・%s：流れた行 = %s、終了の値 = %s  %s" % (nm, got, code, "当たり" if ok else "外れ"))
        # entry9：最小の組が動かした軸。既知の違反の行＝#557 の件の Q2（`482_107b_ratio1e3_precision.py` の版 7c66cda の PRED の形）
        def run9(pred, av):
            log.clear()
            code = 0
            try:
                entry9(all_ok, rd, ms, pred, N5, "w.py", pushed_check=yes, argv=av, stamp_dir=td)
            except SystemExit as e:
                code = e.code
            return list(log), code
        ax = {"比": [10.0, 1e3], "位相": [0.125, 0.25, 0.375, 0.5], "格子": [528, 656, 784]}
        q2 = lambda av10, av1e3, **kw: {"Q1": dict(base7, 型=["比 10", "比 1e3"], 軸=ax, 型の軸=["比"], **kw, 最小={    # noqa: E731
            "比 10": dict({"組": "位相 1/4・n = 400", "値": 6.8234e-9, "式": 6.8234e-9}, **({"軸の値": av10} if av10 is not None else {})),
            "比 1e3": dict({"組": "位相 1/4・n = 272・400", "値": 0.9897, "式": 1.0}, **({"軸の値": av1e3} if av1e3 is not None else {}))})}
        one = {"位相": [0.25], "格子": [272, 400]}
        four = {"位相": [0.125, 0.25, 0.375, 0.5], "格子": [272, 400]}
        rows9 = (("既知の違反：Q2（位相 1/4 だけの最小の組を、4 つの位相の線に当てる）", q2(one, one), [], 1),
                 ("片方の型だけ位相を動かした", q2(four, one), [], 1),
                 ("軸の欄が無い", {"Q1": {k: v for k, v in q2(four, four)["Q1"].items() if k != "軸"}}, [], 1),
                 ("最小に軸の値が無い", q2(None, four), [], 1),
                 ("型の軸を書かない（比が型ごとに 1 つの値：比で止まる）", {"Q1": {k: v for k, v in q2(four, four)["Q1"].items() if k != "型の軸"}}, [], 1),
                 ("同じ値を 2 回書いても、動かした事にならない", q2({"位相": [0.25, 0.25], "格子": [272, 400]}, four), [], 1),
                 ("両方の型で、位相と格子を動かした", q2(four, four), ["read"], 0),
                 ("線を位相 1 つに狭めた（位相 1/4 だけの最小の組）", {"Q1": dict(q2(one, one)["Q1"], 軸=dict(ax, 位相=[0.25]))}, ["read"], 0),
                 ("恒等式（型ごとに理由つきの該当しない）", {"Q1": dict(base7, 型=["比 10"], 軸=ax, 最小={"比 10": "該当しない：恒等式の値"})}, ["read"], 0),
                 # 名で書く軸。既知の違反の行＝#518 の 78.5 節の K3（粘着壁の模型の最小の組から、滑る壁の本の線を置いた形）
                 ("既知の違反：K3（線は滑る壁、最小の組は粘着壁）", {"Q1": dict(base7, 型=["主の形"], 軸={"格子": [64, 128, 256], "壁": ["滑る"]}, 最小={
                     "主の形": {"組": "粘着壁の模型、N = 64・128・256", "値": 4.21, "式": 4.0, "軸の値": {"格子": [64, 128, 256], "壁": ["粘着"]}}})}, [], 1),
                 ("名で書く軸が、最小の組に無い", {"Q1": dict(base7, 型=["主の形"], 軸={"格子": [64, 128], "壁": ["滑る"]}, 最小={
                     "主の形": {"組": "N = 64・128", "値": 4.2, "式": 4.0, "軸の値": {"格子": [64, 128]}}})}, [], 1),
                 ("線が 2 つの模型を言い、最小の組は 1 つだけ", {"Q1": dict(base7, 型=["主の形"], 軸={"格子": [64, 128], "模型": ["射影", "Stokes"]}, 最小={
                     "主の形": {"組": "射影、N = 32・64", "値": 4.3, "式": 4.0, "軸の値": {"格子": [32, 64], "模型": ["射影", "射影"]}}})}, [], 1),
                 ("同じ壁の種類の最小の組", {"Q1": dict(base7, 型=["主の形"], 軸={"格子": [64, 128, 256], "壁": ["滑る"]}, 最小={
                     "主の形": {"組": "滑る壁の模型、N = 32・64", "値": 4.87, "式": 4.0, "軸の値": {"格子": [32, 64], "壁": ["滑る"]}}})}, ["read"], 0),
                 ("数の軸が 1 つの値（格子 128）で、最小の組は別の格子：これまでどおり通る", {"Q1": dict(base7, 型=["主の形"], 軸={"格子": [128], "模型": ["Stokes"]}, 最小={
                     "主の形": {"組": "N = 32・64", "値": 2.2e-6, "式": 2.5e-5, "軸の値": {"格子": [32, 64], "模型": ["Stokes"]}}})}, ["read"], 0))
        for nm, pr, want, wcode in rows9:
            got, code = run9(pr, ["--read"])
            ok = got == want and (code or 0) == wcode
            good = good and ok
            print("  entry9・%s：流れた行 = %s、終了の値 = %s  %s" % (nm, got, code, "当たり" if ok else "外れ"))
        # entry10：欄「固定」。既知の違反の行＝順 121 の見込み R2 の形（`482_121_ka_energy_form.py` の版 ae09ff3：生成器 `ramp_flux` の平らな部分の長さを書いていない）
        def run10(pred, av):
            log.clear()
            code = 0
            try:
                entry10(all_ok, rd, ms, pred, N5, "w.py", pushed_check=yes, argv=av, stamp_dir=td)
            except SystemExit as e:
                code = e.code
            return list(log), code
        r2 = dict(base7, 型=["全ての面が K-A"], 軸={"上がる比": [1.2, 2.0, 4.0], "区間の面の数": [4, 16, 32, 64, 128]}, 最小={
            "全ての面が K-A": {"組": "比 1.5・3.0 × X = 4〜128", "値": 3.07, "式": 3.14, "軸の値": {"上がる比": [1.5, 3.0], "区間の面の数": [4, 8, 16, 32, 64, 128]}}})
        rows10 = (("既知の違反：順 121 の R2（欄「固定」が無い）", {"Q1": r2}, [], 1),
                  ("固定が空の並び", {"Q1": dict(r2, 固定={})}, [], 1),
                  ("固定が「無い：」だけ（理由が無い）", {"Q1": dict(r2, 固定="無い：")}, [], 1),
                  ("固定を、名と値で書いた", {"Q1": dict(r2, 固定={"平らな部分の長さ": "X に同じ", "線の長さ": "4X（周期）"})}, ["read"], 0),
                  ("理由つきの「無い」", {"Q1": dict(r2, 固定="無い：恒等式で、配置に依らない")}, ["read"], 0),
                  ("固定は在るが、entry9 の欄が欠ける（軸が無い）", {"Q1": {k: v for k, v in dict(r2, 固定={"線の長さ": "4X"}).items() if k != "軸"}}, [], 1))
        for nm, pr, want, wcode in rows10:
            got, code = run10(pr, ["--read"])
            ok = got == want and (code or 0) == wcode
            good = good and ok
            print("  entry10・%s：流れた行 = %s、終了の値 = %s  %s" % (nm, got, code, "当たり" if ok else "外れ"))
        # entry11：欄「参照」。既知の違反の行＝順 133 の見込み Y1 の形（`482_133_band_pressure_theory.py` の版 3851433：参照の小区間が足りる事を、密度比 100 だけで見て、線は密度比 1e4 まで）
        def run11(pred, av, notes):
            log.clear()
            code = 0
            try:
                entry11(all_ok, rd, ms, pred, notes, "w.py", pushed_check=yes, argv=av, stamp_dir=td)
            except SystemExit as e:
                code = e.code
            return list(log), code
        r3 = dict(r2, 固定={"線の長さ": "4X（周期）"})
        N11 = dict(N5, **{"K9 参照": {"長さ": "小区間 64 と 256"}})
        full = {"上がる比": [1.2, 4.0], "区間の面の数": [4, 128]}
        rows11 = (("既知の違反：順 133 の Y1（欄「参照」が無い）", {"Q1": r3}, N11, [], 1),
                  ("既知の違反：参照の道具の行が、線の端の値で流していない", {"Q1": dict(r3, 参照={"道具": "K9 参照", "範囲": {"上がる比": [1.2, 2.0], "区間の面の数": [4, 128]}})}, N11, [], 1),
                  ("参照の範囲に、軸が 1 つ欠ける", {"Q1": dict(r3, 参照={"道具": "K9 参照", "範囲": {"上がる比": [1.2, 4.0]}})}, N11, [], 1),
                  ("参照の道具の鍵が TOOLS に無い", {"Q1": dict(r3, 参照={"道具": "K9 参照", "範囲": full})}, N5, [], 1),
                  ("参照の道具の名に「参照」が無い", {"Q1": dict(r3, 参照={"道具": next(iter(N5)), "範囲": full})}, N5, [], 1),
                  ("参照が「無い：」だけ（理由が無い）", {"Q1": dict(r3, 参照="無い：")}, N11, [], 1),
                  ("参照の道具の行が、線の両端で流している", {"Q1": dict(r3, 参照={"道具": "K9 参照", "範囲": full})}, N11, ["read"], 0),
                  ("理由つきの「無い」", {"Q1": dict(r3, 参照="無い：読む量は恒等式の残差で、参照の解を使わない")}, N11, ["read"], 0),
                  ("参照は在るが、entry10 の欄が欠ける（固定が無い）", {"Q1": dict(r2, 参照={"道具": "K9 参照", "範囲": full})}, N11, [], 1))
        for nm, pr, notes, want, wcode in rows11:
            got, code = run11(pr, ["--read"], notes)
            ok = got == want and (code or 0) == wcode
            good = good and ok
            print("  entry11・%s：流れた行 = %s、終了の値 = %s  %s" % (nm, got, code, "当たり" if ok else "外れ"))
        # entry12：欄「切り方」。既知の違反の行＝順 145 の見込み P1 の形（`482_145_component_reading.py` の版 7e61e22：固定に「塊の端＝端から 6 面以内」と書き、その境が覆う事を見る道具の行が無い）
        def run12(pred, av, notes):
            log.clear()
            code = 0
            try:
                entry12(all_ok, rd, ms, pred, notes, "w.py", pushed_check=yes, argv=av, stamp_dir=td)
            except SystemExit as e:
                code = e.code
            return list(log), code
        r4 = dict(r3, 参照="無い：読む量は恒等式の残差で、参照の解を使わない", 固定={"塊の端": "端から 6 面以内"})
        N12 = dict(N5, **{"K8 切り方": {"長さ": "端から k 面までの和 ÷ 全体（k = 6・12）"}})
        rows12 = (("既知の違反：順 145 の P1（欄「切り方」が無い）", {"Q1": r4}, N12, [], 1),
                  ("切り方の道具の鍵が TOOLS に無い", {"Q1": dict(r4, 切り方={"境": "端から 12 面", "道具": "K8 切り方"})}, N5, [], 1),
                  ("切り方の道具の名に「切り方」が無い", {"Q1": dict(r4, 切り方={"境": "端から 12 面", "道具": next(iter(N5))})}, N5, [], 1),
                  ("切り方が「無い：」だけ（理由が無い）", {"Q1": dict(r4, 切り方="無い：")}, N12, [], 1),
                  ("境と道具の行を書いた", {"Q1": dict(r4, 切り方={"境": "端から 12 面", "道具": "K8 切り方"})}, N12, ["read"], 0),
                  ("理由つきの「無い」", {"Q1": dict(r4, 切り方="無い：領域の全体で読む（切らない）")}, N12, ["read"], 0),
                  ("切り方は在るが、entry11 の欄が欠ける（参照が無い）", {"Q1": dict(r3, 切り方={"境": "端から 12 面", "道具": "K8 切り方"})}, N12, [], 1))
        for nm, pr, notes, want, wcode in rows12:
            got, code = run12(pr, ["--read"], notes)
            ok = got == want and (code or 0) == wcode
            good = good and ok
            print("  entry12・%s：流れた行 = %s、終了の値 = %s  %s" % (nm, got, code, "当たり" if ok else "外れ"))
        # 報告の投稿の確かめ（--report）。既知の違反＝順 145 の報告（push が止まって、手元の head が push 先に無いのに投稿した）
        H1, H0 = "9f3b10a" + "0" * 33, "73f3e5f" + "0" * 33
        okbody = "【D 設計】順 145：#518 の 110 節（head `9f3b10a`）。直し：はじめは head `73f3e5f` と書いた。"
        rowsR = (("既知の違反：push が止まった（最後に成功した push の head が古い）", (H1, H0, H0, okbody, False), True),
                 ("push 先の head が違う", (H1, H1, H0, okbody, False), True),
                 ("push の印が無い", (H1, "", H1, okbody, False), True),
                 ("コミットしていない変更が在る", (H1, H1, H1, okbody, True), True),
                 ("本文の最初の head が古い", (H1, H1, H1, "#518 の 110 節（head `73f3e5f`）", False), True),
                 ("本文に head が無い", (H1, H1, H1, "#518 の 110 節", False), True),
                 ("全てそろった", (H1, H1, H1, okbody, False), False),
                 ("PR の本文：いまの head が、2 つ目に在る", (H1, H1, H1, "head `3103adc` の節。head `9f3b10a` の節。", False, True), False),
                 ("PR の本文：いまの head が、どこにも無い", (H1, H1, H1, "head `3103adc` の節。head `73f3e5f` の節。", False, True), True))
        for nm, args_, want in rowsR:
            got = _report_bad(*args_) is not None
            ok = got == want
            good = good and ok
            print("  報告の投稿・%s：止まる = %s  %s" % (nm, got, "当たり" if ok else "外れ"))
        # 「〜は無い」の行の確かめ。既知の違反の行＝#518 の 76.5 節の表の 2 行目（直す前の文）
        viol = "| 2 | 時間 2 次 | 運ぶ値を時間の中点で。切り替えの時刻が Δt の 1 次を作る | 58.1 節の (i)、#514 の 10.1 節 | 条件は在る。消す形は無い |"
        rowsA = (("既知の違反：76.5 節の「消す形は無い」", [viol], 1),
                 ("探した範囲を書いた行", [viol + "（探した範囲：#514 の 10.4 節）"], 0),
                 ("取り消し線の中だけ", ["条件は在る。~~消す形は無い~~（直し：模型では在る）"], 0),
                 ("取り消し線の外にも在る", ["~~消す形は無い~~ 試作で確かめた形は無い"], 1),
                 ("関係の無い「無い」", ["新しい数は無い。証明は無い。"], 0))
        for nm, lines, want in rowsA:
            got = len(_absence_bad(lines))
            ok = got == want
            good = good and ok
            print("  無いの行・%s：止まる行 = %d  %s" % (nm, got, "当たり" if ok else "外れ"))
        # 文書だけの見込みの数の確かめ。既知の違反の行＝#518 の 76.4 節の見出し（891d57a の文）と、75.2 節の、直す前の行の形
        h764 = "### 76.4 見込み（流す前の固定。**型：周期・一様・一様な運ぶ速度。式が厳密な型なので、最小の組は「式の値」**。数は式に入れただけ）"
        l752 = "- **周期の G1 への見込み（A が流す時。型：周期・一様。D は流していない：60.4 節の式に数を入れただけ）**：`T₆` + CCD の `D₂`"
        rowsD = (("既知の違反：76.4 節の見出し", [h764], 1),
                 ("既知の違反：式に数を入れただけの行", [l752], 1),
                 ("見出しに台本を名指した", ["### 76.4 見込み（流す前の固定。台本：`design/checks/482_120_transport_modal.py` の出力）"], 0),
                 ("見出しが「数は無い」", ["### 9.9 見込み（堅い行だけ：数は無い）"], 0),
                 ("見出しの「仮定つきの見込み」", ["### 83.4 答え（証明・仮定つきの見込み・分からない）"], 0),
                 ("見出しでない行の「見込み」", ["- 見込み 6 本、外れ 0 本。"], 0),
                 ("取り消し線の中だけ", ["- ~~数は式に入れただけ~~ → 台本の値（76.6 節）"], 0),
                 ("写す数ではない、と書いた行", ["- 目安（写す数ではない）：式に入れただけの値 0.3"], 0),
                 ("既知の違反：88.2 節の、直す前の行", ["- **刻みの列（次数の行）**：C = 1/4・1/8・1/16・1/32（比 2 つ）。模型の値（提供側・a = 0・拘束つき。後ろの 2 つの比）："], 1),
                 ("模型の値に台本を名指した", ["- 模型の値（台本：`482_127_closed_form_constrained.py` の道具の行 K6）：2.265・2.411"], 0),
                 ("既知の違反：74.6 節の、文の中の見込み", ["  - **`Σ 右辺 ÷ Σ|右辺|` を、格子ごとに記録する（見込み：傾き 2）。** H8 の「内部 2（比 ≠ 1）」は、この読みと合う。"], 1),
                 ("文の中の見込みに台本を名指した", ["  - `Σ 右辺 ÷ Σ|右辺|` を記録する（見込み：丸め。台本：`482_135_cond10_frame.py` の道具の行 K4）。"], 0),
                 ("文の中の見込みに「台本で確かめていない」", ["  - 記録する（見込み：傾き 2。式だけで、台本で確かめていない）。"], 0),
                 ("文の中の見込みが取り消し線の中だけ", ["  - ~~記録する（見込み：傾き 2）~~ → 98 節"], 0))
        for nm, lines, want in rowsD:
            got = len(_docpred_bad(lines))
            ok = got == want
            good = good and ok
            print("  文書だけの見込み・%s：止まる行 = %d  %s" % (nm, got, "当たり" if ok else "外れ"))
        # 「立たない（命題 N）」の行の確かめ。既知の違反の行＝#518 の 117.2 節の A-3 (b) の行（直す前の文：命題 108-1 の設定を当てていない）
        v117 = ("| **A-3 (b)** 右辺の既知の項 | (A6) を外す。(A1)(A2)(A4) は保つ | **1 次元・定常・静止：行列を変えずに、右辺の既知の項 2 つで、内部 4 次・際 2 次**。"
                "2 次元・斜め：**立たない（仮定：直しが与えられた物だけ。命題 108-1＝証明）**。解に依る直しを入れる形：未 |")
        rowsC = (("既知の違反：117.2 節の、直す前の行", [v117], 1),
                 ("設定と当てはめを書いた行", ["- 形 (d) では立たない（命題 108-1。設定：切られた区間が 2 点・抵抗の形／直しは局所で解に依らない。案 A′ の帯には当たらない）"], 0),
                 ("設定だけで、当てはめが無い", ["- 立たない（命題 108-1。設定：切られた区間が 2 点・抵抗の形）"], 1),
                 ("命題の番号の無い「立たない」", ["- 見込みが立たない時は、止まった所を書く。"], 0),
                 ("「立たない」の無い、命題の引用", ["- 命題 149-2（証明）：行の和は、読みの点の間隔に決まる。"], 0),
                 ("取り消し線の中だけ", ["- ~~2 次元・斜めで立たない（命題 108-1）~~（訂正：123.5 節）"], 0),
                 ("系の番号", ["- A-2：立たない（同じ仮定。系 152-1＝証明）"], 1),
                 ("語「できない」（72 節の見出しの語）", ["- 2 次元・斜めでは、右辺の直しはできない（命題 108-1）"], 1),
                 ("語「両立しない」", ["- 2 次の主な項を消す事と両立しない（命題 X-2 の系 3）"], 1),
                 ("語「消せない」", ["- 与えられた物だけの直しでは消せない（命題 108-1：72 節）"], 1),
                 ("「無い（命題 N）」", ["- 2 次元・斜めでは、右辺だけの直しは無い（命題 108-1：72 節）"], 1),
                 ("「できない」に設定と当てはめ", ["- 形 (d) では、右辺の直しはできない（命題 108-1。設定：切られた区間が 2 点・抵抗の形。案 A′ の帯には当たらない）"], 0),
                 ("命題の番号の無い「できない」", ["- 門が、push の前には流さないので、確かめはできない。"], 0),
                 ("当てはめだけで、設定が無い（E の変異の生き残り 1）", ["- 立たない（命題 108-1。案 A′ の帯には当たらない）"], 1),
                 ("語「不可能」（E の Minor 1）", ["- 2 次元・斜めでは不可能（命題 108-1）"], 1),
                 ("語「成り立たない」（E の Minor 1）", ["- 比 ≠ 1 では成り立たない（定理 94-3 の系）"], 1))
        for nm, lines, want in rowsC:
            got = len(_cite_bad(lines))
            ok = got == want
            good = good and ok
            print("  命題を引く行・%s：止まる行 = %d  %s" % (nm, got, "当たり" if ok else "外れ"))
        import inspect
        wired = "_cite_bad(added)" in inspect.getsource(_push)                # E の変異の生き残り 2：規則が push に繋がっている事
        good = good and wired
        print("  命題を引く行・規則が `_push` に繋がっている：%s  %s" % (wired, "当たり" if wired else "外れ"))
        v129 = ("場所の取り方は、台本 `482_126_fast_variable.py` の測るだけの行 `where`（431〜445 行）と同じ：前の縁 ＝ 列 `3N/8 + 1` の ±2 個（j = −2〜+2）。v の線では、列 `3N/8` が"
                "「始めの帯の前の縁の 1 つ先」（同じ台本の 249 行の注）：**j = −2 ＝ 始めの帯の前の縁の列（重い）、j = −1 ＝ この 1 セルの間に満ちる列**")
        rowsP = (("既知の違反：129.5 節の、直す前の行", [v129], 1),
                 ("配置の印字を名指した行", ["- 戻り値の座標での質量は、始めの質量（行 `where` の印字：v の線の重い添字 4〜11）。⇒ j = −2（添字 11）＝ この 1 セルの間に満ちた制御体積"], 0),
                 ("添字と「軽い」で、印字が無い", ["- 添字 12 は、帯の前の 1 つ先の軽いセル。"], 1),
                 ("語「重い」だけ（E の変異の生き残り 1）", ["- 添字 5 は重い列。"], 1),
                 ("語「満ち」だけ（E の変異の生き残り 2）", ["- j = −1 ＝ 満ちる列。"], 1),
                 ("全角の等号（E の探り）", ["- j＝−2 は、重い列。"], 1),
                 ("場所の語の無い「j = 」（面の番号の置き方）", ["- 内部の面 j = 0〜n − 2（制御体積 j と j + 1 の間）。"], 0),
                 ("「重い」だけ（添字・j が無い）", ["- 重い制御体積から重い流体が出る時は、μ ≥ ½。"], 0),
                 ("取り消し線の中だけ", ["- ~~j = −2 ＝ 始めの帯の前の縁の列（重い）~~（直し：129.5 節）"], 0))
        for nm, lines, want in rowsP:
            got = len(_place_bad(lines))
            ok = got == want
            good = good and ok
            print("  場所の読みの行・%s：止まる行 = %d  %s" % (nm, got, "当たり" if ok else "外れ"))
        wired = "_place_bad(added)" in inspect.getsource(_push)
        good = good and wired
        print("  場所の読みの行・規則が `_push` に繋がっている：%s  %s" % (wired, "当たり" if wired else "外れ"))
        got = rlab((0.5, 0.25, 0.125, 0.0625), [8.0, 2.0, 1.0])
        ok = got == "(1/2→1/4→1/8) 4.00・(1/4→1/8→1/16) 2.00"
        good = good and ok
        print("  比の札つきの印字 rlab：%s  %s" % (got, "当たり" if ok else "外れ"))
    finally:
        shutil.rmtree(td, ignore_errors=True)
    print("門の確かめ：%s" % ("当たり" if good else "外れ"))
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    elif "--pr-state" in sys.argv:
        _pr_state(sys.argv[sys.argv.index("--pr-state") + 1])
    elif "--ack" in sys.argv:
        i = sys.argv.index("--ack")
        _ack(sys.argv[i + 1], sys.argv[i + 2])
    elif "--report" in sys.argv:
        i = sys.argv.index("--report")
        j = sys.argv.index("--") if "--" in sys.argv else len(sys.argv)
        _report(sys.argv[i + 1], sys.argv[i + 2], sys.argv[i + 3], sys.argv[j + 1:], "body" if "--pr-body" in sys.argv[:j] else "comment")
    elif "--push" in sys.argv:
        i = sys.argv.index("--push")
        _push(sys.argv[i + 1], sys.argv[i + 2])
