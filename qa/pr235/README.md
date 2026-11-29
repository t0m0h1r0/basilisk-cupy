# E 品質保証：PR #235（対象 487c427、評価の入口の判定）の独立の検証

実行は対象のツリーをカレントにして `PYTHONPATH=. python <このディレクトリ>/<script>.py`（numpy・scipy・pytest。CPU のみ）。`*.log` は 2026-11-29 の出力。

| ファイル | 内容 |
| --- | --- |
| `probe_judges.py` | 合成のデータを `judge_rows` に通す：R3 が R2・R8 の本を読まない、R5・R10 が保留の部分があるまま PASS、必須の行列の欠け、途中終了の検査が効くケース、参照の部分的な一致、未知の構成のキー |
| `probe_runs.py` | 実際の実行の関数に NaN を注入して判定まで通す（A1・A5・R3） |
| `probe_config.py` | `face_density="mean"` で各ケースが実際に作るクラス |
| `probe_trace.py` | 構成の許容誤差が渡るか、記録される引数、保存から落ちる系列、R8・R11 の出力 |
| `mutate.py` | 判定の式を 1 つずつ壊し、PR の回帰試験が落ちるかを見る（`python mutate.py <ツリー> <作業ディレクトリ>`） |

`probe_judges.py` の合成の本は、PR の `tests/test_r0_eval_judge.fake_run` を使う。`mutate.py` の生き残りは、回帰試験として足すと有用（A への引き継ぎは B の判断）。
