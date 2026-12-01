# E 品質保証：V-2 の本番の記録を独立に読む判定器（#185）

設計 `design/319_fixed_mac_analysis.md` の 12.3・12.4・12.5・12.14 節（main 9949be1）から E が独立に実装した。試作と参照の読み（`319_v2_reading.py`）は呼ばない（記録の項目名だけを使う）。

## 実行
```
python qa/v2judge/judge.py <本番の記録.json[.gz]> --out judge.json   # numpy だけ
python qa/v2judge/test_judge.py                                        # 合成の記録への注入（予定の 430 本）
python qa/v2judge/qcheck.py docs/figures/mac_v2_controls.json.gz       # (vii) の実装を公開の対照 12 本に当てる
```

## 出力の読み方（結果の PR の確認の手順）
1. `verdict_12_5`：当初に固定した判定。**V-2 の合否はこれだけ**。予定の一覧は 12.3 節から E が作り直した 430 本。
2. `posthoc_sigma_12_14`：本番の実行中に足した**事後の解析**（σ と分類 A〜D）。**合否に影響させない。**
3. 分類 A は「種で励起した成分（主にモード 8）の成長が、測った Δt の範囲で見えない」。**不安定なモードが無いことは意味しない。**
4. W4m の界面の通過のときのピーク（`jumps` の最大）は、間引いた記録なので**下限**。
5. 別に確かめる：全ての本の版が 1 つで、流した後に道具・閾値が変わっていないこと。方法の承認（12.6 節。#364 の `4cb665d` で E が確認）。

## 記録の要約値に頼る所（系列から作り直せない）
W3・W4 の発散の最大、W3 の誤差と最も遅い時間、W2 の最大値（系列は間引き。系列の値とも照らす）。

## 設計の読みの解釈（D に確認したい点）
12.14 節の「`30 n₀` を下回った後に再び超える本」は、分類 D とした（減衰の行の文言）。`σ_当` の行は「連続しないことを記録する」だけとも読める。分類 B の「σ が下がる」は、最も小さい 2 つの Δt が 0.05 以下で、最も大きい Δt が超える形で読む。

## PR #381 (V-2 main results, c3fd42c)
Interval edges changed to closed on both sides (the reference reading's rule); the earlier half-open rule changed some
sigma values at dt N = 1 but not the verdict. facts_381.py: W4 N = 32 / 64 numbers quoted in note 151 (run it in a
directory holding the merged records as merged.json).
