# #206：PR #192 の候補の構成の GPU での成立と、性能に効く要因（監修。main 329db23、RTX 3080 Ti、CuPy 14.2.0）

`PYTHONPATH=. python audit/gpu206/eq.py <出力の置き場>`（CPU と GPU の一致）、`lock.py N cand`（差の育ち方。`SIGMA`・`XC`・`YC` の環境変数）、
`perf.py time|sync|curv CASE N default|d1|cand`。

- `time256.log`：3 回のうち、vortex の 3 回目の d1・cand と band の全部は、別のセッションの CPU の計算（負荷 30）と重なって使えない。
- `time256_contended.log`：別のセッションの GPU の試験が同時に GPU のメモリを使っていた時の値。CPU の負荷は低く、3 回が揃う。
- `curv.log`：CPU の負荷 32 の下の値。
