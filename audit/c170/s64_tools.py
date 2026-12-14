"""s64 の道具の行（本番の前。別の命令で流して要約を読む）：
T1 密度比 1・6 点の基・N = 16・32・位相 0.5・時刻 1/8：L∞ ÷ 2 sin(δ/2) ∈ [0.97, 1.001]・格子の次数 ≥ 5.5（D の U1 と同じ線）
T2 構成：N = 64・密度比 1e3・位相 0.2・縁が 1 セル進む間の 100 点：S6 で max|K+Kᵀ|・K1・運動量・Ky の残り ≤ 1e-12 ((ρh−ρl)U で割る)・3〜6 次のモーメント ≤ 1e-10・m̄0..m̄2 の S による変化 ≤ 1e-12
T3 時間の積分：N = 128・位相 0.5・時刻 1/8：rtol 1e-10 と 1e-12 の L∞・質量のノルムの差 ≤ 1e-9（S6・N6）、質量の総和は始めと同じ（1e-10）・エネルギーの変化 ≤ 1e-12
T4 4 点の構成（R4：窓 ±2）が、同じ道具で 190c の傾向に乗る事：N = 128・位相 0.5・時刻 1/8 の質量のノルム 2.659e-4（D の記録 2.670e-4 と 0.4 % 違う：閉じ方の取り方の差で、C の構成の値。合否の線ではない：記録）"""
import sys, math, numpy as np
import s64_fast6 as F, s55_dist as D
ok = {}
# T1
D.RHO_H = 1.0
errs = []; rat = []
for N in (16, 32):
    r = F.run(N, 0.5, "6pt", (), 3, [0.125], ratio=1.0)[0.125]["linf"]
    th = 2 * math.pi / N; dl = N * 0.125 * (th - 1.5 * math.sin(th) + 0.3 * math.sin(2 * th) - math.sin(3 * th) / 30)
    rat.append(r / (2 * math.sin(dl / 2))); errs.append(r)
o1 = math.log(errs[0] / errs[1]) / math.log(2.0)
ok["T1"] = all(0.97 <= x <= 1.001 for x in rat) and o1 >= 5.5
print("T1 密度比 1・6 点：L∞ ÷ 2 sin(δ/2) = %s（線 [0.97, 1.001]）、格子の次数 %.2f（線 5.5 以上） %s" % (rat, o1, ok["T1"]), flush=True)
# T2
D.RHO_H = 1000.0; sc = 999.0
m = F.Fast6(64, 0.2, "6pt", (3, 4, 5, 6), 3); m0 = F.Fast6(64, 0.2, "6pt", (), 3); h = m.h
ts = np.linspace(0.0301 * h, 1.0301 * h, 101)[:-1]
sym = k1 = mom = ky = mk = dm = 0.0
for t in ts:
    A, K, mu, dmu = m.Ks(t); A0, K0, *_ = m0.Ks(t)
    sym = max(sym, abs(K + K.T).max() / sc)
    one = np.ones(64); k1 = max(k1, np.abs(K @ one - 0.5 * dmu).max() / sc); mom = max(mom, np.abs(one @ K.toarray() + 0.5 * dmu).max() / sc)
    for edge in (0, 1):
        xe = m.edges(t)[edge]; W, d = m.window(xe); yc = d / h
        tau = lambda KK: (KK @ yc ** 2)[W] - (0.5 * dmu * yc ** 2 - 2 * D.U / h * mu * yc)[W]
        a = np.array([(yc[W] ** k * tau(K)).sum() for k in range(7)]) / sc; b = np.array([(yc[W] ** k * tau(K0)).sum() for k in range(7)]) / sc
        mk = max(mk, np.abs(a[3:]).max()); dm = max(dm, np.abs(a[:3] - b[:3]).max())
ok["T2"] = sym <= 1e-12 and k1 <= 1e-12 and mom <= 1e-12 and mk <= 1e-10 and dm <= 1e-12
print("T2 構成：max|K−Kᵀ|/sc=%.1e K1=%.1e 運動量=%.1e 3〜6 次=%.1e m0..2 の S による変化=%.1e  %s" % (sym, k1, mom, mk, dm, ok["T2"]), flush=True)
# T3
d3 = 0.0; msum = dE = 0.0
for kill in ((3, 4, 5, 6), ()):
    a = F.run(128, 0.5, "6pt", kill, 3, [0.125], rtol=1e-10, atol=1e-12)[0.125]; b = F.run(128, 0.5, "6pt", kill, 3, [0.125], rtol=1e-12, atol=1e-14)[0.125]
    d3 = max(d3, abs(a["linf"] - b["linf"]), abs(a["mass"] - b["mass"])); msum = max(msum, abs(a["msum"])); dE = max(dE, abs(a["dE"]))
ok["T3"] = d3 <= 1e-9 and msum <= 1e-10 and dE <= 1e-12
print("T3 積分：許容 1e-10 と 1e-12 の差 %.1e（線 1e-9）・質量の総和 %.1e・エネルギー %.1e  %s" % (d3, msum, dE, ok["T3"]), flush=True)
print("TOOLS", " ".join("%s=%s" % kv for kv in ok.items()))
