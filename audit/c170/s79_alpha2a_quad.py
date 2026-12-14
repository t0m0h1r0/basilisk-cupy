"""S-α2a の (1) の独立の確かめ：多項式の状態だけでの、計量の塊 H_B への求積の条件の階数。方式の名：CCD の端の計量の塊（比較の代数：多項式の状態だけ・1 つの相・静止の端・1 次元）。
私の設定（D の文書を開く前に、B の文から）：塊の変数は、(…, u_N, τ⁰) の最後の b 個＝節点（x = −(b−2), …, −1, 0）とトレースの点（x = θ）。h = 1。内部（j ≤ N−b+1）は単位の計量 h·I：中点則のセル。
塊の領域は [−(b−1) + ½ − 1, θ] ＝ [−b + 1/2, θ]（最後の内部の節点のセルの右端から、トレースの点まで）。条件：次数 ≤ q の全ての多項式の組 (x^i, x^j) で、(塊の節点の値)ᵀ H_B (塊の節点の値) = ∫_領域 x^{i+j} dx（厳密な求積）。
階数と、右辺つきの階数（解の有無）を、有理数（sympy）で。"""
import sympy as sp
def run(b, q, th):
    xs = [sp.Integer(-(b - 2) + k) for k in range(b - 1)] + [sp.Rational(th)]          # b = 2：(0, θ)・b = 3：(−1, 0, θ)
    L = -sp.Rational(b) + sp.Rational(1, 2); X = sp.Rational(th)
    syms = {}; unk = []
    for a in range(b):
        for c in range(a, b): syms[(a, c)] = sp.Symbol('h%d%d' % (a, c)); unk.append(syms[(a, c)])
    eqs = []
    for i in range(q + 1):
        for j in range(i, q + 1):
            lhs = sum((syms[(min(a, c), max(a, c))] * xs[a] ** i * xs[c] ** j) for a in range(b) for c in range(b))
            rhs = (X ** (i + j + 1) - L ** (i + j + 1)) / (i + j + 1)
            eqs.append(sp.expand(lhs - rhs))
    A, r = sp.linear_eq_to_matrix(eqs, unk)
    return len(unk), len(eqs), A.rank(), A.row_join(r).rank()
print("b | q（多項式の次数）| θ | 未知数 | 式の数 | 階数 | 右辺つきの階数 | 解")
for b in (2, 3):
    for q in range(0, 5):
        for th in (0, sp.Rational(1, 4), sp.Rational(1, 2), sp.Rational(3, 4)):
            nu, ne, ra, rab = run(b, q, th)
            print("%d | %d | %s | %d | %d | %d | %d | %s" % (b, q, th, nu, ne, ra, rab, "在る" if ra == rab else "無い"))
