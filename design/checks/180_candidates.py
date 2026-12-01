"""design/180（3 本目）：多次元の保存型の輸送の流束の高次化。法線方向の再構成の候補 3 つ（どれもコンパクト）と、面の上の積の補正。
ソルバーは動かさない：(A) 記号の主要項、(B) 2 次元・周期の受動的な量の輸送（`180_flux_errors.py` と同じ模型。運ぶ速度は与える）。

候補（セルの平均 q̄ から、面の値 f_{i+1/2} を作る。速度は正。面の上の横方向の平均を取った量どうしの関係なので、面の平均を与える）
  N3   片側の放物線（平均を保つ）： f = (−q̄_{i−1} + 5 q̄_i + 2 q̄_{i+1})/6                        （いまの素材：3 次、散逸あり）
  N4c  中心のコンパクト：        (1/4) f_{i−1/2} + f_{i+1/2} + (1/4) f_{i+3/2} = (3/4)(q̄_i + q̄_{i+1})     （4 次、散逸なし）
  N5u  風上に寄せたコンパクト：  (1/2) f_{i−1/2} + f_{i+1/2} + (1/6) f_{i+3/2} = (1/18) q̄_{i−1} + (19/18) q̄_i + (5/9) q̄_{i+1}   （5 次、散逸あり）
積の補正  流束 = ⟨u⟩⟨q⟩ + K、  K = (1/12) δ_t⟨u⟩ δ_t⟨q⟩ （δ_t：面に沿う隣の面との中心差分）

(A) の結果（記号。実行して確かめた値を、design/180 に書く）
  作用素の誤差（θ = k h。厳密は iθ）：N3：θ⁴/12（実：散逸、3 次）。N4c：−iθ⁵/180（虚：分散、4 次）。N5u：θ⁶/600（実：散逸、5 次）。
  面の上の積：⟨fg⟩ − ⟨f⟩⟨g⟩ = (h²/12) f′g′ + (h⁴/1440)(3 f′g‴ + 2 f″g″ + 3 f‴g′) + …。
  K を足した残り：−(h⁴/720)(11 f′g‴ − f″g″ + 11 f‴g′)：**積の補正を入れた流束は、再構成が何次でも、4 次まで**。

(B) の予測と、候補ごとの打ち切りの条件（実行の前に固定）。時間は RK4・クーラン数 0.2 の線の方法（時間の誤差は無視できる）。L2 の誤差、
    N = 64・128・256・512。比は N = 256 → 512。
  (P1) せん断のある速度（a = 0.5）、積の補正なし：3 つの候補とも、比 4.5 以下（2 次に戻る：1 本目の結果の一般化）。
  (P2) 同、積の補正あり：N3 は 7〜9（3 次）。N4c は 14 以上（4 次）。N5u は 14 以上（4 次：積の補正の残りで決まる。5 次にはならない）。
  (P3) 一様な速度（a = 0。積の項は 0）：N3 は 7〜9、N4c は 14〜18、N5u は 28 以上（5 次）。
  打ち切り：(P2) で、N3 が 7 未満、N4c が 14 未満、N5u が 14 未満なら、その候補は棄却（理由を書く。ほかの候補を足さない）。
            3 つとも棄却なら、#180 を止めて F に上げる。
  記録だけ：N = 64 の誤差の大きさ（粗い格子での、候補の間の順）。

実行：OMP_NUM_THREADS=4 python -u design/checks/180_candidates.py        （十数分）
"""

import importlib.util
import pathlib
import sys

import numpy as np

_spec = importlib.util.spec_from_file_location("fe", pathlib.Path(__file__).with_name("180_flux_errors.py"))
FE = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FE)


def symbolic():
    import sympy as sp
    th = sp.symbols("theta", positive=True)
    one = sp.Integer(1)
    R = {
        "N3": (-sp.exp(-sp.I * th) + 5 + 2 * sp.exp(sp.I * th)) / 6,
        "N4c": sp.Rational(3, 4) * (1 + sp.exp(sp.I * th)) / (sp.exp(-sp.I * th) / 4 + 1 + sp.exp(sp.I * th) / 4),
        "N5u": (sp.exp(-sp.I * th) / 18 + sp.Rational(19, 18) + sp.Rational(5, 9) * sp.exp(sp.I * th))
               / (sp.exp(-sp.I * th) / 2 + 1 + sp.exp(sp.I * th) / 6),
    }
    print("A. 作用素 (1 − e^{−iθ}) R(θ) の、iθ からのずれの最初の 2 項")
    for name, r in R.items():
        err = sp.expand(sp.series((one - sp.exp(-sp.I * th)) * r - sp.I * th, th, 0, 8).removeO())
        terms = [(p, sp.nsimplify(err.coeff(th, p))) for p in range(1, 8) if err.coeff(th, p) != 0][:2]
        print("   %-4s %s" % (name, terms))
    t, h = sp.symbols("t h", positive=True)
    a, b = sp.symbols("a0:6"), sp.symbols("b0:6")
    f = sum(a[k] * t**k / sp.factorial(k) for k in range(6))
    g = sum(b[k] * t**k / sp.factorial(k) for k in range(6))
    avg = lambda e, c=0: sp.integrate(e.subs(t, t + c), (t, -h / 2, h / 2)) / h          # noqa: E731
    d = sp.expand(avg(f * g) - avg(f) * avg(g))
    dc = lambda e: (avg(e, h) - avg(e, -h)) / 2                                         # noqa: E731
    rem = sp.expand(d - dc(f) * dc(g) / 12)
    print("   面の上の積：h² の項 %s、h⁴ の項 %s" % (sp.factor(d.coeff(h, 2)), sp.factor(d.coeff(h, 4))))
    print("   K を足した残り：h² の項 %s、h⁴ の項 %s" % (sp.simplify(rem.coeff(h, 2)), sp.factor(rem.coeff(h, 4))))


def recon(q, ax, kind):
    """The face value at the upper face of each cell along ax (velocity > 0), from the cell averages."""
    n = q.shape[ax]
    th = 2 * np.pi * np.fft.fftfreq(n)
    e = np.exp(1j * th)
    if kind == "N3":
        r = (-np.conj(e) + 5 + 2 * e) / 6
    elif kind == "N4c":
        r = 0.75 * (1 + e) / (0.25 * np.conj(e) + 1 + 0.25 * e)
    elif kind == "N5u":
        r = (np.conj(e) / 18 + 19 / 18 + 5 / 9 * e) / (0.5 * np.conj(e) + 1 + e / 6)
    else:
        raise ValueError(kind)
    shape = [1, 1]
    shape[ax] = n
    return np.real(np.fft.ifft(np.fft.fft(q, axis=ax) * r.reshape(shape), axis=ax))


def run(n, a, kind, product, cfl=0.2, T=0.5):
    h = 1.0 / n
    yc = (np.arange(n) + 0.5) * h
    ubar = 1.0 + a * (np.cos(2 * np.pi * (yc - h / 2)) - np.cos(2 * np.pi * (yc + h / 2))) / (2 * np.pi * h)
    q = FE.cell_average(FE.q0, n)
    steps = int(np.ceil(T * (1.0 + abs(a)) / (cfl * h)))
    dt = T / steps

    def rhs(q):
        Q = recon(q, 0, kind)
        Fx = ubar[None, :] * Q
        if product:                                                   # K = (1/12) dc(<u>) dc(<q>) along the face (y)
            Fx = Fx + (np.roll(ubar, -1) - np.roll(ubar, 1))[None, :] / 2 * (np.roll(Q, -1, 1) - np.roll(Q, 1, 1)) / 2 / 12.0
        Fy = FE.V0 * recon(q, 1, kind)
        return -(Fx - np.roll(Fx, 1, 0)) / h - (Fy - np.roll(Fy, 1, 1)) / h
    for _ in range(steps):
        k1 = rhs(q)
        k2 = rhs(q + 0.5 * dt * k1)
        k3 = rhs(q + 0.5 * dt * k2)
        k4 = rhs(q + dt * k3)
        q = q + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    e = q - FE.exact(n, T, a)
    return float(np.sqrt((e * e).mean()))


if __name__ == "__main__":
    symbolic()
    if "--symbolic" in sys.argv:
        sys.exit(0)
    grids = (64, 128, 256, 512)
    print("B. 受動的な量の輸送：L2 の誤差（N = %s）と、隣の格子との比" % "・".join(str(n) for n in grids), flush=True)
    for label, a, product in (("(P3) 一様な速度", 0.0, False), ("(P1) せん断、積の補正なし", FE.A_SHEAR, False), ("(P2) せん断、積の補正あり", FE.A_SHEAR, True)):
        for kind in ("N3", "N4c", "N5u"):
            e = [run(n, a, kind, product) for n in grids]
            print("   %-22s %-4s %s  比 %s" % (label, kind, " / ".join("%.2e" % v for v in e), " ".join("%.2f" % (e[i] / e[i + 1]) for i in range(3))), flush=True)
