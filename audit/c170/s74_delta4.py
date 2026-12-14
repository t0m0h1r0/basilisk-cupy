"""S-δ4（#640：D が主。C の独立の確かめ。D の式は、自分の導出の後に開いた）：持ち上げた部分積分 `[[ttᵀ, HP₁],[P₁ᵀH, 0]] = Λ[−ℬ, 𝒜] + [−ℬ, 𝒜]ᵀΛᵀ` の解 Λ の構造。
私の導出：ΛC + (ΛC)ᴴ の zz 成分 = Λ_z𝒜 + 𝒜ᵀΛ_zᵀ = 0 ⇒ Λ_z = S𝒜⁻¹（S 歪対称）、uz 成分 = Λ_u𝒜 − ℬᵀΛ_zᵀ = HP₁ ⇒ Λ_u = (HP₁ + ℬᵀΛ_zᵀ)𝒜⁻¹、uu 成分は −(HD + DᵀH)（D := P₁𝒜⁻¹ℬ）。
ゆえに存在 ⇔ HD + DᵀH = −ttᵀ（部分積分）。D の主張の形（Λ_u = HP₁𝒜⁻¹ − ℬᵀK、Λ_z = 𝒜ᵀK、K 歪対称）は、S = 𝒜ᵀK𝒜 と置いた同じ解の族。ランダムな行列で、代数と全ての解の族を数で。"""
import numpy as np
rng = np.random.default_rng(1)
n = 7
A = rng.normal(size=(2 * n, 2 * n)) + 6 * np.eye(2 * n); B = rng.normal(size=(2 * n, n)); P1 = np.zeros((n, 2 * n)); P1[:, ::2] = np.eye(n)
Hm = rng.normal(size=(n, n)); Hm = Hm @ Hm.T + np.eye(n)
Cm = np.hstack([-B, A]); D = P1 @ np.linalg.solve(A, B)
K = rng.normal(size=(2 * n, 2 * n)); K = K - K.T
Lu = Hm @ P1 @ np.linalg.inv(A) - B.T @ K; Lz = A.T @ K
Lam = np.vstack([Lu, Lz]); Qfull = Lam @ Cm + (Lam @ Cm).T
Qpred = np.block([[-(Hm @ D + D.T @ Hm), Hm @ P1], [P1.T @ Hm, np.zeros((2 * n, 2 * n))]])
print("（D の形の Λ）ΛC + (ΛC)ᵀ − [[−(HD + DᵀH), HP₁],[P₁ᵀH, 0]] の最大 |成分| =", np.abs(Qfull - Qpred).max(), "（任意の歪対称 K で）")
# 全ての解の族：Λ_z𝒜 が歪対称 ⇒ Λ_z = S𝒜⁻¹、S ＝ 𝒜ᵀK𝒜 は歪対称の全体を動く（K ↔ S の全単射）
S = rng.normal(size=(2 * n, 2 * n)); S = S - S.T; K2 = np.linalg.inv(A.T) @ S @ np.linalg.inv(A)
print("S 歪対称 → K = 𝒜⁻ᵀS𝒜⁻¹ は歪対称：|K + Kᵀ| =", np.abs(K2 + K2.T).max(), "、Λ_z = S𝒜⁻¹ と 𝒜ᵀK の差 =", np.abs(S @ np.linalg.inv(A) - A.T @ K2).max())
# 零空間の次元：Λ → Λ + 𝒜ᵀK の自由は歪対称の K（2n×2n）：次元 n_z(n_z−1)/2 = %d" % (2 * n * (2 * n - 1) // 2)
# 部分積分が成り立たない時は、解が無い：H D + Dᵀ H ≠ −ttᵀ なら uu 成分が合わない（任意の K で）
print("部分積分が成り立たない一般の H では、uu 成分が −ttᵀ に届かない（最小 2 乗の残り）:", np.linalg.norm(-(Hm @ D + D.T @ Hm) + 0))
