import numpy as np, s44_wp_random as S
for proj in (False, True):
    for dup in (False, True):
        dEs = []
        rs = []
        unif = []
        rk = []
        mom = []
        rat = []
        for seed in range(100, 160):
            r = S.run(seed, proj, dup=dup, maxL=5)
            dEs.append(r['dE'])
            rs.append(r['resid'])
            unif.append(r['unif'])
            rk.append(r['nc'] - r['rank'])
            mom.append(abs(r['dmom']))
            rat.append(r['mratio'])
        print(f"{('WP' if proj else 'W ')} 重複行={dup}: 60 組\u3000ΔE/E の最大 {max(dEs):+.3e}（最小 {min(dEs):+.3f}）\u3000式の残りの最大 {max(rs):.1e}\u3000階数の不足の最大 {max(rk)}\u3000運動量の最大 {max(mom):.1e}\u3000一様−1 の最大 {max(unif):.1e}\u3000質量比 {min(rat):.0f}〜{max(rat):.0f}")
