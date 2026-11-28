import json, sys, numpy as np
for r in sorted(map(json.loads, open(sys.argv[1])), key=lambda r:(r["mod"],r["ratio"],r["offset"],-r["dtn"],r["seed"],r["t_end"])):
    h=np.array(r["hist"])
    print("%-4s r%-5.0f off%.1f dtN%.2f seed%.0e T%.0f | t %.2f first %s step %s uy %.1e xdev %.1e df %.1e end %.1e | dt %.2e-%.2e cfl %.2f %s"%(r["mod"],r["ratio"],r["offset"],r["dtn"],r["seed"],r["t_end"],r["t"],r["t_first"],r["step_first"],r["uy_max"],r["xdev_max"],r["f_change"],h[-1,7],r["dt_min"],r["dt_max"],r["cfl_max"],"BLEW" if r["blew"] else ""))
    if r["mod"] in("P1","P2") and r["t_end"]>2: print("     xdev t=1..8:", " ".join("%.1e"%h[h[:,1]<=t+1e-9][-1,7] for t in range(1,9)), "f modes:", " ".join("%.1e"%h[h[:,1]<=t+1e-9][-1,6] for t in range(1,9)))
