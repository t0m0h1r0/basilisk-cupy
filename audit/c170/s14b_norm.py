import numpy as np, s14_own_band_model as M
for rho in (1e3,):
  for th in (0.0,1.0):
    for ic in ("L","S"):
      for con in (True,False):
        row=[]
        for C in (0.25,1/8,1/16,1/64,1/256,1/1024):
            g,_=M.march(rho,C,th,ic,con); row.append(np.linalg.norm(g))
        print("rho %.0e theta %d ic %s %s  ||g_end||/||g_0|| at C=1/4,1/8,1/16,1/64,1/256,1/1024:"%(rho,th,ic,"con" if con else "free")," ".join("%.6f"%x for x in row),flush=True)
