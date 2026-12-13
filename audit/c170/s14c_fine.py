import s14_own_band_model as M
for ic in ("L","S"):
    r,d=M.ratios(1e3,0.0,ic,True,js=range(1,12)); print("central constrained rho1e3 ic",ic,"ratios(C=1/2..1/2048)"," ".join("%.2f"%x for x in r),flush=True)
