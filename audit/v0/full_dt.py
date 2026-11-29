"""V0-1 の ν = 4、素朴と Anderson 5 を、立ち上がりの後（指定の Δt = 0.5 h、κ = 64）で数ステップ測る。
cases/r0t_v0.cavity の配置のまま、clock.previous を最初から DT にして立ち上がりを無くす（1 ステップ目から κ = 64）。
  PYTHONPATH=. python audit/v0/full_dt.py"""
import warnings

import numpy as np

import basilisk_cupy.time.stepping as st
from cases import r0t_v0 as V

warnings.filterwarnings("ignore")
orig = st.timestep


def timestep(uf, dtmax, cfl, clock):
    clock.previous = 1e30                       # no smoothing of increases
    return orig(uf, dtmax, cfl, clock)


import basilisk_cupy.time.basilisk_centered as bc

st.timestep = bc.timestep = timestep
import basilisk_cupy.interface.two_phase  # noqa: F401

if __name__ == "__main__":
    for mode in ("anderson5", "anderson2"):
        r = V.cavity(mode, 4.0, 32, T=6 * 0.5 / 32)
        dts = np.diff(np.r_[0.0, [x["t"] for x in r["per_step"]]]) * 32
        print(mode, "dt/h:", " ".join("%.3f" % d for d in dts), "| iterations:", [x["iterations"] for x in r["per_step"]],
              "| converged:", all(x["converged"] for x in r["per_step"]), flush=True)
