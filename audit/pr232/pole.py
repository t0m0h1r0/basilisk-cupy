import sys, mpmath as mp
sys.path.insert(0, ".")
import cases.gravwave_exact as G
mp.mp.dps = 50
for g0, sig, guess in ((10.0, 0.0, mp.mpc(-0.6, 7.8)), ):
    s = mp.findroot(lambda s: 1 / G.eta_hat(s, g0, sig), guess)
    print("dominant pole: damping %.5f period %.5f" % (-float(s.real), float(2 * mp.pi / abs(s.imag))))
k = 2 * mp.pi
w = mp.sqrt(10 * k * (1 - 1e-3) / (1 + 1e-3) * mp.tanh(k * 0.5))
print("inviscid period %.5f" % float(2 * mp.pi / w))
