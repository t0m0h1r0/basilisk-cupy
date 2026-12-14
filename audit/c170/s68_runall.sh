#!/bin/bash
# S-β1：1 本ずつ（作業 6）。N = 128 → 256、S6・N6、位相 0.5
for N in 128 256; do for K in S6 N6; do ../../../venv/bin/python s68_beta1.py $K $N 0.5 6; done; done
