#!/bin/sh
# usage: run.sh <main tree> <PR #235 tree> <python>   (3 at a time, one thread each)
Q=$(dirname "$(readlink -f "$0")"); M=$1; R=$2; V=$3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
{ for c in n122_E3_band2_viscous n123_E3band1_kappa10 n130_poiseuille_base n130_poiseuille_a t4_kappa20_d1 t4_bubble_d1; do echo "$M $c"; done
  for c in r10_force_centre r10_force_face; do echo "$R $c"; done; } |
xargs -P 3 -n 2 sh -c 'cd "$0" && PYTHONPATH=. timeout 1800 '"$V"' '"$Q"'/probe.py "$1" '"$Q"'/"$1".json && echo done "$1" || echo FAILED "$1"'
