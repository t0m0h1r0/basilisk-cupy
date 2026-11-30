S=$1; B=<WORK>
for p in "r0 6cf624d r0" "r0min 458e105 r0min" "cb 6cf624d cb" "bas 6cf624d bas"; do
  set -- $p
  ( cd $B/wt-rec-$2 && echo "== $1" && OUT=$S/over_$1.json OMP_NUM_THREADS=1 nice <WORK> $S/remeasure.py $B/wt-325/docs/figures/v3_$1.json.gz $B/wt-325/docs/figures/r0_247_t0_$3.json 256 12 2>&1 | grep -v -i warn )
done
echo ALL-DONE
