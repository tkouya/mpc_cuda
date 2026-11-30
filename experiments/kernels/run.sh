#!/usr/bin/env bash
# Run all run-time-precision-layer benchmarks (TODO A2, B5, B8, B9, B11, B12, C6, C8).
#   env: MACHINE (gb10|h100), REPS (GPU repetitions, default 10), CPUREPS (default 3),
#        OMP_NUM_THREADS (CPU "all cores" baseline; default: all), OMP_PROC_BIND/OMP_PLACES
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
MACHINE="${MACHINE:-gb10}"
OUT="$HERE/../results/$MACHINE"; mkdir -p "$OUT"
export OMP_PROC_BIND="${OMP_PROC_BIND:-close}" OMP_PLACES="${OMP_PLACES:-cores}"
B="$HERE/build/rt_bench"
R="reps=${REPS:-10} cpureps=${CPUREPS:-3} machine=$MACHINE"
LOG="$OUT/kernels.log"
{ echo "# $(date -Is) MACHINE=$MACHINE OMP_NUM_THREADS=${OMP_NUM_THREADS:-all} OMP_PROC_BIND=$OMP_PROC_BIND OMP_PLACES=$OMP_PLACES";
  cat "$HERE/build/build_info.txt"; } > "$LOG"
rm -f "$OUT"/kernels_*.csv
for prec in 1024 256; do
  $B elem    $R prec=$prec csv="$OUT/kernels_elem.csv"    >>"$LOG" 2>&1
  $B linalg  $R prec=$prec csv="$OUT/kernels_linalg.csv"  >>"$LOG" 2>&1
  $B arena   $R prec=$prec csv="$OUT/kernels_arena.csv"   >>"$LOG" 2>&1
  $B slab    $R prec=$prec csv="$OUT/kernels_slab.csv"    >>"$LOG" 2>&1
  $B threads $R prec=$prec csv="$OUT/kernels_threads.csv" >>"$LOG" 2>&1
  $B tstate  $R prec=$prec csv="$OUT/kernels_tstate.csv"  >>"$LOG" 2>&1
done
echo "wrote $OUT/kernels_*.csv"
