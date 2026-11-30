#!/usr/bin/env bash
# run.sh -- run the AXPY comparison and write everything under
#           ../results/$MACHINE/      (MACHINE = gb10 | h100 | ...)
#
#   MACHINE=gb10 CUDA_ARCH=sm_121 ./build.sh && MACHINE=gb10 ./run.sh
#   MACHINE=h100 CUDA_ARCH=sm_90  ./build.sh && MACHINE=h100 ./run.sh
#
# Outputs
#   devprops.csv            device properties (SM count, registers/SM, L2 size, memory)
#   axpy_times.csv          1 warm-up + $AXPY_REPS (20) timed launches per (library, bits):
#                           mean/std/min/max/median [ms], max rel. error, y[0]
#                           (columns: BENCH_CSV_HEADER in bench_common.h)
#   axpy_cump_limbs.csv     limbs CUMP actually carries per requested precision
#   axpy_sweep_freal.csv    cu_freal AXPY, grid-stride kernel, launched threads varied
#   axpy_sweep_mpfr.csv     cu_mpfr  AXPY (1024 bits), launched threads varied
#   regs_axpy.csv           registers / local memory per kernel (regs.sh; SKIP_REGS=1 to skip)
#   axpy_run.log            stderr of all programs, build_info
#
# Env: MACHINE, AXPY_REPS (20), SWEEP_REPS (5), SWEEP_BITS (1024,...,16384), SKIP_SWEEP=1, SKIP_REGS=1,
#      CUDA_VISIBLE_DEVICES (pick ONE GPU on a multi-GPU machine; default 0),
#      and for regs.sh: MPC_CUDA_DIR, GMP_PREFIX, CUDA_DIR.
# Every timed execution holds ../.bench.lock (flock) so that concurrent
# benchmark jobs of the other experiment directories never overlap.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE"
MACHINE="${MACHINE:-gb10}"
OUT="${OUTDIR:-$HERE/../results/$MACHINE}"; mkdir -p "$OUT"
LOCK="$HERE/../.bench.lock"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export AXPY_REPS="${AXPY_REPS:-20}"
SWEEP_REPS="${SWEEP_REPS:-5}"
HDR="library,bits,N,reps,blocks,threads,stack_kb,mean_ms,std_ms,min_ms,max_ms,median_ms,max_rel_err,sample_y0,work_limbs,limb_bits"
LOG="$OUT/axpy_run.log"
{ echo "=== $(date) machine=$MACHINE host=$(hostname) reps=$AXPY_REPS"; cat build_info.txt 2>/dev/null
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv 2>/dev/null; } > "$LOG"

flock "$LOCK" ./devprops > "$OUT/devprops.csv" 2>>"$LOG"

# ---- main comparison ---------------------------------------------------------
echo "$HDR" > "$OUT/axpy_times.csv"
for b in axpy_cump axpy_campary axpy_mpc_mpfr axpy_mpc_freal; do
  [ -x "./$b" ] || { echo "(skip $b: not built)" | tee -a "$LOG" >&2; continue; }
  echo ">> $b" >&2
  flock "$LOCK" ./"$b" >> "$OUT/axpy_times.csv" 2>>"$LOG"
done
{ echo "bits,prec_limbs,alloc_limbs,max_result_limbs,limb_bits"
  grep '^CUMP_LIMBS' "$LOG" | sed 's/^CUMP_LIMBS,//; s/[a-z_]*=//g'; } > "$OUT/axpy_cump_limbs.csv"

# ---- launched-thread sweeps (grid-stride kernels) ------------------------------
if [ "${SKIP_SWEEP:-0}" != 1 ]; then
  echo "$HDR" > "$OUT/axpy_sweep_freal.csv"
  for g in 4x32 8x32 16x32 32x32 64x32 128x32 256x32 512x32 1024x32 2048x32; do
    echo ">> freal sweep $g" >&2
    AXPY_GRID=$g AXPY_BITS=${SWEEP_BITS:-1024,2048,4096,8192,16384} AXPY_REPS=$SWEEP_REPS flock "$LOCK" ./axpy_mpc_freal >> "$OUT/axpy_sweep_freal.csv" 2>>"$LOG"
  done
  echo "$HDR" > "$OUT/axpy_sweep_mpfr.csv"
  # 1024 bits, 32 KB slab per thread (the real-AXPY setting of the paper), 2^8..2^16 threads
  for g in 4x64 8x64 16x64 32x64 64x64 128x64 256x64 512x64 1024x64; do
    echo ">> mpfr sweep $g" >&2
    AXPY_GRID=$g AXPY_SLAB_KB=32 AXPY_BITS=1024 AXPY_MPFR_DBL=0 AXPY_REPS=$SWEEP_REPS \
      flock "$LOCK" ./axpy_mpc_mpfr >> "$OUT/axpy_sweep_mpfr.csv" 2>>"$LOG"
  done
fi

# ---- registers / local memory (compile only) -----------------------------------
[ "${SKIP_REGS:-0}" = 1 ] || MACHINE="$MACHINE" OUTDIR="$OUT" ./regs.sh

echo "done: $OUT"; ls "$OUT"
