#!/usr/bin/env bash
# profile.sh -- OPTIONAL Nsight Compute (ncu) profile of the AXPY kernels.
# Needs permission to read GPU performance counters (otherwise ncu fails with
# ERR_NVGPUCTRPERM: run as root, or have the administrator set
# NVreg_RestrictProfilingToAdminUsers=0).  On the GB10 used for the paper the
# counters were NOT accessible to the unprivileged user, so no profile exists.
#
#   MACHINE=h100 ./profile.sh            # writes ../results/$MACHINE/ncu_axpy_*.txt
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE"
MACHINE="${MACHINE:-gb10}"; OUT="${OUTDIR:-$HERE/../results/$MACHINE}"; mkdir -p "$OUT"
LOCK="$HERE/../.bench.lock"
NCU="${NCU:-$(command -v ncu || echo /usr/local/cuda/bin/ncu)}"
MET="gpu__time_duration.sum,smsp__inst_executed.sum,sm__warps_active.avg.pct_of_peak_sustained_active,l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct,l1tex__t_bytes.sum,lts__t_bytes.sum,dram__bytes_read.sum,dram__bytes_write.sum,smsp__inst_executed_op_local_ld.sum,smsp__inst_executed_op_local_st.sum,smsp__inst_executed_op_global_ld.sum,smsp__inst_executed_op_global_st.sum"
run () {  # tag env... -- program
  local tag="$1"; shift
  env "$@" AXPY_REPS=1 flock "$LOCK" "$NCU" --metrics "$MET" --launch-skip 1 --launch-count 1 \
      ./"$PROG" > "$OUT/ncu_axpy_$tag.txt" 2>&1
  grep -q ERR_NVGPUCTRPERM "$OUT/ncu_axpy_$tag.txt" && { echo "!! no permission for GPU counters (see header of $0)"; exit 2; }
  echo "wrote $OUT/ncu_axpy_$tag.txt"
}
for b in 1024 2048 4096 8192 16384; do
  PROG=axpy_mpc_freal; run "freal_${b}"            AXPY_BITS=$b
  PROG=axpy_mpc_freal; run "freal_${b}_grid64x32"  AXPY_BITS=$b AXPY_GRID=64x32
done
PROG=axpy_mpc_mpfr; run "mpfr_1024" AXPY_BITS=1024 AXPY_MPFR_DBL=0
if [ -x ./axpy_cump ]; then PROG=axpy_cump; run "cump_1024" AXPY_BITS=1024; fi   # only with the CUMP sources
