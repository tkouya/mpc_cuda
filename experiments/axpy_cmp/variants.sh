#!/usr/bin/env bash
# variants.sh -- diagnostic for the abrupt slow-down of the cu_freal AXPY above
# 2048 bits: rebuild axpy_mpc_freal with other code-path thresholds of
# cu_freal.cuh and time 4096/8192 bits.
#   default        : mulhigh multiply for N<=32 limbs (CU_FP_DEV_MULHIGH_MAX_N=32),
#                    by-value operand selection for N<=128 limbs (CU_FP_DEV_SEL_MAX_LIMBS=128)
#   sel32          : -DCU_FP_DEV_SEL_MAX_LIMBS=32
#   mulhigh128     : -DCU_FP_DEV_MULHIGH_MAX_N=128
#   sel32_mulhigh128
# Output: ../results/$MACHINE/axpy_freal_variants.csv (+ ptxas logs in variants/)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE"
MACHINE="${MACHINE:-gb10}"; CUDA_ARCH="${CUDA_ARCH:-sm_121}"
CUDA_DIR="${CUDA_DIR:-/usr/local/cuda}"; GMP_PREFIX="${GMP_PREFIX:-/usr/local}"
MPC="${MPC_CUDA_DIR:-$( [ -d "$HERE/../mpc_cuda" ] && (cd "$HERE/../mpc_cuda" && pwd) || (cd "$HERE/../.." && pwd) )}"; OUT="${OUTDIR:-$HERE/../results/$MACHINE}"; mkdir -p "$OUT" variants
LOCK="$HERE/../.bench.lock"; export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
echo "variant,library,bits,N,reps,blocks,threads,stack_kb,mean_ms,std_ms,min_ms,max_ms,median_ms,max_rel_err,sample_y0,work_limbs,limb_bits" > "$OUT/axpy_freal_variants.csv"
for v in "default:" "sel32:-DCU_FP_DEV_SEL_MAX_LIMBS=32" "mulhigh128:-DCU_FP_DEV_MULHIGH_MAX_N=128" \
         "sel32_mulhigh128:-DCU_FP_DEV_SEL_MAX_LIMBS=32 -DCU_FP_DEV_MULHIGH_MAX_N=128"; do
  n=${v%%:*}; f=${v#*:}
  "$CUDA_DIR/bin/nvcc" -arch="$CUDA_ARCH" -O3 -fmad=false -DVLEN=100000 $f -I"$MPC/include" -I"$GMP_PREFIX/include" \
     -diag-suppress 20011,20044 -Xptxas -v axpy_mpc_freal.cu -L"$GMP_PREFIX/lib" -Xlinker -rpath -Xlinker "$GMP_PREFIX/lib" -lgmp \
     -o variants/freal_$n > variants/freal_$n.ptxas.log 2>&1 || { echo "!! $n: build failed"; continue; }
  for g in "" 64x32; do
    AXPY_GRID=$g AXPY_REPS=${AXPY_REPS:-10} AXPY_BITS=4096,8192 flock "$LOCK" ./variants/freal_$n 2>/dev/null | sed "s/^/$n,/" >> "$OUT/axpy_freal_variants.csv"
  done
  rm -f variants/freal_$n
done
cut -d, -f1-3,6,7,9,10 "$OUT/axpy_freal_variants.csv"
