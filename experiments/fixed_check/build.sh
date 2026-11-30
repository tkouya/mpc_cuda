#!/usr/bin/env bash
# Build the fixed-precision accuracy check (header-only layer; no libmpc_cuda link).
#   env: CUDA_ARCH (sm_121|sm_90), MPC_CUDA_DIR (default ../mpc_cuda), GMP_PREFIX (/usr/local)
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"; EXP="$(cd "$HERE/.." && pwd)"
CUDA_ARCH="${CUDA_ARCH:-sm_121}"
MPC_CUDA_DIR="${MPC_CUDA_DIR:-$( [ -d "$EXP/mpc_cuda" ] && echo "$EXP/mpc_cuda" || (cd "$EXP/.." && pwd) )}"
GMP_PREFIX="${GMP_PREFIX:-/usr/local}"
REF="$EXP/third_party/build-ref"
"$EXP/third_party/build_ref_mpc.sh"
if [ -f "$GMP_PREFIX/lib/libmpfr.a" ] && [ -f "$GMP_PREFIX/lib/libgmp.a" ]; then
  SYSLIBS="$GMP_PREFIX/lib/libmpfr.a $GMP_PREFIX/lib/libgmp.a"
else
  SYSLIBS="-L$GMP_PREFIX/lib -lmpfr -lgmp"
fi
mkdir -p "$HERE/build"
[ "$(cat "$HERE/build/arch" 2>/dev/null)" = "$CUDA_ARCH" ] || rm -f "$HERE"/build/ulp_check_*
# One binary per part (PBSEL=0: +,-,*; PBSEL=64..1024: functions at that precision),
# compiled in parallel: a single translation unit with all precisions takes hours in nvcc.
pids=""
# ULP_PBS: precisions of the function check.  nvcc needs about 1 min (64 bits) to
# 10 min (256 bits) per binary on GB10 and far longer at 512 and 1024 bits, so the
# default stops at 512; add 1024 explicitly: ULP_PBS="64 128 256 512 1024".
ULP_PBS="${ULP_PBS:-64 128 256 512}"
for sel in 0 $ULP_PBS; do
  [ -x "$HERE/build/ulp_check_$sel" ] && [ "$(cat "$HERE/build/arch" 2>/dev/null)" = "$CUDA_ARCH" ] \
    && [ "$HERE/build/ulp_check_$sel" -nt "$HERE/ulp_check.cu" ] && continue
  ( "${NVCC:-nvcc}" -arch="$CUDA_ARCH" -O3 -std=c++17 -fmad=false -Xcompiler -fopenmp -DPBSEL=$sel \
      -I"$MPC_CUDA_DIR/include" -I"$MPC_CUDA_DIR/tools" -I"$REF/include" -I"$GMP_PREFIX/include" \
      "$HERE/ulp_check.cu" -o "$HERE/build/ulp_check_$sel" "$REF/lib/libmpc.a" $SYSLIBS -lgomp \
      > "$HERE/build/build_$sel.log" 2>&1 \
    && echo "built ulp_check_$sel ($(date +%T))" || echo "FAILED ulp_check_$sel (see build/build_$sel.log)" ) &
  pids="$pids $!"
done
wait $pids
echo "$CUDA_ARCH" > "$HERE/build/arch"
for sel in 0 $ULP_PBS; do [ -x "$HERE/build/ulp_check_$sel" ] || exit 1; done
