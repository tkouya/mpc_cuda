#!/usr/bin/env bash
# Build rt_bench (run-time-precision layer benchmarks).
#   env: CUDA_ARCH (sm_121|sm_90), MPC_CUDA_DIR, GMP_PREFIX (default /usr/local), NVCC, CXX
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
EXP="$(cd "$HERE/.." && pwd)"
CUDA_ARCH="${CUDA_ARCH:-sm_121}"
MPC_CUDA_DIR="${MPC_CUDA_DIR:-$( [ -d "$EXP/mpc_cuda" ] && echo "$EXP/mpc_cuda" || (cd "$EXP/.." && pwd) )}"
GMP_PREFIX="${GMP_PREFIX:-/usr/local}"
NVCC="${NVCC:-nvcc}"; CXX="${CXX:-g++}"
REF="$EXP/third_party/build-ref"
"$EXP/third_party/build_ref_mpc.sh"
mkdir -p "$HERE/build"
if [ -f "$GMP_PREFIX/lib/libmpfr.a" ] && [ -f "$GMP_PREFIX/lib/libgmp.a" ]; then
  SYSLIBS="$GMP_PREFIX/lib/libmpfr.a $GMP_PREFIX/lib/libgmp.a"
else
  SYSLIBS="-L$GMP_PREFIX/lib -lmpfr -lgmp"
fi
# CPU baseline: system GMP/MPFR + reference MPC 1.4.1, -O2
CPUFLAGS="-O2 -fopenmp"
$CXX $CPUFLAGS -I"$REF/include" -I"$GMP_PREFIX/include" -I"$HERE" \
     -c "$HERE/rt_cpu.cpp" -o "$HERE/build/rt_cpu.o"
# GPU program: same options as the library (tools/link_program.sh) plus OpenMP for
# the host-path loops; host code of this file is compiled with -O2.
DEFS="$(grep '^-D' "$MPC_CUDA_DIR/tools/mpfr_cuda_defs.txt" | tr '\n' ' ')"
GPUFLAGS="-arch=$CUDA_ARCH -diag-suppress 20011 -fmad=false -Xcompiler -fopenmp -Xcompiler -O2"
$NVCC -x cu -dc $GPUFLAGS $DEFS -I"$MPC_CUDA_DIR/include" -I"$HERE" \
      "$HERE/rt_bench.cu" -o "$HERE/build/rt_bench.dco.o"
$NVCC -arch=$CUDA_ARCH -rdc=true -fmad=false "$HERE/build/rt_bench.dco.o" \
      "$MPC_CUDA_DIR/build/libmpc_cuda.a" "$HERE/build/rt_cpu.o" "$REF/lib/libmpc.a" $SYSLIBS -lgomp \
      -o "$HERE/build/rt_bench"
{ echo "CUDA_ARCH=$CUDA_ARCH"; echo "CPUFLAGS=$CPUFLAGS"; echo "GPUFLAGS=$GPUFLAGS"; echo "DEFS=$DEFS";
  $NVCC --version | tail -2; $CXX --version | head -1; } > "$HERE/build/build_info.txt"
echo "built $HERE/build/rt_bench"
