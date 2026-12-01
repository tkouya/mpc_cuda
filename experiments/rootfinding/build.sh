#!/usr/bin/env bash
# build.sh -- build the root-finding benchmarks (aberth_bench, sts_bench).
#
# Environment:
#   CUDA_ARCH     sm_121 (GB10, default) | sm_90 (H100)
#   MPC_CUDA_DIR  mpc_cuda source tree with include/ and build/libmpc_cuda.a
#                 (default: ../mpc_cuda if present, else the enclosing repository)
#   GMP_PREFIX    prefix of the system GMP/MPFR/MPC (default /usr/local)
#   NVCC          nvcc (default: nvcc on PATH)
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE"
CUDA_ARCH="${CUDA_ARCH:-sm_121}"
MPC_CUDA_DIR="${MPC_CUDA_DIR:-$( [ -d "$HERE/../mpc_cuda" ] && (cd "$HERE/../mpc_cuda" && pwd) || (cd "$HERE/../.." && pwd) )}"
GMP_PREFIX="${GMP_PREFIX:-/usr/local}"
NVCC="${NVCC:-nvcc}"
LIB="$MPC_CUDA_DIR/build/libmpc_cuda.a"
# CPU baseline and reference roots: MPC 1.4.1 (the version of the port), built
# statically against the system GMP/MPFR -- NOT whatever libmpc happens to be
# installed in $GMP_PREFIX (on GB10 that was 1.4.0).
REF="$HERE/../third_party/build-ref"
GMP_PREFIX="$GMP_PREFIX" "$HERE/../third_party/build_ref_mpc.sh"
[ -f "$LIB" ] || { echo "missing $LIB -- build mpc_cuda first (make CUDA_ARCH=$CUDA_ARCH)" >&2; exit 1; }
mkdir -p bin build
SUP="-diag-suppress 20011,20040,63"
for prog in ${PROGS:-aberth_bench sts_bench}; do
  echo ">> $prog ($CUDA_ARCH, mpc_cuda at $MPC_CUDA_DIR)"
  "$NVCC" -x cu -dc -O2 -arch="$CUDA_ARCH" -fmad=false -std=c++17 \
      -I"$REF/include" -I"$MPC_CUDA_DIR/include" -I"$GMP_PREFIX/include" -Isrc \
      -Xcompiler -fopenmp $SUP src/$prog.cu -o build/$prog.o
  "$NVCC" -arch="$CUDA_ARCH" -rdc=true -fmad=false build/$prog.o "$LIB" "$REF/lib/libmpc.a" \
      -L"$GMP_PREFIX/lib" -Xlinker -rpath,"$GMP_PREFIX/lib" -lmpfr -lgmp \
      -Xcompiler -fopenmp -o bin/$prog
done
# record what was built
{ echo "CUDA_ARCH=$CUDA_ARCH"; echo "MPC_CUDA_DIR=$MPC_CUDA_DIR"
  (cd "$MPC_CUDA_DIR" && git rev-parse HEAD 2>/dev/null | sed 's/^/mpc_cuda_commit=/' || true)
  (cd "$MPC_CUDA_DIR" && echo "mpc_cuda_uncommitted_files=$(git status --short 2>/dev/null | wc -l)" || true)
  grep -h 'define MPC_VERSION_STRING' "$REF/include/mpc.h" | sed 's/.*STRING /reference_mpc=/'
  "$NVCC" --version | tail -2; g++ --version | head -1; } > bin/BUILD_INFO
echo "build OK"
