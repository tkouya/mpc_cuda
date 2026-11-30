#!/usr/bin/env bash
# Build the full-significand verification program.
#   env: CUDA_ARCH (sm_121|sm_90), MPC_CUDA_DIR, GMP_PREFIX (default /usr/local)
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
EXP="$(cd "$HERE/.." && pwd)"
export CUDA_ARCH="${CUDA_ARCH:-sm_121}"
MPC_CUDA_DIR="${MPC_CUDA_DIR:-$( [ -d "$EXP/mpc_cuda" ] && echo "$EXP/mpc_cuda" || (cd "$EXP/.." && pwd) )}"
GMP_PREFIX="${GMP_PREFIX:-/usr/local}"
REF="$EXP/third_party/build-ref"
"$EXP/third_party/build_ref_mpc.sh"
mkdir -p "$HERE/build"
# link the system MPFR/GMP statically when the archives exist (no rpath needed)
if [ -f "$GMP_PREFIX/lib/libmpfr.a" ] && [ -f "$GMP_PREFIX/lib/libgmp.a" ]; then
  SYSLIBS="$GMP_PREFIX/lib/libmpfr.a $GMP_PREFIX/lib/libgmp.a"
else
  SYSLIBS="-L$GMP_PREFIX/lib -lmpfr -lgmp"
fi
g++ -O2 -fopenmp -I"$REF/include" -I"$GMP_PREFIX/include" -I"$HERE" \
    -c "$HERE/verify_main.cpp" -o "$HERE/build/verify_main.o"
( cd "$MPC_CUDA_DIR" &&
  BUILDDIR=build INCDIRS="-Iinclude -I$HERE" \
  EXTRA_LINK="$HERE/build/verify_main.o $REF/lib/libmpc.a $SYSLIBS -lgomp" \
  bash tools/link_program.sh "$HERE/verify_gpu.cu" "$HERE/build/verify" )
echo "built $HERE/build/verify"
