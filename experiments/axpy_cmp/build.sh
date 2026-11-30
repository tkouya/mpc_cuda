#!/usr/bin/env bash
# build.sh -- build everything the AXPY comparison needs, from vendored sources.
#
#   CUDA_ARCH=sm_121 ./build.sh        # GB10 (DGX Spark)
#   CUDA_ARCH=sm_90  ./build.sh        # H100
#
# Environment (all optional):
#   CUDA_ARCH     sm_121 | sm_90                     (default sm_121)
#   MPC_CUDA_DIR  mpc_cuda tree, already built for the same CUDA_ARCH
#                 (build/libmpc_cuda.a)              (default ../mpc_cuda)
#   GMP_PREFIX    prefix of the system GMP           (default /usr/local)
#   CUDA_DIR      CUDA toolkit                       (default /usr/local/cuda)
#   N             vector length                      (default 100000)
#
# Steps: (1) CUMP 1.0.1(+2 local commits) from ../third_party/cump_sm121_src.tar.xz
#            -> ../third_party/build-$CUDA_ARCH/cump_sm121/libcump.a
#        (2) CAMPARY (01.06.17) -> ../third_party/src/CAMPARY  (header-only)
#        (3) the four benchmark programs in this directory.
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE"
export CUDA_ARCH="${CUDA_ARCH:-sm_121}"
export CUDA_DIR="${CUDA_DIR:-/usr/local/cuda}"
export GMP_PREFIX="${GMP_PREFIX:-/usr/local}"
export MPC_CUDA_DIR="${MPC_CUDA_DIR:-$( [ -d "$HERE/../mpc_cuda" ] && (cd "$HERE/../mpc_cuda" && pwd) || (cd "$HERE/../.." && pwd) )}"
export PATH="$CUDA_DIR/bin:$PATH"
TP="$HERE/../third_party"
N="${N:-100000}"

# The CUMP and CAMPARY programs (axpy_cump.cu, axpy_campary.cu) and the sources
# of these libraries are not distributed with mpc_cuda; without them only the
# mpc_cuda programs are built.
BINS="axpy_mpc_mpfr axpy_mpc_freal devprops"
HAVE_CUMP=0; HAVE_CAMPARY=0
[ -f axpy_cump.cu ] && [ -f "$TP/cump_sm121_src.tar.xz" ] && HAVE_CUMP=1
[ -f axpy_campary.cu ] && [ -f "$TP/campary_01.06.17.tar.gz" ] && HAVE_CAMPARY=1
[ $HAVE_CUMP = 1 ] && BINS="axpy_cump $BINS"
[ $HAVE_CAMPARY = 1 ] && BINS="axpy_campary $BINS"

# ---- (1) CUMP ---------------------------------------------------------------
CB="$TP/build-$CUDA_ARCH"
if [ $HAVE_CUMP = 1 ] && [ ! -f "$CB/cump_sm121/libcump.a" ]; then
  echo ">> building CUMP for $CUDA_ARCH"
  rm -rf "$CB/cump_sm121"; mkdir -p "$CB"
  tar -xJf "$TP/cump_sm121_src.tar.xz" -C "$CB"
  ( cd "$CB/cump_sm121"
    # The tarball carries a configured tree from another machine: drop its
    # outputs, and order the timestamps of the autotools files so that make
    # does not try to re-run aclocal/automake/autoconf (not needed, may be absent).
    rm -f config.status config.log config.h stamp-h1 Makefile */Makefile libtool
    find . -name '*.o' -o -name '*.a' -o -name '*.lo' | xargs -r rm -f
    touch aclocal.m4; sleep 1
    touch configure; sleep 1
    find . -name Makefile.in | xargs touch; touch config.h.in
    ./configure CUFLAGS="-arch=$CUDA_ARCH" --with-cuda="$CUDA_DIR" \
                CPPFLAGS="-I$GMP_PREFIX/include" LDFLAGS="-L$GMP_PREFIX/lib" \
                > configure.out 2>&1 || { tail -30 configure.out; exit 1; }
    make > make.out 2>&1 || { tail -40 make.out; exit 1; } )
  [ -f "$CB/cump_sm121/libcump.a" ] || { echo "!! CUMP build failed (see $CB/cump_sm121/make.out)"; exit 1; }
fi

# ---- (2) CAMPARY ------------------------------------------------------------
if [ $HAVE_CAMPARY = 1 ] && [ ! -f "$TP/src/CAMPARY/Doubles/src_gpu/multi_prec.h" ]; then
  echo ">> unpacking CAMPARY"
  mkdir -p "$TP/src"; tar -xzf "$TP/campary_01.06.17.tar.gz" -C "$TP/src"
fi

# ---- (3) benchmark programs -------------------------------------------------
[ -f "$MPC_CUDA_DIR/build/libmpc_cuda.a" ] || {
  echo "!! $MPC_CUDA_DIR/build/libmpc_cuda.a missing: build mpc_cuda for $CUDA_ARCH first"; exit 1; }
make clean >/dev/null
make -j4 N="$N" CUDA_ARCH="$CUDA_ARCH" CUDA_DIR="$CUDA_DIR" GMP_PREFIX="$GMP_PREFIX" \
     MPC_CUDA_DIR="$MPC_CUDA_DIR" TP="$TP" BINS="$BINS"
# remember what was built (run.sh records it next to the results)
{ echo "CUDA_ARCH=$CUDA_ARCH"; echo "N=$N"; echo "MPC_CUDA_DIR=$MPC_CUDA_DIR"
  echo "mpc_cuda_commit=$(git -C "$MPC_CUDA_DIR" rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "mpc_cuda_dirty=$(git -C "$MPC_CUDA_DIR" status --porcelain 2>/dev/null | grep -vc '^??' || true)"
  echo "nvcc=$(nvcc --version | tail -1)"; echo "gxx=$(g++ --version | head -1)"
  [ $HAVE_CUMP = 1 ] && echo "cump=1.0.1+2 local commits (sha256 $(sha256sum "$TP/cump_sm121_src.tar.xz" | cut -c1-16))"
  [ $HAVE_CAMPARY = 1 ] && echo "campary=campary_01.06.17.tar.gz (sha256 $(sha256sum "$TP/campary_01.06.17.tar.gz" | cut -c1-16))"
  true
} > build_info.txt
echo ">> built: $(ls axpy_cump axpy_campary axpy_mpc_mpfr axpy_mpc_freal 2>/dev/null | tr '\n' ' ')"
