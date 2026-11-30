#!/usr/bin/env bash
# Build the reference MPC 1.4.1 (same version as the port) against the system
# GMP/MPFR in $GMP_PREFIX.  Result: third_party/build-ref/{include,lib}.
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
GMP_PREFIX="${GMP_PREFIX:-/usr/local}"
MPFR_PREFIX="${MPFR_PREFIX:-$GMP_PREFIX}"
OUT="$HERE/build-ref"
[ -f "$OUT/lib/libmpc.a" ] && { echo "reference MPC already built: $OUT"; exit 0; }
mkdir -p "$OUT/src" && cd "$OUT/src"
TB="$HERE/mpc-1.4.1.tar.xz"
if [ ! -f "$TB" ]; then   # not distributed with mpc_cuda: fetch the release tarball
  TB="$OUT/src/mpc-1.4.1.tar.xz"
  curl -fsSL -o "$TB" https://ftp.gnu.org/gnu/mpc/mpc-1.4.1.tar.xz
  echo "91204cd32f164bd3b7c992d4a6a8ce6519511aadab30f78b6982d0bf8d73e931  $TB" | sha256sum -c - >/dev/null
fi
tar xJf "$TB"
cd mpc-1.4.1
./configure --prefix="$OUT" --with-gmp="$GMP_PREFIX" --with-mpfr="$MPFR_PREFIX" \
            --disable-shared --enable-static >"$OUT/configure.log" 2>&1
make -j"$(getconf _NPROCESSORS_ONLN)" >"$OUT/make.log" 2>&1
make install >>"$OUT/make.log" 2>&1
echo "reference MPC 1.4.1 installed in $OUT"
