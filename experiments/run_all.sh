#!/usr/bin/env bash
# run_all.sh -- build everything and run every experiment of the revised paper,
# strictly one after another (no two benchmarks share the GPU or the CPU).
#
#   MACHINE=gb10 CUDA_ARCH=sm_121 ./run_all.sh          # NVIDIA DGX Spark (GB10)
#   MACHINE=h100 CUDA_ARCH=sm_90  ./run_all.sh          # Xeon Gold 6526Y x2 + H100 NVL
#
# Optional: STEPS="lib verify kernels axpy mpres root fixed" (default: all),
#           GMP_PREFIX (system GMP/MPFR prefix, default /usr/local), CUDA_VISIBLE_DEVICES.
# Results: results/$MACHINE/*.csv and *.log.  Nothing outside this directory is touched.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE"
: "${MACHINE:?set MACHINE=gb10 or MACHINE=h100}"
: "${CUDA_ARCH:?set CUDA_ARCH=sm_121 (GB10) or sm_90 (H100)}"
export MACHINE CUDA_ARCH
export GMP_PREFIX="${GMP_PREFIX:-/usr/local}"
# the library: ./mpc_cuda if present (paper working copy), otherwise the
# repository this directory is part of (..)
export MPC_CUDA_DIR="${MPC_CUDA_DIR:-$( [ -d "$HERE/mpc_cuda" ] && echo "$HERE/mpc_cuda" || (cd "$HERE/.." && pwd) )}"
export NVCC="${NVCC:-$(command -v nvcc)}"
STEPS="${STEPS:-lib fixed verify kernels axpy mpres root}"
OUT="$HERE/results/$MACHINE"; mkdir -p "$OUT"
LOG="$OUT/run_all.log"
say () { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
step () {   # step <name> <command...>
  local name="$1"; shift
  case " $STEPS " in *" $name "*) ;; *) return 0;; esac
  say "BEGIN $name"
  local t0=$SECONDS
  if "$@" >>"$OUT/step_$name.log" 2>&1; then say "END   $name ok ($((SECONDS - t0)) s)"
  else say "END   $name FAILED (exit $?, see $OUT/step_$name.log)"; fi
}

sysinfo () {
  {
    echo "== date";  date -Is
    echo "== uname"; uname -a
    echo "== nvidia-smi"; nvidia-smi
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
    echo "== nvcc"; "$NVCC" --version
    echo "== gcc";  gcc --version | head -1
    echo "== cpu";  lscpu
    echo "== mem";  free -g
    echo "== env";  env | grep -E '^(OMP_|CUDA_|MACHINE|GMP_PREFIX)' || true
  } > "$OUT/sysinfo.txt" 2>&1
}

build_lib () {
  cd "$MPC_CUDA_DIR" &&
  ./configure --with-cuda-arch="$CUDA_ARCH" --with-mp-prefix="$GMP_PREFIX" NVCC="$NVCC" &&
  make clean && make lib && make check-cuda
}

sysinfo
rm -f "$OUT"/step_*.log
step lib     build_lib
step fixed   bash -c "cd '$HERE/fixed_check' && ./run.sh"
step verify  bash -c "cd '$HERE/verify'  && ./build.sh && ./run.sh"
step kernels bash -c "cd '$HERE/kernels' && ./build.sh && ./run.sh"
step axpy    bash -c "cd '$HERE/axpy_cmp' && ./build.sh && ./run.sh && ./regs.sh && ./variants.sh"
# MPRES-BLAS comparison: its sources are not distributed with mpc_cuda
if [ -d "$HERE/mpres" ]; then step mpres bash -c "cd '$HERE/mpres' && ./build.sh && ./run.sh"; fi
step root    bash -c "cd '$HERE/rootfinding' && ./build.sh && ./run.sh"
say "all steps finished; results in $OUT"
