#!/usr/bin/env bash
# regs.sh -- per-thread register / local-memory usage of the AXPY kernels (B10).
#
# Compiles (does NOT run) the four benchmark kernels for each architecture in
# $ARCHS (default "sm_121 sm_90"; both can be compiled on either machine) with
# the same flags as the Makefile plus `-Xptxas -v`, disassembles the result with
# cuobjdump, and writes
#     ../results/$MACHINE/regs_axpy.csv
# Columns:
#   library,kernel,bits,arch,registers,stack_frame_bytes,cumulative_stack_bytes,
#   spill_store_bytes,spill_load_bytes,sass_instructions,code_bytes,ldl_instr,stl_instr
#   registers            : "Used N registers" (per thread; hardware maximum 255)
#   stack_frame_bytes    : per-thread local-memory frame of the kernel function
#   spill_*_bytes        : ptxas "bytes spill stores / spill loads" (register
#                          allocator spills; 0 = nothing spilled)
#   ldl_instr, stl_instr : SASS instructions that load from / store to
#                          thread-local memory (spills AND arrays kept in local memory)
# cu_mpfr kernels call separately compiled library functions, so their numbers
# cover the kernel function only (callee frames are not included).
#
# Env: MACHINE (default gb10), MPC_CUDA_DIR (default ../mpc_cuda; headers only),
#      GMP_PREFIX (/usr/local), CUDA_DIR (/usr/local/cuda), ARCHS, OUTDIR.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE"
MACHINE="${MACHINE:-gb10}"
CUDA_DIR="${CUDA_DIR:-/usr/local/cuda}"
GMP_PREFIX="${GMP_PREFIX:-/usr/local}"
MPC="${MPC_CUDA_DIR:-$( [ -d "$HERE/../mpc_cuda" ] && (cd "$HERE/../mpc_cuda" && pwd) || (cd "$HERE/../.." && pwd) )}"
ARCHS="${ARCHS:-sm_121 sm_90}"
OUTDIR="${OUTDIR:-$HERE/../results/$MACHINE}"
TP="$HERE/../third_party"
NVCC="$CUDA_DIR/bin/nvcc"; OBJDUMP="$CUDA_DIR/bin/cuobjdump"
W="$OUTDIR/regs_work"; mkdir -p "$W"
OUT="$OUTDIR/regs_axpy.csv"

# header-only third-party sources (arch independent)
# (the CUMP / CAMPARY kernels are skipped when their sources are not present)
HAVE_CUMP=0; HAVE_CAMPARY=0
[ -f axpy_cump.cu ] && [ -f "$TP/cump_sm121_src.tar.xz" ] && HAVE_CUMP=1
[ -f axpy_campary.cu ] && [ -f "$TP/campary_01.06.17.tar.gz" ] && HAVE_CAMPARY=1
[ $HAVE_CAMPARY = 0 ] || [ -f "$TP/src/CAMPARY/Doubles/src_gpu/multi_prec.h" ] || { mkdir -p "$TP/src"; tar -xzf "$TP/campary_01.06.17.tar.gz" -C "$TP/src"; }
[ $HAVE_CUMP = 0 ] || [ -f "$TP/src/cump_sm121/cump.h" ] || { mkdir -p "$TP/src"; tar -xJf "$TP/cump_sm121_src.tar.xz" -C "$TP/src" --exclude='.git'; }
CUMP="$TP/src/cump_sm121"; CAMP="$TP/src/CAMPARY/Doubles/src_gpu"
GI="-I$GMP_PREFIX/include"
DEFS="$(grep '^-D' "$MPC/tools/mpfr_cuda_defs.txt" | tr '\n' ' ')"

echo "library,kernel,bits,arch,registers,stack_frame_bytes,cumulative_stack_bytes,spill_store_bytes,spill_load_bytes,sass_instructions,code_bytes,ldl_instr,stl_instr" > "$OUT"
one () {  # lib arch src flags...
  local lib="$1" arch="$2" src="$3"; shift 3
  local o="$W/${lib}_${arch}.o"
  if ! "$NVCC" -arch="$arch" -O3 -DVLEN=100000 "$@" -Xptxas -v -c "$src" -o "$o" > "$W/${lib}_${arch}.ptxas.log" 2>&1; then
    echo "!! $lib $arch: compile failed (see $W/${lib}_${arch}.ptxas.log)" >&2; return
  fi
  "$OBJDUMP" -sass "$o" > "$W/${lib}_${arch}.sass" 2>/dev/null
  python3 regs_parse.py "$lib" "$arch" "$W/${lib}_${arch}.ptxas.log" "$W/${lib}_${arch}.sass" >> "$OUT"
  rm -f "$W/${lib}_${arch}.sass" "$o"
}
for a in $ARCHS; do
  echo ">> $a" >&2
  one MPC_freal "$a" axpy_mpc_freal.cu -fmad=false -I"$MPC/include" $GI -diag-suppress 20011,20044
  [ $HAVE_CAMPARY = 1 ] && one CAMPARY   "$a" axpy_campary.cu   -I"$CAMP" $GI -diag-suppress 20011,20012,20014
  [ $HAVE_CUMP = 1 ] && one CUMP      "$a" axpy_cump.cu      -I"$CUDA_DIR/include" -I"$CUMP" -I"$CUMP/include" $GI
  one MPC_mpfr  "$a" axpy_mpc_mpfr.cu  -x cu -dc -fmad=false $DEFS -I"$MPC/src/mpfr_cuda" -I"$MPC/include" $GI -diag-suppress 20011
done
{ echo "nvcc: $("$NVCC" --version | tail -2 | tr '\n' ' ')"
  echo "mpc_cuda: $MPC commit $(git -C "$MPC" rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "archs: $ARCHS"; date; } > "$OUTDIR/regs_axpy.info"
echo "wrote $OUT ($(($(wc -l < "$OUT") - 1)) kernels)"
