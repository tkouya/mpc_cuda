#!/usr/bin/env bash
# Fixed-precision layer checks (TODO B3 rows 1-3, B4, C4).  Same on both machines:
#   MACHINE=gb10 CUDA_ARCH=sm_121 ./run.sh
#   MACHINE=h100 CUDA_ARCH=sm_90  ./run.sh
# env: MPC_CUDA_DIR (default ../mpc_cuda), GMP_PREFIX (default /usr/local),
#      ULP_M (inputs per function/precision/class, default 100000),
#      ULP_PBS (precisions of the function check, default "64 128 256 512"; 1024 is opt-in),
#      SKIP_LIBTESTS=1 to skip the library's own make targets.
# Output: ../results/$MACHINE/fixed_*.log and fixed_ulp.csv
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; EXP="$(cd "$HERE/.." && pwd)"
MACHINE="${MACHINE:-gb10}"
export CUDA_ARCH="${CUDA_ARCH:-sm_121}"
export MPC_CUDA_DIR="${MPC_CUDA_DIR:-$( [ -d "$EXP/mpc_cuda" ] && echo "$EXP/mpc_cuda" || (cd "$EXP/.." && pwd) )}"
export GMP_PREFIX="${GMP_PREFIX:-/usr/local}"
OUT="$EXP/results/$MACHINE"; mkdir -p "$OUT"

if [ "${SKIP_LIBTESTS:-0}" != 1 ]; then
  # the library's own tests (GPU vs MPFR/MPC, device vs host, host vs MPFR/MPC, max-ulp)
  for t in check-fixed check-fixed-host check-fmath; do
    ( cd "$MPC_CUDA_DIR" && make CUDA_ARCH="$CUDA_ARCH" "$t" ) > "$OUT/fixed_$t.log" 2>&1
    echo "$t: exit $? (log: $OUT/fixed_$t.log)"
  done
fi

# edge-case behaviour of cu_freal (host build of the header-only layer)
g++ -std=c++17 -O1 -I"$MPC_CUDA_DIR/include" "$HERE/c4_probe.cpp" -o "$HERE/build/c4_probe" 2>/dev/null \
  || { mkdir -p "$HERE/build"; g++ -std=c++17 -O1 -I"$MPC_CUDA_DIR/include" "$HERE/c4_probe.cpp" -o "$HERE/build/c4_probe"; }
"$HERE/build/c4_probe" > "$OUT/fixed_c4_probe.log" 2>&1

# extended GPU accuracy check: one binary per part (see build.sh); build.sh only
# rebuilds what is missing, stale, or built for another architecture.
export ULP_PBS="${ULP_PBS:-64 128 256 512}"
"$HERE/build.sh" || { echo "build failed"; exit 1; }
: > "$OUT/fixed_ulp.log"
for sel in 0 $ULP_PBS; do
  "$HERE/build/ulp_check_$sel" --machine "$MACHINE" --m "${ULP_M:-100000}" >> "$OUT/fixed_ulp.log" 2>&1
  echo "ulp_check_$sel: exit $?"
done
grep '^CSV,' "$OUT/fixed_ulp.log" | sed 's/^CSV,//' > "$OUT/fixed_ulp.csv"
python3 "$HERE/summarize.py" "$OUT/fixed_ulp.csv" | tee "$OUT/fixed_ulp_summary.txt"
