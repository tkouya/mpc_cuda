#!/usr/bin/env bash
# Full-significand verification of cu_mpfr/cu_mpc (TODO B1/B2/B3).
#   env: MACHINE (gb10|h100), VERIFY_SCALE (default 1), VERIFY_SEED
#   1. passes row + mixed with the per-thread MPFR state  -> verify.csv (must be clean)
#   2. control: the same mixed cases with the state SHARED by all threads (the
#      situation of the library used for the submitted manuscript), launched
#      with 1, 2, 32 and 8192 threads; default exponent range only ("shared"),
#      and with per-case exponent ranges ("sharedrange", 8192 threads).
#      These runs are EXPECTED to show mismatches as soon as more than one
#      thread runs, and may abort with a device error; both outcomes are
#      recorded (verify_shared.csv: one line per configuration).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
MACHINE="${MACHINE:-gb10}"
OUT="$HERE/../results/$MACHINE"; mkdir -p "$OUT"
SEED="${VERIFY_SEED:-20261130}"
V="$HERE/build/verify --machine $MACHINE --seed $SEED"
$V --scale "${VERIFY_SCALE:-1}" --passes row,mixed --csv "$OUT/verify.csv" > "$OUT/verify.log" 2>&1; rc=$?
echo "verify (per-thread state): exit $rc" | tee -a "$OUT/verify.log"

S="$OUT/verify_shared.csv"; L="$OUT/verify_shared.log"; : > "$L"
echo "machine,pass,blocks,threads_per_block,exit_status,cases,value_mismatch,ternary_mismatch,flag_mismatch" > "$S"
ctl () {  # ctl <pass> <blocks> <threads>
  local tmp; tmp="$(mktemp)"
  echo "=== pass $1, $2 x $3 threads" >> "$L"
  $V --scale 0.25 --passes "$1" --blocks "$2" --threads "$3" --maxprint 2 --csv "$tmp" >> "$L" 2>&1
  local st=$?
  if [ $st -le 1 ] && grep -q ',ALL,' "$tmp"; then
    awk -F, -v m="$MACHINE" -v p="$1" -v b="$2" -v t="$3" \
      '$4=="ALL" && $3!="thread_state" {c+=$5; v+=$6; n+=$7; f+=$8} END {printf "%s,%s,%s,%s,completed,%d,%d,%d,%d\n", m,p,b,t,c,v,n,f}' "$tmp" >> "$S"
  else
    echo "$MACHINE,$1,$2,$3,kernel_aborted,,,," >> "$S"
  fi
  rm -f "$tmp"
}
ctl shared 1 1; ctl shared 1 2; ctl shared 1 32; ctl shared 32 256; ctl sharedrange 32 256
cat "$S"
exit $rc
