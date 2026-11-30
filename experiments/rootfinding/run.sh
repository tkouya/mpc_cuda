#!/usr/bin/env bash
# ============================================================================
# run.sh -- root-finding experiments of Section 6 (TODO items A3, B13, B14, C7)
#
#   MACHINE=gb10|h100 ./run.sh            (after ./build.sh)
#
# Output (RESULTS_DIR, default ../results/$MACHINE):
#   root_throughput.csv  fixed iteration count (Ehrlich-Aberth 20, STS 12), no
#                        early exit: time per iteration of cpu / mpc / fc.
#                        The CPU is measured for every thread configuration
#                        (CPU_CONFIGS); post/make_tables.py and post/make_figs.py
#                        take the FASTEST CPU configuration per problem size as
#                        the baseline.
#   root_conv.csv        run to convergence (max |correction| < 2^-floor(.75p),
#                        limits 800 / 400): iterations, wall-clock time (time to
#                        solution), forward error against reference roots of the
#                        rounded-coefficient polynomial, normalized residual.
#   root_run.log         complete stdout/stderr of every run
#   root_env.txt         machine / compiler / library identification
#
# Environment:
#   MACHINE       label written to the CSVs (gb10 | h100 | anything)
#   RESULTS_DIR   output directory
#   PHASES        "throughput conv symconv" (default all three)
#   REPS_T        repetitions of each throughput measurement   (default 5)
#   REPS_C        repetitions of each converged run            (default 3)
#   CPU_CONFIGS   override the CPU thread configurations: space separated
#                 "label|threads|proc_bind|places" (empty field = unset)
#   CAP_UNRESOLVED  iteration limit for Wilkinson runs with p < log2(n!)
#                 (the coefficients are not representable, the criterion cannot
#                 be met); default 0 = use the full limits 800 / 400.  If set,
#                 the limit actually used is recorded in column iter_limit.
#   STALL         convergence runs: stop a run, and report it as NOT converged,
#                 when the smallest max|correction| reached so far has not
#                 halved during the last STALL iterations (default 100; 0 = run
#                 every non-converging case to the full limit 800 / 400).  The
#                 rule is applied by the same host code to all implementations
#                 (rc_stop in src/root_common.h); column "stop" = conv|stall|limit.
#   RUN_TIMEOUT   seconds after which one program invocation is killed and
#                 logged as FAILED (default 1800)
#   TGRID         override the throughput grid: space separated "n:bits"
#   INIT          asym (default) | sym   initial angles of the main runs:
#                 asym = 2 pi i/n + pi/(2n) (Aberth's choice, not symmetric about
#                 the real axis); sym = 2 pi (i+1/2)/n as in the submitted
#                 version.  With sym the starting set is conjugate-symmetric and
#                 both problems have real roots, so the iteration count is
#                 decided by how rounding errors break the symmetry and differs
#                 arbitrarily between implementations; phase "symconv" records
#                 this (root_conv_sym.csv).
#   NLIST, PLIST  degrees / precisions of the convergence grid
#
# All runs of one case (one problem, degree and precision: both methods, all
# CPU configurations) are executed while holding an exclusive lock on
# ../.bench.lock, so benchmark scripts of the other experiments never overlap
# with a timed run of this one.
# ============================================================================
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE"
EXP="$(cd "$HERE/.." && pwd)"
LOCK="$EXP/.bench.lock"

guess_machine() {
  local g; g="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
  case "$g" in *GB10*) echo gb10;; *H100*) echo h100;; *) echo unknown;; esac
}
MACHINE="${MACHINE:-$(guess_machine)}"
RESULTS_DIR="${RESULTS_DIR:-$EXP/results/$MACHINE}"
PHASES="${PHASES:-throughput conv symconv}"
REPS_T="${REPS_T:-5}"
REPS_C="${REPS_C:-3}"
CAP_UNRESOLVED="${CAP_UNRESOLVED:-0}"
STALL="${STALL:-100}"
RUN_TIMEOUT="${RUN_TIMEOUT:-1800}"
INIT="${INIT:-asym}"
NLIST="${NLIST:-32 64 96 128 160 192}"
PLIST="${PLIST:-256 512 1024}"
TPB="${TPB:-32}"
mkdir -p "$RESULTS_DIR"
LOG="$RESULTS_DIR/root_run.log"
CSV_T="$RESULTS_DIR/root_throughput.csv"
CSV_C="$RESULTS_DIR/root_conv.csv"
CSV_S="$RESULTS_DIR/root_conv_sym.csv"

for b in aberth_bench sts_bench; do
  [ -x bin/$b ] || { echo "bin/$b missing: run ./build.sh first" >&2; exit 1; }
done

# ---- CPU thread configurations ---------------------------------------------
# cores with the highest maximum frequency (the Cortex-X925 cores of the GB10)
big_cores() {
  local best=0 f c list=""
  for d in /sys/devices/system/cpu/cpu[0-9]*; do
    f="$(cat "$d/cpufreq/cpuinfo_max_freq" 2>/dev/null || echo 0)"; [ "$f" -gt "$best" ] && best="$f"
  done
  for d in /sys/devices/system/cpu/cpu[0-9]*; do
    f="$(cat "$d/cpufreq/cpuinfo_max_freq" 2>/dev/null || echo 0)"; c="${d##*cpu}"
    [ "$f" -eq "$best" ] && list="$list $c"
  done
  echo $list | tr ' ' '\n' | sort -n | tr '\n' ' '
}
NPROC="$(nproc)"
if [ -z "${CPU_CONFIGS:-}" ]; then
  case "$MACHINE" in
    gb10)
      BIG="$(big_cores)"; NBIG="$(echo $BIG | wc -w)"
      PLACES="$(for c in $BIG; do printf '{%s},' "$c"; done | sed 's/,$//')"
      CPU_CONFIGS="all${NPROC}_unbound|$NPROC|| all${NPROC}_bound|$NPROC|close|cores"
      [ "$NBIG" -gt 0 ] && [ "$NBIG" -lt "$NPROC" ] && CPU_CONFIGS="$CPU_CONFIGS big${NBIG}_bound|$NBIG|close|$PLACES"
      ;;
    h100)
      # 2 x 16 cores.  t20_unbound is the configuration of the submitted version.
      CPU_CONFIGS="t20_unbound|20|| t16_close|16|close|cores t20_spread|20|spread|cores t32_close|32|close|cores t32_spread|32|spread|cores"
      ;;
    *) CPU_CONFIGS="all${NPROC}_unbound|$NPROC||";;
  esac
fi

{
  echo "date: $(date -Is)"; echo "machine label: $MACHINE"; echo "host: $(uname -srm)"
  echo "--- lscpu"; lscpu | head -30
  echo "--- nvidia-smi"; nvidia-smi 2>&1 | head -15
  echo "--- build"; cat bin/BUILD_INFO 2>/dev/null
  echo "--- cpu configs: $CPU_CONFIGS"
  echo "--- settings: REPS_T=$REPS_T REPS_C=$REPS_C STALL=$STALL CAP_UNRESOLVED=$CAP_UNRESOLVED INIT=$INIT TPB=$TPB"
  echo "--- OpenMP: $(echo | cpp -fopenmp -dM 2>/dev/null | grep -i '_OPENMP')"
  echo "--- cpufreq governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)"
} > "$RESULTS_DIR/root_env.txt"

: > "$LOG"
T_START=$(date +%s)

# run one binary under one CPU configuration
#   run_one <cfg> <impl-list> <csv> <binary> <args...>
run_one() {
  local cfg="$1" impl="$2" csv="$3" bin="$4"; shift 4
  local label thr bind places
  IFS='|' read -r label thr bind places <<< "$cfg"
  (
    export OMP_NUM_THREADS="$thr"
    if [ -n "$bind" ]; then export OMP_PROC_BIND="$bind"; else unset OMP_PROC_BIND; fi
    if [ -n "$places" ]; then export OMP_PLACES="$places"; else unset OMP_PLACES; fi
    export OMP_DYNAMIC=false
    timeout "$RUN_TIMEOUT" "bin/$bin" "$@" --impl "$impl" --cpucfg "$label" --machine "$MACHINE" \
        --csv "$csv" --init "${INIT_NOW:-$INIT}" --tpb "$TPB"
  ) >> "$LOG" 2>&1 || echo "!! FAILED: $bin $* (cfg $label impl $impl)" | tee -a "$LOG"
}

# exclusive benchmark lock (fd 9), held per case
exec 9>"$LOCK"
lock()   { flock 9; }
unlock() { flock -u 9; }

# all CPU configurations for one case; the GPU implementations run once
run_case() { # <csv> <binary> <args...>
  local csv="$1" bin="$2"; shift 2
  local first=1 cfg
  for cfg in $CPU_CONFIGS; do
    if [ $first = 1 ]; then run_one "$cfg" "cpu,mpc,fc" "$csv" "$bin" "$@"; first=0
    else run_one "$cfg" "cpu" "$csv" "$bin" "$@" --noacc; fi
  done
}

# ---- phase 1: throughput (fixed iterations) ---------------------------------
# grid = union of the sweeps shown in the paper:
#   degree sweeps at 128, 256 and 1024 bits; precision sweeps at n = 32, 96, 192
if echo " $PHASES " | grep -q " throughput "; then
  rm -f "$CSV_T"
  GRID=""
  for n in 32 64 96 128 160 192; do for p in 128 256 1024; do GRID="$GRID $n:$p"; done; done
  for n in 32 96 192; do GRID="$GRID $n:512"; done
  [ -n "${TGRID:-}" ] && GRID="$TGRID"
  for prob in wilkinson chebyshev; do
    for np in $GRID; do
      n="${np%%:*}"; p="${np##*:}"
      lock
      echo "[throughput] $prob n=$n p=$p  ($(( $(date +%s) - T_START )) s)"
      run_case "$CSV_T" aberth_bench --problem $prob --n $n --prec $p --mode fixed --iters 20 --reps "$REPS_T"
      run_case "$CSV_T" sts_bench    --problem $prob --n $n --prec $p --mode fixed --iters 12 --reps "$REPS_T"
      unlock
    done
  done
fi

# ---- phase 2: convergence, accuracy, time to solution -----------------------
if echo " $PHASES " | grep -q " conv "; then
  rm -f "$CSV_C"
  for prob in wilkinson chebyshev; do
    for n in $NLIST; do
      for p in $PLIST; do
        ita=800; its=400
        if [ "$prob" = wilkinson ] && [ "$CAP_UNRESOLVED" -gt 0 ]; then
          # log2(n!) > p : the coefficients are not representable at p bits
          if python3 -c "import math,sys; sys.exit(0 if math.lgamma($n+1)/math.log(2) > $p else 1)"; then
            ita="$CAP_UNRESOLVED"; its="$CAP_UNRESOLVED"
          fi
        fi
        lock
        echo "[conv] $prob n=$n p=$p limits $ita/$its  ($(( $(date +%s) - T_START )) s)"
        run_case "$CSV_C" aberth_bench --problem $prob --n $n --prec $p --mode conv --iters $ita --reps "$REPS_C" --stall "$STALL"
        run_case "$CSV_C" sts_bench    --problem $prob --n $n --prec $p --mode conv --iters $its --reps "$REPS_C" --stall "$STALL"
        unlock
      done
    done
  done
fi

# ---- phase 3: conjugate-symmetric initial values ------------------------------
# Only for the cases in which all three implementations converged in phase 2
# (read from root_conv.csv); full limits, no stagnation rule, one repetition.
if echo " $PHASES " | grep -q " symconv "; then
  rm -f "$CSV_S"
  FIRST_CFG="${CPU_CONFIGS%% *}"
  python3 "$HERE/post/converged_cases.py" "$CSV_C" | while read -r meth prob n p; do
    lock
    echo "[symconv] $meth $prob n=$n p=$p  ($(( $(date +%s) - T_START )) s)"
    if [ "$meth" = aberth ]; then lim=800; else lim=400; fi
    INIT_NOW=sym run_one "$FIRST_CFG" "cpu,mpc,fc" "$CSV_S" ${meth}_bench --problem $prob --n $n --prec $p --mode conv --iters $lim --reps 1 < /dev/null
    unlock
  done
fi

echo "total time: $(( $(date +%s) - T_START )) s" | tee -a "$RESULTS_DIR/root_env.txt"

# ---- consistency check: every implementation received the same data ---------
python3 "$HERE/post/check_inputs.py" "$RESULTS_DIR" | tee -a "$RESULTS_DIR/root_env.txt"
# ---- tables -------------------------------------------------------------------
python3 "$HERE/post/make_tables.py" "$RESULTS_DIR" || true
echo "DONE -> $RESULTS_DIR"
