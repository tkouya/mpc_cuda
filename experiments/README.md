# Experiments of the mpc_cuda paper

Programs, scripts and raw results of the experiments reported in the paper on
mpc_cuda (verification against the system MPFR/MPC, kernel benchmarks, real
AXPY, polynomial root-finding).  The numbers in `results/gb10/` were measured
with the library at commit `83c78d6` on an NVIDIA DGX Spark (GB10, `sm_121`,
CUDA 13.0, GCC 13.3).

Only programs that use mpc_cuda itself are distributed here; the system
GMP 6.3.0 / MPFR 4.2.2 / MPC 1.4.1 (the upstream of the port) serve as the
reference for the verification and as the CPU baseline.  The comparison
programs for **other GPU multiple-precision libraries (CUMP, CAMPARY,
MPRES-BLAS)** and the sources of those libraries are **not** included; their
measured results are kept in `results/gb10/` (`axpy_times.csv`, `mpres_*.csv`,
...) as data only.  The scripts skip these comparisons when the programs are
absent.

## Requirements

- CUDA toolkit (13.0 was used) and a GPU; GCC with OpenMP
- GMP 6.3.0 and MPFR 4.2.2 installed under `GMP_PREFIX` (default `/usr/local`)
- MPC 1.4.1 is built automatically as a static reference library
  (`third_party/build_ref_mpc.sh` downloads the release tarball from
  ftp.gnu.org and checks its SHA-256)
- Python 3 (and matplotlib for the figures)

## Running

```sh
cd experiments
MACHINE=gb10 CUDA_ARCH=sm_121 ./run_all.sh     # e.g. sm_90 for an H100
# a subset: STEPS="lib verify kernels" MACHINE=... CUDA_ARCH=... ./run_all.sh
```

`run_all.sh` configures and builds the library in the enclosing repository,
then runs every step serially; nothing else should run on the machine.
Results go to `results/$MACHINE/` (existing files of that machine are
overwritten), progress to `results/$MACHINE/run_all.log`.

| step | directory | content | time on GB10 |
|---|---|---|---|
| `lib` | `..` | build the library, `make check-cuda` | 1.5 min |
| `fixed` | `fixed_check/` | fixed-precision types: bit-exact add/sub/mul checks, ulp errors of division and functions against MPFR | 54 min + first build (the 512-bit checker alone compiles for about 35 min) |
| `verify` | `verify/` | run-time-precision layer against the system MPFR/MPC: full significand, ternary value and flags (3.3 million cases); control experiment with shared state | 5 min |
| `kernels` | `kernels/` | elementary functions, AXPY, matrix-vector (thread-per-row and block-per-row), matrix product; CPU baselines (system MPFR/MPC with 1 thread and all cores; host path of the port); arena, slab size, thread count, per-thread-state cost | 4.5 min |
| `axpy` | `axpy_cmp/` | real AXPY with `cu_mpfr` and `cu_freal` at 128–16384 bits, registers / local memory per kernel, multiplication-path variants | 27 min |
| `root` | `rootfinding/` | Ehrlich–Aberth and STS: identical rounded coefficients and initial values for CPU, `cu_mpc`, `cu_fcomplex`; forward error, normalized residual, iterations, time to solution, CPU thread configurations | 100 min |

In `verify`, mismatches or device errors in the *shared-state* control
experiment (`verify_shared.csv`) are the expected outcome; the criterion is
zero mismatches in `verify.csv`.

`verify/mpfr_div_tie_repro.c` is a stand-alone program (system MPFR only)
showing the rounding of some exact midpoints by `mpfr_div` of MPFR 4.2.2 that
was observed during the verification.

## Post-processing

```sh
./make_paper_tables.py          # tables/*.tex and tables/digest.txt
./make_root_paper_tables.py     # tables/root_*.tex and tables/root_digest.txt
python3 rootfinding/post/check_inputs.py results/gb10   # all implementations received the same inputs
python3 rootfinding/post/make_tables.py  results/gb10   # results/gb10/root_summary.md
python3 rootfinding/post/make_figs.py    results figs   # figs/*.pdf
```

The table generators read every machine found in `results/` and leave the
columns of a missing machine marked as to be done.
