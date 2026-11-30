# Root-finding experiments (root-finding section of the paper)

## Programs

| file | content |
|---|---|
| `src/aberth_bench.cu` | higher-order Ehrlich–Aberth (L = 3): CPU (system MPC + OpenMP), GPU `cu_mpc`, GPU `cu_fcomplex` in one binary |
| `src/sts_bench.cu` | STS (m = 4, Algorithm A'): the same three implementations |
| `src/root_common.h` | host side shared by both: exact coefficient generation and single rounding, initial values, stopping rule, reference roots, accuracy metrics, CSV output |
| `src/gpu_xfer.cuh` | exact (sign, exponent, limbs) transfer host ⇄ `cu_mpc_t` slots ⇄ `cu_fcomplex<PB>`; arena / per-thread-state install |
| `src/bench_main.h` | common `main()` |

### What is common to the three implementations

* **Coefficients.** Generated exactly on the host (Wilkinson: integers with `mpz`; Chebyshev
  nodes: the recurrence in exact rationals with `mpq`), rounded **once** to p bits with
  `MPFR_RNDN`, and passed to all three implementations as (sign, exponent, limbs). Each
  implementation reads the coefficients back from its own storage (device memory for the GPU
  versions); the hash of these bits is written to the CSV (`coeff_hash`, `init_hash`) and
  `post/check_inputs.py` fails if they differ.
* **Initial values.** Computed with MPFR at p bits on the problem's circle and passed the same
  way. Default angles are 2πi/n + π/(2n) (`--init asym`). The submitted version used
  2π(i+½)/n (`--init sym`), which is symmetric about the real axis; since both test problems
  have real roots, the iteration then has to break the symmetry through rounding errors, and
  the number of iterations depends on the summation order of the implementation. Phase
  `symconv` of `run.sh` records this effect.
* **Stopping rule.** max_i |correction_i| < 2^-⌊0.75p⌋ on the binary64 rounding of
  |correction_i|, identical code path in the host loop of all three. No freezing of converged
  roots, no step rejection, no stagnation exit (the earlier `cu_mpc` program had these).
* **Results.** Roots are returned as limbs and evaluated on the host:
  forward error max_i min_j |x_i − ξ_j| against reference roots ξ of the *rounded-coefficient*
  polynomial (plus a check that the nearest-root map is a bijection, column `matched`);
  normalized residual max_i |p(x_i)| / Σ_k |a_k||x_i|^(n−k) and max_i |p(x_i)| at 2p+64 bits.
* **Reference roots.** If no coefficient was rounded and the problem is Wilkinson, ξ = 1..n
  exactly. Otherwise Ehrlich–Aberth with system MPC at P = max(4p, 2048) bits until
  max|correction| < 2^-(P/2); accepted if n·|p(ξ)/p'(ξ)|/max(1,|ξ|) < 2^-(p+32) for all roots,
  else P is doubled (≤ 32768). `ref_ok`, `ref_prec`, `ref_bound` are in the CSV. References are
  cached in `refcache/` (keyed by problem, n, p and the coefficient hash).

### Timing

* CPU: wall-clock time of the solver loop (`omp_get_wtime`).
* GPU: `cudaEvent` around the whole iteration loop including the per-iteration download of the
  n binary64 corrections; one warm-up launch before; upload/download of the data excluded.
* `--mode fixed`: exactly K iterations, no early exit (throughput; Aberth 20, STS 12).
* `--mode conv`: until the criterion is met (time to solution); a converged run is repeated
  `--reps` times, a non-converged run is executed once.

## How to run

```sh
# GB10 (DGX Spark)
CUDA_ARCH=sm_121 ./build.sh          # ~10 min (template instantiation of the fixed-precision kernels)
MACHINE=gb10 ./run.sh

# H100
CUDA_ARCH=sm_90 ./build.sh
MACHINE=h100 ./run.sh

# after both machines: figures (matplotlib) from results/gb10 and results/h100
python3 post/make_figs.py            # -> ../figs/root_speedup*.pdf, root_threads.pdf
python3 post/make_tables.py ../results/h100
```

Environment: `MPC_CUDA_DIR` (default `../mpc_cuda`, must contain `include/` and
`build/libmpc_cuda.a` built for the same `CUDA_ARCH`), `GMP_PREFIX` (default `/usr/local`),
`NVCC`. See the header of `run.sh` for `PHASES`, `REPS_T`, `REPS_C`, `CPU_CONFIGS`,
`CAP_UNRESOLVED`, `INIT`.

CPU thread configurations measured (`CPU_CONFIGS`): GB10 — 20 threads unbound, 20 threads
bound to cores, 10 threads on the Cortex-X925 cores; H100 — 20 unbound (submitted version),
16 close, 20 spread, 32 close, 32 spread. The post-processing takes the fastest configuration
per case as the CPU baseline and lists all of them in `root_summary.md`.

## Outputs (`../results/$MACHINE/`)

`root_throughput.csv`, `root_conv.csv`, `root_conv_sym.csv`, `root_run.log`, `root_env.txt`,
`root_summary.md`, `root_tab_conv_{wilkinson,chebyshev}.tex`,
`root_tab_acc_{wilkinson,chebyshev}.tex`, `root_tab_tts.tex`, `root_tab_corner.tex`.

## CSV columns (`root_throughput.csv`, `root_conv.csv`, `root_conv_sym.csv`)

One row per (case, implementation[, CPU configuration]).

| column | meaning |
|---|---|
| `machine`, `method` (aberth\|sts), `problem`, `n`, `prec` | case |
| `impl` | `cpu` (system MPC+OpenMP), `mpc` (GPU cu_mpc), `fc` (GPU cu_fcomplex) |
| `mode` | `fixed` (exactly `iter_limit` iterations) or `conv` (run to the criterion) |
| `init` | `asym` / `sym` initial angles |
| `cpucfg`, `cpu_threads`, `omp_proc_bind`, `omp_places` | CPU thread configuration (cpu rows; `;` replaces `,` in places) |
| `tpb` | GPU threads per block (GPU rows) |
| `iter_limit`, `stall` | iteration limit; stagnation window (0 = off) |
| `iters`, `converged`, `stop` | iterations executed; 1 if the criterion was met; `conv`\|`stall`\|`limit` |
| `reps`, `time_ms_mean/min/max/sd` | repetitions and wall time of the iteration loop [ms] |
| `ms_per_iter_min` | `time_ms_min / iters` |
| `final_delta` | last max_i \|correction_i\| (binary64) |
| `fwd_err`, `rel_fwd_err` | max_i min_j \|x_i−ξ_j\| and the same divided by \|ξ_j\| (decimal strings from MPFR; `nan` = not evaluated) |
| `matched` | 1 if the nearest-reference map is a bijection |
| `norm_res`, `max_res` | max_i \|p(x_i)\|/Σ\|a_k\|\|x_i\|^(n−k) and max_i \|p(x_i)\| |
| `ref_ok`, `ref_prec`, `ref_exact`, `ref_bound` | reference validated; its precision; 1 = exact integer roots; n\|p/p'\|/max(1,\|ξ\|) |
| `coeff_inexact` | number of coefficients changed by the rounding to `prec` bits |
| `coeff_hash`, `init_hash` | hash of the bits the implementation read back from its own storage |
| `log2_nfact` | log2(n!) |

Accuracy columns are filled only in the row produced together with the reference (first CPU
configuration and the GPU rows of `conv` runs); CPU rows of the other configurations carry
timing only (the iterates do not depend on the thread count).

## Regenerating tables and figures from existing CSVs

```sh
python3 post/check_inputs.py ../results/$MACHINE      # same input bits for all implementations
python3 post/make_tables.py  ../results/$MACHINE      # root_tab_*.tex, root_summary.md
python3 post/make_figs.py    ../results ../figs       # root_speedup*.pdf, root_threads.pdf (gb10 and/or h100)
```
