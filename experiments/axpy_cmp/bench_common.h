/* bench_common.h -- shared host-side helpers for the real-AXPY benchmark.
 *
 * Uses ONLY GMP (mpf_t), so it is safe to include from every program
 * (CUMP, CAMPARY, MPC_CUDA) alongside their device headers -- the MPC_CUDA
 * umbrella header keeps all of its symbols cu_*-prefixed and does not redefine
 * the system mpf_* names, so the two coexist (see demos/sample_easy.cu).
 *
 * The four benchmarks generate IDENTICAL random inputs by seeding GMP with the
 * same constant and issuing the same mpf_urandomb sequence, so their results
 * are mutually comparable.  Inputs use the FULL prec-bit mantissa (a, x, y are
 * random in [0,1)), so a*x+y genuinely exercises every bit.
 *
 * A multiple-precision value is exchanged with the device as an "expansion":
 * an array of EXP_LEN(prec) non-overlapping IEEE doubles whose exact sum is the
 * value.  Every library can build/read it with only double + add + sub, so no
 * library-specific limb layout is needed.
 */
#ifndef BENCH_COMMON_H
#define BENCH_COMMON_H

#include <gmp.h>
#include <stdlib.h>
#include <stdint.h>

#define BENCH_SEED   20260618UL          /* fixed: identical inputs everywhere */

/* doubles needed to hold a prec-bit value exactly (53 bits each), + guard */
static inline int EXP_LEN (int prec) { return prec / 53 + 3; }

/* ----- exact, underflow-free interchange via GMP/MPFR-style limbs -----
 * A nonzero value is (sign, exp, L 64-bit limbs), L = ceil(prec/64), where
 *   value = sign * M * 2^(exp - L*64),   M = the L limbs as a big integer,
 * with M's top bit set (MSB at L*64-1).  This is the shared layout of BOTH
 * cu_freal<PB> (m[], exp, sign) and cu_mpfr (_mpfr_d, _mpfr_exp, _mpfr_sign) --
 * faithful ports of the MPFR significand -- so the same host conversion feeds
 * and reads both, with no double-expansion underflow at high precision. */
static inline int LIMB_LEN (int prec) { return (prec + 63) / 64; }

/* mpf v (prec-bit) -> (sign, exp, m[L]).  m is zeroed for v == 0. */
static inline void
mpf_to_limbs (const mpf_t v, int prec, uint64_t *m, long *eout, int *sout)
{
  int L = LIMB_LEN (prec);
  for (int i = 0; i < L; ++i) m[i] = 0;
  if (mpf_sgn (v) == 0) { *eout = 0; *sout = 1; return; }
  *sout = mpf_sgn (v) < 0 ? -1 : 1;
  mpf_t a, w; mpf_init2 (a, (mp_bitcnt_t) L * 64 + 64);
  mpf_init2 (w, (mp_bitcnt_t) L * 64 + 64);
  mpf_abs (a, v);
  signed long e; mpf_get_d_2exp (&e, a);          /* a = d*2^e, d in [0.5,1) */
  *eout = e;
  long sh = (long) L * 64 - e;
  if (sh >= 0) mpf_mul_2exp (w, a, sh); else mpf_div_2exp (w, a, -sh);
  mpz_t M; mpz_init (M); mpz_set_f (M, w);        /* exact: w is an integer  */
  mpz_export (m, NULL, -1, sizeof (uint64_t), 0, 0, M);
  mpz_clear (M); mpf_clear (a); mpf_clear (w);
}

/* (sign, exp, m[L]) -> mpf v at REF_PREC(prec) bits (exact). */
static inline void
limbs_to_mpf (mpf_t v, int prec, const uint64_t *m, long e, int s)
{
  int L = LIMB_LEN (prec);
  mpz_t M; mpz_init (M);
  mpz_import (M, L, -1, sizeof (uint64_t), 0, 0, m);
  mpf_set_z (v, M);
  long sh = (long) L * 64 - e;                    /* value = M * 2^(e-L*64)  */
  if (sh >= 0) mpf_div_2exp (v, v, sh); else mpf_mul_2exp (v, v, -sh);
  if (s < 0) mpf_neg (v, v);
  mpz_clear (M);
}

/* reference / comparison precision: a few guards above the target */
static inline int REF_PREC (int prec) { return prec + 64; }

/* v (prec-bit) -> non-overlapping expansion d[0..m-1], exact (sum d == v). */
static inline void
mpf_to_expansion (const mpf_t v, double *d, int m)
{
  mpf_t t, td;
  mpf_init2 (t,  mpf_get_prec (v) + 128);
  mpf_init2 (td, 64);
  mpf_set (t, v);
  for (int k = 0; k < m; ++k)
    {
      double dk = mpf_get_d (t);
      d[k] = dk;
      mpf_set_d (td, dk);
      mpf_sub (t, t, td);
    }
  mpf_clear (t); mpf_clear (td);
}

/* expansion d[0..m-1] -> v at `prec` bits (sum of the doubles). */
static inline void
expansion_to_mpf (mpf_t v, const double *d, int m, int prec)
{
  mpf_t td;
  mpf_set_prec (v, prec);
  mpf_init2 (td, 64);
  mpf_set_ui (v, 0);
  for (int k = 0; k < m; ++k) { mpf_set_d (td, d[k]); mpf_add (v, v, td); }
  mpf_clear (td);
}

/* Allocate + generate identical random inputs: scalar a, vectors X[n], Y[n],
 * all prec-bit in [0,1).  Caller frees with bench_free_inputs. */
static inline void
bench_gen_inputs (int prec, int n, mpf_t a, mpf_t **pX, mpf_t **pY)
{
  gmp_randstate_t st;
  gmp_randinit_default (st);
  gmp_randseed_ui (st, BENCH_SEED);

  mpf_t *X = (mpf_t *) malloc (n * sizeof (mpf_t));
  mpf_t *Y = (mpf_t *) malloc (n * sizeof (mpf_t));
  mpf_set_prec (a, prec);
  mpf_urandomb (a, st, prec);
  for (int i = 0; i < n; ++i)
    {
      mpf_init2 (X[i], prec); mpf_urandomb (X[i], st, prec);
      mpf_init2 (Y[i], prec); mpf_urandomb (Y[i], st, prec);
    }
  gmp_randclear (st);
  *pX = X; *pY = Y;
}

static inline void
bench_free_inputs (int n, mpf_t *X, mpf_t *Y)
{
  for (int i = 0; i < n; ++i) { mpf_clear (X[i]); mpf_clear (Y[i]); }
  free (X); free (Y);
}

/* Reference R[i] = a*X[i] + Y[i] computed at REF_PREC(prec) bits.
 * R must be an array of n mpf_t (uninitialized); caller clears + frees. */
static inline void
bench_reference (int prec, int n, const mpf_t a, mpf_t *X, mpf_t *Y, mpf_t *R)
{
  mpf_t t; mpf_init2 (t, REF_PREC (prec));
  for (int i = 0; i < n; ++i)
    {
      mpf_init2 (R[i], REF_PREC (prec));
      mpf_mul (t, a, X[i]);
      mpf_add (R[i], t, Y[i]);
    }
  mpf_clear (t);
}

/* max_i |Yout[i] - R[i]| / |R[i]|, evaluated at REF_PREC(prec), formatted into
 * `out` (e.g. "3.5e-622").  Returned as a decimal string because the relative
 * error at high precision underflows IEEE double (< 1e-308), so it cannot be
 * reported as a plain double. */
static inline void
bench_max_relerr (int prec, int n, mpf_t *R, mpf_t *Yout, char *out, size_t outsz)
{
  mpf_t d, q, maxq;
  mpf_init2 (d, REF_PREC (prec)); mpf_init2 (q, REF_PREC (prec));
  mpf_init2 (maxq, REF_PREC (prec)); mpf_set_ui (maxq, 0);
  for (int i = 0; i < n; ++i)
    {
      mpf_sub (d, Yout[i], R[i]);
      mpf_abs (d, d);
      if (mpf_sgn (R[i]) != 0) { mpf_div (q, d, R[i]); mpf_abs (q, q); }
      else mpf_set (q, d);
      if (mpf_cmp (q, maxq) > 0) mpf_set (maxq, q);
    }
  gmp_snprintf (out, outsz, "%.2Fe", maxq);
  mpf_clear (d); mpf_clear (q); mpf_clear (maxq);
}


/* ===================== repeated timing + CSV output ======================
 * Every program does 1 warm-up launch + R timed launches (R = env AXPY_REPS,
 * default 20).  Each launch does identical work (all kernels are out-of-place,
 * so no input is overwritten between launches).  One CSV row per
 * (library, bits):
 *
 *   library,bits,N,reps,blocks,threads,stack_kb,mean_ms,std_ms,min_ms,max_ms,
 *   median_ms,max_rel_err,sample_y0,work_limbs,limb_bits
 *
 *   blocks x threads : launch configuration of the timed kernel
 *   stack_kb         : cudaLimitStackSize in effect (0 = CUDA default)
 *   std_ms           : sample standard deviation (n-1) over the R launches
 *   work_limbs       : limbs (or binary64 components) the library carries
 *   limb_bits        : bits per limb / component (64, or 53 for CAMPARY)
 *
 * Environment knobs (all optional):
 *   AXPY_REPS=20          timed launches
 *   AXPY_BITS=128,1024    restrict the precisions
 *   AXPY_THREADS=256      threads per block (1 element per thread kernels)
 *   AXPY_GRID=BxT         grid-stride launch with B blocks x T threads
 *                         (cu_mpfr always; cu_freal when set)
 *   AXPY_STACK_KB=n       device stack limit
 *   AXPY_SLAB_KB=n        arena slab per thread (cu_mpfr)
 */
#include <stdio.h>
#include <string.h>
#include <math.h>

static inline long
bench_env_long (const char *name, long dflt)
{
  const char *s = getenv (name);
  return (s && *s) ? atol (s) : dflt;
}

/* AXPY_BITS filter: unset => every precision enabled. */
static inline int
bench_bits_enabled (int bits)
{
  const char *s = getenv ("AXPY_BITS");
  if (!s || !*s) return 1;
  char buf[256]; strncpy (buf, s, sizeof buf - 1); buf[sizeof buf - 1] = 0;
  for (char *t = strtok (buf, ","); t; t = strtok (NULL, ","))
    if (atoi (t) == bits) return 1;
  return 0;
}

/* AXPY_GRID=BxT -> 1 and (*b,*t) if set, else 0. */
static inline int
bench_env_grid (int *b, int *t)
{
  const char *s = getenv ("AXPY_GRID");
  if (!s || !*s) return 0;
  return sscanf (s, "%dx%d", b, t) == 2;
}

typedef struct { double mean, std, min, max, median; int n; } bench_stat;

static int bench_cmp_f (const void *a, const void *b)
{ float x = *(const float *) a, y = *(const float *) b; return (x > y) - (x < y); }

static inline bench_stat
bench_stats (float *ms, int n)
{
  bench_stat s; s.n = n;
  double sum = 0; for (int i = 0; i < n; ++i) sum += ms[i];
  s.mean = sum / n;
  double v = 0; for (int i = 0; i < n; ++i) v += (ms[i] - s.mean) * (ms[i] - s.mean);
  s.std = n > 1 ? sqrt (v / (n - 1)) : 0.0;
  qsort (ms, n, sizeof (float), bench_cmp_f);
  s.min = ms[0]; s.max = ms[n - 1];
  s.median = (n & 1) ? ms[n / 2] : 0.5 * (ms[n / 2 - 1] + ms[n / 2]);
  return s;
}

static inline void
bench_print_row (const char *lib, int bits, int n, bench_stat s, int blocks,
                 int threads, long stack_kb, const char *err, const char *y0,
                 int work_limbs, int limb_bits)
{
  printf ("%s,%d,%d,%d,%d,%d,%ld,%.5f,%.5f,%.5f,%.5f,%.5f,%s,%s,%d,%d\n",
          lib, bits, n, s.n, blocks, threads, stack_kb,
          s.mean, s.std, s.min, s.max, s.median, err, y0, work_limbs, limb_bits);
  fflush (stdout);
}

#define BENCH_CSV_HEADER \
  "library,bits,N,reps,blocks,threads,stack_kb,mean_ms,std_ms,min_ms,max_ms," \
  "median_ms,max_rel_err,sample_y0,work_limbs,limb_bits"

/* Time R launches of LAUNCH (a statement launching the kernel) after one
 * warm-up; fills float array MS[R]; ERR receives the last cudaError_t. */
#define BENCH_TIME(R, MS, ERR, ...)                                       \
  do {                                                                    \
    cudaEvent_t e0_, e1_; cudaEventCreate (&e0_); cudaEventCreate (&e1_); \
    (void) cudaGetLastError ();      /* drop stale errors of the setup */ \
    __VA_ARGS__;                                         /* warm-up */    \
    (ERR) = cudaGetLastError ();        /* launch errors (bad config) */  \
    if ((ERR) == cudaSuccess) (ERR) = cudaDeviceSynchronize ();           \
    for (int r_ = 0; r_ < (R) && (ERR) == cudaSuccess; ++r_)              \
      {                                                                   \
        cudaEventRecord (e0_); __VA_ARGS__; cudaEventRecord (e1_);        \
        (ERR) = cudaDeviceSynchronize ();                                 \
        cudaEventElapsedTime (&(MS)[r_], e0_, e1_);                       \
      }                                                                   \
    cudaEventDestroy (e0_); cudaEventDestroy (e1_);                       \
  } while (0)

#endif /* BENCH_COMMON_H */

