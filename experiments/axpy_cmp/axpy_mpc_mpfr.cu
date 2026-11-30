/* axpy_mpc_mpfr.cu -- real AXPY (y = a*x + y) with MPC_CUDA's faithful MPFR
 * port (cu_mpfr_*).  Precision is a run-time argument; a fixed pool of threads
 * grid-strides over the elements with a bounded per-thread bump arena.
 *
 *   y_i <- a * x_i + y_i,   i = 0..VLEN-1.
 *
 * Inputs are RANDOM full prec-bit values (shared GMP helper, identical across
 * all four benchmarks).
 *
 *   * MPC_mpfr row (the row used in the paper): the FULL-precision kernel.
 *     Operands are the same random prec-bit values as in the other three
 *     programs, wrapped on the device through the MPFR custom interface (no
 *     copy); the result limbs/exp/sign are exported and compared against the
 *     GMP reference (REF_PREC bits).  This kernel is both timed and verified.
 *   * MPC_mpfr_dbl row (kept for continuity with the submitted manuscript,
 *     whose cu_mpfr times were measured this way): operands enter as binary64
 *     (cu_mpfr_set_d), the result leaves as binary64; includes 4 init2/clear
 *     and the conversions.  Its operands carry only 53 significant bits, so
 *     it is NOT the same input as the other libraries; error column is n/a.
 *
 * CSV rows: see BENCH_CSV_HEADER in bench_common.h.
 */
#include <cstdio>
#include <cstdlib>
#include <gmp.h>
#include "mpc_cuda.cuh"
#include "bench_common.h"

#ifndef VLEN
#define VLEN 100000
#endif
#ifndef SLAB
#define SLAB (256 * 1024)
#endif
#ifndef LBLOCKS
#define LBLOCKS 128
#endif
#ifndef LTHREADS
#define LTHREADS 64
#endif
#ifndef STACK_KB
#define STACK_KB 64
#endif
#ifndef HEAP_MB
#define HEAP_MB 64
#endif

/* ---- timed: pure prec-bit AXPY, double in / double out ---- */
__host__ __device__ static double
axpy_elt (int prec, double a, double x, double y)
{
  cu_mpfr_t ma, mx, my, t;
  cu_mpfr_init2 (ma, prec); cu_mpfr_init2 (mx, prec);
  cu_mpfr_init2 (my, prec); cu_mpfr_init2 (t,  prec);
  cu_mpfr_set_d (ma, a, CU_MPFR_RNDN);
  cu_mpfr_set_d (mx, x, CU_MPFR_RNDN);
  cu_mpfr_set_d (my, y, CU_MPFR_RNDN);
  cu_mpfr_mul (t, ma, mx, CU_MPFR_RNDN);
  cu_mpfr_add (my, t, my, CU_MPFR_RNDN);
  double r = cu_mpfr_get_d (my, CU_MPFR_RNDN);
  cu_mpfr_clear (ma); cu_mpfr_clear (mx); cu_mpfr_clear (my); cu_mpfr_clear (t);
  return r;
}

__global__ void
axpy_kernel (int n, int prec, double a, const double *x, const double *y, double *out)
{
  int stride = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
    { mpc_cuda_arena_reset (); out[i] = axpy_elt (prec, a, x[i], y[i]); }
}

/* ---- verify: full-precision AXPY, exact (sign,exp,limbs) in / out ----
 * Operands are carried at FULL precision via the MPFR custom interface: the
 * uploaded limb buffers are wrapped as cu_mpfr without copying, the result is
 * computed in the arena, and its limbs/exp/sign are exported to plain arrays.
 * No double-expansion, so no underflow of the low limbs at high precision. */
__global__ void
verify_kernel (int n, int prec, int L,
               const uint64_t *am, long ae, int as,
               const uint64_t *xm, const long *xe, const int *xs,
               const uint64_t *ym, const long *ye, const int *ys,
               uint64_t *om, long *oe, int *os)
{
  int stride = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
    {
      mpc_cuda_arena_reset ();
      cu_mpfr_t a, x, y, t, r;
      cu_mpfr_custom_init_set (a, CU_MPFR_REGULAR_KIND * as, ae, prec,
                               (cu_mp_limb_t *) am);
      cu_mpfr_custom_init_set (x, CU_MPFR_REGULAR_KIND * xs[i], xe[i], prec,
                               (cu_mp_limb_t *) (xm + (size_t) i * L));
      cu_mpfr_custom_init_set (y, CU_MPFR_REGULAR_KIND * ys[i], ye[i], prec,
                               (cu_mp_limb_t *) (ym + (size_t) i * L));
      cu_mpfr_init2 (t, prec); cu_mpfr_init2 (r, prec);
      cu_mpfr_mul (t, a, x, CU_MPFR_RNDN);
      cu_mpfr_add (r, t, y, CU_MPFR_RNDN);
      cu_mp_limb_t *rd = (cu_mp_limb_t *) cu_mpfr_custom_get_significand (r);
      for (int k = 0; k < L; ++k) om[(size_t) i * L + k] = rd[k];
      oe[i] = cu_mpfr_custom_get_exp (r);
      os[i] = cu_mpfr_sgn (r) < 0 ? -1 : 1;
    }
}

static char *g_arena; static size_t *g_atop;
static int g_blocks = LBLOCKS, g_threads = LTHREADS;
static long g_stack_kb = STACK_KB;

static void
run (int bits, const mpf_t a, mpf_t *X, mpf_t *Y, mpf_t *R)
{
  int reps = (int) bench_env_long ("AXPY_REPS", 20);
  float *ms = (float *) malloc (reps * sizeof (float));
  cudaError_t err;

  /* --- full precision: (sign,exp,limbs) in/out via the custom interface --- */
  int L = LIMB_LEN (bits);
  size_t Bm = (size_t) VLEN * L * sizeof (uint64_t);
  uint64_t *ham = (uint64_t *) malloc ((size_t) L * sizeof (uint64_t));
  uint64_t *hxm = (uint64_t *) malloc (Bm), *hym = (uint64_t *) malloc (Bm);
  uint64_t *hom = (uint64_t *) malloc (Bm);
  long *hxe = (long *) malloc (VLEN * sizeof (long));
  long *hye = (long *) malloc (VLEN * sizeof (long));
  long *hoe = (long *) malloc (VLEN * sizeof (long));
  int *hxs = (int *) malloc (VLEN * sizeof (int));
  int *hys = (int *) malloc (VLEN * sizeof (int));
  int *hos = (int *) malloc (VLEN * sizeof (int));
  long ae; int as; mpf_to_limbs (a, bits, ham, &ae, &as);
  for (int i = 0; i < VLEN; ++i)
    { mpf_to_limbs (X[i], bits, hxm + (size_t) i * L, &hxe[i], &hxs[i]);
      mpf_to_limbs (Y[i], bits, hym + (size_t) i * L, &hye[i], &hys[i]); }

  uint64_t *dam, *dxm, *dym, *dom;
  long *dxe, *dye, *doe; int *dxs, *dys, *dos;
  cudaMalloc (&dam, (size_t) L * sizeof (uint64_t));
  cudaMalloc (&dxm, Bm); cudaMalloc (&dym, Bm); cudaMalloc (&dom, Bm);
  cudaMalloc (&dxe, VLEN * sizeof (long)); cudaMalloc (&dye, VLEN * sizeof (long));
  cudaMalloc (&doe, VLEN * sizeof (long));
  cudaMalloc (&dxs, VLEN * sizeof (int)); cudaMalloc (&dys, VLEN * sizeof (int));
  cudaMalloc (&dos, VLEN * sizeof (int));
  cudaMemcpy (dam, ham, (size_t) L * sizeof (uint64_t), cudaMemcpyHostToDevice);
  cudaMemcpy (dxm, hxm, Bm, cudaMemcpyHostToDevice);
  cudaMemcpy (dym, hym, Bm, cudaMemcpyHostToDevice);
  cudaMemcpy (dxe, hxe, VLEN * sizeof (long), cudaMemcpyHostToDevice);
  cudaMemcpy (dye, hye, VLEN * sizeof (long), cudaMemcpyHostToDevice);
  cudaMemcpy (dxs, hxs, VLEN * sizeof (int), cudaMemcpyHostToDevice);
  cudaMemcpy (dys, hys, VLEN * sizeof (int), cudaMemcpyHostToDevice);

  BENCH_TIME (reps, ms, err,
              verify_kernel<<<g_blocks, g_threads>>> (VLEN, bits, L, dam, ae, as,
                                                    dxm, dxe, dxs, dym, dye, dys,
                                                    dom, doe, dos));
  if (err != cudaSuccess)
    fprintf (stderr, "MPC_mpfr %d bits full-precision kernel failed: %s\n",
             bits, cudaGetErrorString (err));
  else
    {
      char ebuf[64] = "n/a", buf[64] = "n/a";
      cudaMemcpy (hom, dom, Bm, cudaMemcpyDeviceToHost);
      cudaMemcpy (hoe, doe, VLEN * sizeof (long), cudaMemcpyDeviceToHost);
      cudaMemcpy (hos, dos, VLEN * sizeof (int), cudaMemcpyDeviceToHost);
      mpf_t *Yout = (mpf_t *) malloc (VLEN * sizeof (mpf_t));
      for (int i = 0; i < VLEN; ++i)
        { mpf_init2 (Yout[i], REF_PREC (bits));
          limbs_to_mpf (Yout[i], bits, hom + (size_t) i * L, hoe[i], hos[i]); }
      bench_max_relerr (bits, VLEN, R, Yout, ebuf, sizeof ebuf);
      gmp_snprintf (buf, sizeof buf, "%.25Fe", Yout[0]);
      for (int i = 0; i < VLEN; ++i) mpf_clear (Yout[i]);
      free (Yout);
      bench_print_row ("MPC_mpfr", bits, VLEN, bench_stats (ms, reps), g_blocks,
                       g_threads, g_stack_kb, ebuf, buf, L, 64);
    }

  /* --- binary64 in/out kernel (as timed in the submitted manuscript) --- */
  if (bench_env_long ("AXPY_MPFR_DBL", 1))
    {
      size_t Bd = (size_t) VLEN * sizeof (double);
      double *hx = (double *) malloc (Bd), *hy = (double *) malloc (Bd);
      double ad0 = mpf_get_d (a);
      for (int i = 0; i < VLEN; ++i) { hx[i] = mpf_get_d (X[i]); hy[i] = mpf_get_d (Y[i]); }
      double *dx, *dy, *dout;
      cudaMalloc (&dx, Bd); cudaMalloc (&dy, Bd); cudaMalloc (&dout, Bd);
      cudaMemcpy (dx, hx, Bd, cudaMemcpyHostToDevice);
      cudaMemcpy (dy, hy, Bd, cudaMemcpyHostToDevice);
      BENCH_TIME (reps, ms, err,
                  axpy_kernel<<<g_blocks, g_threads>>> (VLEN, bits, ad0, dx, dy, dout));
      if (err != cudaSuccess)
        fprintf (stderr, "MPC_mpfr_dbl %d bits kernel failed: %s\n",
                 bits, cudaGetErrorString (err));
      else
        bench_print_row ("MPC_mpfr_dbl", bits, VLEN, bench_stats (ms, reps), g_blocks,
                         g_threads, g_stack_kb, "n/a", "n/a", L, 64);
      free (hx); free (hy); cudaFree (dx); cudaFree (dy); cudaFree (dout);
    }

  free (ms);
  free (ham); free (hxm); free (hym); free (hom);
  free (hxe); free (hye); free (hoe); free (hxs); free (hys); free (hos);
  cudaFree (dam); cudaFree (dxm); cudaFree (dym); cudaFree (dom);
  cudaFree (dxe); cudaFree (dye); cudaFree (doe);
  cudaFree (dxs); cudaFree (dys); cudaFree (dos);
}

int
main (void)
{
  bench_env_grid (&g_blocks, &g_threads);
  g_stack_kb = bench_env_long ("AXPY_STACK_KB", STACK_KB);
  size_t slab = (size_t) bench_env_long ("AXPY_SLAB_KB", SLAB / 1024) * 1024;
  cudaDeviceSetLimit (cudaLimitMallocHeapSize, (size_t) HEAP_MB * 1024 * 1024);
  cudaDeviceSetLimit (cudaLimitStackSize,      (size_t) g_stack_kb * 1024);

  size_t ntot = (size_t) g_blocks * g_threads;
  if (cudaMalloc (&g_arena, ntot * slab) != cudaSuccess
      || cudaMalloc (&g_atop,  ntot * sizeof (size_t)) != cudaSuccess)
    { fprintf (stderr, "MPC_mpfr: arena allocation failed (%zu threads x %zu B)\n",
               ntot, slab); return 1; }
  cudaMemset (g_atop, 0, ntot * sizeof (size_t));
  mpc_cuda_arena_base = g_arena; mpc_cuda_arena_slab = slab; mpc_cuda_arena_top = g_atop;
#if defined(MPC_CUDA_HAVE_TSTATE) || defined(CU_MPC_CUDA_HAVE_TSTATE)
  mpc_cuda_tstate_install (ntot);       /* per-thread MPFR exponent range/flags */
  fprintf (stderr, "MPC_mpfr: per-thread state installed for %zu threads\n", ntot);
#else
  fprintf (stderr, "MPC_mpfr: library without per-thread state (shared MPFR globals)\n");
#endif
  fprintf (stderr, "MPC_mpfr: launch %d x %d, slab %zu KB, stack %ld KB, heap %d MB\n",
           g_blocks, g_threads, slab / 1024, g_stack_kb, HEAP_MB);
  cudaDeviceSynchronize ();

  const int precs[] = { 128, 256, 512, 1024, 2048, 4096, 8192, 16384 };
  for (int p = 0; p < 8; ++p)
    {
      int bits = precs[p];
      if (!bench_bits_enabled (bits)) continue;
      mpf_set_default_prec (REF_PREC (bits));
      mpf_t a, *X, *Y; mpf_init (a);
      bench_gen_inputs (bits, VLEN, a, &X, &Y);
      mpf_t *Rf = (mpf_t *) malloc (VLEN * sizeof (mpf_t));
      bench_reference (bits, VLEN, a, X, Y, Rf);
      run (bits, a, X, Y, Rf);
      for (int i = 0; i < VLEN; ++i) mpf_clear (Rf[i]);
      free (Rf);
      bench_free_inputs (VLEN, X, Y);
      mpf_clear (a);
    }
#if defined(MPC_CUDA_HAVE_TSTATE) || defined(CU_MPC_CUDA_HAVE_TSTATE)
  mpc_cuda_tstate_uninstall ();
#endif
  cudaFree (g_arena); cudaFree (g_atop);
  return 0;
}
