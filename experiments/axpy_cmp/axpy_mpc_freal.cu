/* axpy_mpc_freal.cu -- real AXPY (y = a*x + y) with MPC_CUDA's fixed-precision
 * fast-path type cu_fp::cu_freal<PB> (register-resident, PB-bit mantissa,
 * arithmetic bit-exact to MPFR RNDN; header-only, no library link).
 *
 *   y_i <- a * x_i + y_i,   i = 0..VLEN-1.
 *
 * Inputs are RANDOM full prec-bit values (shared GMP helper, identical across
 * all four benchmarks).  Each value is built into cu_freal<PB> on the host from
 * its exact double-expansion, uploaded as a POD array, processed on the device,
 * brought back and compared against the GMP reference (REF_PREC bits).  PB is
 * the compile-time mantissa width and exactly matches the target precision.
 *
 * CSV row per precision: see BENCH_CSV_HEADER in bench_common.h.
 */
#include <cstdio>
#include <cstdlib>
#include <gmp.h>
#include "mpc_cuda.cuh"
#include "bench_common.h"
using cu_fp::cu_freal;

#ifndef VLEN
#define VLEN 100000
#endif
#ifndef THREADS
#define THREADS 256
#endif

template <int PB>
__global__ void
axpy_kernel (int n, const cu_freal<PB> *a, const cu_freal<PB> *x,
             const cu_freal<PB> *y, cu_freal<PB> *out)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[0] * x[i] + y[i];
}

/* grid-stride variant (AXPY_GRID=BxT): a fixed number of launched threads
   strides over the n elements -- used for the launched-thread sweep. */
template <int PB>
__global__ void
axpy_kernel_grid (int n, const cu_freal<PB> *a, const cu_freal<PB> *x,
                  const cu_freal<PB> *y, cu_freal<PB> *out)
{
  int stride = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
    out[i] = a[0] * x[i] + y[i];
}

static long g_stack_kb = 0;

/* host: mpf -> cu_freal<PB> via the shared (sign,exp,limbs) layout (exact). */
template <int PB>
static cu_freal<PB> freal_from_mpf (const mpf_t v)
{
  cu_freal<PB> r;
  if (mpf_sgn (v) == 0) { r.set_zero (); return r; }
  uint64_t m[cu_freal<PB>::N]; long e; int s;
  mpf_to_limbs (v, PB, m, &e, &s);
  for (int i = 0; i < cu_freal<PB>::N; ++i) r.m[i] = m[i];
  r.exp = e; r.sign = s;
  return r;
}

/* host: cu_freal<PB> -> mpf via the shared (sign,exp,limbs) layout (exact). */
template <int PB>
static void freal_to_mpf (mpf_t v, const cu_freal<PB> &r)
{
  if (r.is_zero ()) { mpf_set_ui (v, 0); return; }
  uint64_t m[cu_freal<PB>::N];
  for (int i = 0; i < cu_freal<PB>::N; ++i) m[i] = r.m[i];
  limbs_to_mpf (v, PB, m, r.exp, r.sign);
}

template <int PB>
static void
run (int bits, const mpf_t a, mpf_t *X, mpf_t *Y, mpf_t *R)
{
  size_t bytes = (size_t) VLEN * sizeof (cu_freal<PB>);
  cu_freal<PB> *ha = (cu_freal<PB> *) malloc (sizeof (cu_freal<PB>));
  cu_freal<PB> *hx = (cu_freal<PB> *) malloc (bytes);
  cu_freal<PB> *hy = (cu_freal<PB> *) malloc (bytes);
  cu_freal<PB> *ho = (cu_freal<PB> *) malloc (bytes);
  ha[0] = freal_from_mpf<PB> (a);
  for (int i = 0; i < VLEN; ++i)
    { hx[i] = freal_from_mpf<PB> (X[i]); hy[i] = freal_from_mpf<PB> (Y[i]); }

  cu_freal<PB> *da, *dx, *dy, *dout;
  cudaMalloc (&da, sizeof (cu_freal<PB>)); cudaMalloc (&dx, bytes);
  cudaMalloc (&dy, bytes); cudaMalloc (&dout, bytes);
  cudaMemcpy (da, ha, sizeof (cu_freal<PB>), cudaMemcpyHostToDevice);
  cudaMemcpy (dx, hx, bytes, cudaMemcpyHostToDevice);
  cudaMemcpy (dy, hy, bytes, cudaMemcpyHostToDevice);

  int reps = (int) bench_env_long ("AXPY_REPS", 20);
  int threads = (int) bench_env_long ("AXPY_THREADS", THREADS);
  int blocks = (VLEN + threads - 1) / threads;
  int grid = bench_env_grid (&blocks, &threads);
  float *ms = (float *) malloc (reps * sizeof (float));
  cudaError_t err;
  if (grid)
    BENCH_TIME (reps, ms, err,
                axpy_kernel_grid<PB><<<blocks, threads>>> (VLEN, da, dx, dy, dout));
  else
    BENCH_TIME (reps, ms, err,
                axpy_kernel<PB><<<blocks, threads>>> (VLEN, da, dx, dy, dout));

  if (err != cudaSuccess)
    fprintf (stderr, "MPC_freal %d bits kernel failed: %s\n", bits, cudaGetErrorString (err));
  else
    {
      cudaMemcpy (ho, dout, bytes, cudaMemcpyDeviceToHost);
      mpf_t *Yout = (mpf_t *) malloc (VLEN * sizeof (mpf_t));
      for (int i = 0; i < VLEN; ++i)
        { mpf_init2 (Yout[i], REF_PREC (bits)); freal_to_mpf<PB> (Yout[i], ho[i]); }
      char ebuf[64], buf[64];
      bench_max_relerr (bits, VLEN, R, Yout, ebuf, sizeof ebuf);
      gmp_snprintf (buf, sizeof buf, "%.25Fe", Yout[0]);
      bench_print_row (grid ? "MPC_freal_grid" : "MPC_freal", bits, VLEN,
                       bench_stats (ms, reps), blocks, threads, g_stack_kb,
                       ebuf, buf, cu_freal<PB>::N, 64);
      for (int i = 0; i < VLEN; ++i) mpf_clear (Yout[i]);
      free (Yout);
    }

  free (ms);
  free (ha); free (hx); free (hy); free (ho);
  cudaFree (da); cudaFree (dx); cudaFree (dy); cudaFree (dout);
}

template <int PB>
static void
gen_run (int bits)
{
  if (!bench_bits_enabled (bits)) return;
  mpf_set_default_prec (REF_PREC (bits));
  mpf_t a, *X, *Y; mpf_init (a);
  bench_gen_inputs (bits, VLEN, a, &X, &Y);
  mpf_t *R = (mpf_t *) malloc (VLEN * sizeof (mpf_t));
  bench_reference (bits, VLEN, a, X, Y, R);
  run<PB> (bits, a, X, Y, R);
  for (int i = 0; i < VLEN; ++i) mpf_clear (R[i]);
  free (R);
  bench_free_inputs (VLEN, X, Y);
  mpf_clear (a);
}

int
main (void)
{
  g_stack_kb = bench_env_long ("AXPY_STACK_KB", 256);   /* 256 KB as in the submitted runs */
  if (g_stack_kb > 0)
    cudaDeviceSetLimit (cudaLimitStackSize, (size_t) g_stack_kb * 1024);
  gen_run<128>   (  128);
  gen_run<256>   (  256);
  gen_run<512>   (  512);
  gen_run<1024>  ( 1024);
  gen_run<2048>  ( 2048);
  gen_run<4096>  ( 4096);
  gen_run<8192>  ( 8192);
  gen_run<16384> (16384);
  return 0;
}
