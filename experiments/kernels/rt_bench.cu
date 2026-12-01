/* rt_bench.cu -- benchmarks of the run-time-precision layer (cu_mpfr/cu_mpc).
 *
 * Differences from the demos shipped with mpc_cuda (which produced the numbers
 * of the submitted manuscript):
 *   - operands are random and use the full significand (the demos converted
 *     binary64 values with cu_mpfr_set_d inside the kernel);
 *   - operands enter and results leave as exact (sign, exponent, limbs) through
 *     the MPFR custom interface, and every GPU result is compared bit by bit
 *     with the system MPFR/MPC result of the same operations in the same order;
 *   - every GPU time is measured REPS times after a warm-up launch and reported
 *     as mean / sample standard deviation / minimum / median;
 *   - CPU baselines: the system GMP/MPFR/MPC (1 thread and all cores) and the
 *     host path of mpc_cuda (same converted sources; 1 thread and all cores);
 *   - the per-thread MPFR state (mpc_cuda_tstate_install) is on unless stated.
 *
 * Usage: rt_bench <suite> [key=value ...]
 *   suites: elem linalg arena slab threads tstate
 *   keys  : machine=<name> csv=<file> prec=<bits> reps=<n> cpureps=<n> hostpath=<0|1>
 * CSV columns: see CSV_HEADER.
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#include <omp.h>
typedef long int gmp_randstate_t[1];
#include "mpc_cuda.cuh"
#include "rt_common.h"

#define CSV_HEADER "machine,suite,kernel,impl,prec,n,blocks,threads_per_block,active_threads,slab_bytes,arena,tstate,cpu_threads,reps,mean_ms,std_ms,min_ms,median_ms,mismatch,arena_peak_bytes"

/* ------------------------------------------------------------------ views */
__host__ __device__ static inline void
wrap (cu_mpfr_ptr x, rvec v, size_t i, int prec)
{
  int s = v.s[i];
  cu_mpfr_custom_init_set (x, s == 0 ? CU_MPFR_ZERO_KIND
                              : s < 0 ? -CU_MPFR_REGULAR_KIND : CU_MPFR_REGULAR_KIND,
                           v.e[i], prec, (cu_mp_limb_t *) (v.m + i * v.L));
}
__host__ __device__ static inline void
wrap_zero (cu_mpfr_ptr x, rvec v, size_t i, int prec)
{
  cu_mpfr_custom_init_set (x, CU_MPFR_ZERO_KIND, 0, prec, (cu_mp_limb_t *) (v.m + i * v.L));
}
__host__ __device__ static inline void
fin (cu_mpfr_srcptr x, rvec v, size_t i)
{
  v.s[i] = cu_mpfr_zero_p (x) ? 0 : (cu_mpfr_sgn (x) < 0 ? -1 : 1);
  v.e[i] = cu_mpfr_regular_p (x) ? cu_mpfr_get_exp (x) : 0;
}
__host__ __device__ static inline void
put (cu_mpfr_srcptr x, rvec v, size_t i)
{
  uint64_t *d = v.m + i * v.L;
  if (cu_mpfr_regular_p (x))
    {
      const cu_mp_limb_t *sp = (const cu_mp_limb_t *) cu_mpfr_custom_get_significand (x);
      for (int k = 0; k < v.L; ++k) d[k] = sp[k];
    }
  else
    for (int k = 0; k < v.L; ++k) d[k] = 0;
  fin (x, v, i);
}
__host__ __device__ static inline void
arena_item_reset (void)
{
#ifdef __CUDA_ARCH__
  mpc_cuda_arena_reset ();
#endif
}

/* ------------------------------------------------- work items (host+device) */
__host__ __device__ static void
elem_real (int fid, int prec, rvec x, rvec r, size_t i)
{
  cu_mpfr_t a, y;
  wrap (a, x, i, prec);
  cu_mpfr_init2 (y, prec);
  switch (fid)
    {
    case RF_SQRT:  cu_mpfr_sqrt (y, a, CU_MPFR_RNDN); break;
    case RF_CBRT:  cu_mpfr_cbrt (y, a, CU_MPFR_RNDN); break;
    case RF_EXP:   cu_mpfr_exp (y, a, CU_MPFR_RNDN); break;
    case RF_EXPM1: cu_mpfr_expm1 (y, a, CU_MPFR_RNDN); break;
    case RF_LOG:   cu_mpfr_log (y, a, CU_MPFR_RNDN); break;
    case RF_LOG1P: cu_mpfr_log1p (y, a, CU_MPFR_RNDN); break;
    case RF_SIN:   cu_mpfr_sin (y, a, CU_MPFR_RNDN); break;
    case RF_COS:   cu_mpfr_cos (y, a, CU_MPFR_RNDN); break;
    case RF_TAN:   cu_mpfr_tan (y, a, CU_MPFR_RNDN); break;
    case RF_ATAN:  cu_mpfr_atan (y, a, CU_MPFR_RNDN); break;
    case RF_SINH:  cu_mpfr_sinh (y, a, CU_MPFR_RNDN); break;
    default:       cu_mpfr_cosh (y, a, CU_MPFR_RNDN); break;
    }
  put (y, r, i);
  cu_mpfr_clear (y);
}

__host__ __device__ static void
elem_cplx (int fid, int prec, rvec xr, rvec xi, rvec rr, rvec ri, size_t i)
{
  cu_mpc_t a, y;
  wrap (cu_mpc_realref (a), xr, i, prec); wrap (cu_mpc_imagref (a), xi, i, prec);
  cu_mpc_init2 (y, prec);
  switch (fid)
    {
    case CF_SQR:  cu_mpc_sqr (y, a, CU_MPC_RNDNN); break;
    case CF_SQRT: cu_mpc_sqrt (y, a, CU_MPC_RNDNN); break;
    case CF_EXP:  cu_mpc_exp (y, a, CU_MPC_RNDNN); break;
    case CF_LOG:  cu_mpc_log (y, a, CU_MPC_RNDNN); break;
    case CF_SIN:  cu_mpc_sin (y, a, CU_MPC_RNDNN); break;
    case CF_COS:  cu_mpc_cos (y, a, CU_MPC_RNDNN); break;
    case CF_TAN:  cu_mpc_tan (y, a, CU_MPC_RNDNN); break;
    case CF_SINH: cu_mpc_sinh (y, a, CU_MPC_RNDNN); break;
    case CF_COSH: cu_mpc_cosh (y, a, CU_MPC_RNDNN); break;
    case CF_ASIN: cu_mpc_asin (y, a, CU_MPC_RNDNN); break;
    case CF_ACOS: cu_mpc_acos (y, a, CU_MPC_RNDNN); break;
    default:      cu_mpc_atan (y, a, CU_MPC_RNDNN); break;
    }
  put (cu_mpc_realref (y), rr, i); put (cu_mpc_imagref (y), ri, i);
  cu_mpc_clear (y);
}

__host__ __device__ static void
axpy_real (int prec, rvec a, rvec x, rvec y, rvec o, size_t i)
{
  cu_mpfr_t ma, mx, my, mo, t;
  wrap (ma, a, 0, prec); wrap (mx, x, i, prec); wrap (my, y, i, prec);
  wrap_zero (mo, o, i, prec);
  cu_mpfr_init2 (t, prec);
  cu_mpfr_mul (t, ma, mx, CU_MPFR_RNDN);
  cu_mpfr_add (mo, t, my, CU_MPFR_RNDN);
  fin (mo, o, i);
  cu_mpfr_clear (t);
}

__host__ __device__ static void
axpy_cplx (int prec, rvec ar, rvec ai, rvec xr, rvec xi, rvec yr, rvec yi,
           rvec outr, rvec outi, size_t i)
{
  cu_mpc_t a, x, y, o, t;
  wrap (cu_mpc_realref (a), ar, 0, prec); wrap (cu_mpc_imagref (a), ai, 0, prec);
  wrap (cu_mpc_realref (x), xr, i, prec); wrap (cu_mpc_imagref (x), xi, i, prec);
  wrap (cu_mpc_realref (y), yr, i, prec); wrap (cu_mpc_imagref (y), yi, i, prec);
  wrap_zero (cu_mpc_realref (o), outr, i, prec); wrap_zero (cu_mpc_imagref (o), outi, i, prec);
  cu_mpc_init2 (t, prec);
  cu_mpc_mul (t, a, x, CU_MPC_RNDNN);
  cu_mpc_add (o, t, y, CU_MPC_RNDNN);
  fin (cu_mpc_realref (o), outr, i); fin (cu_mpc_imagref (o), outi, i);
  cu_mpc_clear (t);
}

/* acc += sum_{j = j0, j0+js, ... < n} P[pb + j*ps] * Q[qb + j*qs]  (in this order) */
__host__ __device__ static void
chain_real (int prec, cu_mpfr_ptr acc, rvec P, size_t pb, size_t ps,
            rvec Q, size_t qb, size_t qs, int j0, int n, int js)
{
  cu_mpfr_t a, b, t;
#ifndef __CUDA_ARCH__
  cu_mpfr_init2 (t, prec);
#endif
  for (int j = j0; j < n; j += js)
    {
#ifdef __CUDA_ARCH__
      mpc_cuda_arena_reset ();          /* the arena holds one multiply-add */
      cu_mpfr_init2 (t, prec);
#endif
      wrap (a, P, pb + (size_t) j * ps, prec); wrap (b, Q, qb + (size_t) j * qs, prec);
      cu_mpfr_mul (t, a, b, CU_MPFR_RNDN);
      cu_mpfr_add (acc, acc, t, CU_MPFR_RNDN);
    }
#ifndef __CUDA_ARCH__
  cu_mpfr_clear (t);
#endif
}

__host__ __device__ static void
chain_cplx (int prec, cu_mpc_ptr acc, rvec Pr, rvec Pi, size_t pb, size_t ps,
            rvec Qr, rvec Qi, size_t qb, size_t qs, int j0, int n, int js)
{
  cu_mpc_t a, b, t;
#ifndef __CUDA_ARCH__
  cu_mpc_init2 (t, prec);
#endif
  for (int j = j0; j < n; j += js)
    {
#ifdef __CUDA_ARCH__
      mpc_cuda_arena_reset ();
      cu_mpc_init2 (t, prec);
#endif
      size_t p = pb + (size_t) j * ps, q = qb + (size_t) j * qs;
      wrap (cu_mpc_realref (a), Pr, p, prec); wrap (cu_mpc_imagref (a), Pi, p, prec);
      wrap (cu_mpc_realref (b), Qr, q, prec); wrap (cu_mpc_imagref (b), Qi, q, prec);
      cu_mpc_mul (t, a, b, CU_MPC_RNDNN);
      cu_mpc_add (acc, acc, t, CU_MPC_RNDNN);
    }
#ifndef __CUDA_ARCH__
  cu_mpc_clear (t);
#endif
}

/* ---------------------------------------------------------------- kernels */
__global__ void
k_elem_real (int fid, int prec, int n, rvec x, rvec r)
{
  int st = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += st)
    { mpc_cuda_arena_reset (); elem_real (fid, prec, x, r, i); }
}
__global__ void
k_elem_cplx (int fid, int prec, int n, rvec xr, rvec xi, rvec rr, rvec ri)
{
  int st = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += st)
    { mpc_cuda_arena_reset (); elem_cplx (fid, prec, xr, xi, rr, ri, i); }
}
__global__ void
k_axpy_real (int prec, int n, rvec a, rvec x, rvec y, rvec o)
{
  int st = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += st)
    { mpc_cuda_arena_reset (); axpy_real (prec, a, x, y, o, i); }
}
__global__ void
k_axpy_cplx (int prec, int n, rvec ar, rvec ai, rvec xr, rvec xi, rvec yr, rvec yi,
             rvec outr, rvec outi)
{
  int st = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += st)
    { mpc_cuda_arena_reset (); axpy_cplx (prec, ar, ai, xr, xi, yr, yi, outr, outi, i); }
}

/* y = A x, one THREAD per row: a sequential inner product of length n */
__global__ void
k_matvec_real_row (int prec, int n, rvec A, rvec x, rvec y)
{
  int st = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += st)
    {
      cu_mpfr_t acc; wrap_zero (acc, y, i, prec);
      chain_real (prec, acc, A, (size_t) i * n, 1, x, 0, 1, 0, n, 1);
      fin (acc, y, i);
    }
}
__global__ void
k_matvec_cplx_row (int prec, int n, rvec Ar, rvec Ai, rvec xr, rvec xi, rvec yr, rvec yi)
{
  int st = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += st)
    {
      cu_mpc_t acc;
      wrap_zero (cu_mpc_realref (acc), yr, i, prec); wrap_zero (cu_mpc_imagref (acc), yi, i, prec);
      chain_cplx (prec, acc, Ar, Ai, (size_t) i * n, 1, xr, xi, 0, 1, 0, n, 1);
      fin (cu_mpc_realref (acc), yr, i); fin (cu_mpc_imagref (acc), yi, i);
    }
}

/* y = A x, one BLOCK per row: thread s of the block accumulates the terms
   j = s, s+B, s+2B, ... into its partial sum (stored in P, one slot per
   launched thread), then the B partial sums are added pairwise in a tree. */
__global__ void
k_matvec_real_blk (int prec, int n, rvec A, rvec x, rvec y, rvec P)
{
  int B = blockDim.x, s = threadIdx.x;
  size_t me = (size_t) blockIdx.x * B + s;
  for (int i = blockIdx.x; i < n; i += gridDim.x)
    {
      cu_mpfr_t acc, peer; wrap_zero (acc, P, me, prec);
      chain_real (prec, acc, A, (size_t) i * n, 1, x, 0, 1, s, n, B);
      fin (acc, P, me);
      __syncthreads ();
      for (int st = B / 2; st >= 1; st /= 2)
        {
          if (s < st)
            {
              mpc_cuda_arena_reset ();
              wrap (acc, P, me, prec); wrap (peer, P, me + st, prec);
              cu_mpfr_add (acc, acc, peer, CU_MPFR_RNDN);
              fin (acc, P, me);
            }
          __syncthreads ();
        }
      if (s == 0)
        {
          for (int k = 0; k < y.L; ++k) y.m[(size_t) i * y.L + k] = P.m[me * P.L + k];
          y.e[i] = P.e[me]; y.s[i] = P.s[me];
        }
      __syncthreads ();
    }
}
__global__ void
k_matvec_cplx_blk (int prec, int n, rvec Ar, rvec Ai, rvec xr, rvec xi, rvec yr, rvec yi,
                   rvec Pr, rvec Pi)
{
  int B = blockDim.x, s = threadIdx.x;
  size_t me = (size_t) blockIdx.x * B + s;
  for (int i = blockIdx.x; i < n; i += gridDim.x)
    {
      cu_mpc_t acc, peer;
      wrap_zero (cu_mpc_realref (acc), Pr, me, prec); wrap_zero (cu_mpc_imagref (acc), Pi, me, prec);
      chain_cplx (prec, acc, Ar, Ai, (size_t) i * n, 1, xr, xi, 0, 1, s, n, B);
      fin (cu_mpc_realref (acc), Pr, me); fin (cu_mpc_imagref (acc), Pi, me);
      __syncthreads ();
      for (int st = B / 2; st >= 1; st /= 2)
        {
          if (s < st)
            {
              mpc_cuda_arena_reset ();
              wrap (cu_mpc_realref (acc), Pr, me, prec); wrap (cu_mpc_imagref (acc), Pi, me, prec);
              wrap (cu_mpc_realref (peer), Pr, me + st, prec); wrap (cu_mpc_imagref (peer), Pi, me + st, prec);
              cu_mpc_add (acc, acc, peer, CU_MPC_RNDNN);
              fin (cu_mpc_realref (acc), Pr, me); fin (cu_mpc_imagref (acc), Pi, me);
            }
          __syncthreads ();
        }
      if (s == 0)
        {
          for (int k = 0; k < yr.L; ++k)
            {
              yr.m[(size_t) i * yr.L + k] = Pr.m[me * Pr.L + k];
              yi.m[(size_t) i * yi.L + k] = Pi.m[me * Pi.L + k];
            }
          yr.e[i] = Pr.e[me]; yr.s[i] = Pr.s[me]; yi.e[i] = Pi.e[me]; yi.s[i] = Pi.s[me];
        }
      __syncthreads ();
    }
}

/* C = A B, one thread per element of C */
__global__ void
k_matmul_real (int prec, int n, rvec A, rvec Bm, rvec C)
{
  int st = gridDim.x * blockDim.x;
  for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n * n; e += st)
    {
      int i = e / n, j = e % n;
      cu_mpfr_t acc; wrap_zero (acc, C, e, prec);
      chain_real (prec, acc, A, (size_t) i * n, 1, Bm, j, n, 0, n, 1);
      fin (acc, C, e);
    }
}
__global__ void
k_matmul_cplx (int prec, int n, rvec Ar, rvec Ai, rvec Br, rvec Bi, rvec Cr, rvec Ci)
{
  int st = gridDim.x * blockDim.x;
  for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n * n; e += st)
    {
      int i = e / n, j = e % n;
      cu_mpc_t acc;
      wrap_zero (cu_mpc_realref (acc), Cr, e, prec); wrap_zero (cu_mpc_imagref (acc), Ci, e, prec);
      chain_cplx (prec, acc, Ar, Ai, (size_t) i * n, 1, Br, Bi, j, n, 0, n, 1);
      fin (cu_mpc_realref (acc), Cr, e); fin (cu_mpc_imagref (acc), Ci, e);
    }
}

/* ------------------------------------------------------------ host helpers */
struct Vec {            /* host buffer + device mirror */
  rvec h, d; size_t n;
  Vec () : n (0) { h.m = d.m = 0; }
  void alloc (size_t n_, int prec)
  {
    n = n_; h.L = d.L = (prec + 63) / 64;
    h.m = (uint64_t *) calloc (n * h.L, 8); h.e = (long *) calloc (n, sizeof (long));
    h.s = (int *) calloc (n, sizeof (int));
    cudaMalloc (&d.m, n * d.L * 8); cudaMalloc (&d.e, n * sizeof (long));
    cudaMalloc (&d.s, n * sizeof (int));
    cudaMemset (d.m, 0, n * d.L * 8); cudaMemset (d.e, 0, n * sizeof (long));
    cudaMemset (d.s, 0, n * sizeof (int));
  }
  void up ()
  {
    cudaMemcpy (d.m, h.m, n * h.L * 8, cudaMemcpyHostToDevice);
    cudaMemcpy (d.e, h.e, n * sizeof (long), cudaMemcpyHostToDevice);
    cudaMemcpy (d.s, h.s, n * sizeof (int), cudaMemcpyHostToDevice);
  }
  void down ()
  {
    cudaMemcpy (h.m, d.m, n * h.L * 8, cudaMemcpyDeviceToHost);
    cudaMemcpy (h.e, d.e, n * sizeof (long), cudaMemcpyDeviceToHost);
    cudaMemcpy (h.s, d.s, n * sizeof (int), cudaMemcpyDeviceToHost);
  }
  void release ()
  {
    if (!h.m) return;
    free (h.m); free (h.e); free (h.s); cudaFree (d.m); cudaFree (d.e); cudaFree (d.s);
    h.m = d.m = 0;
  }
};

static long
count_diff (rvec a, rvec b, size_t n)
{
  long bad = 0;
  for (size_t i = 0; i < n; ++i)
    {
      bool same = a.s[i] == b.s[i];
      if (same && a.s[i] != 0)
        same = a.e[i] == b.e[i] && memcmp (a.m + i * a.L, b.m + i * b.L, (size_t) a.L * 8) == 0;
      bad += !same;
    }
  return bad;
}

struct St { double mean, sd, mn, med; int reps; };
static St
stats (std::vector<double> v)
{
  St s; s.reps = (int) v.size (); double sum = 0;
  for (double x : v) sum += x;
  s.mean = sum / v.size (); double q = 0;
  for (double x : v) q += (x - s.mean) * (x - s.mean);
  s.sd = v.size () > 1 ? sqrt (q / (v.size () - 1)) : 0;
  std::sort (v.begin (), v.end ());
  s.mn = v[0];
  s.med = v.size () % 2 ? v[v.size () / 2] : 0.5 * (v[v.size () / 2 - 1] + v[v.size () / 2]);
  return s;
}
static double
now_ms ()
{
  using namespace std::chrono;
  return duration<double, std::milli> (steady_clock::now ().time_since_epoch ()).count ();
}

/* ---- arena / thread state ---- */
static char *g_arena; static size_t *g_top; static size_t g_nthr, g_slab;
static int g_tstate = 1;

static void
launch_setup (size_t nthreads, size_t slab)   /* slab == 0: device malloc only */
{
  if (g_arena) { cudaFree (g_arena); g_arena = 0; }
  if (g_top) { cudaFree (g_top); g_top = 0; }
  g_nthr = nthreads; g_slab = slab;
  mpc_cuda_arena_base = 0; mpc_cuda_arena_slab = 0; mpc_cuda_arena_top = 0;
  if (slab)
    {
      if (cudaMalloc (&g_arena, nthreads * slab) != cudaSuccess
          || cudaMalloc (&g_top, nthreads * sizeof (size_t)) != cudaSuccess)
        { fprintf (stderr, "arena allocation failed (%zu x %zu bytes)\n", nthreads, slab); exit (1); }
      cudaMemset (g_top, 0, nthreads * sizeof (size_t));
      mpc_cuda_arena_base = g_arena; mpc_cuda_arena_slab = slab; mpc_cuda_arena_top = g_top;
    }
  if (g_tstate) { if (mpc_cuda_tstate_install (nthreads) != 0) { fprintf (stderr, "tstate install failed\n"); exit (1); } }
  else mpc_cuda_tstate_uninstall ();
  cudaDeviceSynchronize ();
}
static size_t
arena_peak ()        /* largest per-thread offset left by the last kernel */
{
  if (!g_top) return 0;
  std::vector<size_t> t (g_nthr);
  cudaMemcpy (t.data (), g_top, g_nthr * sizeof (size_t), cudaMemcpyDeviceToHost);
  return *std::max_element (t.begin (), t.end ());
}

template <class F> static St
time_gpu (int reps, F launch)
{
  cudaEvent_t e0, e1; cudaEventCreate (&e0); cudaEventCreate (&e1);
  std::vector<double> ms;
  launch ();                                   /* warm-up */
  if (cudaDeviceSynchronize () != cudaSuccess)
    { fprintf (stderr, "kernel failed: %s\n", cudaGetErrorString (cudaGetLastError ())); exit (1); }
  for (int r = 0; r < reps; ++r)
    {
      float f = 0;
      cudaEventRecord (e0); launch (); cudaEventRecord (e1);
      cudaError_t e = cudaDeviceSynchronize ();
      if (e != cudaSuccess) { fprintf (stderr, "kernel failed: %s\n", cudaGetErrorString (e)); exit (1); }
      cudaEventElapsedTime (&f, e0, e1); ms.push_back (f);
    }
  cudaEventDestroy (e0); cudaEventDestroy (e1);
  return stats (ms);
}
template <class F> static St
time_cpu (int reps, F run)      /* run() returns ms */
{
  std::vector<double> ms;
  for (int r = 0; r < reps; ++r) ms.push_back (run ());
  return stats (ms);
}

/* ---- output ---- */
static FILE *g_csv; static std::string g_machine = "unknown", g_suite;
static void
emit (const char *kernel, const char *impl, int prec, long n, int blocks, int tpb, long active,
      size_t slab, const char *arena, int cpu_threads, St s, long mism, long peak)
{
  char line[640];
  snprintf (line, sizeof line, "%s,%s,%s,%s,%d,%ld,%d,%d,%ld,%zu,%s,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%ld,%ld",
            g_machine.c_str (), g_suite.c_str (), kernel, impl, prec, n, blocks, tpb, active, slab,
            arena, g_tstate, cpu_threads, s.reps, s.mean, s.sd, s.mn, s.med, mism, peak);
  printf ("%s\n", line); fflush (stdout);
  if (g_csv) { fprintf (g_csv, "%s\n", line); fflush (g_csv); }
}
static long imin (long a, long b) { return a < b ? a : b; }

static const char *RFN[RF_COUNT] = { "sqrt", "cbrt", "exp", "expm1", "log", "log1p", "sin",
                                     "cos", "tan", "atan", "sinh", "cosh" };
static const char *CFN[CF_COUNT] = { "sqr", "sqrt", "exp", "log", "sin", "cos", "tan", "sinh",
                                     "cosh", "asin", "acos", "atan" };

static int g_reps = 10, g_cpureps = 3, g_hostpath = 1, g_ncpu = 1;

/* peak arena use of one work item, measured with a slab large enough to hold it */
template <class F> static size_t
probe_peak (size_t big_slab, F launch_probe)
{
  launch_setup (256, big_slab);
  launch_probe ();
  if (cudaDeviceSynchronize () != cudaSuccess) { fprintf (stderr, "probe kernel failed\n"); exit (1); }
  return arena_peak ();
}

/* ======================================================= suite: elem ===== */
static void
suite_elem (int prec, int only_fid)
{
  const int N = 4096, BLK = 256, TPB = 32;
  Vec x, xi, r, ri, ref, refi, hp, hpi;
  x.alloc (N, prec); xi.alloc (N, prec); r.alloc (N, prec); ri.alloc (N, prec);
  ref.alloc (N, prec); refi.alloc (N, prec); hp.alloc (N, prec); hpi.alloc (N, prec);
  sys_gen_uniform (x.h, N, prec, 0.5, 1.5, 101); x.up ();
  sys_gen_uniform (xi.h, N, prec, 0.3, 0.8, 102); xi.up ();

  for (int f = 0; f < RF_COUNT; ++f)
    {
      if (only_fid >= 0 && f != only_fid) continue;
      char name[32]; snprintf (name, sizeof name, "real_%s", RFN[f]);
      size_t peak = probe_peak ((size_t) 16 << 20, [&] { k_elem_real<<<4, 64>>> (f, prec, 256, x.d, r.d); });
      size_t slab = (size_t) 1 << 20;
      launch_setup ((size_t) BLK * TPB, slab);
      St g = time_gpu (g_reps, [&] { k_elem_real<<<BLK, TPB>>> (f, prec, N, x.d, r.d); });
      r.down ();
      sys_elem_real (f, prec, N, x.h, ref.h, g_ncpu);
      long bad = count_diff (r.h, ref.h, N);
      emit (name, "gpu", prec, N, BLK, TPB, imin (N, BLK * TPB), slab, "arena", 0, g, bad, (long) peak);
      emit (name, "sys1", prec, N, 0, 0, 0, 0, "-", 1,
            time_cpu (g_cpureps, [&] { return sys_elem_real (f, prec, N, x.h, ref.h, 1); }), 0, 0);
      emit (name, "sysN", prec, N, 0, 0, 0, 0, "-", g_ncpu,
            time_cpu (g_cpureps, [&] { return sys_elem_real (f, prec, N, x.h, ref.h, g_ncpu); }), 0, 0);
      if (g_hostpath)
        {
          St h1 = time_cpu (1, [&] { double t0 = now_ms ();
                                     for (int i = 0; i < N; ++i) elem_real (f, prec, x.h, hp.h, i);
                                     return now_ms () - t0; });
          emit (name, "host1", prec, N, 0, 0, 0, 0, "-", 1, h1, count_diff (hp.h, ref.h, N), 0);
          rvec xh = x.h, hh = hp.h;
          St hn = time_cpu (1, [&] { double t0 = now_ms ();
#pragma omp parallel for schedule(static) num_threads(g_ncpu)
                                     for (int i = 0; i < N; ++i) elem_real (f, prec, xh, hh, i);
                                     return now_ms () - t0; });
          emit (name, "hostN", prec, N, 0, 0, 0, 0, "-", g_ncpu, hn, count_diff (hp.h, ref.h, N), 0);
        }
    }
  for (int f = 0; f < CF_COUNT; ++f)
    {
      if (only_fid >= 0) continue;
      char name[32]; snprintf (name, sizeof name, "cplx_%s", CFN[f]);
      size_t peak = probe_peak ((size_t) 32 << 20, [&] { k_elem_cplx<<<4, 64>>> (f, prec, 256, x.d, xi.d, r.d, ri.d); });
      size_t slab = (size_t) 2 << 20;
      launch_setup ((size_t) BLK * TPB, slab);
      St g = time_gpu (g_reps, [&] { k_elem_cplx<<<BLK, TPB>>> (f, prec, N, x.d, xi.d, r.d, ri.d); });
      r.down (); ri.down ();
      sys_elem_cplx (f, prec, N, x.h, xi.h, ref.h, refi.h, g_ncpu);
      long bad = count_diff (r.h, ref.h, N) + count_diff (ri.h, refi.h, N);
      emit (name, "gpu", prec, N, BLK, TPB, imin (N, BLK * TPB), slab, "arena", 0, g, bad, (long) peak);
      emit (name, "sys1", prec, N, 0, 0, 0, 0, "-", 1,
            time_cpu (g_cpureps, [&] { return sys_elem_cplx (f, prec, N, x.h, xi.h, ref.h, refi.h, 1); }), 0, 0);
      emit (name, "sysN", prec, N, 0, 0, 0, 0, "-", g_ncpu,
            time_cpu (g_cpureps, [&] { return sys_elem_cplx (f, prec, N, x.h, xi.h, ref.h, refi.h, g_ncpu); }), 0, 0);
      if (g_hostpath)
        {
          St h1 = time_cpu (1, [&] { double t0 = now_ms ();
                                     for (int i = 0; i < N; ++i) elem_cplx (f, prec, x.h, xi.h, hp.h, hpi.h, i);
                                     return now_ms () - t0; });
          emit (name, "host1", prec, N, 0, 0, 0, 0, "-", 1, h1,
                count_diff (hp.h, ref.h, N) + count_diff (hpi.h, refi.h, N), 0);
          rvec a = x.h, b = xi.h, c = hp.h, d = hpi.h;
          St hn = time_cpu (1, [&] { double t0 = now_ms ();
#pragma omp parallel for schedule(static) num_threads(g_ncpu)
                                     for (int i = 0; i < N; ++i) elem_cplx (f, prec, a, b, c, d, i);
                                     return now_ms () - t0; });
          emit (name, "hostN", prec, N, 0, 0, 0, 0, "-", g_ncpu, hn,
                count_diff (hp.h, ref.h, N) + count_diff (hpi.h, refi.h, N), 0);
        }
    }
}

/* ===================================================== AXPY building block */
struct AxpyData {
  int prec, n; Vec a, ai, x, xi, y, yi, o, oi, ref, refi, hp, hpi;
  void init (int prec_, int n_)
  {
    prec = prec_; n = n_;
    a.alloc (1, prec); ai.alloc (1, prec);
    Vec *vs[] = { &x, &xi, &y, &yi, &o, &oi, &ref, &refi, &hp, &hpi };
    for (Vec *v : vs) v->alloc (n, prec);
    sys_gen_uniform (a.h, 1, prec, 0, 1, 11); sys_gen_uniform (ai.h, 1, prec, 0, 1, 12);
    sys_gen_uniform (x.h, n, prec, 0, 1, 13); sys_gen_uniform (xi.h, n, prec, 0, 1, 14);
    sys_gen_uniform (y.h, n, prec, 0, 1, 15); sys_gen_uniform (yi.h, n, prec, 0, 1, 16);
    a.up (); ai.up (); x.up (); xi.up (); y.up (); yi.up ();
    sys_axpy_real (prec, n, a.h, x.h, y.h, ref.h, g_ncpu);
  }
  void fini ()
  {
    Vec *vs[] = { &a, &ai, &x, &xi, &y, &yi, &o, &oi, &ref, &refi, &hp, &hpi };
    for (Vec *v : vs) v->release ();
  }
  St gpu_real (int blk, int tpb, long *bad)
  {
    St g = time_gpu (g_reps, [&] { k_axpy_real<<<blk, tpb>>> (prec, n, a.d, x.d, y.d, o.d); });
    o.down (); sys_axpy_real (prec, n, a.h, x.h, y.h, ref.h, g_ncpu);
    *bad = count_diff (o.h, ref.h, n); return g;
  }
  St gpu_cplx (int blk, int tpb, long *bad)
  {
    St g = time_gpu (g_reps, [&] { k_axpy_cplx<<<blk, tpb>>> (prec, n, a.d, ai.d, x.d, xi.d, y.d, yi.d, o.d, oi.d); });
    o.down (); oi.down ();
    sys_axpy_cplx (prec, n, a.h, ai.h, x.h, xi.h, y.h, yi.h, ref.h, refi.h, g_ncpu);
    *bad = count_diff (o.h, ref.h, n) + count_diff (oi.h, refi.h, n); return g;
  }
  size_t peak_real ()
  { return probe_peak ((size_t) 4 << 20, [&] { k_axpy_real<<<4, 64>>> (prec, 256, a.d, x.d, y.d, o.d); }); }
  size_t peak_cplx ()
  { return probe_peak ((size_t) 8 << 20, [&] { k_axpy_cplx<<<4, 64>>> (prec, 256, a.d, ai.d, x.d, xi.d, y.d, yi.d, o.d, oi.d); }); }
};

static void
cpu_axpy_rows (AxpyData &D, const char *kr, const char *kc)
{
  int prec = D.prec, n = D.n;
  emit (kr, "sys1", prec, n, 0, 0, 0, 0, "-", 1,
        time_cpu (g_cpureps, [&] { return sys_axpy_real (prec, n, D.a.h, D.x.h, D.y.h, D.ref.h, 1); }), 0, 0);
  emit (kr, "sysN", prec, n, 0, 0, 0, 0, "-", g_ncpu,
        time_cpu (g_cpureps, [&] { return sys_axpy_real (prec, n, D.a.h, D.x.h, D.y.h, D.ref.h, g_ncpu); }), 0, 0);
  emit (kc, "sys1", prec, n, 0, 0, 0, 0, "-", 1,
        time_cpu (g_cpureps, [&] { return sys_axpy_cplx (prec, n, D.a.h, D.ai.h, D.x.h, D.xi.h, D.y.h, D.yi.h, D.ref.h, D.refi.h, 1); }), 0, 0);
  emit (kc, "sysN", prec, n, 0, 0, 0, 0, "-", g_ncpu,
        time_cpu (g_cpureps, [&] { return sys_axpy_cplx (prec, n, D.a.h, D.ai.h, D.x.h, D.xi.h, D.y.h, D.yi.h, D.ref.h, D.refi.h, g_ncpu); }), 0, 0);
  if (!g_hostpath) return;
  rvec a = D.a.h, ai = D.ai.h, x = D.x.h, xi = D.xi.h, y = D.y.h, yi = D.yi.h, h = D.hp.h, hi = D.hpi.h;
  for (int nt : { 1, g_ncpu })
    {
      St s = time_cpu (g_cpureps, [&] { double t0 = now_ms ();
#pragma omp parallel for schedule(static) num_threads(nt)
                                         for (int i = 0; i < n; ++i) axpy_real (prec, a, x, y, h, i);
                                         return now_ms () - t0; });
      sys_axpy_real (prec, n, a, x, y, D.ref.h, g_ncpu);
      emit (kr, nt == 1 ? "host1" : "hostN", prec, n, 0, 0, 0, 0, "-", nt, s, count_diff (h, D.ref.h, n), 0);
      if (nt == g_ncpu && g_ncpu == 1) break;
    }
  for (int nt : { 1, g_ncpu })
    {
      St s = time_cpu (g_cpureps, [&] { double t0 = now_ms ();
#pragma omp parallel for schedule(static) num_threads(nt)
                                         for (int i = 0; i < n; ++i) axpy_cplx (prec, a, ai, x, xi, y, yi, h, hi, i);
                                         return now_ms () - t0; });
      sys_axpy_cplx (prec, n, a, ai, x, xi, y, yi, D.ref.h, D.refi.h, g_ncpu);
      emit (kc, nt == 1 ? "host1" : "hostN", prec, n, 0, 0, 0, 0, "-", nt, s,
            count_diff (h, D.ref.h, n) + count_diff (hi, D.refi.h, n), 0);
      if (nt == g_ncpu && g_ncpu == 1) break;
    }
}

/* ===================================================== suite: linalg ===== */
static void
matvec_case (int prec, int n, int cplx)
{
  const int B = 32;
  Vec A, Ai, x, xi, y, yi, ref, refi, hp, hpi, P, Pi;
  A.alloc ((size_t) n * n, prec); x.alloc (n, prec); y.alloc (n, prec); ref.alloc (n, prec); hp.alloc (n, prec);
  sys_gen_uniform (A.h, n * n, prec, 0, 1, 21); sys_gen_uniform (x.h, n, prec, 0, 1, 22); A.up (); x.up ();
  if (cplx)
    {
      Ai.alloc ((size_t) n * n, prec); xi.alloc (n, prec); yi.alloc (n, prec); refi.alloc (n, prec); hpi.alloc (n, prec);
      sys_gen_uniform (Ai.h, n * n, prec, 0, 1, 23); sys_gen_uniform (xi.h, n, prec, 0, 1, 24); Ai.up (); xi.up ();
    }
  size_t slab = cplx ? 64 * 1024 : 16 * 1024;
  const char *kt = cplx ? "cplx_matvec_thread_per_row" : "real_matvec_thread_per_row";
  const char *kb = cplx ? "cplx_matvec_block_per_row" : "real_matvec_block_per_row";
  long bad; St g; size_t peak;

  /* (a) one thread per row */
  {
    int blk = 128, tpb = 32;
    while ((long) blk * tpb < n) blk *= 2;
    if (cplx) peak = probe_peak ((size_t) 4 << 20, [&] { k_matvec_cplx_row<<<4, 64>>> (prec, imin (n, 256), A.d, Ai.d, x.d, xi.d, y.d, yi.d); });
    else peak = probe_peak ((size_t) 4 << 20, [&] { k_matvec_real_row<<<4, 64>>> (prec, imin (n, 256), A.d, x.d, y.d); });
    launch_setup ((size_t) blk * tpb, slab);
    if (cplx)
      {
        g = time_gpu (g_reps, [&] { k_matvec_cplx_row<<<blk, tpb>>> (prec, n, A.d, Ai.d, x.d, xi.d, y.d, yi.d); });
        y.down (); yi.down ();
        sys_matvec_cplx (prec, n, A.h, Ai.h, x.h, xi.h, ref.h, refi.h, 0, g_ncpu);
        bad = count_diff (y.h, ref.h, n) + count_diff (yi.h, refi.h, n);
      }
    else
      {
        g = time_gpu (g_reps, [&] { k_matvec_real_row<<<blk, tpb>>> (prec, n, A.d, x.d, y.d); });
        y.down (); sys_matvec_real (prec, n, A.h, x.h, ref.h, 0, g_ncpu);
        bad = count_diff (y.h, ref.h, n);
      }
    emit (kt, "gpu", prec, n, blk, tpb, imin (n, (long) blk * tpb), slab, "arena", 0, g, bad, (long) peak);
  }
  /* (b) one block per row, B partial sums + tree */
  {
    int blk = n, tpb = B;
    P.alloc ((size_t) blk * tpb, prec); if (cplx) Pi.alloc ((size_t) blk * tpb, prec);
    launch_setup ((size_t) blk * tpb, slab);
    if (cplx)
      {
        g = time_gpu (g_reps, [&] { k_matvec_cplx_blk<<<blk, tpb>>> (prec, n, A.d, Ai.d, x.d, xi.d, y.d, yi.d, P.d, Pi.d); });
        y.down (); yi.down ();
        sys_matvec_cplx (prec, n, A.h, Ai.h, x.h, xi.h, ref.h, refi.h, B, g_ncpu);
        bad = count_diff (y.h, ref.h, n) + count_diff (yi.h, refi.h, n);
      }
    else
      {
        g = time_gpu (g_reps, [&] { k_matvec_real_blk<<<blk, tpb>>> (prec, n, A.d, x.d, y.d, P.d); });
        y.down (); sys_matvec_real (prec, n, A.h, x.h, ref.h, B, g_ncpu);
        bad = count_diff (y.h, ref.h, n);
      }
    emit (kb, "gpu", prec, n, blk, tpb, (long) blk * imin (tpb, n), slab, "arena", 0, g, bad, (long) arena_peak ());
  }
  /* CPU baselines (sequential summation order, as in (a)) */
  for (int nt : { 1, g_ncpu })
    {
      St s = cplx ? time_cpu (g_cpureps, [&] { return sys_matvec_cplx (prec, n, A.h, Ai.h, x.h, xi.h, ref.h, refi.h, 0, nt); })
                  : time_cpu (g_cpureps, [&] { return sys_matvec_real (prec, n, A.h, x.h, ref.h, 0, nt); });
      emit (kt, nt == 1 ? "sys1" : "sysN", prec, n, 0, 0, 0, 0, "-", nt, s, 0, 0);
    }
  if (g_hostpath)
    for (int nt : { 1, g_ncpu })
      {
        rvec a = A.h, ai = Ai.h, xx = x.h, xxi = xi.h, h = hp.h, hi = hpi.h;
        St s = time_cpu (1, [&] { double t0 = now_ms ();
#pragma omp parallel for schedule(static) num_threads(nt)
                                  for (int i = 0; i < n; ++i)
                                    if (cplx)
                                      {
                                        cu_mpc_t acc;
                                        wrap_zero (cu_mpc_realref (acc), h, i, prec); wrap_zero (cu_mpc_imagref (acc), hi, i, prec);
                                        chain_cplx (prec, acc, a, ai, (size_t) i * n, 1, xx, xxi, 0, 1, 0, n, 1);
                                        fin (cu_mpc_realref (acc), h, i); fin (cu_mpc_imagref (acc), hi, i);
                                      }
                                    else
                                      {
                                        cu_mpfr_t acc; wrap_zero (acc, h, i, prec);
                                        chain_real (prec, acc, a, (size_t) i * n, 1, xx, 0, 1, 0, n, 1);
                                        fin (acc, h, i);
                                      }
                                  return now_ms () - t0; });
        long hb = count_diff (hp.h, ref.h, n) + (cplx ? count_diff (hpi.h, refi.h, n) : 0);
        emit (kt, nt == 1 ? "host1" : "hostN", prec, n, 0, 0, 0, 0, "-", nt, s, hb, 0);
      }
  Vec *vs[] = { &A, &Ai, &x, &xi, &y, &yi, &ref, &refi, &hp, &hpi, &P, &Pi };
  for (Vec *v : vs) v->release ();
}

static void
matmul_case (int prec, int n, int cplx)
{
  size_t nn = (size_t) n * n;
  Vec A, Ai, Bm, Bi, C, Ci, ref, refi, hp, hpi;
  A.alloc (nn, prec); Bm.alloc (nn, prec); C.alloc (nn, prec); ref.alloc (nn, prec); hp.alloc (nn, prec);
  sys_gen_uniform (A.h, nn, prec, 0, 1, 31); sys_gen_uniform (Bm.h, nn, prec, 0, 1, 32); A.up (); Bm.up ();
  if (cplx)
    {
      Ai.alloc (nn, prec); Bi.alloc (nn, prec); Ci.alloc (nn, prec); refi.alloc (nn, prec); hpi.alloc (nn, prec);
      sys_gen_uniform (Ai.h, nn, prec, 0, 1, 33); sys_gen_uniform (Bi.h, nn, prec, 0, 1, 34); Ai.up (); Bi.up ();
    }
  size_t slab = cplx ? 64 * 1024 : 16 * 1024;
  const char *k = cplx ? "cplx_matmul" : "real_matmul";
  int blk = 256, tpb = 64; long bad; St g;
  launch_setup ((size_t) blk * tpb, slab);
  if (cplx)
    {
      g = time_gpu (g_reps, [&] { k_matmul_cplx<<<blk, tpb>>> (prec, n, A.d, Ai.d, Bm.d, Bi.d, C.d, Ci.d); });
      C.down (); Ci.down ();
      sys_matmul_cplx (prec, n, A.h, Ai.h, Bm.h, Bi.h, ref.h, refi.h, g_ncpu);
      bad = count_diff (C.h, ref.h, nn) + count_diff (Ci.h, refi.h, nn);
    }
  else
    {
      g = time_gpu (g_reps, [&] { k_matmul_real<<<blk, tpb>>> (prec, n, A.d, Bm.d, C.d); });
      C.down (); sys_matmul_real (prec, n, A.h, Bm.h, ref.h, g_ncpu);
      bad = count_diff (C.h, ref.h, nn);
    }
  emit (k, "gpu", prec, n, blk, tpb, imin ((long) nn, (long) blk * tpb), slab, "arena", 0, g, bad, (long) arena_peak ());
  for (int nt : { 1, g_ncpu })
    {
      St s = cplx ? time_cpu (nt == 1 ? 1 : g_cpureps, [&] { return sys_matmul_cplx (prec, n, A.h, Ai.h, Bm.h, Bi.h, ref.h, refi.h, nt); })
                  : time_cpu (nt == 1 ? 1 : g_cpureps, [&] { return sys_matmul_real (prec, n, A.h, Bm.h, ref.h, nt); });
      emit (k, nt == 1 ? "sys1" : "sysN", prec, n, 0, 0, 0, 0, "-", nt, s, 0, 0);
    }
  if (g_hostpath)
    for (int nt : { 1, g_ncpu })
      {
        rvec a = A.h, ai = Ai.h, b = Bm.h, bi = Bi.h, h = hp.h, hi = hpi.h;
        St s = time_cpu (1, [&] { double t0 = now_ms ();
#pragma omp parallel for schedule(static) num_threads(nt)
                                  for (long e = 0; e < (long) nn; ++e)
                                    {
                                      int i = (int) (e / n), j = (int) (e % n);
                                      if (cplx)
                                        {
                                          cu_mpc_t acc;
                                          wrap_zero (cu_mpc_realref (acc), h, e, prec); wrap_zero (cu_mpc_imagref (acc), hi, e, prec);
                                          chain_cplx (prec, acc, a, ai, (size_t) i * n, 1, b, bi, j, n, 0, n, 1);
                                          fin (cu_mpc_realref (acc), h, e); fin (cu_mpc_imagref (acc), hi, e);
                                        }
                                      else
                                        {
                                          cu_mpfr_t acc; wrap_zero (acc, h, e, prec);
                                          chain_real (prec, acc, a, (size_t) i * n, 1, b, j, n, 0, n, 1);
                                          fin (acc, h, e);
                                        }
                                    }
                                  return now_ms () - t0; });
        long hb = count_diff (hp.h, ref.h, nn) + (cplx ? count_diff (hpi.h, refi.h, nn) : 0);
        emit (k, nt == 1 ? "host1" : "hostN", prec, n, 0, 0, 0, 0, "-", nt, s, hb, 0);
      }
  Vec *vs[] = { &A, &Ai, &Bm, &Bi, &C, &Ci, &ref, &refi, &hp, &hpi };
  for (Vec *v : vs) v->release ();
}

static void
suite_linalg (int prec)
{
  {
    AxpyData D; D.init (prec, 16384); long bad;
    size_t pr = D.peak_real (), pc = D.peak_cplx ();
    launch_setup (256 * 64, 32 * 1024);
    St g = D.gpu_real (256, 64, &bad);
    emit ("real_axpy", "gpu", prec, D.n, 256, 64, 16384, 32 * 1024, "arena", 0, g, bad, (long) pr);
    launch_setup (256 * 32, 256 * 1024);
    g = D.gpu_cplx (256, 32, &bad);
    emit ("cplx_axpy", "gpu", prec, D.n, 256, 32, 8192, 256 * 1024, "arena", 0, g, bad, (long) pc);
    cpu_axpy_rows (D, "real_axpy", "cplx_axpy");
    D.fini ();
  }
  matvec_case (prec, 256, 0); matvec_case (prec, 1024, 0);
  matvec_case (prec, 128, 1); matvec_case (prec, 512, 1);
  matmul_case (prec, 96, 0); matmul_case (prec, 192, 0);
  matmul_case (prec, 64, 1); matmul_case (prec, 128, 1);
}

/* ====================================================== suite: arena ===== */
/* device malloc only / arena / arena whose slab holds half of one work item */
static void
suite_arena (int prec)
{
  AxpyData D; D.init (prec, 16384); long bad;
  size_t pr = D.peak_real (), pc = D.peak_cplx ();
  struct { const char *name; size_t slab_r, slab_c; } cfg[] = {
    { "arena", 32 * 1024, 256 * 1024 }, { "malloc", 0, 0 },
    { "arena_half", (pr / 2 + 15) & ~(size_t) 15, (pc / 2 + 15) & ~(size_t) 15 } };
  for (auto &c : cfg)
    {
      launch_setup (256 * 64, c.slab_r);
      St g = D.gpu_real (256, 64, &bad);
      emit ("real_axpy", "gpu", prec, D.n, 256, 64, 16384, c.slab_r, c.name, 0, g, bad, (long) pr);
      launch_setup (256 * 32, c.slab_c);
      g = D.gpu_cplx (256, 32, &bad);
      emit ("cplx_axpy", "gpu", prec, D.n, 256, 32, 8192, c.slab_c, c.name, 0, g, bad, (long) pc);
    }
  D.fini ();
  /* one elementary function: real exp, N = 4096 */
  const int N = 4096; Vec x, r, ref;
  x.alloc (N, prec); r.alloc (N, prec); ref.alloc (N, prec);
  sys_gen_uniform (x.h, N, prec, 0.5, 1.5, 101); x.up ();
  size_t pe = probe_peak ((size_t) 16 << 20, [&] { k_elem_real<<<4, 64>>> (RF_EXP, prec, 256, x.d, r.d); });
  struct { const char *name; size_t slab; } ce[] = {
    { "arena", (size_t) 1 << 20 }, { "malloc", 0 }, { "arena_half", (pe / 2 + 15) & ~(size_t) 15 } };
  for (auto &c : ce)
    {
      launch_setup (256 * 32, c.slab);
      St g = time_gpu (g_reps, [&] { k_elem_real<<<256, 32>>> (RF_EXP, prec, N, x.d, r.d); });
      r.down (); sys_elem_real (RF_EXP, prec, N, x.h, ref.h, g_ncpu);
      emit ("real_exp", "gpu", prec, N, 256, 32, 4096, c.slab, c.name, 0, g, count_diff (r.h, ref.h, N), (long) pe);
    }
  x.release (); r.release (); ref.release ();
}

/* ======================================================= suite: slab ===== */
/* fixed work, slab size varied: the per-thread scratch areas move apart */
static void
suite_slab (int prec)
{
  AxpyData D; D.init (prec, 16384); long bad;
  size_t pr = D.peak_real (), pc = D.peak_cplx ();
  for (size_t kb = 4; kb <= 4096; kb *= 2)
    {
      size_t slab = kb * 1024;
      /* the device stack/heap reservation (256 KB x max resident threads + 2 GB) can leave too
         little memory for the largest slabs (H100: ~29 GB free); skip such sizes, do not abort */
      if (g_arena) { cudaFree (g_arena); g_arena = 0; }
      if (g_top) { cudaFree (g_top); g_top = 0; }
      size_t fr = 0, tot = 0; cudaMemGetInfo (&fr, &tot);
      if (slab >= pr && (size_t) 256 * 64 * slab > fr)
        fprintf (stderr, "slab %zu KB: real_axpy skipped (arena %zu MB > free device memory %zu MB)\n",
                 kb, (size_t) 256 * 64 * slab >> 20, fr >> 20);
      else if (slab >= pr)
        {
          launch_setup (256 * 64, slab);
          St g = D.gpu_real (256, 64, &bad);
          emit ("real_axpy", "gpu", prec, D.n, 256, 64, 16384, slab, "arena", 0, g, bad, (long) pr);
        }
      if (g_arena) { cudaFree (g_arena); g_arena = 0; }
      if (g_top) { cudaFree (g_top); g_top = 0; }
      cudaMemGetInfo (&fr, &tot);
      if (slab >= pc && slab <= 2048 * 1024 && (size_t) 256 * 32 * slab > fr)
        fprintf (stderr, "slab %zu KB: cplx_axpy skipped (arena %zu MB > free device memory %zu MB)\n",
                 kb, (size_t) 256 * 32 * slab >> 20, fr >> 20);
      else if (slab >= pc && slab <= 2048 * 1024)
        {
          launch_setup (256 * 32, slab);
          St g = D.gpu_cplx (256, 32, &bad);
          emit ("cplx_axpy", "gpu", prec, D.n, 256, 32, 8192, slab, "arena", 0, g, bad, (long) pc);
        }
    }
  D.fini ();
}

/* ==================================================== suite: threads ===== */
/* fixed N, number of launched threads varied */
static void
suite_threads (int prec)
{
  AxpyData D; D.init (prec, 65536); long bad;
  size_t pr = D.peak_real ();
  for (int lg = 0; lg <= 16; ++lg)
    {
      long T = 1L << lg;
      int tpb = (int) imin (T, 64), blk = (int) (T / tpb);
      launch_setup ((size_t) T, 32 * 1024);
      int save = g_reps; if (lg < 6) g_reps = imin (g_reps, 3);
      St g = D.gpu_real (blk, tpb, &bad);
      g_reps = save;
      emit ("real_axpy", "gpu", prec, D.n, blk, tpb, T, 32 * 1024, "arena", 0, g, bad, (long) pr);
    }
  D.fini ();
}

/* ===================================================== suite: tstate ===== */
/* cost of the per-thread MPFR state: same kernels with the state shared */
static void
suite_tstate (int prec)
{
  AxpyData D; D.init (prec, 16384); long bad;
  const int N = 4096; Vec x, r, ref;
  x.alloc (N, prec); r.alloc (N, prec); ref.alloc (N, prec);
  sys_gen_uniform (x.h, N, prec, 0.5, 1.5, 101); x.up ();
  for (int ts = 1; ts >= 0; --ts)
    {
      g_tstate = ts;
      launch_setup (256 * 64, 32 * 1024);
      St g = D.gpu_real (256, 64, &bad);
      emit ("real_axpy", "gpu", prec, D.n, 256, 64, 16384, 32 * 1024, "arena", 0, g, bad, 0);
      launch_setup (256 * 32, 256 * 1024);
      g = D.gpu_cplx (256, 32, &bad);
      emit ("cplx_axpy", "gpu", prec, D.n, 256, 32, 8192, 256 * 1024, "arena", 0, g, bad, 0);
      launch_setup (256 * 32, (size_t) 1 << 20);
      g = time_gpu (g_reps, [&] { k_elem_real<<<256, 32>>> (RF_EXP, prec, N, x.d, r.d); });
      r.down (); sys_elem_real (RF_EXP, prec, N, x.h, ref.h, g_ncpu);
      emit ("real_exp", "gpu", prec, N, 256, 32, 4096, (size_t) 1 << 20, "arena", 0, g, count_diff (r.h, ref.h, N), 0);
    }
  g_tstate = 1;
  D.fini (); x.release (); r.release (); ref.release ();
}

int
main (int argc, char **argv)
{
  if (argc < 2) { fprintf (stderr, "usage: rt_bench <elem|linalg|arena|slab|threads|tstate> [key=value ...]\n"); return 2; }
  g_suite = argv[1];
  int prec = 1024, fid = -1; const char *csv = 0;
  g_ncpu = sys_max_threads ();
  for (int i = 2; i < argc; ++i)
    {
      std::string a = argv[i]; size_t q = a.find ('=');
      if (q == std::string::npos) { fprintf (stderr, "bad argument %s\n", argv[i]); return 2; }
      std::string k = a.substr (0, q), v = a.substr (q + 1);
      if (k == "machine") g_machine = v;
      else if (k == "csv") csv = argv[i] + q + 1;
      else if (k == "prec") prec = atoi (v.c_str ());
      else if (k == "reps") g_reps = atoi (v.c_str ());
      else if (k == "cpureps") g_cpureps = atoi (v.c_str ());
      else if (k == "hostpath") g_hostpath = atoi (v.c_str ());
      else if (k == "cputhreads") g_ncpu = atoi (v.c_str ());
      else if (k == "func") fid = atoi (v.c_str ());
      else { fprintf (stderr, "unknown key %s\n", k.c_str ()); return 2; }
    }
  if (csv)
    {
      FILE *t = fopen (csv, "r"); bool fresh = !t; if (t) fclose (t);
      g_csv = fopen (csv, "a"); if (fresh) fprintf (g_csv, "%s\n", CSV_HEADER);
    }
  /* device limits: the largest values used by the mpc_cuda demos */
  size_t stack = (size_t) 256 * 1024, heap = (size_t) 2048 * 1024 * 1024;
  cudaDeviceSetLimit (cudaLimitStackSize, stack);
  cudaDeviceSetLimit (cudaLimitMallocHeapSize, heap);
  fprintf (stderr, "# rt_bench %s: prec=%d reps=%d cpureps=%d cpu_threads=%d; reference %s; port MPFR %s, MPC %s; "
           "device stack %zu KB, malloc heap %zu MB\n", g_suite.c_str (), prec, g_reps, g_cpureps, g_ncpu,
           sys_versions (), cu_mpfr_get_version (), cu_mpc_get_version (), stack >> 10, heap >> 20);
  printf ("%s\n", CSV_HEADER);
  if (g_suite == "elem") suite_elem (prec, fid);
  else if (g_suite == "linalg") suite_linalg (prec);
  else if (g_suite == "arena") suite_arena (prec);
  else if (g_suite == "slab") suite_slab (prec);
  else if (g_suite == "threads") suite_threads (prec);
  else if (g_suite == "tstate") suite_tstate (prec);
  else { fprintf (stderr, "unknown suite %s\n", g_suite.c_str ()); return 2; }
  if (g_csv) fclose (g_csv);
  return 0;
}
