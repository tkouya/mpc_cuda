/* rt_cpu.cpp -- CPU baselines with the system GMP/MPFR/MPC (GMP-based, with
 * assembly kernels), single-threaded or OpenMP over the independent work items.
 * The operations, their order and the rounding are the same as in the GPU
 * kernels of rt_bench.cu, so results must agree bit by bit. */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <omp.h>
#include <gmp.h>
#include <mpfr.h>
#include <mpc.h>
#include "rt_common.h"

static double now_ms ()
{
  using namespace std::chrono;
  return duration<double, std::milli> (steady_clock::now ().time_since_epoch ()).count ();
}
static inline void wrap (mpfr_ptr x, rvec v, size_t i, int prec)
{
  int s = v.s[i];
  mpfr_custom_init_set (x, s == 0 ? MPFR_ZERO_KIND : s < 0 ? -MPFR_REGULAR_KIND : MPFR_REGULAR_KIND,
                        v.e[i], prec, v.m + i * v.L);
}
static inline void wrap_zero (mpfr_ptr x, rvec v, size_t i, int prec)
{ mpfr_custom_init_set (x, MPFR_ZERO_KIND, 0, prec, v.m + i * v.L); }
static inline void fin (mpfr_srcptr x, rvec v, size_t i)
{
  v.s[i] = mpfr_zero_p (x) ? 0 : mpfr_sgn (x);
  v.e[i] = mpfr_regular_p (x) ? mpfr_get_exp (x) : 0;
}
static inline void put (mpfr_srcptr x, rvec v, size_t i)
{
  if (mpfr_regular_p (x)) memcpy (v.m + i * v.L, x->_mpfr_d, (size_t) v.L * 8);
  else memset (v.m + i * v.L, 0, (size_t) v.L * 8);
  fin (x, v, i);
}

extern "C" const char *sys_versions (void)
{
  static char b[200];
  snprintf (b, sizeof b, "GMP %s, MPFR %s, MPC %s", gmp_version, mpfr_get_version (), mpc_get_version ());
  return b;
}
extern "C" int sys_max_threads (void) { return omp_get_max_threads (); }

extern "C" void
sys_gen_uniform (rvec v, int n, int prec, double lo, double hi, unsigned long seed)
{
  gmp_randstate_t rs; gmp_randinit_mt (rs); gmp_randseed_ui (rs, seed);
  mpfr_t u, x; mpfr_init2 (u, prec); mpfr_init2 (x, prec);
  for (int i = 0; i < n; ++i)
    {
      do {
        mpfr_urandomb (u, rs);                    /* prec random bits in [0,1) */
        mpfr_mul_d (x, u, hi - lo, MPFR_RNDN);
        mpfr_add_d (x, x, lo, MPFR_RNDN);
      } while (!mpfr_regular_p (x));
      put (x, v, i);
    }
  mpfr_clear (u); mpfr_clear (x); gmp_randclear (rs);
}

static int real_fn (int fid, mpfr_ptr r, mpfr_srcptr x)
{
  switch (fid)
    {
    case RF_SQRT: return mpfr_sqrt (r, x, MPFR_RNDN);
    case RF_CBRT: return mpfr_cbrt (r, x, MPFR_RNDN);
    case RF_EXP: return mpfr_exp (r, x, MPFR_RNDN);
    case RF_EXPM1: return mpfr_expm1 (r, x, MPFR_RNDN);
    case RF_LOG: return mpfr_log (r, x, MPFR_RNDN);
    case RF_LOG1P: return mpfr_log1p (r, x, MPFR_RNDN);
    case RF_SIN: return mpfr_sin (r, x, MPFR_RNDN);
    case RF_COS: return mpfr_cos (r, x, MPFR_RNDN);
    case RF_TAN: return mpfr_tan (r, x, MPFR_RNDN);
    case RF_ATAN: return mpfr_atan (r, x, MPFR_RNDN);
    case RF_SINH: return mpfr_sinh (r, x, MPFR_RNDN);
    default: return mpfr_cosh (r, x, MPFR_RNDN);
    }
}
static int cplx_fn (int fid, mpc_ptr r, mpc_srcptr x)
{
  switch (fid)
    {
    case CF_SQR: return mpc_sqr (r, x, MPC_RNDNN);
    case CF_SQRT: return mpc_sqrt (r, x, MPC_RNDNN);
    case CF_EXP: return mpc_exp (r, x, MPC_RNDNN);
    case CF_LOG: return mpc_log (r, x, MPC_RNDNN);
    case CF_SIN: return mpc_sin (r, x, MPC_RNDNN);
    case CF_COS: return mpc_cos (r, x, MPC_RNDNN);
    case CF_TAN: return mpc_tan (r, x, MPC_RNDNN);
    case CF_SINH: return mpc_sinh (r, x, MPC_RNDNN);
    case CF_COSH: return mpc_cosh (r, x, MPC_RNDNN);
    case CF_ASIN: return mpc_asin (r, x, MPC_RNDNN);
    case CF_ACOS: return mpc_acos (r, x, MPC_RNDNN);
    default: return mpc_atan (r, x, MPC_RNDNN);
    }
}

extern "C" double
sys_elem_real (int fid, int prec, int n, rvec x, rvec r, int nt)
{
  double t0 = now_ms ();
#pragma omp parallel num_threads(nt)
  {
    mpfr_t a, y; mpfr_init2 (y, prec);
#pragma omp for schedule(static)
    for (int i = 0; i < n; ++i) { wrap (a, x, i, prec); real_fn (fid, y, a); put (y, r, i); }
    mpfr_clear (y);
  }
  return now_ms () - t0;
}

extern "C" double
sys_elem_cplx (int fid, int prec, int n, rvec xr, rvec xi, rvec rr, rvec ri, int nt)
{
  double t0 = now_ms ();
#pragma omp parallel num_threads(nt)
  {
    mpc_t a, y; mpc_init2 (y, prec);
#pragma omp for schedule(static)
    for (int i = 0; i < n; ++i)
      {
        wrap (mpc_realref (a), xr, i, prec); wrap (mpc_imagref (a), xi, i, prec);
        cplx_fn (fid, y, a);
        put (mpc_realref (y), rr, i); put (mpc_imagref (y), ri, i);
      }
    mpc_clear (y);
  }
  return now_ms () - t0;
}

extern "C" double
sys_axpy_real (int prec, int n, rvec a, rvec x, rvec y, rvec o, int nt)
{
  double t0 = now_ms ();
#pragma omp parallel num_threads(nt)
  {
    mpfr_t ma, mx, my, mo, t; mpfr_init2 (t, prec); wrap (ma, a, 0, prec);
#pragma omp for schedule(static)
    for (int i = 0; i < n; ++i)
      {
        wrap (mx, x, i, prec); wrap (my, y, i, prec); wrap_zero (mo, o, i, prec);
        mpfr_mul (t, ma, mx, MPFR_RNDN); mpfr_add (mo, t, my, MPFR_RNDN); fin (mo, o, i);
      }
    mpfr_clear (t);
  }
  return now_ms () - t0;
}

extern "C" double
sys_axpy_cplx (int prec, int n, rvec ar, rvec ai, rvec xr, rvec xi, rvec yr, rvec yi,
               rvec outr, rvec outi, int nt)
{
  double t0 = now_ms ();
#pragma omp parallel num_threads(nt)
  {
    mpc_t a, x, y, o, t; mpc_init2 (t, prec);
    wrap (mpc_realref (a), ar, 0, prec); wrap (mpc_imagref (a), ai, 0, prec);
#pragma omp for schedule(static)
    for (int i = 0; i < n; ++i)
      {
        wrap (mpc_realref (x), xr, i, prec); wrap (mpc_imagref (x), xi, i, prec);
        wrap (mpc_realref (y), yr, i, prec); wrap (mpc_imagref (y), yi, i, prec);
        wrap_zero (mpc_realref (o), outr, i, prec); wrap_zero (mpc_imagref (o), outi, i, prec);
        mpc_mul (t, a, x, MPC_RNDNN); mpc_add (o, t, y, MPC_RNDNN);
        fin (mpc_realref (o), outr, i); fin (mpc_imagref (o), outi, i);
      }
    mpc_clear (t);
  }
  return now_ms () - t0;
}

extern "C" double
sys_matvec_real (int prec, int n, rvec A, rvec x, rvec y, int B, int nt)
{
  double t0 = now_ms ();
#pragma omp parallel num_threads(nt)
  {
    mpfr_t a, b, acc, t; mpfr_init2 (t, prec);
    mpfr_t *part = 0;
    if (B > 0) { part = new mpfr_t[B]; for (int s = 0; s < B; ++s) mpfr_init2 (part[s], prec); }
#pragma omp for schedule(static)
    for (int i = 0; i < n; ++i)
      {
        wrap_zero (acc, y, i, prec);
        if (B == 0)
          for (int j = 0; j < n; ++j)
            {
              wrap (a, A, (size_t) i * n + j, prec); wrap (b, x, j, prec);
              mpfr_mul (t, a, b, MPFR_RNDN); mpfr_add (acc, acc, t, MPFR_RNDN);
            }
        else
          {
            for (int s = 0; s < B; ++s)
              {
                mpfr_set_zero (part[s], 1);
                for (int j = s; j < n; j += B)
                  {
                    wrap (a, A, (size_t) i * n + j, prec); wrap (b, x, j, prec);
                    mpfr_mul (t, a, b, MPFR_RNDN); mpfr_add (part[s], part[s], t, MPFR_RNDN);
                  }
              }
            for (int st = B / 2; st >= 1; st /= 2)
              for (int s = 0; s < st; ++s) mpfr_add (part[s], part[s], part[s + st], MPFR_RNDN);
            mpfr_set (acc, part[0], MPFR_RNDN);
          }
        fin (acc, y, i);
      }
    if (B > 0) { for (int s = 0; s < B; ++s) mpfr_clear (part[s]); delete[] part; }
    mpfr_clear (t);
  }
  return now_ms () - t0;
}

extern "C" double
sys_matvec_cplx (int prec, int n, rvec Ar, rvec Ai, rvec xr, rvec xi, rvec yr, rvec yi,
                 int B, int nt)
{
  double t0 = now_ms ();
#pragma omp parallel num_threads(nt)
  {
    mpc_t a, b, acc, t; mpc_init2 (t, prec);
    mpc_t *part = 0;
    if (B > 0) { part = new mpc_t[B]; for (int s = 0; s < B; ++s) mpc_init2 (part[s], prec); }
#pragma omp for schedule(static)
    for (int i = 0; i < n; ++i)
      {
        wrap_zero (mpc_realref (acc), yr, i, prec); wrap_zero (mpc_imagref (acc), yi, i, prec);
        if (B == 0)
          for (int j = 0; j < n; ++j)
            {
              size_t k = (size_t) i * n + j;
              wrap (mpc_realref (a), Ar, k, prec); wrap (mpc_imagref (a), Ai, k, prec);
              wrap (mpc_realref (b), xr, j, prec); wrap (mpc_imagref (b), xi, j, prec);
              mpc_mul (t, a, b, MPC_RNDNN); mpc_add (acc, acc, t, MPC_RNDNN);
            }
        else
          {
            for (int s = 0; s < B; ++s)
              {
                mpfr_set_zero (mpc_realref (part[s]), 1); mpfr_set_zero (mpc_imagref (part[s]), 1);
                for (int j = s; j < n; j += B)
                  {
                    size_t k = (size_t) i * n + j;
                    wrap (mpc_realref (a), Ar, k, prec); wrap (mpc_imagref (a), Ai, k, prec);
                    wrap (mpc_realref (b), xr, j, prec); wrap (mpc_imagref (b), xi, j, prec);
                    mpc_mul (t, a, b, MPC_RNDNN); mpc_add (part[s], part[s], t, MPC_RNDNN);
                  }
              }
            for (int st = B / 2; st >= 1; st /= 2)
              for (int s = 0; s < st; ++s) mpc_add (part[s], part[s], part[s + st], MPC_RNDNN);
            mpc_set (acc, part[0], MPC_RNDNN);
          }
        fin (mpc_realref (acc), yr, i); fin (mpc_imagref (acc), yi, i);
      }
    if (B > 0) { for (int s = 0; s < B; ++s) mpc_clear (part[s]); delete[] part; }
    mpc_clear (t);
  }
  return now_ms () - t0;
}

extern "C" double
sys_matmul_real (int prec, int n, rvec A, rvec Bm, rvec C, int nt)
{
  double t0 = now_ms ();
#pragma omp parallel num_threads(nt)
  {
    mpfr_t a, b, acc, t; mpfr_init2 (t, prec);
#pragma omp for schedule(static)
    for (int e = 0; e < n * n; ++e)
      {
        int i = e / n, j = e % n;
        wrap_zero (acc, C, e, prec);
        for (int k = 0; k < n; ++k)
          {
            wrap (a, A, (size_t) i * n + k, prec); wrap (b, Bm, (size_t) k * n + j, prec);
            mpfr_mul (t, a, b, MPFR_RNDN); mpfr_add (acc, acc, t, MPFR_RNDN);
          }
        fin (acc, C, e);
      }
    mpfr_clear (t);
  }
  return now_ms () - t0;
}

extern "C" double
sys_matmul_cplx (int prec, int n, rvec Ar, rvec Ai, rvec Br, rvec Bi, rvec Cr, rvec Ci, int nt)
{
  double t0 = now_ms ();
#pragma omp parallel num_threads(nt)
  {
    mpc_t a, b, acc, t; mpc_init2 (t, prec);
#pragma omp for schedule(static)
    for (int e = 0; e < n * n; ++e)
      {
        int i = e / n, j = e % n;
        wrap_zero (mpc_realref (acc), Cr, e, prec); wrap_zero (mpc_imagref (acc), Ci, e, prec);
        for (int k = 0; k < n; ++k)
          {
            size_t p = (size_t) i * n + k, q = (size_t) k * n + j;
            wrap (mpc_realref (a), Ar, p, prec); wrap (mpc_imagref (a), Ai, p, prec);
            wrap (mpc_realref (b), Br, q, prec); wrap (mpc_imagref (b), Bi, q, prec);
            mpc_mul (t, a, b, MPC_RNDNN); mpc_add (acc, acc, t, MPC_RNDNN);
          }
        fin (mpc_realref (acc), Cr, e); fin (mpc_imagref (acc), Ci, e);
      }
    mpc_clear (t);
  }
  return now_ms () - t0;
}
