/* ulp_check.cu -- accuracy of the fixed-precision layer (cu_freal / cu_fcomplex)
 * of mpc_cuda, evaluated on the GPU and compared with system MPFR / MPC.
 *
 * Part 1 (arith): +, -, * of cu_freal<PB> and cu_fcomplex<PB> on the DEVICE
 *   against MPFR RNDN / MPC RNDNN at PB bits, on the corner-case operands of
 *   the library's own generator (tools/fixed_testgen.h: shaped significands,
 *   exponent gaps, near-total cancellation, exact ties, zeros) and on random
 *   operands.  A mismatch is any difference in value.
 *
 * Part 2 (func): division, sqrt, cbrt and the elementary functions.  For every
 *   result the error is measured against a reference computed at PB+192 bits,
 *   in units of the last place of the correctly rounded PB-bit result:
 *     not_cr  : result differs from the correctly rounded (RNDN) result
 *     ge1     : error >= 1 ulp (result is not a faithful rounding)
 *     max_ulp : largest error
 *   Input classes:
 *     common : exponents in the function's ordinary range
 *     tiny   : |x| in [2^(-2PB), 2^(-PB/2)]
 *     large  : large |x| (see gen())
 *     crit   : arguments placed where cancellation occurs in a naive
 *              evaluation (x near k*pi/2, x near 1, |x| near 1, exact ties of
 *              division and square root, |z| near 1, ...)
 *
 * CSV on stdout (lines starting with "CSV,").
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <omp.h>
#include "mpc_cuda/cu_fmath.cuh"
#include "mpc_cuda/cu_fcmath.cuh"
using namespace cu_fp;
#include <gmp.h>
#include <mpfr.h>
#include <mpc.h>
#include "fixed_testgen.h"

static const char *MACHINE = "unknown";

/* ------------------------------------------------------------ conversions */
template<int PB> static void to_mpfr (mpfr_t o, const cu_freal<PB> &x)   /* exact if prec(o) >= PB */
{
  const int N = cu_freal<PB>::N;
  if (x.is_zero ()) { mpfr_set_zero (o, 1); return; }
  mpz_t M; mpz_init (M);
  mpz_import (M, N, -1, sizeof (cu_limb), 0, 0, x.m);
  mpfr_set_z_2exp (o, M, x.exp - (long) N * 64, MPFR_RNDN);
  if (x.sign < 0) mpfr_neg (o, o, MPFR_RNDN);
  mpz_clear (M);
}
template<int PB> static cu_freal<PB> from_mpfr (mpfr_srcptr x)            /* rounds x to PB bits */
{
  cu_freal<PB> r; const int N = cu_freal<PB>::N;
  mpfr_t t; mpfr_init2 (t, PB); mpfr_set (t, x, MPFR_RNDN);
  if (!mpfr_regular_p (t)) { r.set_zero (); mpfr_clear (t); return r; }
  mpz_t z; mpz_init (z);
  mpfr_exp_t e2 = mpfr_get_z_2exp (z, t);
  r.sign = mpz_sgn (z) < 0 ? -1 : 1; mpz_abs (z, z);
  long nb = (long) mpz_sizeinbase (z, 2);
  mpz_mul_2exp (z, z, (long) N * 64 - nb);
  for (int i = 0; i < N; i++) r.m[i] = 0;
  mpz_export (r.m, 0, -1, sizeof (cu_limb), 0, 0, z);
  r.exp = (long) e2 + nb;
  mpz_clear (z); mpfr_clear (t);
  return r;
}

/* ---------------------------------------------------------------- part 1 */
template<int PB> __global__ void
k_arith (int n, const cu_freal<PB> *A, const cu_freal<PB> *B,
         cu_freal<PB> *MU, cu_freal<PB> *AD, cu_freal<PB> *SU)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { MU[i] = cu_fmul<PB> (A[i], B[i]); AD[i] = cu_fadd<PB> (A[i], B[i]); SU[i] = cu_fsub<PB> (A[i], B[i]); }
}
template<int PB> __global__ void
k_carith (int n, const cu_fcomplex<PB> *A, const cu_fcomplex<PB> *B,
          cu_fcomplex<PB> *MU, cu_fcomplex<PB> *AD, cu_fcomplex<PB> *SU)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { MU[i] = cu_cmul<PB> (A[i], B[i]); AD[i] = cu_cadd<PB> (A[i], B[i]); SU[i] = cu_csub<PB> (A[i], B[i]); }
}

template<int PB> static cu_freal<PB> rnd_plain (cu_limb *s, int spread)
{
  cu_freal<PB> r; const int N = cu_freal<PB>::N, SB = cu_freal<PB>::SB;
  r.sign = (xs (s) & 1) ? 1 : -1;
  for (int i = 0; i < N; i++) r.m[i] = xs (s);
  r.m[N - 1] |= 1ULL << 63;
  if (SB) r.m[0] &= ~(((cu_limb) 1 << SB) - 1);
  r.exp = (long) (xs (s) % (2 * spread + 1)) - spread;
  return r;
}

/* corner: 0 = random operands, 1 = corner-case generator */
template<int PB> static long
arith (int M, int corner)
{
  typedef cu_freal<PB> F; typedef cu_fcomplex<PB> C;
  cu_limb s = 0x5eed1234abcdULL ^ ((cu_limb) PB << 20) ^ (cu_limb) corner;
  std::vector<F> A (M), B (M), MU (M), AD (M), SU (M);
  for (int i = 0; i < M; i++)
    {
      if (!corner) { int sp = (i & 3) ? 40 : (PB + 200); A[i] = rnd_plain<PB> (&s, sp); B[i] = rnd_plain<PB> (&s, sp); }
      else
        {
          const int k = i % 8;
          if (k < 5) randpair<PB> (&s, A[i], B[i]);
          else if (k < 7) tiepair<PB> (&s, A[i], B[i]);
          else { randpair<PB> (&s, A[i], B[i]); if (xs (&s) & 1) A[i].set_zero (); else B[i].set_zero (); }
        }
    }
  F *dA, *dB, *d1, *d2, *d3; size_t z = (size_t) M * sizeof (F);
  cudaMalloc (&dA, z); cudaMalloc (&dB, z); cudaMalloc (&d1, z); cudaMalloc (&d2, z); cudaMalloc (&d3, z);
  cudaMemcpy (dA, A.data (), z, cudaMemcpyHostToDevice); cudaMemcpy (dB, B.data (), z, cudaMemcpyHostToDevice);
  k_arith<PB><<<(M + 127) / 128, 128>>> (M, dA, dB, d1, d2, d3);
  if (cudaDeviceSynchronize () != cudaSuccess) { printf ("KERNEL ERROR arith PB=%d\n", PB); exit (1); }
  cudaMemcpy (MU.data (), d1, z, cudaMemcpyDeviceToHost); cudaMemcpy (AD.data (), d2, z, cudaMemcpyDeviceToHost);
  cudaMemcpy (SU.data (), d3, z, cudaMemcpyDeviceToHost);
  long bm = 0, ba = 0, bs = 0;
#pragma omp parallel reduction(+:bm,ba,bs)
  {
    mpfr_t a, b, ref, mine; mpfr_inits2 (PB, a, b, ref, mine, (mpfr_ptr) 0);
#pragma omp for
    for (int i = 0; i < M; i++)
      {
        to_mpfr<PB> (a, A[i]); to_mpfr<PB> (b, B[i]);
        mpfr_mul (ref, a, b, MPFR_RNDN); to_mpfr<PB> (mine, MU[i]); bm += !mpfr_equal_p (ref, mine);
        mpfr_add (ref, a, b, MPFR_RNDN); to_mpfr<PB> (mine, AD[i]); ba += !mpfr_equal_p (ref, mine);
        mpfr_sub (ref, a, b, MPFR_RNDN); to_mpfr<PB> (mine, SU[i]); bs += !mpfr_equal_p (ref, mine);
      }
    mpfr_clears (a, b, ref, mine, (mpfr_ptr) 0);
  }
  printf ("CSV,%s,arith,freal,%s,%d,%d,%ld,%ld,%ld\n", MACHINE, corner ? "corner" : "random", PB, M, bm, ba, bs);

  /* complex: consecutive reals paired up */
  const int MC = M / 2;
  const C *cA = (const C *) A.data (), *cB = (const C *) B.data ();
  std::vector<C> CM (MC), CA (MC), CS (MC);
  k_carith<PB><<<(MC + 127) / 128, 128>>> (MC, (C *) dA, (C *) dB, (C *) d1, (C *) d2, (C *) d3);
  if (cudaDeviceSynchronize () != cudaSuccess) { printf ("KERNEL ERROR carith PB=%d\n", PB); exit (1); }
  cudaMemcpy (CM.data (), d1, MC * sizeof (C), cudaMemcpyDeviceToHost);
  cudaMemcpy (CA.data (), d2, MC * sizeof (C), cudaMemcpyDeviceToHost);
  cudaMemcpy (CS.data (), d3, MC * sizeof (C), cudaMemcpyDeviceToHost);
  long cm = 0, ca = 0, cs = 0;
#pragma omp parallel reduction(+:cm,ca,cs)
  {
    mpc_t a, b, ref, mine; mpc_init2 (a, PB); mpc_init2 (b, PB); mpc_init2 (ref, PB); mpc_init2 (mine, PB);
#pragma omp for
    for (int i = 0; i < MC; i++)
      {
        to_mpfr<PB> (mpc_realref (a), cA[i].re); to_mpfr<PB> (mpc_imagref (a), cA[i].im);
        to_mpfr<PB> (mpc_realref (b), cB[i].re); to_mpfr<PB> (mpc_imagref (b), cB[i].im);
        mpc_mul (ref, a, b, MPC_RNDNN);
        to_mpfr<PB> (mpc_realref (mine), CM[i].re); to_mpfr<PB> (mpc_imagref (mine), CM[i].im); cm += mpc_cmp (ref, mine) != 0;
        mpc_add (ref, a, b, MPC_RNDNN);
        to_mpfr<PB> (mpc_realref (mine), CA[i].re); to_mpfr<PB> (mpc_imagref (mine), CA[i].im); ca += mpc_cmp (ref, mine) != 0;
        mpc_sub (ref, a, b, MPC_RNDNN);
        to_mpfr<PB> (mpc_realref (mine), CS[i].re); to_mpfr<PB> (mpc_imagref (mine), CS[i].im); cs += mpc_cmp (ref, mine) != 0;
      }
    mpc_clear (a); mpc_clear (b); mpc_clear (ref); mpc_clear (mine);
  }
  printf ("CSV,%s,arith,fcomplex,%s,%d,%d,%ld,%ld,%ld\n", MACHINE, corner ? "corner" : "random", PB, MC, cm, ca, cs);
  fflush (stdout);
  cudaFree (dA); cudaFree (dB); cudaFree (d1); cudaFree (d2); cudaFree (d3);
  return bm + ba + bs + cm + ca + cs;
}

/* ---------------------------------------------------------------- part 2 */
enum { F_DIV, F_SQRT, F_CBRT, F_EXP, F_EXPM1, F_LOG, F_LOG1P, F_SIN, F_COS, F_TAN, F_ATAN,
       F_SINH, F_COSH, F_ASIN, F_ACOS, F_ATANH, F_POW, NRF,
       G_CDIV = NRF, G_CEXP, G_CLOG, G_CSQRT, G_CSIN, G_CCOS, G_CTAN, G_CSINH, G_CCOSH, NF };
static const char *FN[NF] = { "div", "sqrt", "cbrt", "exp", "expm1", "log", "log1p", "sin", "cos",
  "tan", "atan", "sinh", "cosh", "asin", "acos", "atanh", "pow",
  "cdiv", "cexp", "clog", "csqrt", "csin", "ccos", "ctan", "csinh", "ccosh" };
enum { K_COMMON, K_TINY, K_LARGE, K_CRIT, NK };
static const char *KN[NK] = { "common", "tiny", "large", "crit" };

template<int PB> __global__ void
k_func (int n, int fn, const cu_freal<PB> *A, const cu_freal<PB> *B, cu_freal<PB> *R)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  cu_freal<PB> x = A[i];
  switch (fn)
    {
    case F_DIV:   R[i] = cu_fdiv<PB> (x, B[i]); break;
#ifndef ULP_DIVONLY   /* -DULP_DIVONLY: real and complex division only (used for the 1024-bit check) */
    case F_SQRT:  R[i] = cu_sqrt<PB> (x); break;
    case F_CBRT:  R[i] = cu_cbrt<PB> (x); break;
    case F_EXP:   R[i] = cu_exp<PB> (x); break;
    case F_EXPM1: R[i] = cu_expm1<PB> (x); break;
    case F_LOG:   R[i] = cu_log<PB> (x); break;
    case F_LOG1P: R[i] = cu_log1p<PB> (x); break;
    case F_SIN:   R[i] = cu_sin<PB> (x); break;
    case F_COS:   R[i] = cu_cos<PB> (x); break;
    case F_TAN:   R[i] = cu_tan<PB> (x); break;
    case F_ATAN:  R[i] = cu_atan<PB> (x); break;
    case F_SINH:  R[i] = cu_sinh<PB> (x); break;
    case F_COSH:  R[i] = cu_cosh<PB> (x); break;
    case F_ASIN:  R[i] = cu_asin<PB> (x); break;
    case F_ACOS:  R[i] = cu_acos<PB> (x); break;
    case F_ATANH: R[i] = cu_atanh<PB> (x); break;
    case F_POW:   R[i] = cu_pow<PB> (x, B[i]); break;
#endif
    }
}
template<int PB> __global__ void
k_cfunc (int n, int fn, const cu_fcomplex<PB> *A, const cu_fcomplex<PB> *B, cu_fcomplex<PB> *R)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  cu_fcomplex<PB> z = A[i];
  switch (fn)
    {
    case G_CDIV:  R[i] = cu_cdiv<PB> (z, B[i]); break;
#ifndef ULP_DIVONLY
    case G_CEXP:  R[i] = cu_cexp<PB> (z); break;
    case G_CLOG:  R[i] = cu_clog<PB> (z); break;
    case G_CSQRT: R[i] = cu_csqrt<PB> (z); break;
    case G_CSIN:  R[i] = cu_csin<PB> (z); break;
    case G_CCOS:  R[i] = cu_ccos<PB> (z); break;
    case G_CTAN:  R[i] = cu_ctan<PB> (z); break;
    case G_CSINH: R[i] = cu_csinh<PB> (z); break;
    case G_CCOSH: R[i] = cu_ccosh<PB> (z); break;
#endif
    }
}

static long urange (cu_limb *s, long lo, long hi) { return lo + (long) (xs (s) % (cu_limb) (hi - lo + 1)); }

/* random PB-bit value with exponent in [elo, ehi] */
template<int PB> static cu_freal<PB> rexp (cu_limb *s, long elo, long ehi)
{ cu_freal<PB> r = rnd_plain<PB> (s, 0); r.exp = urange (s, elo, ehi); return r; }

/* x = RN_PB(k*pi/2) + j ulp */
template<int PB> static cu_freal<PB> near_kpih (cu_limb *s)
{
  mpfr_t t; mpfr_init2 (t, PB);
  mpfr_const_pi (t, MPFR_RNDN); mpfr_mul_si (t, t, urange (s, 1, 2000), MPFR_RNDN);
  mpfr_div_2ui (t, t, 1, MPFR_RNDN);
  long j = urange (s, -3, 3);
  for (; j > 0; j--) mpfr_nextabove (t);
  for (; j < 0; j++) mpfr_nextbelow (t);
  if (xs (s) & 1) mpfr_neg (t, t, MPFR_RNDN);
  cu_freal<PB> r = from_mpfr<PB> (t); mpfr_clear (t); return r;
}
/* x = c + sg * u * 2^-j, u in [1,2), j in [1, jmax], rounded to PB bits */
template<int PB> static cu_freal<PB> near_c (cu_limb *s, int c, int sg, long jmax)
{
  mpfr_t t, u; mpfr_init2 (t, PB); mpfr_init2 (u, PB);
  cu_freal<PB> uu = rexp<PB> (s, 1, 1); uu.sign = 1; to_mpfr<PB> (u, uu);
  mpfr_div_2si (u, u, urange (s, 1, jmax), MPFR_RNDN);
  mpfr_set_si (t, c, MPFR_RNDN);
  if (sg > 0) mpfr_add (t, t, u, MPFR_RNDN); else mpfr_sub (t, t, u, MPFR_RNDN);
  cu_freal<PB> r = from_mpfr<PB> (t); mpfr_clears (t, u, (mpfr_ptr) 0); return r;
}

template<int PB> static void
gen (int fn, int kind, cu_limb *s, cu_freal<PB> a[2], cu_freal<PB> b[2])
{
  typedef cu_freal<PB> F;
  const long P = PB;
  for (int j = 0; j < 2; j++) { a[j] = rexp<PB> (s, -3, 3); b[j] = rexp<PB> (s, -3, 3); }
  if (kind == K_TINY)
    for (int j = 0; j < 2; j++) a[j] = rexp<PB> (s, -2 * P, -P / 2);
  switch (fn)
    {
    case F_DIV:
      if (kind == K_COMMON) { a[0] = rexp<PB> (s, -40, 40); b[0] = rexp<PB> (s, -40, 40); }
      if (kind == K_LARGE) { a[0] = rexp<PB> (s, -100000, 100000); b[0] = rexp<PB> (s, -100000, 100000); }
      if (kind == K_CRIT)
        { /* quotient with P+1 significant bits (exact tie) or P bits (exact):
             a = b*c with b of kb bits and c of P+1-kb.. bits, so that a fits P bits */
          F x, y; tiepair<PB> (s, x, y);       /* x*y has P or P+1 bits ... used as (x*y)/y */
          mpfr_t t, u, v; mpfr_inits2 (2 * P + 8, t, u, v, (mpfr_ptr) 0);
          to_mpfr<PB> (u, x); to_mpfr<PB> (v, y);
          mpfr_mul (t, u, v, MPFR_RNDN);       /* exact */
          a[0] = from_mpfr<PB> (t);            /* rounded to P bits when it has P+1 bits */
          b[0] = y;
          mpfr_clears (t, u, v, (mpfr_ptr) 0);
        }
      break;
    case F_SQRT:
      a[0].sign = 1;
      if (kind == K_COMMON) { a[0] = rexp<PB> (s, -40, 40); a[0].sign = 1; }
      if (kind == K_LARGE) { a[0] = rexp<PB> (s, -100000, 100000); a[0].sign = 1; }
      if (kind == K_CRIT)
        { /* squares of numbers with at most P/2 bits: exact results */
          F x; odd_kbits<PB> (x, s, 1 + (int) (xs (s) % (P / 2)));
          mpfr_t t; mpfr_init2 (t, P); to_mpfr<PB> (t, x); mpfr_sqr (t, t, MPFR_RNDN);
          a[0] = from_mpfr<PB> (t); mpfr_clear (t);
        }
      break;
    case F_CBRT:
      if (kind == K_COMMON) a[0] = rexp<PB> (s, -40, 40);
      if (kind == K_LARGE) a[0] = rexp<PB> (s, -100000, 100000);
      if (kind == K_CRIT)
        { F x; odd_kbits<PB> (x, s, 1 + (int) (xs (s) % (P / 3)));
          mpfr_t t, u; mpfr_init2 (t, P); mpfr_init2 (u, P); to_mpfr<PB> (u, x);
          mpfr_sqr (t, u, MPFR_RNDN); mpfr_mul (t, t, u, MPFR_RNDN);
          a[0] = from_mpfr<PB> (t); mpfr_clears (t, u, (mpfr_ptr) 0); }
      break;
    case F_EXP: case F_SINH: case F_COSH: case F_EXPM1:
      if (kind == K_LARGE) a[0] = rexp<PB> (s, 4, 40);
      if (kind == K_CRIT) a[0] = rexp<PB> (s, -8, 2);          /* around the series/formula switch */
      break;
    case F_LOG:
      a[0].sign = 1;
      if (kind == K_COMMON) { a[0] = rexp<PB> (s, -20, 20); a[0].sign = 1; }
      if (kind == K_TINY) { a[0] = rexp<PB> (s, -100000, -1000); a[0].sign = 1; }
      if (kind == K_LARGE) { a[0] = rexp<PB> (s, 1000, 100000); a[0].sign = 1; }
      if (kind == K_CRIT) a[0] = near_c<PB> (s, 1, (xs (s) & 1) ? 1 : -1, P - 1);
      break;
    case F_LOG1P:
      if (kind == K_COMMON) { a[0] = rexp<PB> (s, -8, 3); if (a[0].exp >= 1) a[0].sign = 1; }
      if (kind == K_LARGE) { a[0] = rexp<PB> (s, 4, 100000); a[0].sign = 1; }
      if (kind == K_CRIT) a[0] = near_c<PB> (s, -1, 1, P - 1);  /* -1 + small */
      break;
    case F_SIN: case F_COS: case F_TAN:
      if (kind == K_COMMON) a[0] = rexp<PB> (s, -5, 5);
      if (kind == K_LARGE) a[0] = rexp<PB> (s, 8, 60);
      if (kind == K_CRIT) a[0] = near_kpih<PB> (s);
      break;
    case F_ATAN:
      if (kind == K_LARGE) a[0] = rexp<PB> (s, 4, 2 * P);
      if (kind == K_CRIT) a[0] = near_c<PB> (s, 1, (xs (s) & 1) ? 1 : -1, P - 1);
      break;
    case F_ASIN: case F_ACOS: case F_ATANH:
      if (kind == K_COMMON || kind == K_LARGE) a[0] = rexp<PB> (s, -4, 0);
      if (kind == K_CRIT) { a[0] = near_c<PB> (s, 1, -1, P - 1); if (xs (s) & 1) a[0].sign = -1; }
      break;
    case F_POW:
      a[0].sign = 1;
      if (kind == K_TINY) { a[0] = rexp<PB> (s, -3, 3); a[0].sign = 1; b[0] = rexp<PB> (s, -2 * P, -P / 2); }
      if (kind == K_LARGE) { b[0] = rexp<PB> (s, 3, 20); }
      if (kind == K_CRIT) { a[0] = near_c<PB> (s, 1, (xs (s) & 1) ? 1 : -1, P - 1); b[0] = rexp<PB> (s, -3, 20); }
      break;
    case G_CDIV:
      if (kind == K_COMMON || kind == K_CRIT)
        for (int j = 0; j < 2; j++) { a[j] = rexp<PB> (s, -40, 40); b[j] = rexp<PB> (s, -40, 40); }
      if (kind == K_LARGE)
        for (int j = 0; j < 2; j++) { a[j] = rexp<PB> (s, -100000, 100000); b[j] = rexp<PB> (s, -100000, 100000); }
      if (kind == K_TINY) for (int j = 0; j < 2; j++) b[j] = rexp<PB> (s, -3, 3);
      break;
    case G_CEXP: case G_CSIN: case G_CCOS: case G_CTAN: case G_CSINH: case G_CCOSH:
      {
        int trig = (fn == G_CEXP || fn == G_CSINH || fn == G_CCOSH) ? 1 : 0;   /* part fed to sin/cos */
        if (kind == K_COMMON) for (int j = 0; j < 2; j++) a[j] = rexp<PB> (s, -2, 2);
        if (kind == K_LARGE) { a[trig] = rexp<PB> (s, 8, 60); a[1 - trig] = rexp<PB> (s, 3, 6); }
        if (kind == K_CRIT) { a[trig] = near_kpih<PB> (s); a[1 - trig] = rexp<PB> (s, -2, 2); }
      }
      break;
    case G_CLOG:
      if (kind == K_LARGE) for (int j = 0; j < 2; j++) a[j] = rexp<PB> (s, 1000, 100000);
      if (kind == K_TINY) for (int j = 0; j < 2; j++) a[j] = rexp<PB> (s, -100000, -1000);
      if (kind == K_CRIT)
        { /* |z| close to 1: z = RN(cos t), RN(sin t) */
          mpfr_t t, c, sn; mpfr_inits2 (P, t, c, sn, (mpfr_ptr) 0);
          F tt = rexp<PB> (s, -3, 2); to_mpfr<PB> (t, tt);
          mpfr_sin_cos (sn, c, t, MPFR_RNDN);
          a[0] = from_mpfr<PB> (c); a[1] = from_mpfr<PB> (sn);
          mpfr_clears (t, c, sn, (mpfr_ptr) 0);
        }
      break;
    case G_CSQRT:
      if (kind == K_COMMON) for (int j = 0; j < 2; j++) a[j] = rexp<PB> (s, -40, 40);
      if (kind == K_LARGE) for (int j = 0; j < 2; j++) a[j] = rexp<PB> (s, -100000, 100000);
      if (kind == K_CRIT)
        { a[0] = rexp<PB> (s, -3, 3); a[1] = a[0]; a[1].exp -= urange (s, 1, 2 * P); a[1].sign = (xs (s) & 1) ? 1 : -1;
          a[1].m[0] ^= (cu_limb) 1 << (cu_freal<PB>::SB + 1); }
      break;
    }
}

struct Acc { long n = 0, valid = 0, notcr = 0, ge1 = 0; double mx = 0; };

static void
ulp_err (mpfr_srcptr refhp, mpfr_srcptr mine, int PB, Acc &acc)
{
  /* error in ulp of the correctly rounded PB-bit result */
  mpfr_t cr, d; mpfr_init2 (cr, PB); mpfr_init2 (d, 64);
  mpfr_set (cr, refhp, MPFR_RNDN);
  acc.valid++;
  if (!mpfr_equal_p (cr, mine)) acc.notcr++;
  if (mpfr_zero_p (cr))
    { if (!mpfr_zero_p (mine)) { acc.ge1++; acc.mx = INFINITY; } }
  else
    {
      mpfr_t t; mpfr_init2 (t, mpfr_get_prec (refhp) + 8);
      mpfr_sub (t, refhp, mine, MPFR_RNDN); mpfr_abs (t, t, MPFR_RNDN);
      mpfr_mul_2si (d, t, (long) PB - mpfr_get_exp (cr), MPFR_RNDU);
      double u = mpfr_get_d (d, MPFR_RNDU);
      if (u >= 1.0) acc.ge1++;
      if (u > acc.mx) acc.mx = u;
      mpfr_clear (t);
    }
  mpfr_clears (cr, d, (mpfr_ptr) 0);
}

template<int PB> static void
func (int M, int fn)
{
  typedef cu_freal<PB> F; typedef cu_fcomplex<PB> C;
  const int HP = PB + 192;
  const bool cplx = fn >= NRF;
  for (int kind = 0; kind < NK; kind++)
    {
      cu_limb s = 0xfeed5eedULL ^ ((cu_limb) PB << 24) ^ ((cu_limb) fn << 8) ^ (cu_limb) kind;
      std::vector<C> A (M), B (M), R (M);
      for (int i = 0; i < M; i++)
        { F a[2], b[2]; gen<PB> (fn, kind, &s, a, b); A[i].re = a[0]; A[i].im = a[1]; B[i].re = b[0]; B[i].im = b[1]; }
      Acc acc;
      if (!cplx)
        {
          std::vector<F> a (M), b (M), r (M);
          for (int i = 0; i < M; i++) { a[i] = A[i].re; b[i] = B[i].re; }
          F *dA, *dB, *dR; size_t z = (size_t) M * sizeof (F);
          cudaMalloc (&dA, z); cudaMalloc (&dB, z); cudaMalloc (&dR, z);
          cudaMemcpy (dA, a.data (), z, cudaMemcpyHostToDevice); cudaMemcpy (dB, b.data (), z, cudaMemcpyHostToDevice);
          k_func<PB><<<(M + 127) / 128, 128>>> (M, fn, dA, dB, dR);
          if (cudaDeviceSynchronize () != cudaSuccess) { printf ("KERNEL ERROR %s PB=%d\n", FN[fn], PB); exit (1); }
          cudaMemcpy (r.data (), dR, z, cudaMemcpyDeviceToHost);
          cudaFree (dA); cudaFree (dB); cudaFree (dR);
#pragma omp parallel
          {
            Acc la; mpfr_t x, y, ref, mine; mpfr_init2 (x, PB); mpfr_init2 (y, PB); mpfr_init2 (ref, HP); mpfr_init2 (mine, PB);
#pragma omp for schedule(dynamic,256)
            for (int i = 0; i < M; i++)
              {
                la.n++;
                to_mpfr<PB> (x, a[i]); to_mpfr<PB> (y, b[i]);
                switch (fn)
                  {
                  case F_DIV: mpfr_div (ref, x, y, MPFR_RNDN); break;
                  case F_SQRT: mpfr_sqrt (ref, x, MPFR_RNDN); break;
                  case F_CBRT: mpfr_cbrt (ref, x, MPFR_RNDN); break;
                  case F_EXP: mpfr_exp (ref, x, MPFR_RNDN); break;
                  case F_EXPM1: mpfr_expm1 (ref, x, MPFR_RNDN); break;
                  case F_LOG: mpfr_log (ref, x, MPFR_RNDN); break;
                  case F_LOG1P: mpfr_log1p (ref, x, MPFR_RNDN); break;
                  case F_SIN: mpfr_sin (ref, x, MPFR_RNDN); break;
                  case F_COS: mpfr_cos (ref, x, MPFR_RNDN); break;
                  case F_TAN: mpfr_tan (ref, x, MPFR_RNDN); break;
                  case F_ATAN: mpfr_atan (ref, x, MPFR_RNDN); break;
                  case F_SINH: mpfr_sinh (ref, x, MPFR_RNDN); break;
                  case F_COSH: mpfr_cosh (ref, x, MPFR_RNDN); break;
                  case F_ASIN: mpfr_asin (ref, x, MPFR_RNDN); break;
                  case F_ACOS: mpfr_acos (ref, x, MPFR_RNDN); break;
                  case F_ATANH: mpfr_atanh (ref, x, MPFR_RNDN); break;
                  case F_POW: mpfr_pow (ref, x, y, MPFR_RNDN); break;
                  }
                if (!mpfr_number_p (ref)) continue;          /* outside the domain */
                to_mpfr<PB> (mine, r[i]);
                ulp_err (ref, mine, PB, la);
              }
#pragma omp critical
            { acc.n += la.n; acc.valid += la.valid; acc.notcr += la.notcr; acc.ge1 += la.ge1; if (la.mx > acc.mx) acc.mx = la.mx; }
            mpfr_clears (x, y, ref, mine, (mpfr_ptr) 0);
          }
        }
      else
        {
          C *dA, *dB, *dR; size_t z = (size_t) M * sizeof (C);
          cudaMalloc (&dA, z); cudaMalloc (&dB, z); cudaMalloc (&dR, z);
          cudaMemcpy (dA, A.data (), z, cudaMemcpyHostToDevice); cudaMemcpy (dB, B.data (), z, cudaMemcpyHostToDevice);
          k_cfunc<PB><<<(M + 127) / 128, 128>>> (M, fn, dA, dB, dR);
          if (cudaDeviceSynchronize () != cudaSuccess) { printf ("KERNEL ERROR %s PB=%d\n", FN[fn], PB); exit (1); }
          cudaMemcpy (R.data (), dR, z, cudaMemcpyDeviceToHost);
          cudaFree (dA); cudaFree (dB); cudaFree (dR);
#pragma omp parallel
          {
            Acc la; mpc_t x, y, ref; mpfr_t mine;
            mpc_init2 (x, PB); mpc_init2 (y, PB); mpc_init2 (ref, HP); mpfr_init2 (mine, PB);
#pragma omp for schedule(dynamic,256)
            for (int i = 0; i < M; i++)
              {
                la.n++;
                to_mpfr<PB> (mpc_realref (x), A[i].re); to_mpfr<PB> (mpc_imagref (x), A[i].im);
                to_mpfr<PB> (mpc_realref (y), B[i].re); to_mpfr<PB> (mpc_imagref (y), B[i].im);
                switch (fn)
                  {
                  case G_CDIV: mpc_div (ref, x, y, MPC_RNDNN); break;
                  case G_CEXP: mpc_exp (ref, x, MPC_RNDNN); break;
                  case G_CLOG: mpc_log (ref, x, MPC_RNDNN); break;
                  case G_CSQRT: mpc_sqrt (ref, x, MPC_RNDNN); break;
                  case G_CSIN: mpc_sin (ref, x, MPC_RNDNN); break;
                  case G_CCOS: mpc_cos (ref, x, MPC_RNDNN); break;
                  case G_CTAN: mpc_tan (ref, x, MPC_RNDNN); break;
                  case G_CSINH: mpc_sinh (ref, x, MPC_RNDNN); break;
                  case G_CCOSH: mpc_cosh (ref, x, MPC_RNDNN); break;
                  }
                if (!mpfr_number_p (mpc_realref (ref)) || !mpfr_number_p (mpc_imagref (ref))) continue;
                Acc one;                       /* a complex result counts once */
                to_mpfr<PB> (mine, R[i].re); ulp_err (mpc_realref (ref), mine, PB, one);
                to_mpfr<PB> (mine, R[i].im); ulp_err (mpc_imagref (ref), mine, PB, one);
                la.valid++; la.notcr += one.notcr != 0; la.ge1 += one.ge1 != 0; if (one.mx > la.mx) la.mx = one.mx;
              }
#pragma omp critical
            { acc.n += la.n; acc.valid += la.valid; acc.notcr += la.notcr; acc.ge1 += la.ge1; if (la.mx > acc.mx) acc.mx = la.mx; }
            mpc_clear (x); mpc_clear (y); mpc_clear (ref); mpfr_clear (mine);
          }
        }
      printf ("CSV,%s,func,%s,%s,%d,%ld,%ld,%ld,%ld,%.6g\n", MACHINE, FN[fn], KN[kind], PB,
              acc.n, acc.valid, acc.notcr, acc.ge1, acc.mx);
      fflush (stdout);
    }
}

template<int PB> static void all_func (int M, int only)
{
  for (int fn = 0; fn < NF; fn++)
    {
#ifdef ULP_DIVONLY
      if (fn != F_DIV && fn != G_CDIV) continue;
#endif
      if (only < 0 || only == fn) func<PB> (M, fn);
    }
}

int
main (int argc, char **argv)
{
  int M = 40000, MA = 200000, only = -1; const char *part = "all";
  for (int i = 1; i < argc; i++)
    {
      if (!strcmp (argv[i], "--machine")) MACHINE = argv[++i];
      else if (!strcmp (argv[i], "--m")) M = atoi (argv[++i]);
      else if (!strcmp (argv[i], "--ma")) MA = atoi (argv[++i]);
      else if (!strcmp (argv[i], "--part")) part = argv[++i];
      else if (!strcmp (argv[i], "--fn"))
        { for (int f = 0; f < NF; f++) if (!strcmp (argv[i + 1], FN[f])) only = f; i++; }
    }
  cudaDeviceSetLimit (cudaLimitStackSize, (size_t) 512 * 1024);
  printf ("# fixed-precision layer check; reference: GMP %s, MPFR %s, MPC %s; %d OpenMP threads\n",
          gmp_version, mpfr_get_version (), mpc_get_version (), omp_get_max_threads ());
  printf ("# CSV,machine,arith,type,inputs,PB,cases,mul_mismatch,add_mismatch,sub_mismatch\n");
  printf ("# CSV,machine,func,function,class,PB,inputs,in_domain,not_correctly_rounded,error_ge_1ulp,max_ulp\n");
  long bad = 0;
#if !defined(PBSEL) || PBSEL == 0
  if (!strcmp (part, "all") || !strcmp (part, "arith"))
    for (int corner = 0; corner < 2; corner++)
      {
        bad += arith<32> (MA, corner);  bad += arith<64> (MA, corner);  bad += arith<96> (MA, corner);
        bad += arith<128> (MA, corner); bad += arith<160> (MA, corner); bad += arith<192> (MA, corner);
        bad += arith<256> (MA, corner); bad += arith<288> (MA, corner); bad += arith<384> (MA, corner);
        bad += arith<512> (MA, corner); bad += arith<544> (MA, corner); bad += arith<768> (MA, corner);
        bad += arith<1024> (MA, corner); bad += arith<1056> (MA, corner); bad += arith<2048> (MA, corner);
      }
  if (!strcmp (part, "all") || !strcmp (part, "arith"))
    printf ("# arith: total mismatches %ld\n", bad);
#endif
  /* PBSEL (compile time): 0 = arithmetic part only, 64..1024 = functions at that
     precision only (one binary per precision keeps the nvcc time acceptable);
     undefined = everything in one binary. */
#if !defined(PBSEL)
  if (!strcmp (part, "all") || !strcmp (part, "func"))
    {
      all_func<64> (M, only); all_func<128> (M, only); all_func<256> (M, only);
      all_func<512> (M, only); all_func<1024> (M, only);
    }
#elif PBSEL != 0
  all_func<PBSEL> (M, only);
#endif
  return bad != 0;
}
