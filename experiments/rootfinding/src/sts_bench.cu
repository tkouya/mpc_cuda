/*
 * ============================================================================
 * File: sts_bench.cu
 * ============================================================================
 * Sakurai--Torii--Sugiura simultaneous iteration (Pade parameter m = 4,
 * Algorithm A', formal order 9), three implementations in ONE binary, run on
 * the SAME data (see aberth_bench.cu and root_common.h for the conventions):
 *
 *   cpu : system GMP/MPFR/MPC + OpenMP
 *   mpc : GPU cu_mpc, one block per root (block-assembled Taylor series)
 *   fc  : GPU cu_fcomplex<PB>, one THREAD per root
 * ============================================================================
 */
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <omp.h>

#include <gmp.h>
#include <mpfr.h>
#include <mpc.h>
#include "mpc_cuda.cuh"

#define CPU_MPC_RND  MPC_RNDNN
#define CPU_MPFR_RND MPFR_RNDN
#define GPU_MPC_RND  CU_MPC_RNDNN
#define GPU_MPFR_RND CU_MPFR_RNDN

#ifndef MAXPREC
#define MAXPREC 1024
#endif
#ifndef MAXM
#define MAXM 8                      /* maximum supported Pade parameter m */
#endif
#define GNB 64
#define MAXLIMBS (((MAXPREC) - 1) / GNB + 1)

/* one stack-backed cu_mpc_t (significand on the stack -> survives arena reset) */
#define CU_MPC_DECL_INIT(z, prec)                                              \
    cu_mpc_t z;                                                                \
    cu_mp_limb_t z##_rl[MAXLIMBS], z##_il[MAXLIMBS];                           \
    cu_mpfr_custom_init_set(cu_mpc_realref(z), CU_MPFR_ZERO_KIND, 0, (prec), z##_rl); \
    cu_mpfr_custom_init_set(cu_mpc_imagref(z), CU_MPFR_ZERO_KIND, 0, (prec), z##_il)

/* fixed-size stack-backed cu_mpfr_t with runtime precision */
#define CU_MPFR_DECL_INIT2(z, prec)                                            \
    cu_mpfr_t z;                                                               \
    cu_mp_limb_t z##_l[MAXLIMBS];                                              \
    cu_mpfr_custom_init_set(z, CU_MPFR_ZERO_KIND, 0, (prec), z##_l)

/* an array of (MAXM+1) stack-backed cu_mpc_t, all significands on the stack */
#define CU_MPC_ARR_DECL(name)                                                  \
    cu_mpc_t name[MAXM + 1];                                                   \
    cu_mp_limb_t name##_rl[MAXM + 1][MAXLIMBS], name##_il[MAXM + 1][MAXLIMBS]
#define CU_MPC_ARR_INIT(name, prec)                                            \
    for (int _i = 0; _i <= MAXM; _i++) {                                       \
        cu_mpfr_custom_init_set(cu_mpc_realref(name[_i]), CU_MPFR_ZERO_KIND, 0, (prec), name##_rl[_i]); \
        cu_mpfr_custom_init_set(cu_mpc_imagref(name[_i]), CU_MPFR_ZERO_KIND, 0, (prec), name##_il[_i]); \
    }

#include "root_common.h"
#include "gpu_xfer.cuh"

#define STS_M 4
#define STS_AP 1

/* ======================================================================== *
 *  CPU side: system MPC + OpenMP                                            *
 * ======================================================================== */

static void cpu_poly_eval(int n, const mpc_t *a, const mpc_t z, mpc_t y)
{
    mpc_set(y, a[0], CPU_MPC_RND);
    for (int i = 1; i <= n; i++) { mpc_mul(y, y, z, CPU_MPC_RND); mpc_add(y, y, a[i], CPU_MPC_RND); }
}

static void cpu_poly_taylor(int n, const mpc_t *a, const mpc_t z0, int m, mpc_t *c, mpc_t tmp)
{
    for (int j = 0; j <= m; j++) mpc_set_ui(c[j], 0, CPU_MPC_RND);
    mpc_set(c[0], a[0], CPU_MPC_RND);
    for (int k = 1; k <= n; k++) {
        int jm = (k < m) ? k : m;
        for (int j = jm; j >= 1; j--) {
            mpc_mul(tmp, c[j], z0, CPU_MPC_RND);
            mpc_add(c[j], tmp, c[j - 1], CPU_MPC_RND);
        }
        mpc_mul(tmp, c[0], z0, CPU_MPC_RND);
        mpc_add(c[0], tmp, a[k], CPU_MPC_RND);
    }
}

static void cpu_gk_taylor(int n, int k, const mpc_t *x, const mpc_t *zstar, int m,
                          mpc_t *g, mpc_t c, mpc_t tmp)
{
    for (int j = 0; j <= m; j++) mpc_set_ui(g[j], 0, CPU_MPC_RND);
    mpc_set_ui(g[0], 1, CPU_MPC_RND);
    int deg = 0;
    for (int i = 0; i < n; i++) {
        if (i == k) continue;
        mpc_sub(c, x[k], zstar[i], CPU_MPC_RND);
        int nd = deg + 1;
        int jm = (nd < m) ? nd : m;
        for (int j = jm; j >= 1; j--) {
            mpc_mul(tmp, g[j], c, CPU_MPC_RND);
            mpc_add(g[j], tmp, g[j - 1], CPU_MPC_RND);
        }
        mpc_mul(g[0], g[0], c, CPU_MPC_RND);
        deg = nd;
    }
}

static int cpu_series_div(int m, const mpc_t *num, const mpc_t *den, mpc_t *q,
                          mpc_t s, mpc_t tmp, mpfr_t absden)
{
    mpc_abs(absden, den[0], CPU_MPFR_RND);
    if (mpfr_zero_p(absden)) return -1;
    for (int k = 0; k <= m; k++) {
        mpc_set(s, num[k], CPU_MPC_RND);
        for (int i = 1; i <= k; i++) {
            mpc_mul(tmp, den[i], q[k - i], CPU_MPC_RND);
            mpc_sub(s, s, tmp, CPU_MPC_RND);
        }
        mpc_div(q[k], s, den[0], CPU_MPC_RND);
    }
    return 0;
}

typedef struct {
    mpc_t f[MAXM + 1], fp[MAXM + 1], g[MAXM + 1], q[MAXM + 1];
    mpc_t s, tmp, w, c;
    mpfr_t absval;
} cpu_ws;

/* fixed != 0: run exactly max_iter iterations (throughput measurement) */
static int sts_cpu(int n, const mpc_t *a, mpc_t *x, int m, int useAp, int max_iter,
                   double tol_d, int fixed, mpfr_prec_t prec, int *converged, double *final_delta)
{
    int T = omp_get_max_threads();
    *converged = 0; *final_delta = NAN;

    mpc_t *xnew  = (mpc_t *)malloc((size_t)n * sizeof(mpc_t));
    mpc_t *zstar = (mpc_t *)malloc((size_t)n * sizeof(mpc_t));
    double *step = (double *)malloc((size_t)n * sizeof(double));
    for (int i = 0; i < n; i++) { mpc_init2(xnew[i], prec); mpc_init2(zstar[i], prec); }

    cpu_ws *ws = (cpu_ws *)malloc((size_t)T * sizeof(cpu_ws));
    for (int t = 0; t < T; t++) {
        for (int j = 0; j <= m; j++) {
            mpc_init2(ws[t].f[j], prec); mpc_init2(ws[t].fp[j], prec);
            mpc_init2(ws[t].g[j], prec); mpc_init2(ws[t].q[j], prec);
        }
        mpc_init2(ws[t].s, prec); mpc_init2(ws[t].tmp, prec);
        mpc_init2(ws[t].w, prec); mpc_init2(ws[t].c, prec);
        mpfr_init2(ws[t].absval, prec);
    }

    int it;
    for (it = 0; it < max_iter; it++) {
        if (useAp) {
            #pragma omp parallel for schedule(static)
            for (int k = 0; k < n; k++) {
                cpu_ws *W = &ws[omp_get_thread_num()];
                cpu_poly_taylor(n, a, x[k], m, W->f, W->tmp);
                for (int j = 0; j <= m - 1; j++)
                    mpc_mul_ui(W->fp[j], W->f[j + 1], (unsigned long)(j + 1), CPU_MPC_RND);
                if (cpu_series_div(m - 1, W->fp, W->f, W->q, W->s, W->tmp, W->absval) != 0) {
                    mpc_set(zstar[k], x[k], CPU_MPC_RND);
                } else {
                    mpc_abs(W->absval, W->q[m - 1], CPU_MPFR_RND);
                    if (mpfr_zero_p(W->absval)) mpc_set(zstar[k], x[k], CPU_MPC_RND);
                    else { mpc_div(W->w, W->q[m - 2], W->q[m - 1], CPU_MPC_RND);
                           mpc_add(zstar[k], x[k], W->w, CPU_MPC_RND); }
                }
            }
        } else {
            #pragma omp parallel for schedule(static)
            for (int k = 0; k < n; k++) mpc_set(zstar[k], x[k], CPU_MPC_RND);
        }

        #pragma omp parallel for schedule(static)
        for (int k = 0; k < n; k++) {
            cpu_ws *W = &ws[omp_get_thread_num()];
            cpu_poly_taylor(n, a, x[k], m, W->f, W->tmp);
            cpu_gk_taylor(n, k, x, zstar, m, W->g, W->c, W->tmp);
            if (cpu_series_div(m, W->g, W->f, W->q, W->s, W->tmp, W->absval) != 0) {
                mpc_set(xnew[k], x[k], CPU_MPC_RND);
            } else {
                mpc_abs(W->absval, W->q[m], CPU_MPFR_RND);
                if (mpfr_zero_p(W->absval)) mpc_set(xnew[k], x[k], CPU_MPC_RND);
                else { mpc_div(W->w, W->q[m - 1], W->q[m], CPU_MPC_RND);
                       mpc_add(xnew[k], x[k], W->w, CPU_MPC_RND); }
            }
            mpc_sub(W->tmp, xnew[k], x[k], CPU_MPC_RND);
            mpc_abs(W->absval, W->tmp, CPU_MPFR_RND);
            step[k] = mpfr_get_d(W->absval, CPU_MPFR_RND);
        }

        double mstep = 0.0;
        for (int k = 0; k < n; k++) { mpc_set(x[k], xnew[k], CPU_MPC_RND); if (!(step[k] <= mstep)) mstep = step[k]; }
        *final_delta = mstep;
        { int s_ = rc_stop(it, mstep, tol_d, fixed); if (s_ == 1) *converged = 1; if (s_ && !fixed) { it++; break; } }
    }

    for (int i = 0; i < n; i++) { mpc_clear(xnew[i]); mpc_clear(zstar[i]); }
    for (int t = 0; t < T; t++) {
        for (int j = 0; j <= m; j++) { mpc_clear(ws[t].f[j]); mpc_clear(ws[t].fp[j]); mpc_clear(ws[t].g[j]); mpc_clear(ws[t].q[j]); }
        mpc_clear(ws[t].s); mpc_clear(ws[t].tmp); mpc_clear(ws[t].w); mpc_clear(ws[t].c); mpfr_clear(ws[t].absval);
    }
    free(xnew); free(zstar); free(step); free(ws);
    return it;
}
/* ======================================================================== *
 *  GPU side: mpc_cuda (cu_mpc_*)                                            *
 * ======================================================================== */

__device__ static void dev_poly_taylor(int n, const cu___mpc_struct *a, cu_mpc_srcptr z0,
                                        int m, cu_mpc_t *c, cu_mpc_ptr tmp)
{
    for (int j = 0; j <= m; j++) cu_mpc_set_ui(c[j], 0, GPU_MPC_RND);
    cu_mpc_set(c[0], &a[0], GPU_MPC_RND);
    for (int k = 1; k <= n; k++) {
        mpc_cuda_arena_reset();
        int jm = (k < m) ? k : m;
        for (int j = jm; j >= 1; j--) {
            cu_mpc_mul(tmp, c[j], z0, GPU_MPC_RND);
            cu_mpc_add(c[j], tmp, c[j - 1], GPU_MPC_RND);
        }
        cu_mpc_mul(tmp, c[0], z0, GPU_MPC_RND);
        cu_mpc_add(c[0], tmp, &a[k], GPU_MPC_RND);
    }
}

/* r = A*B truncated to degree m; r must not alias A or B. */
__device__ static void gpu_series_mul(int m, cu_mpc_t *r, const cu_mpc_t *A, const cu_mpc_t *B, int prec)
{
    CU_MPC_DECL_INIT(acc, prec);
    CU_MPC_DECL_INIT(t2, prec);
    for (int j = 0; j <= m; ++j) {
        cu_mpc_set_ui(acc, 0, GPU_MPC_RND);
        for (int i = 0; i <= j; ++i) {
            mpc_cuda_arena_reset();
            cu_mpc_mul(t2, A[i], B[j - i], GPU_MPC_RND);
            cu_mpc_add(acc, acc, t2, GPU_MPC_RND);
        }
        cu_mpc_set(r[j], acc, GPU_MPC_RND);
    }
}

/* out = (xk + w)^e truncated to degree m, by binary powering of the series. */
__device__ static void gpu_series_pow_xw(int m, cu_mpc_t *out, cu_mpc_srcptr xk,
                                         unsigned long e, int prec)
{
    CU_MPC_ARR_DECL(base); CU_MPC_ARR_INIT(base, prec);
    CU_MPC_ARR_DECL(tmp);  CU_MPC_ARR_INIT(tmp, prec);
    for (int j = 0; j <= m; ++j) cu_mpc_set_ui(out[j], 0, GPU_MPC_RND);
    cu_mpc_set_ui(out[0], 1, GPU_MPC_RND);
    cu_mpc_set(base[0], xk, GPU_MPC_RND);
    if (m >= 1) cu_mpc_set_ui(base[1], 1, GPU_MPC_RND);
    while (e) {
        if (e & 1) {
            gpu_series_mul(m, tmp, out, base, prec);
            for (int j = 0; j <= m; ++j) cu_mpc_set(out[j], tmp[j], GPU_MPC_RND);
        }
        e >>= 1;
        if (e) {
            gpu_series_mul(m, tmp, base, base, prec);
            for (int j = 0; j <= m; ++j) cu_mpc_set(base[j], tmp[j], GPU_MPC_RND);
        }
    }
}

/* Assemble f = Taylor series of p(x_k + w) (degree m) into this block's
 * scratch row 0 by CHUNKED TAYLOR SHIFT:  p(z) = sum_t s_t(z) z^(t*L), thread
 * t shifts its own chunk (the contiguous descending slice a[n-hi..n-lo]) and
 * multiplies by the truncated series (x_k+w)^(t*L); a tree of truncated series
 * ADDITIONS combines the rows.  srow = sred + k*T*(m+1). */
__device__ static void blk_f_series(int n, int m, int prec, const cu___mpc_struct *a,
                                    cu_mpc_srcptr xk, cu___mpc_struct *srow)
{
    int t = threadIdx.x, T = blockDim.x;
    cu___mpc_struct *row = srow + (size_t)t * (m + 1);

    int N = n + 1, L = (N + T - 1) / T;
    int lo = t * L;
    int hi = ((lo + L <= N) ? lo + L : N) - 1;

    if (lo < N) {
        CU_MPC_ARR_DECL(cloc); CU_MPC_ARR_INIT(cloc, prec);
        CU_MPC_ARR_DECL(u);    CU_MPC_ARR_INIT(u, prec);
        CU_MPC_DECL_INIT(tmp, prec);
        dev_poly_taylor(hi - lo, a + (n - hi), xk, m, cloc, tmp);
        gpu_series_pow_xw(m, u, xk, (unsigned long)lo, prec);
        gpu_series_mul(m, (cu_mpc_t *)row, cloc, u, prec);
    } else {
        for (int j = 0; j <= m; ++j) cu_mpc_set_ui(&row[j], 0, GPU_MPC_RND);
    }
    __syncthreads();
    for (int h = T >> 1; h; h >>= 1) {
        if (t < h) {
            cu___mpc_struct *o = srow + (size_t)(t + h) * (m + 1);
            for (int j = 0; j <= m; ++j) {
                mpc_cuda_arena_reset();
                cu_mpc_add(&row[j], &row[j], &o[j], GPU_MPC_RND);
            }
        }
        __syncthreads();
    }
}

/* Assemble g_k = prod_{i!=k}(x_k + w - zstar[i]) truncated to degree m into
 * this block's scratch row 0 by a FACTOR-PRODUCT TREE: thread t multiplies its
 * strided factor subset locally, then a tree of truncated series
 * MULTIPLICATIONS combines the rows (log2 T levels of O(m^2) MP work). */
__device__ static void blk_g_series(int k, int n, int m, int prec,
                                    const cu___mpc_struct *x, const cu___mpc_struct *zstar,
                                    cu___mpc_struct *srow)
{
    int t = threadIdx.x, T = blockDim.x;
    cu___mpc_struct *row = srow + (size_t)t * (m + 1);

    CU_MPC_ARR_DECL(g); CU_MPC_ARR_INIT(g, prec);
    CU_MPC_DECL_INIT(c, prec);
    CU_MPC_DECL_INIT(tmp, prec);
    cu_mpc_set_ui(g[0], 1, GPU_MPC_RND);
    for (int i = t; i < n; i += T) {
        if (i == k) continue;
        mpc_cuda_arena_reset();
        cu_mpc_sub(c, &x[k], &zstar[i], GPU_MPC_RND);
        for (int j = m; j >= 1; --j) {
            mpc_cuda_arena_reset();
            cu_mpc_mul(tmp, g[j], c, GPU_MPC_RND);
            cu_mpc_add(g[j], tmp, g[j - 1], GPU_MPC_RND);
        }
        mpc_cuda_arena_reset();
        cu_mpc_mul(g[0], g[0], c, GPU_MPC_RND);
    }
    for (int j = 0; j <= m; ++j) {
        mpc_cuda_arena_reset();
        cu_mpc_set(&row[j], g[j], GPU_MPC_RND);
    }
    __syncthreads();
    {
        CU_MPC_ARR_DECL(tt); CU_MPC_ARR_INIT(tt, prec);
        for (int h = T >> 1; h; h >>= 1) {
            if (t < h) {
                gpu_series_mul(m, tt, (const cu_mpc_t *)row,
                               (const cu_mpc_t *)(srow + (size_t)(t + h) * (m + 1)), prec);
                for (int j = 0; j <= m; ++j) cu_mpc_set(&row[j], tt[j], GPU_MPC_RND);
            }
            __syncthreads();
        }
    }
}

__device__ static int dev_series_div(int m, const cu_mpc_t *num, const cu_mpc_t *den,
                                      cu_mpc_t *q, cu_mpc_ptr s, cu_mpc_ptr tmp, cu_mpfr_ptr absden)
{
    cu_mpc_abs(absden, den[0], GPU_MPFR_RND);
    if (cu_mpfr_zero_p(absden)) return -1;
    for (int k = 0; k <= m; k++) {
        mpc_cuda_arena_reset();
        cu_mpc_set(s, num[k], GPU_MPC_RND);
        for (int i = 1; i <= k; i++) {
            cu_mpc_mul(tmp, den[i], q[k - i], GPU_MPC_RND);
            cu_mpc_sub(s, s, tmp, GPU_MPC_RND);
        }
        cu_mpc_div(q[k], s, den[0], GPU_MPC_RND);
    }
    return 0;
}

/* phase pre (one block per root k = blockIdx.x):
 * zstar[k] (A': Pade on f'/f via block-assembled f; A: identity z*=x). */
__global__ void k_pre(int n, int prec, int m, int useAp, const cu___mpc_struct *a,
                      const cu___mpc_struct *x, cu___mpc_struct *zstar,
                      cu___mpc_struct *sred)
{
    int k = blockIdx.x;
    int t = threadIdx.x, T = blockDim.x;
    cu___mpc_struct *srow = sred + (size_t)k * T * (m + 1);

    if (!useAp) {
        if (t == 0) { mpc_cuda_arena_reset(); cu_mpc_set(&zstar[k], &x[k], GPU_MPC_RND); }
        return;
    }

    blk_f_series(n, m, prec, a, &x[k], srow);

    if (t == 0) {
        CU_MPC_ARR_DECL(farr); CU_MPC_ARR_INIT(farr, prec);
        CU_MPC_ARR_DECL(fp);   CU_MPC_ARR_INIT(fp, prec);
        CU_MPC_ARR_DECL(q);    CU_MPC_ARR_INIT(q, prec);
        CU_MPC_DECL_INIT(s, prec);
        CU_MPC_DECL_INIT(tmp, prec);
        CU_MPC_DECL_INIT(w, prec);
        CU_MPFR_DECL_INIT2(absval, prec);

        for (int j = 0; j <= m; ++j) { mpc_cuda_arena_reset(); cu_mpc_set(farr[j], &srow[j], GPU_MPC_RND); }
        for (int j = 0; j <= m - 1; ++j) {
            mpc_cuda_arena_reset();
            cu_mpc_mul_ui(fp[j], farr[j + 1], (unsigned long)(j + 1), GPU_MPC_RND);
        }
        if (dev_series_div(m - 1, fp, farr, q, s, tmp, absval) != 0) {
            cu_mpc_set(&zstar[k], &x[k], GPU_MPC_RND);
        } else {
            cu_mpc_abs(absval, q[m - 1], GPU_MPFR_RND);
            if (cu_mpfr_zero_p(absval)) cu_mpc_set(&zstar[k], &x[k], GPU_MPC_RND);
            else {
                mpc_cuda_arena_reset();
                cu_mpc_div(w, q[m - 2], q[m - 1], GPU_MPC_RND);
                cu_mpc_add(&zstar[k], &x[k], w, GPU_MPC_RND);
            }
        }
    }
}

/* phase main (one block per root k = blockIdx.x):
 * xnew[k] from the g_k(z)/f(z) Pade zero; f and g block-assembled. */
__global__ void k_main(int n, int prec, int m, const cu___mpc_struct *a,
                       const cu___mpc_struct *x, const cu___mpc_struct *zstar,
                       cu___mpc_struct *xnew, double *step, cu___mpc_struct *sred)
{
    int k = blockIdx.x;
    int t = threadIdx.x, T = blockDim.x;
    cu___mpc_struct *srow = sred + (size_t)k * T * (m + 1);

    blk_f_series(n, m, prec, a, &x[k], srow);

    /* thread 0 must copy f out of the scratch before g overwrites it */
    CU_MPC_ARR_DECL(farr); CU_MPC_ARR_INIT(farr, prec);
    if (t == 0)
        for (int j = 0; j <= m; ++j) { mpc_cuda_arena_reset(); cu_mpc_set(farr[j], &srow[j], GPU_MPC_RND); }
    __syncthreads();

    blk_g_series(k, n, m, prec, x, zstar, srow);

    if (t == 0) {
        CU_MPC_ARR_DECL(garr); CU_MPC_ARR_INIT(garr, prec);
        CU_MPC_ARR_DECL(q);    CU_MPC_ARR_INIT(q, prec);
        CU_MPC_DECL_INIT(s, prec);
        CU_MPC_DECL_INIT(tmp, prec);
        CU_MPC_DECL_INIT(w, prec);
        CU_MPFR_DECL_INIT2(absval, prec);

        for (int j = 0; j <= m; ++j) { mpc_cuda_arena_reset(); cu_mpc_set(garr[j], &srow[j], GPU_MPC_RND); }
        if (dev_series_div(m, garr, farr, q, s, tmp, absval) != 0) {
            cu_mpc_set(&xnew[k], &x[k], GPU_MPC_RND);
        } else {
            cu_mpc_abs(absval, q[m], GPU_MPFR_RND);
            if (cu_mpfr_zero_p(absval)) cu_mpc_set(&xnew[k], &x[k], GPU_MPC_RND);
            else {
                mpc_cuda_arena_reset();
                cu_mpc_div(w, q[m - 1], q[m], GPU_MPC_RND);
                cu_mpc_add(&xnew[k], &x[k], w, GPU_MPC_RND);
            }
        }
        mpc_cuda_arena_reset();
        cu_mpc_sub(tmp, &xnew[k], &x[k], GPU_MPC_RND);
        cu_mpc_abs(absval, tmp, GPU_MPFR_RND);
        step[k] = cu_mpfr_get_d(absval, GPU_MPFR_RND);
    }
}

/* phase finish: x[k] <- xnew[k]. */
__global__ void k_finish(int n, const cu___mpc_struct *xnew, cu___mpc_struct *x)
{
    int stride = gridDim.x * blockDim.x;
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < n; k += stride) {
        mpc_cuda_arena_reset();
        cu_mpc_set(&x[k], &xnew[k], GPU_MPC_RND);
    }
}

struct gpu_out { int iters; int converged; double ms; double final_delta;
                 FlatVec roots; uint64_t coeff_hash, init_hash; };

static gpu_out sts_gpu_mpc(int n, int prec, const FlatVec &fa, const FlatVec &fx, int m, int useAp,
                           int max_iter, double tol_d, int fixed, int tpb, size_t slab_bytes)
{
    int T = tpb, sblocks = (n + 63) / 64;
    cu___mpc_struct *d_a, *d_x, *d_xnew, *d_zstar, *d_sred;
    CUCHECK(cudaMalloc(&d_a, (size_t)(n + 1) * sizeof(cu___mpc_struct)));
    CUCHECK(cudaMalloc(&d_x, (size_t)n * sizeof(cu___mpc_struct)));
    CUCHECK(cudaMalloc(&d_xnew, (size_t)n * sizeof(cu___mpc_struct)));
    CUCHECK(cudaMalloc(&d_zstar, (size_t)n * sizeof(cu___mpc_struct)));
    CUCHECK(cudaMalloc(&d_sred, (size_t)n * T * (m + 1) * sizeof(cu___mpc_struct)));
    double *d_step; CUCHECK(cudaMalloc(&d_step, (size_t)n * sizeof(double)));

    arena_off();
    kx_alloc<<<sblocks, 64>>>(n + 1, prec, d_a);
    kx_alloc<<<sblocks, 64>>>(n, prec, d_x);
    kx_alloc<<<sblocks, 64>>>(n, prec, d_xnew);
    kx_alloc<<<sblocks, 64>>>(n, prec, d_zstar);
    kx_alloc<<<n, T>>>(n * T * (m + 1), prec, d_sred);
    CUCHECK(cudaDeviceSynchronize());
    xf_upload(d_a, fa, prec);
    xf_upload(d_x, fx, prec);

    gpu_out R;
    R.coeff_hash = rc_hash(xf_download(d_a, n + 1, prec));
    R.init_hash  = rc_hash(xf_download(d_x, n, prec));

    ArenaH ar = arena_on((size_t)n * T, slab_bytes);
    double *h_step = (double *)malloc((size_t)n * sizeof(double));

    cudaEvent_t e0, e1; CUCHECK(cudaEventCreate(&e0)); CUCHECK(cudaEventCreate(&e1));
    CUCHECK(cudaEventRecord(e0));
    int it; R.converged = 0; R.final_delta = NAN;
    for (it = 0; it < max_iter; it++) {
        k_pre<<<n, T>>>(n, prec, m, useAp, d_a, d_x, d_zstar, d_sred);
        k_main<<<n, T>>>(n, prec, m, d_a, d_x, d_zstar, d_xnew, d_step, d_sred);
        k_finish<<<sblocks, 64>>>(n, d_xnew, d_x);
        CUCHECK(cudaMemcpy(h_step, d_step, (size_t)n * sizeof(double), cudaMemcpyDeviceToHost));
        double md = 0.0;
        for (int i = 0; i < n; i++) if (!(h_step[i] <= md)) md = h_step[i];
        R.final_delta = md;
        { int s_ = rc_stop(it, md, tol_d, fixed); if (s_ == 1) R.converged = 1; if (s_ && !fixed) { it++; break; } }
    }
    CUCHECK(cudaEventRecord(e1));
    CUCHECK(cudaEventSynchronize(e1));
    float gms = 0.0f; CUCHECK(cudaEventElapsedTime(&gms, e0, e1));
    R.iters = it; R.ms = gms;

    R.roots = xf_download(d_x, n, prec);

    arena_release(ar);
    kx_free<<<sblocks, 64>>>(n + 1, d_a);
    kx_free<<<sblocks, 64>>>(n, d_x);
    kx_free<<<sblocks, 64>>>(n, d_xnew);
    kx_free<<<sblocks, 64>>>(n, d_zstar);
    kx_free<<<n, T>>>(n * T * (m + 1), d_sred);
    CUCHECK(cudaDeviceSynchronize());
    free(h_step);
    cudaFree(d_a); cudaFree(d_x); cudaFree(d_xnew); cudaFree(d_zstar); cudaFree(d_sred); cudaFree(d_step);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return R;
}

/* ---- GPU, fixed-precision layer: one thread per root ---- */

template<int PB> using FR = cu_fp::cu_freal<PB>;
template<int PB> using FC = cu_fp::cu_fcomplex<PB>;

template<int PB> __host__ __device__ static inline bool fc_is_zero(const FC<PB>& z)
{ return z.re.is_zero() && z.im.is_zero(); }
template<int PB> __host__ __device__ static inline FC<PB> fc_mul_si(const FC<PB>& z, long k)
{ FR<PB> s = cu_fp::cu_from_si<PB>(k); return FC<PB>(z.re * s, z.im * s); }
template<int PB> __host__ __device__ static inline double fc_abs_d(const FC<PB>& z)
{ return cu_fp::cu_sqrt<PB>(z.re * z.re + z.im * z.im).to_double(); }

/* first m+1 Taylor coefficients of p around z0 (descending coeffs a[0..n]) */
template<int PB> __device__ static void d_poly_taylor(int n, const FC<PB>* a, FC<PB> z0,
                                                      int m, FC<PB>* c)
{
    for (int j = 0; j <= m; j++) c[j] = FC<PB>(0.0, 0.0);
    c[0] = a[0];
    for (int k = 1; k <= n; k++) {
        int jm = (k < m) ? k : m;
        for (int j = jm; j >= 1; j--) c[j] = c[j] * z0 + c[j - 1];
        c[0] = c[0] * z0 + a[k];
    }
}

/* g_k = prod_{i!=k} ((x_k - zstar_i) + w), truncated to degree m */
template<int PB> __device__ static void d_gk_taylor(int n, int k, const FC<PB>* x,
                                                    const FC<PB>* zstar, int m, FC<PB>* g)
{
    for (int j = 0; j <= m; j++) g[j] = FC<PB>(0.0, 0.0);
    g[0] = FC<PB>(1.0, 0.0);
    int deg = 0;
    for (int i = 0; i < n; i++) {
        if (i == k) continue;
        FC<PB> c = x[k] - zstar[i];
        int nd = deg + 1, jm = (nd < m) ? nd : m;
        for (int j = jm; j >= 1; j--) g[j] = g[j] * c + g[j - 1];
        g[0] = g[0] * c;
        deg = nd;
    }
}

/* q = num/den as truncated power series (degree m); -1 if den[0]=0 */
template<int PB> __device__ static int d_series_div(int m, const FC<PB>* num,
                                                    const FC<PB>* den, FC<PB>* q)
{
    if (fc_is_zero<PB>(den[0])) return -1;
    for (int k = 0; k <= m; k++) {
        FC<PB> s = num[k];
        for (int i = 1; i <= k; i++) s = s - den[i] * q[k - i];
        q[k] = cu_fp::cu_cdiv<PB>(s, den[0]);
    }
    return 0;
}

/* A': pre-improve zstar[k] from the [.] Pade of f'/f; A: zstar[k]=x[k] */
template<int PB> __global__ void kf_pre(int n, int m, int useAp, const FC<PB>* a,
                                        const FC<PB>* x, FC<PB>* zstar)
{
    int stride = gridDim.x * blockDim.x;
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < n; k += stride) {
        if (!useAp) { zstar[k] = x[k]; continue; }
        FC<PB> f[MAXM + 1], fp[MAXM + 1], q[MAXM + 1];
        d_poly_taylor<PB>(n, a, x[k], m, f);
        for (int j = 0; j <= m - 1; j++) fp[j] = fc_mul_si<PB>(f[j + 1], j + 1);
        if (d_series_div<PB>(m - 1, fp, f, q) != 0) { zstar[k] = x[k]; continue; }
        if (fc_is_zero<PB>(q[m - 1])) zstar[k] = x[k];
        else zstar[k] = x[k] + cu_fp::cu_cdiv<PB>(q[m - 2], q[m - 1]);
    }
}

/* main STS-Pade step: xnew[k] from the [.] Pade of g_k/f */
template<int PB> __global__ void kf_main(int n, int m, const FC<PB>* a, const FC<PB>* x,
                                         const FC<PB>* zstar, FC<PB>* xnew, double* step)
{
    int stride = gridDim.x * blockDim.x;
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < n; k += stride) {
        FC<PB> f[MAXM + 1], g[MAXM + 1], q[MAXM + 1];
        d_poly_taylor<PB>(n, a, x[k], m, f);
        d_gk_taylor<PB>(n, k, x, zstar, m, g);
        FC<PB> xn;
        if (d_series_div<PB>(m, g, f, q) != 0) xn = x[k];
        else if (fc_is_zero<PB>(q[m])) xn = x[k];
        else xn = x[k] + cu_fp::cu_cdiv<PB>(q[m - 1], q[m]);
        xnew[k] = xn;
        step[k] = fc_abs_d<PB>(xn - x[k]);
    }
}

template<int PB> __global__ void kf_finish(int n, const FC<PB>* xnew, FC<PB>* x)
{
    int stride = gridDim.x * blockDim.x;
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < n; k += stride) x[k] = xnew[k];
}

template<int PB> static gpu_out sts_gpu_fc_t(int n, const FlatVec &fa, const FlatVec &fx, int m, int useAp,
                                             int max_iter, double tol_d, int fixed, int tpb)
{
    int grid = (n + tpb - 1) / tpb;
    FC<PB> *h_a = (FC<PB>*)malloc((size_t)(n + 1) * sizeof(FC<PB>));
    FC<PB> *h_x = (FC<PB>*)malloc((size_t)n * sizeof(FC<PB>));
    fc_from_flat<PB>(h_a, fa);
    fc_from_flat<PB>(h_x, fx);

    FC<PB> *d_a, *d_x, *d_xnew, *d_zstar;
    CUCHECK(cudaMalloc(&d_a, (size_t)(n + 1) * sizeof(FC<PB>)));
    CUCHECK(cudaMalloc(&d_x, (size_t)n * sizeof(FC<PB>)));
    CUCHECK(cudaMalloc(&d_xnew, (size_t)n * sizeof(FC<PB>)));
    CUCHECK(cudaMalloc(&d_zstar, (size_t)n * sizeof(FC<PB>)));
    CUCHECK(cudaMemcpy(d_a, h_a, (size_t)(n + 1) * sizeof(FC<PB>), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(d_x, h_x, (size_t)n * sizeof(FC<PB>), cudaMemcpyHostToDevice));
    double *d_step; CUCHECK(cudaMalloc(&d_step, (size_t)n * sizeof(double)));
    double *h_step = (double*)malloc((size_t)n * sizeof(double));

    gpu_out R;
    CUCHECK(cudaMemcpy(h_a, d_a, (size_t)(n + 1) * sizeof(FC<PB>), cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(h_x, d_x, (size_t)n * sizeof(FC<PB>), cudaMemcpyDeviceToHost));
    R.coeff_hash = rc_hash(fc_to_flat<PB>(h_a, n + 1));
    R.init_hash  = rc_hash(fc_to_flat<PB>(h_x, n));

    cudaEvent_t e0, e1; CUCHECK(cudaEventCreate(&e0)); CUCHECK(cudaEventCreate(&e1));
    CUCHECK(cudaEventRecord(e0));
    int it; R.converged = 0; R.final_delta = NAN;
    for (it = 0; it < max_iter; it++) {
        kf_pre<PB><<<grid, tpb>>>(n, m, useAp, d_a, d_x, d_zstar);
        kf_main<PB><<<grid, tpb>>>(n, m, d_a, d_x, d_zstar, d_xnew, d_step);
        kf_finish<PB><<<grid, tpb>>>(n, d_xnew, d_x);
        CUCHECK(cudaMemcpy(h_step, d_step, (size_t)n * sizeof(double), cudaMemcpyDeviceToHost));
        double md = 0.0;
        for (int i = 0; i < n; i++) if (!(h_step[i] <= md)) md = h_step[i];
        R.final_delta = md;
        { int s_ = rc_stop(it, md, tol_d, fixed); if (s_ == 1) R.converged = 1; if (s_ && !fixed) { it++; break; } }
    }
    CUCHECK(cudaEventRecord(e1));
    CUCHECK(cudaEventSynchronize(e1));
    float gms = 0.0f; CUCHECK(cudaEventElapsedTime(&gms, e0, e1));
    R.iters = it; R.ms = gms;

    CUCHECK(cudaMemcpy(h_x, d_x, (size_t)n * sizeof(FC<PB>), cudaMemcpyDeviceToHost));
    R.roots = fc_to_flat<PB>(h_x, n);

    free(h_step); free(h_a); free(h_x);
    cudaFree(d_a); cudaFree(d_x); cudaFree(d_xnew); cudaFree(d_zstar); cudaFree(d_step);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return R;
}

static gpu_out sts_gpu_fc(int n, int prec, const FlatVec &fa, const FlatVec &fx, int m, int useAp,
                          int max_iter, double tol_d, int fixed, int tpb)
{
    switch (prec) {
        case 128:  return sts_gpu_fc_t<128>(n, fa, fx, m, useAp, max_iter, tol_d, fixed, tpb);
        case 256:  return sts_gpu_fc_t<256>(n, fa, fx, m, useAp, max_iter, tol_d, fixed, tpb);
        case 512:  return sts_gpu_fc_t<512>(n, fa, fx, m, useAp, max_iter, tol_d, fixed, tpb);
        default:   return sts_gpu_fc_t<1024>(n, fa, fx, m, useAp, max_iter, tol_d, fixed, tpb);
    }
}

#define METHOD "sts"
#define DEFAULT_FIXED_ITERS 12
#define DEFAULT_MAX_ITERS 400

/* slab per launched thread for the cu_mpc path (as in the earlier program) */
static size_t mpc_slab(long prec) { return (size_t)((prec + 255) / 256) * 128 * 1024; }

static void run_cpu(const Args &A, const mpc_t *a, const mpc_t *x0, mpc_t *x, double tol_d, RunStat &S)
{
    int fixed = (A.mode == "fixed");
    for (int r = 0; r < A.reps; r++) {
        for (int i = 0; i < A.n; i++) mpc_set(x[i], x0[i], CPU_MPC_RND);
        double t0 = omp_get_wtime();
        S.iters = sts_cpu(A.n, a, x, STS_M, STS_AP, A.iters, tol_d, fixed, A.prec, &S.converged, &S.final_delta);
        S.ms.push_back((omp_get_wtime() - t0) * 1.0e3); S.stop = rc_last_stop;
        if (!fixed && !S.converged) break;
    }
}

static gpu_out run_gpu(const Args &A, const char *impl, const FlatVec &fa, const FlatVec &fx,
                       double tol_d, RunStat &S)
{
    int fixed = (A.mode == "fixed");
    int is_mpc = (strcmp(impl, "mpc") == 0);
    gpu_out G;
    if (is_mpc) sts_gpu_mpc(A.n, (int)A.prec, fa, fx, STS_M, STS_AP, 1, tol_d, 1, A.tpb, mpc_slab(A.prec));
    else        sts_gpu_fc(A.n, (int)A.prec, fa, fx, STS_M, STS_AP, 1, tol_d, 1, A.tpb);
    for (int r = 0; r < A.reps; r++) {
        G = is_mpc ? sts_gpu_mpc(A.n, (int)A.prec, fa, fx, STS_M, STS_AP, A.iters, tol_d, fixed, A.tpb, mpc_slab(A.prec))
                   : sts_gpu_fc(A.n, (int)A.prec, fa, fx, STS_M, STS_AP, A.iters, tol_d, fixed, A.tpb);
        S.ms.push_back(G.ms); S.iters = G.iters; S.converged = G.converged; S.final_delta = G.final_delta; S.stop = rc_last_stop;
        if (!fixed && !G.converged) break;
    }
    return G;
}

#include "bench_main.h"
