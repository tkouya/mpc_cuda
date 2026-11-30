/*
 * ============================================================================
 * File: aberth_bench.cu
 * ============================================================================
 * Higher-order Ehrlich--Aberth simultaneous iteration (level L = 3, formal
 * order 7), three implementations in ONE binary, run on the SAME data:
 *
 *   cpu : system GMP/MPFR/MPC, loop over the roots parallelised with OpenMP
 *   mpc : GPU, run-time-precision layer cu_mpc (one block per root, segmented
 *         Horner + tree reductions, per-thread arena)
 *   fc  : GPU, fixed-precision layer cu_fcomplex<PB> (same block structure)
 *
 * Differences from the earlier aberth_mpc_cuda.cu / aberth_freal_cuda.cu:
 *   - coefficients and initial values are generated once on the host
 *     (root_common.h), rounded once to p bits, and the SAME bits are given to
 *     all three implementations (verified by hashing what each one reads back);
 *   - all three use the same stopping rule (max |correction| < 2^-floor(.75p)
 *     on the binary64 rounding of |correction|); the cu_mpc version no longer
 *     freezes converged roots, rejects large steps or stops on stagnation;
 *   - roots come back at full precision and are assessed on the host against
 *     reference roots of the rounded-coefficient polynomial.
 *
 * Usage: see run.sh;  ./aberth_bench --problem wilkinson|chebyshev --n N
 *        --prec 128|256|512|1024 --mode conv|fixed --iters K --impl cpu,mpc,fc
 *        --reps R --csv FILE --machine NAME
 * ============================================================================
 */
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <omp.h>

/* ---- system CPU multiple precision (plain names) ---- */
#include <gmp.h>
#include <mpfr.h>
#include <mpc.h>

/* ---- GPU library: one include, every cu_ function/type/constant ---- */
#include "mpc_cuda.cuh"

#define CPU_MPC_RND  MPC_RNDNN
#define CPU_MPFR_RND MPFR_RNDN
#define GPU_MPC_RND  CU_MPC_RNDNN
#define GPU_MPFR_RND CU_MPFR_RNDN

#ifndef MAXPREC
#define MAXPREC 1024            /* compile-time cap for stack-backed scratch */
#endif
#define GNB 64                  /* GMP_NUMB_BITS on this platform */
#define MAXLIMBS (((MAXPREC) - 1) / GNB + 1)

/* stack-backed cu_mpc_t initialised to +0, significand on the thread stack so
 * it survives mpc_cuda_arena_reset(). prec is a runtime value <= MAXPREC. */
#define CU_MPC_DECL_INIT(z, prec)                                              \
    cu_mpc_t z;                                                                \
    cu_mp_limb_t z##_rl[MAXLIMBS], z##_il[MAXLIMBS];                           \
    cu_mpfr_custom_init_set(cu_mpc_realref(z), CU_MPFR_ZERO_KIND, 0, (prec), z##_rl); \
    cu_mpfr_custom_init_set(cu_mpc_imagref(z), CU_MPFR_ZERO_KIND, 0, (prec), z##_il)

/* fixed-size (MAXLIMBS) stack-backed cu_mpfr_t with a runtime precision. */
#define CU_MPFR_DECL_INIT2(z, prec)                                            \
    cu_mpfr_t z;                                                               \
    cu_mp_limb_t z##_l[MAXLIMBS];                                              \
    cu_mpfr_custom_init_set(z, CU_MPFR_ZERO_KIND, 0, (prec), z##_l)

#include "root_common.h"
#include "gpu_xfer.cuh"

#define LEVEL 3

/* ======================================================================== *
 *  CPU side: system MPC + OpenMP                                            *
 * ======================================================================== */

static void cpu_poly_eval(int n, mpc_t rop, const mpc_t *a, const mpc_t z)
{
    mpc_set(rop, a[0], CPU_MPC_RND);
    for (int k = 1; k <= n; k++) {
        mpc_mul(rop, rop, z, CPU_MPC_RND);
        mpc_add(rop, rop, a[k], CPU_MPC_RND);
    }
}

static void cpu_poly_deriv_eval(int n, mpc_t rop, const mpc_t *a, const mpc_t z, mpc_t tmp)
{
    if (n <= 0) { mpc_set_ui(rop, 0, CPU_MPC_RND); return; }
    mpc_mul_ui(rop, a[0], (unsigned long)n, CPU_MPC_RND);
    for (int k = 1; k < n; k++) {
        mpc_mul(rop, rop, z, CPU_MPC_RND);
        mpc_mul_ui(tmp, a[k], (unsigned long)(n - k), CPU_MPC_RND);
        mpc_add(rop, rop, tmp, CPU_MPC_RND);
    }
}

static int cpu_is_zero(const mpc_t z)
{
    return mpfr_zero_p(mpc_realref(z)) && mpfr_zero_p(mpc_imagref(z));
}
/* fixed != 0: run exactly max_iter iterations (throughput measurement) */
static int aberth_cpu(int n, const mpc_t *a, mpc_t *x, int level, int max_iter,
                      double tol_d, int fixed, mpfr_prec_t prec, int *converged, double *final_delta)
{
    int T = omp_get_max_threads();
    *converged = 0; *final_delta = NAN;

    mpc_t *Tprev = (mpc_t *)malloc((size_t)n * sizeof(mpc_t));
    mpc_t *Tnext = (mpc_t *)malloc((size_t)n * sizeof(mpc_t));
    mpc_t *pval  = (mpc_t *)malloc((size_t)n * sizeof(mpc_t));
    mpc_t *dpval = (mpc_t *)malloc((size_t)n * sizeof(mpc_t));
    for (int i = 0; i < n; i++) {
        mpc_init2(Tprev[i], prec); mpc_init2(Tnext[i], prec);
        mpc_init2(pval[i], prec);  mpc_init2(dpval[i], prec);
    }
    /* per-thread scratch */
    mpc_t *s = (mpc_t *)malloc((size_t)T * sizeof(mpc_t));
    mpc_t *diff = (mpc_t *)malloc((size_t)T * sizeof(mpc_t));
    mpc_t *inv = (mpc_t *)malloc((size_t)T * sizeof(mpc_t));
    mpc_t *den = (mpc_t *)malloc((size_t)T * sizeof(mpc_t));
    mpc_t *cor = (mpc_t *)malloc((size_t)T * sizeof(mpc_t));
    mpc_t *ptmp = (mpc_t *)malloc((size_t)T * sizeof(mpc_t));
    mpfr_t *amax = (mpfr_t *)malloc((size_t)T * sizeof(mpfr_t));
    for (int t = 0; t < T; t++) {
        mpc_init2(s[t], prec); mpc_init2(diff[t], prec); mpc_init2(inv[t], prec);
        mpc_init2(den[t], prec); mpc_init2(cor[t], prec); mpc_init2(ptmp[t], prec);
        mpfr_init2(amax[t], prec);
    }
    mpfr_t mx; mpfr_init2(mx, prec);

    int iter;
    for (iter = 0; iter < max_iter; iter++) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++) {
            int t = omp_get_thread_num();
            cpu_poly_eval(n, pval[i], a, x[i]);
            cpu_poly_deriv_eval(n, dpval[i], a, x[i], ptmp[t]);
            mpc_set(Tprev[i], x[i], CPU_MPC_RND);
        }

        for (int lev = 1; lev <= level; lev++) {
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < n; i++) {
                int t = omp_get_thread_num();
                mpc_set_ui(s[t], 0, CPU_MPC_RND);
                for (int j = 0; j < n; j++) {
                    if (j == i) continue;
                    mpc_sub(diff[t], x[i], Tprev[j], CPU_MPC_RND);
                    if (cpu_is_zero(diff[t])) continue;
                    mpc_ui_div(inv[t], 1, diff[t], CPU_MPC_RND);
                    mpc_add(s[t], s[t], inv[t], CPU_MPC_RND);
                }
                mpc_mul(den[t], pval[i], s[t], CPU_MPC_RND);
                mpc_sub(den[t], dpval[i], den[t], CPU_MPC_RND);
                if (cpu_is_zero(den[t])) mpc_set(Tnext[i], x[i], CPU_MPC_RND);
                else { mpc_div(cor[t], pval[i], den[t], CPU_MPC_RND);
                       mpc_sub(Tnext[i], x[i], cor[t], CPU_MPC_RND); }
            }
            mpc_t *tmp = Tprev; Tprev = Tnext; Tnext = tmp;
        }

        for (int t = 0; t < T; t++) mpfr_set_ui(amax[t], 0, CPU_MPFR_RND);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++) {
            int t = omp_get_thread_num();
            mpc_sub(cor[t], Tprev[i], x[i], CPU_MPC_RND);
            mpc_abs(inv[t]->re, cor[t], CPU_MPFR_RND);   /* reuse inv[t].re as a scratch mpfr */
            if (mpfr_cmp(inv[t]->re, amax[t]) > 0) mpfr_set(amax[t], inv[t]->re, CPU_MPFR_RND);
            mpc_set(x[i], Tprev[i], CPU_MPC_RND);
        }
        mpfr_set_ui(mx, 0, CPU_MPFR_RND);
        for (int t = 0; t < T; t++) if (mpfr_cmp(amax[t], mx) > 0) mpfr_set(mx, amax[t], CPU_MPFR_RND);

        double md = mpfr_get_d(mx, CPU_MPFR_RND);
        *final_delta = md;
        { int s_ = rc_stop(iter, md, tol_d, fixed); if (s_ == 1) *converged = 1; if (s_ && !fixed) { iter++; break; } }
    }

    for (int i = 0; i < n; i++) { mpc_clear(Tprev[i]); mpc_clear(Tnext[i]); mpc_clear(pval[i]); mpc_clear(dpval[i]); }
    for (int t = 0; t < T; t++) { mpc_clear(s[t]); mpc_clear(diff[t]); mpc_clear(inv[t]); mpc_clear(den[t]); mpc_clear(cor[t]); mpc_clear(ptmp[t]); mpfr_clear(amax[t]); }
    free(Tprev); free(Tnext); free(pval); free(dpval);
    free(s); free(diff); free(inv); free(den); free(cor); free(ptmp); free(amax);
    mpfr_clear(mx);
    return iter;
}
/* ======================================================================== *
 *  GPU side: mpc_cuda (cu_mpc_*)                                            *
 * ======================================================================== */

__device__ static int gpu_is_zero(cu_mpc_srcptr z)
{
    return cu_mpfr_zero_p(cu_mpc_realref(z)) && cu_mpfr_zero_p(cu_mpc_imagref(z));
}

/* w := z^e (w must be stack-backed by the caller); arena reset per multiply. */
__device__ static void gpu_pow_ui(cu_mpc_ptr w, cu_mpc_srcptr z, unsigned long e, int prec)
{
    CU_MPC_DECL_INIT(base, prec);
    cu_mpc_set_ui(w, 1, GPU_MPC_RND);
    cu_mpc_set(base, z, GPU_MPC_RND);
    while (e) {
        if (e & 1) { mpc_cuda_arena_reset(); cu_mpc_mul(w, w, base, GPU_MPC_RND); }
        e >>= 1;
        if (e) { mpc_cuda_arena_reset(); cu_mpc_mul(base, base, base, GPU_MPC_RND); }
    }
}
/* phase A (one block per root i = blockIdx.x): segmented Horner.
 * Ascending coefficients b_j = a[n-j]; thread t owns chunk j in [t*L,(t+1)*L)
 * and computes s_t = sum b_j z^(j-lo) and q_t = sum j*b_j z^(j-lo) by local
 * Horner, multiplies both by z^lo (binary powering), then a tree reduction in
 * the per-block global scratch yields P = p(z_i) and Q = z_i p'(z_i); finally
 * p' = Q / z_i (initial points never sit at z = 0). */
__global__ void k_eval(int n, int prec, const cu___mpc_struct *a, const cu___mpc_struct *z,
                       cu___mpc_struct *pval, cu___mpc_struct *dpval, cu___mpc_struct *Tprev,
                       cu___mpc_struct *red)
{
    int i = blockIdx.x;
    int t = threadIdx.x, T = blockDim.x;
    cu___mpc_struct *rr = red + (size_t)i * T;

    int N = n + 1, L = (N + T - 1) / T;
    int lo = t * L;
    int hi = ((lo + L <= N) ? lo + L : N) - 1;

    CU_MPC_DECL_INIT(s, prec);
    CU_MPC_DECL_INIT(q, prec);
    CU_MPC_DECL_INIT(tmp, prec);
    cu_mpc_set_ui(s, 0, GPU_MPC_RND);
    cu_mpc_set_ui(q, 0, GPU_MPC_RND);

    if (lo < N) {
        mpc_cuda_arena_reset();
        cu_mpc_set(s, &a[n - hi], GPU_MPC_RND);
        cu_mpc_mul_ui(q, &a[n - hi], (unsigned long)hi, GPU_MPC_RND);
        for (int j = hi - 1; j >= lo; --j) {
            mpc_cuda_arena_reset();
            cu_mpc_mul(s, s, &z[i], GPU_MPC_RND);
            cu_mpc_add(s, s, &a[n - j], GPU_MPC_RND);
            cu_mpc_mul(q, q, &z[i], GPU_MPC_RND);
            cu_mpc_mul_ui(tmp, &a[n - j], (unsigned long)j, GPU_MPC_RND);
            cu_mpc_add(q, q, tmp, GPU_MPC_RND);
        }
        CU_MPC_DECL_INIT(w, prec);
        gpu_pow_ui(w, &z[i], (unsigned long)lo, prec);
        mpc_cuda_arena_reset();
        cu_mpc_mul(s, s, w, GPU_MPC_RND);
        cu_mpc_mul(q, q, w, GPU_MPC_RND);
    }

    /* reduce P */
    mpc_cuda_arena_reset();
    cu_mpc_set(&rr[t], s, GPU_MPC_RND);
    __syncthreads();
    for (int h = T >> 1; h; h >>= 1) {
        if (t < h) { mpc_cuda_arena_reset(); cu_mpc_add(&rr[t], &rr[t], &rr[t + h], GPU_MPC_RND); }
        __syncthreads();
    }
    if (t == 0) cu_mpc_set(&pval[i], &rr[0], GPU_MPC_RND);
    __syncthreads();

    /* reduce Q, then dp = Q / z_i */
    mpc_cuda_arena_reset();
    cu_mpc_set(&rr[t], q, GPU_MPC_RND);
    __syncthreads();
    for (int h = T >> 1; h; h >>= 1) {
        if (t < h) { mpc_cuda_arena_reset(); cu_mpc_add(&rr[t], &rr[t], &rr[t + h], GPU_MPC_RND); }
        __syncthreads();
    }
    if (t == 0) {
        if (gpu_is_zero(&z[i])) cu_mpc_set_ui(&dpval[i], 0, GPU_MPC_RND);
        else { mpc_cuda_arena_reset(); cu_mpc_div(&dpval[i], &rr[0], &z[i], GPU_MPC_RND); }
        cu_mpc_set(&Tprev[i], &z[i], GPU_MPC_RND);
    }
}

/* one level step (one block per root i = blockIdx.x):
 * Tnext[i] = z_i - p/(p' - p * sum_{j!=i} 1/(z_i - Tprev_j)).
 * Threads accumulate strided partial repulsion sums; a tree reduction in the
 * per-block global scratch yields the full sum; thread 0 finishes the update. */
__global__ void k_level(int n, int prec, const cu___mpc_struct *z,
                        const cu___mpc_struct *pval, const cu___mpc_struct *dpval,
                        const cu___mpc_struct *Tprev, cu___mpc_struct *Tnext,
                        cu___mpc_struct *red)
{
    int i = blockIdx.x;
    int t = threadIdx.x, T = blockDim.x;
    cu___mpc_struct *rr = red + (size_t)i * T;

    CU_MPC_DECL_INIT(s, prec);
    CU_MPC_DECL_INIT(diff, prec);
    CU_MPC_DECL_INIT(inv, prec);

    cu_mpc_set_ui(s, 0, GPU_MPC_RND);
    for (int j = t; j < n; j += T) {
        if (j == i) continue;
        mpc_cuda_arena_reset();
        cu_mpc_sub(diff, &z[i], &Tprev[j], GPU_MPC_RND);
        if (gpu_is_zero(diff)) continue;
        cu_mpc_ui_div(inv, 1, diff, GPU_MPC_RND);
        cu_mpc_add(s, s, inv, GPU_MPC_RND);
    }

    mpc_cuda_arena_reset();
    cu_mpc_set(&rr[t], s, GPU_MPC_RND);
    __syncthreads();
    for (int h = T >> 1; h; h >>= 1) {
        if (t < h) { mpc_cuda_arena_reset(); cu_mpc_add(&rr[t], &rr[t], &rr[t + h], GPU_MPC_RND); }
        __syncthreads();
    }

    if (t == 0) {
        CU_MPC_DECL_INIT(den, prec);
        CU_MPC_DECL_INIT(cor, prec);
        mpc_cuda_arena_reset();
        cu_mpc_mul(den, &pval[i], &rr[0], GPU_MPC_RND);
        cu_mpc_sub(den, &dpval[i], den, GPU_MPC_RND);
        if (gpu_is_zero(den)) {
            cu_mpc_set(&Tnext[i], &z[i], GPU_MPC_RND);
        } else {
            mpc_cuda_arena_reset();
            cu_mpc_div(cor, &pval[i], den, GPU_MPC_RND);
            cu_mpc_sub(&Tnext[i], &z[i], cor, GPU_MPC_RND);
        }
    }
}

/* x <- Tprev, delta[i] = |Tprev[i] - x[i]| rounded to binary64 */
__global__ void k_finish(int n, int prec, const cu___mpc_struct *Tprev,
                         cu___mpc_struct *z, double *delta)
{
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        mpc_cuda_arena_reset();
        CU_MPC_DECL_INIT(cor, prec);
        CU_MPFR_DECL_INIT2(ar, prec);
        cu_mpc_sub(cor, &Tprev[i], &z[i], GPU_MPC_RND);
        cu_mpc_abs(ar, cor, GPU_MPFR_RND);
        delta[i] = cu_mpfr_get_d(ar, GPU_MPFR_RND);
        cu_mpc_set(&z[i], &Tprev[i], GPU_MPC_RND);
    }
}

struct gpu_out { int iters; int converged; double ms; double final_delta;
                 FlatVec roots; uint64_t coeff_hash, init_hash; };

static gpu_out aberth_gpu_mpc(int n, int prec, const FlatVec &fa, const FlatVec &fx, int level,
                              int max_iter, double tol_d, int fixed, int tpb, size_t slab_bytes)
{
    int T = tpb, sblocks = (n + 63) / 64;
    cu___mpc_struct *d_a, *d_z, *d_pval, *d_dpval, *d_Tprev, *d_Tnext, *d_red;
    CUCHECK(cudaMalloc(&d_a, (size_t)(n + 1) * sizeof(cu___mpc_struct)));
    CUCHECK(cudaMalloc(&d_z, (size_t)n * sizeof(cu___mpc_struct)));
    CUCHECK(cudaMalloc(&d_pval, (size_t)n * sizeof(cu___mpc_struct)));
    CUCHECK(cudaMalloc(&d_dpval, (size_t)n * sizeof(cu___mpc_struct)));
    CUCHECK(cudaMalloc(&d_Tprev, (size_t)n * sizeof(cu___mpc_struct)));
    CUCHECK(cudaMalloc(&d_Tnext, (size_t)n * sizeof(cu___mpc_struct)));
    CUCHECK(cudaMalloc(&d_red, (size_t)n * T * sizeof(cu___mpc_struct)));
    double *d_delta; CUCHECK(cudaMalloc(&d_delta, (size_t)n * sizeof(double)));

    /* persistent slots: limbs from the device heap (arena OFF) */
    arena_off();
    kx_alloc<<<sblocks, 64>>>(n + 1, prec, d_a);
    kx_alloc<<<sblocks, 64>>>(n, prec, d_z);
    kx_alloc<<<sblocks, 64>>>(n, prec, d_pval);
    kx_alloc<<<sblocks, 64>>>(n, prec, d_dpval);
    kx_alloc<<<sblocks, 64>>>(n, prec, d_Tprev);
    kx_alloc<<<sblocks, 64>>>(n, prec, d_Tnext);
    kx_alloc<<<n, T>>>(n * T, prec, d_red);
    CUCHECK(cudaDeviceSynchronize());
    xf_upload(d_a, fa, prec);
    xf_upload(d_z, fx, prec);

    gpu_out R;
    R.coeff_hash = rc_hash(xf_download(d_a, n + 1, prec));   /* what the device actually holds */
    R.init_hash  = rc_hash(xf_download(d_z, n, prec));

    ArenaH ar = arena_on((size_t)n * T, slab_bytes);
    double *h_delta = (double *)malloc((size_t)n * sizeof(double));

    cudaEvent_t e0, e1;
    CUCHECK(cudaEventCreate(&e0)); CUCHECK(cudaEventCreate(&e1));
    CUCHECK(cudaEventRecord(e0));

    cu___mpc_struct *Tp = d_Tprev, *Tn = d_Tnext;
    int iter; R.converged = 0; R.final_delta = NAN;
    for (iter = 0; iter < max_iter; iter++) {
        k_eval<<<n, T>>>(n, prec, d_a, d_z, d_pval, d_dpval, Tp, d_red);
        for (int lev = 1; lev <= level; lev++) {
            k_level<<<n, T>>>(n, prec, d_z, d_pval, d_dpval, Tp, Tn, d_red);
            cu___mpc_struct *t = Tp; Tp = Tn; Tn = t;
        }
        k_finish<<<sblocks, 64>>>(n, prec, Tp, d_z, d_delta);
        CUCHECK(cudaMemcpy(h_delta, d_delta, (size_t)n * sizeof(double), cudaMemcpyDeviceToHost));
        double md = 0.0;
        for (int i = 0; i < n; i++) if (!(h_delta[i] <= md)) md = h_delta[i];   /* NaN propagates */
        R.final_delta = md;
        { int s_ = rc_stop(iter, md, tol_d, fixed); if (s_ == 1) R.converged = 1; if (s_ && !fixed) { iter++; break; } }
    }
    CUCHECK(cudaEventRecord(e1));
    CUCHECK(cudaEventSynchronize(e1));
    float ms = 0.0f; CUCHECK(cudaEventElapsedTime(&ms, e0, e1));
    R.iters = iter; R.ms = ms;

    R.roots = xf_download(d_z, n, prec);

    arena_release(ar);
    kx_free<<<sblocks, 64>>>(n + 1, d_a);
    kx_free<<<sblocks, 64>>>(n, d_z);
    kx_free<<<sblocks, 64>>>(n, d_pval);
    kx_free<<<sblocks, 64>>>(n, d_dpval);
    kx_free<<<sblocks, 64>>>(n, d_Tprev);
    kx_free<<<sblocks, 64>>>(n, d_Tnext);
    kx_free<<<n, T>>>(n * T, d_red);
    CUCHECK(cudaDeviceSynchronize());
    free(h_delta);
    cudaFree(d_a); cudaFree(d_z); cudaFree(d_pval); cudaFree(d_dpval);
    cudaFree(d_Tprev); cudaFree(d_Tnext); cudaFree(d_red); cudaFree(d_delta);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return R;
}

/* ======================================================================== *
 *  GPU side: cu_freal / cu_fcomplex (fixed precision, register-resident)    *
 * ------------------------------------------------------------------------ *
 *  ONE BLOCK PER ROOT with in-block tree reductions, EXACTLY the layout of  *
 *  aberth_mpc_cuda.cu, so the comparison isolates the arithmetic TYPE       *
 *  (register-resident cu_freal<PB> vs arena-resident cu_mpc).  cu_fcomplex  *
 *  is a POD value type: no init/clear, no arena, the per-block reduction    *
 *  scratch red[n*T] is plain global memory written by assignment.           *
 *  Precision PB is a COMPILE-TIME template; the host dispatches on prec.     *
 * ======================================================================== */

template<int PB> using FR = cu_fp::cu_freal<PB>;
template<int PB> using FC = cu_fp::cu_fcomplex<PB>;

template<int PB> __host__ __device__ static inline bool fc_is_zero(const FC<PB>& z)
{ return z.re.is_zero() && z.im.is_zero(); }

/* complex * (small) integer, exact */
template<int PB> __host__ __device__ static inline FC<PB> fc_mul_si(const FC<PB>& z, long k)
{ FR<PB> s = cu_fp::cu_from_si<PB>(k); return FC<PB>(z.re * s, z.im * s); }

/* |z| returned as a double */
template<int PB> __host__ __device__ static inline double fc_abs_d(const FC<PB>& z)
{ return cu_fp::cu_sqrt<PB>(z.re * z.re + z.im * z.im).to_double(); }

/* w = z^e by binary powering (register-resident) */
template<int PB> __device__ static inline FC<PB> fc_pow_ui(FC<PB> z, unsigned long e)
{ FC<PB> w(1.0, 0.0); while (e) { if (e & 1) w = w * z; e >>= 1; if (e) z = z * z; } return w; }

/* phase A (one block per root i): segmented Horner for P=p(z_i) and Q=z_i p'(z_i),
 * then p' = Q/z_i.  Ascending b_j = a[n-j]; thread t owns chunk [t*L,(t+1)*L). */
template<int PB> __global__ void kf_eval(int n, const FC<PB>* a, const FC<PB>* z,
                                         FC<PB>* pval, FC<PB>* dpval, FC<PB>* Tprev, FC<PB>* red)
{
    int i = blockIdx.x, t = threadIdx.x, T = blockDim.x;
    FC<PB>* rr = red + (size_t)i * T;
    int N = n + 1, L = (N + T - 1) / T;
    int lo = t * L, hi = ((lo + L <= N) ? lo + L : N) - 1;

    FC<PB> s(0.0, 0.0), q(0.0, 0.0);
    if (lo < N) {
        s = a[n - hi];
        q = fc_mul_si<PB>(a[n - hi], hi);
        for (int j = hi - 1; j >= lo; --j) {
            s = s * z[i] + a[n - j];
            q = q * z[i] + fc_mul_si<PB>(a[n - j], j);
        }
        FC<PB> w = fc_pow_ui<PB>(z[i], (unsigned long)lo);
        s = s * w; q = q * w;
    }
    rr[t] = s; __syncthreads();
    for (int h = T >> 1; h; h >>= 1) { if (t < h) rr[t] = rr[t] + rr[t + h]; __syncthreads(); }
    if (t == 0) pval[i] = rr[0];
    __syncthreads();
    rr[t] = q; __syncthreads();
    for (int h = T >> 1; h; h >>= 1) { if (t < h) rr[t] = rr[t] + rr[t + h]; __syncthreads(); }
    if (t == 0) {
        if (fc_is_zero<PB>(z[i])) dpval[i] = FC<PB>(0.0, 0.0);
        else dpval[i] = cu_fp::cu_cdiv<PB>(rr[0], z[i]);
        Tprev[i] = z[i];
    }
}

/* one Ehrlich level (one block per root i):
 * Tnext[i] = z_i - p/(p' - p sum_{j!=i} 1/(z_i - Tprev_j)). */
template<int PB> __global__ void kf_level(int n, const FC<PB>* z, const FC<PB>* pval,
                                          const FC<PB>* dpval, const FC<PB>* Tprev,
                                          FC<PB>* Tnext, FC<PB>* red)
{
    int i = blockIdx.x, t = threadIdx.x, T = blockDim.x;
    FC<PB>* rr = red + (size_t)i * T;
    FC<PB> s(0.0, 0.0), one(1.0, 0.0);
    for (int j = t; j < n; j += T) {
        if (j == i) continue;
        FC<PB> diff = z[i] - Tprev[j];
        if (fc_is_zero<PB>(diff)) continue;
        s = s + cu_fp::cu_cdiv<PB>(one, diff);
    }
    rr[t] = s; __syncthreads();
    for (int h = T >> 1; h; h >>= 1) { if (t < h) rr[t] = rr[t] + rr[t + h]; __syncthreads(); }
    if (t == 0) {
        FC<PB> den = dpval[i] - pval[i] * rr[0];
        if (fc_is_zero<PB>(den)) Tnext[i] = z[i];
        else Tnext[i] = z[i] - cu_fp::cu_cdiv<PB>(pval[i], den);
    }
}

template<int PB> __global__ void kf_finish(int n, const FC<PB>* Tprev, FC<PB>* z, double* delta)
{
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        delta[i] = fc_abs_d<PB>(Tprev[i] - z[i]);
        z[i] = Tprev[i];
    }
}

template<int PB> static gpu_out aberth_gpu_fc_t(int n, const FlatVec &fa, const FlatVec &fx, int level,
                                                int max_iter, double tol_d, int fixed, int tpb)
{
    int T = tpb, sblocks = (n + 63) / 64;
    FC<PB> *h_a = (FC<PB>*)malloc((size_t)(n + 1) * sizeof(FC<PB>));
    FC<PB> *h_z = (FC<PB>*)malloc((size_t)n * sizeof(FC<PB>));
    fc_from_flat<PB>(h_a, fa);
    fc_from_flat<PB>(h_z, fx);

    FC<PB> *d_a, *d_z, *d_pval, *d_dpval, *d_Tprev, *d_Tnext, *d_red;
    CUCHECK(cudaMalloc(&d_a, (size_t)(n + 1) * sizeof(FC<PB>)));
    CUCHECK(cudaMalloc(&d_z, (size_t)n * sizeof(FC<PB>)));
    CUCHECK(cudaMalloc(&d_pval, (size_t)n * sizeof(FC<PB>)));
    CUCHECK(cudaMalloc(&d_dpval, (size_t)n * sizeof(FC<PB>)));
    CUCHECK(cudaMalloc(&d_Tprev, (size_t)n * sizeof(FC<PB>)));
    CUCHECK(cudaMalloc(&d_Tnext, (size_t)n * sizeof(FC<PB>)));
    CUCHECK(cudaMalloc(&d_red, (size_t)n * T * sizeof(FC<PB>)));
    CUCHECK(cudaMemcpy(d_a, h_a, (size_t)(n + 1) * sizeof(FC<PB>), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(d_z, h_z, (size_t)n * sizeof(FC<PB>), cudaMemcpyHostToDevice));
    double *d_delta; CUCHECK(cudaMalloc(&d_delta, (size_t)n * sizeof(double)));
    double *h_delta = (double*)malloc((size_t)n * sizeof(double));

    gpu_out R;
    CUCHECK(cudaMemcpy(h_a, d_a, (size_t)(n + 1) * sizeof(FC<PB>), cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(h_z, d_z, (size_t)n * sizeof(FC<PB>), cudaMemcpyDeviceToHost));
    R.coeff_hash = rc_hash(fc_to_flat<PB>(h_a, n + 1));      /* what the device actually holds */
    R.init_hash  = rc_hash(fc_to_flat<PB>(h_z, n));

    cudaEvent_t e0, e1; CUCHECK(cudaEventCreate(&e0)); CUCHECK(cudaEventCreate(&e1));
    CUCHECK(cudaEventRecord(e0));

    FC<PB> *Tp = d_Tprev, *Tn = d_Tnext;
    int iter; R.converged = 0; R.final_delta = NAN;
    for (iter = 0; iter < max_iter; iter++) {
        kf_eval<PB><<<n, T>>>(n, d_a, d_z, d_pval, d_dpval, Tp, d_red);
        for (int lev = 1; lev <= level; lev++) {
            kf_level<PB><<<n, T>>>(n, d_z, d_pval, d_dpval, Tp, Tn, d_red);
            FC<PB> *t = Tp; Tp = Tn; Tn = t;
        }
        kf_finish<PB><<<sblocks, 64>>>(n, Tp, d_z, d_delta);
        CUCHECK(cudaMemcpy(h_delta, d_delta, (size_t)n * sizeof(double), cudaMemcpyDeviceToHost));
        double md = 0.0;
        for (int i = 0; i < n; i++) if (!(h_delta[i] <= md)) md = h_delta[i];
        R.final_delta = md;
        { int s_ = rc_stop(iter, md, tol_d, fixed); if (s_ == 1) R.converged = 1; if (s_ && !fixed) { iter++; break; } }
    }
    CUCHECK(cudaEventRecord(e1));
    CUCHECK(cudaEventSynchronize(e1));
    float ms = 0.0f; CUCHECK(cudaEventElapsedTime(&ms, e0, e1));
    R.iters = iter; R.ms = ms;

    CUCHECK(cudaMemcpy(h_z, d_z, (size_t)n * sizeof(FC<PB>), cudaMemcpyDeviceToHost));
    R.roots = fc_to_flat<PB>(h_z, n);

    free(h_delta); free(h_a); free(h_z);
    cudaFree(d_a); cudaFree(d_z); cudaFree(d_pval); cudaFree(d_dpval);
    cudaFree(d_Tprev); cudaFree(d_Tnext); cudaFree(d_red); cudaFree(d_delta);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return R;
}

static gpu_out aberth_gpu_fc(int n, int prec, const FlatVec &fa, const FlatVec &fx, int level,
                             int max_iter, double tol_d, int fixed, int tpb)
{
    switch (prec) {
        case 128:  return aberth_gpu_fc_t<128>(n, fa, fx, level, max_iter, tol_d, fixed, tpb);
        case 256:  return aberth_gpu_fc_t<256>(n, fa, fx, level, max_iter, tol_d, fixed, tpb);
        case 512:  return aberth_gpu_fc_t<512>(n, fa, fx, level, max_iter, tol_d, fixed, tpb);
        default:   return aberth_gpu_fc_t<1024>(n, fa, fx, level, max_iter, tol_d, fixed, tpb);
    }
}

#define METHOD "aberth"
#define DEFAULT_FIXED_ITERS 20
#define DEFAULT_MAX_ITERS 800

/* slab per launched thread for the cu_mpc path (as in the earlier program) */
static size_t mpc_slab(long prec) { return (size_t)((prec + 255) / 256) * 32 * 1024; }

static void run_cpu(const Args &A, const mpc_t *a, const mpc_t *x0, mpc_t *x, double tol_d, RunStat &S)
{
    int fixed = (A.mode == "fixed");
    for (int r = 0; r < A.reps; r++) {
        for (int i = 0; i < A.n; i++) mpc_set(x[i], x0[i], CPU_MPC_RND);
        double t0 = omp_get_wtime();
        S.iters = aberth_cpu(A.n, a, x, LEVEL, A.iters, tol_d, fixed, A.prec, &S.converged, &S.final_delta);
        S.ms.push_back((omp_get_wtime() - t0) * 1.0e3); S.stop = rc_last_stop;
        if (!fixed && !S.converged) break;      /* a non-converged run is not re-timed */
    }
}

static gpu_out run_gpu(const Args &A, const char *impl, const FlatVec &fa, const FlatVec &fx,
                       double tol_d, RunStat &S)
{
    int fixed = (A.mode == "fixed");
    int is_mpc = (strcmp(impl, "mpc") == 0);
    gpu_out G;
    /* warm-up launch: excludes module load / first-launch cost from the timing */
    if (is_mpc) aberth_gpu_mpc(A.n, (int)A.prec, fa, fx, LEVEL, 1, tol_d, 1, A.tpb, mpc_slab(A.prec));
    else        aberth_gpu_fc(A.n, (int)A.prec, fa, fx, LEVEL, 1, tol_d, 1, A.tpb);
    for (int r = 0; r < A.reps; r++) {
        G = is_mpc ? aberth_gpu_mpc(A.n, (int)A.prec, fa, fx, LEVEL, A.iters, tol_d, fixed, A.tpb, mpc_slab(A.prec))
                   : aberth_gpu_fc(A.n, (int)A.prec, fa, fx, LEVEL, A.iters, tol_d, fixed, A.tpb);
        S.ms.push_back(G.ms); S.iters = G.iters; S.converged = G.converged; S.final_delta = G.final_delta; S.stop = rc_last_stop;
        if (!fixed && !G.converged) break;
    }
    return G;
}

#include "bench_main.h"
