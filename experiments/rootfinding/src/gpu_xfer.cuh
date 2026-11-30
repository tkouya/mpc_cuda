/*
 * gpu_xfer.cuh -- exact transfer of multiple-precision data between the host
 * (flat (kind, exponent, limbs) format of root_common.h) and the two GPU
 * representations: device-heap cu_mpc_t slots and cu_fcomplex<PB> PODs.
 * Include after "mpc_cuda.cuh" and "root_common.h".
 */
#ifndef GPU_XFER_CUH
#define GPU_XFER_CUH

/* the library announces per-thread MPFR state with either spelling */
#if defined(CU_MPC_CUDA_HAVE_TSTATE) && !defined(MPC_CUDA_HAVE_TSTATE)
#define MPC_CUDA_HAVE_TSTATE 1
#endif

#define CUCHECK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) {  \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_),        \
            __FILE__, __LINE__); exit(EXIT_FAILURE); } } while (0)

/* ------------------------------------------------------------------ *
 *  cu_mpc slots (limbs in the device heap; arena must be OFF for      *
 *  kx_alloc / kx_free so that the storage persists across kernels)    *
 * ------------------------------------------------------------------ */
__global__ void kx_alloc(int cnt, int prec, cu___mpc_struct *v)
{
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < cnt; i += stride) {
        cu_mpc_init2(&v[i], prec);
        cu_mpc_set_ui(&v[i], 0, CU_MPC_RNDNN);
    }
}

__global__ void kx_free(int cnt, cu___mpc_struct *v)
{
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < cnt; i += stride) cu_mpc_clear(&v[i]);
}

__device__ static void xf_set(cu_mpfr_ptr dst, int prec, const FlatMeta *m, const unsigned long long *l)
{
    if (m->kind == 0) { cu_mpfr_set_zero(dst, 1); return; }
    if (m->kind == 2) { cu_mpfr_set_inf(dst, 1); return; }
    if (m->kind == 3) { cu_mpfr_set_nan(dst); return; }
    cu_mpfr_t t;
    cu_mpfr_custom_init_set(t, CU_MPFR_REGULAR_KIND * m->kind, m->exp, prec, (cu_mp_limb_t *)l);
    cu_mpfr_set(dst, t, CU_MPFR_RNDN);            /* same precision: exact copy */
}

__device__ static void xf_get(cu_mpfr_srcptr x, int L, FlatMeta *m, unsigned long long *l)
{
    m->pad = 0; m->exp = 0;
    for (int k = 0; k < L; k++) l[k] = 0;
    if (cu_mpfr_nan_p(x)) { m->kind = 3; return; }
    if (cu_mpfr_inf_p(x)) { m->kind = 2; return; }
    if (cu_mpfr_zero_p(x)) { m->kind = 0; return; }
    m->kind = cu_mpfr_sgn(x) < 0 ? -1 : 1;
    m->exp = (long)cu_mpfr_custom_get_exp(x);
    const cu_mp_limb_t *d = (const cu_mp_limb_t *)cu_mpfr_custom_get_significand(x);
    for (int k = 0; k < L; k++) l[k] = d[k];
}

__global__ void kx_load(int cnt, int prec, int L, cu___mpc_struct *v,
                        const FlatMeta *mre, const unsigned long long *lre,
                        const FlatMeta *mim, const unsigned long long *lim)
{
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < cnt; i += stride) {
        xf_set(cu_mpc_realref(&v[i]), prec, &mre[i], lre + (size_t)i * L);
        xf_set(cu_mpc_imagref(&v[i]), prec, &mim[i], lim + (size_t)i * L);
    }
}

__global__ void kx_store(int cnt, int L, const cu___mpc_struct *v,
                         FlatMeta *mre, unsigned long long *lre,
                         FlatMeta *mim, unsigned long long *lim)
{
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < cnt; i += stride) {
        xf_get(cu_mpc_realref(&v[i]), L, &mre[i], lre + (size_t)i * L);
        xf_get(cu_mpc_imagref(&v[i]), L, &mim[i], lim + (size_t)i * L);
    }
}

/* host: upload a flat vector into already-allocated cu_mpc slots */
static void xf_upload(cu___mpc_struct *d_v, const FlatVec &f, int prec)
{
    FlatMeta *dmr, *dmi; unsigned long long *dlr, *dli;
    size_t nm = (size_t)f.cnt * sizeof(FlatMeta), nl = (size_t)f.cnt * f.L * sizeof(uint64_t);
    CUCHECK(cudaMalloc(&dmr, nm)); CUCHECK(cudaMalloc(&dmi, nm));
    CUCHECK(cudaMalloc(&dlr, nl)); CUCHECK(cudaMalloc(&dli, nl));
    CUCHECK(cudaMemcpy(dmr, f.mre.data(), nm, cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dmi, f.mim.data(), nm, cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dlr, f.lre.data(), nl, cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dli, f.lim.data(), nl, cudaMemcpyHostToDevice));
    kx_load<<<(f.cnt + 63) / 64, 64>>>(f.cnt, prec, f.L, d_v, dmr, dlr, dmi, dli);
    CUCHECK(cudaDeviceSynchronize());
    cudaFree(dmr); cudaFree(dmi); cudaFree(dlr); cudaFree(dli);
}

/* host: download cu_mpc slots at full precision */
static FlatVec xf_download(const cu___mpc_struct *d_v, int cnt, int prec)
{
    FlatVec f(cnt, rc_limbs(prec));
    FlatMeta *dmr, *dmi; unsigned long long *dlr, *dli;
    size_t nm = (size_t)cnt * sizeof(FlatMeta), nl = (size_t)cnt * f.L * sizeof(uint64_t);
    CUCHECK(cudaMalloc(&dmr, nm)); CUCHECK(cudaMalloc(&dmi, nm));
    CUCHECK(cudaMalloc(&dlr, nl)); CUCHECK(cudaMalloc(&dli, nl));
    kx_store<<<(cnt + 63) / 64, 64>>>(cnt, f.L, d_v, dmr, dlr, dmi, dli);
    CUCHECK(cudaDeviceSynchronize());
    CUCHECK(cudaMemcpy(f.mre.data(), dmr, nm, cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(f.mim.data(), dmi, nm, cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(f.lre.data(), dlr, nl, cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(f.lim.data(), dli, nl, cudaMemcpyDeviceToHost));
    cudaFree(dmr); cudaFree(dmi); cudaFree(dlr); cudaFree(dli);
    return f;
}

/* ------------------------------------------------------------------ *
 *  per-thread arena (and, when the library provides it, per-thread    *
 *  MPFR state) for `nthreads` launched threads                        *
 * ------------------------------------------------------------------ */
struct ArenaH { char *arena; size_t *top; size_t nthreads; };

static void arena_off(void)
{
    CUCHECK(cudaDeviceSynchronize());
    mpc_cuda_arena_base = NULL; mpc_cuda_arena_top = NULL; mpc_cuda_arena_slab = 0;
    CUCHECK(cudaDeviceSynchronize());
}

static ArenaH arena_on(size_t nthreads, size_t slab_bytes)
{
    ArenaH h; h.nthreads = nthreads;
    CUCHECK(cudaMalloc(&h.arena, nthreads * slab_bytes));
    CUCHECK(cudaMalloc(&h.top, nthreads * sizeof(size_t)));
    CUCHECK(cudaMemset(h.top, 0, nthreads * sizeof(size_t)));
    CUCHECK(cudaDeviceSynchronize());
    mpc_cuda_arena_base = h.arena; mpc_cuda_arena_slab = slab_bytes; mpc_cuda_arena_top = h.top;
#ifdef MPC_CUDA_HAVE_TSTATE
    mpc_cuda_tstate_install(nthreads);
#endif
    CUCHECK(cudaDeviceSynchronize());
    return h;
}

static void arena_release(ArenaH &h)
{
    arena_off();
#ifdef MPC_CUDA_HAVE_TSTATE
    mpc_cuda_tstate_uninstall();
#endif
    cudaFree(h.arena); cudaFree(h.top);
}

static const char *xf_tstate_status(void)
{
#ifdef MPC_CUDA_HAVE_TSTATE
    return "per-thread";
#else
    return "shared";
#endif
}

/* ------------------------------------------------------------------ *
 *  cu_fcomplex<PB> <-> flat (PB a multiple of 64: N limbs == L)       *
 * ------------------------------------------------------------------ */
template<int PB> static void fc_from_flat(cu_fp::cu_fcomplex<PB> *v, const FlatVec &f)
{
    typedef cu_fp::cu_freal<PB> F;
    if (F::N != f.L) { fprintf(stderr, "fc_from_flat: limb count mismatch\n"); exit(1); }
    for (int i = 0; i < f.cnt; i++)
        for (int part = 0; part < 2; part++) {
            const FlatMeta &m = part ? f.mim[i] : f.mre[i];
            const uint64_t *l = part ? &f.lim[(size_t)i * f.L] : &f.lre[(size_t)i * f.L];
            F &r = part ? v[i].im : v[i].re;
            if (m.kind == 0) { r.set_zero(); continue; }
            if (m.kind != 1 && m.kind != -1) { fprintf(stderr, "fc_from_flat: non-finite input\n"); exit(1); }
            r.sign = m.kind; r.exp = m.exp;
            for (int k = 0; k < F::N; k++) r.m[k] = l[k];
        }
}

template<int PB> static FlatVec fc_to_flat(const cu_fp::cu_fcomplex<PB> *v, int cnt)
{
    typedef cu_fp::cu_freal<PB> F;
    FlatVec f(cnt, F::N);
    for (int i = 0; i < cnt; i++)
        for (int part = 0; part < 2; part++) {
            FlatMeta &m = part ? f.mim[i] : f.mre[i];
            uint64_t *l = part ? &f.lim[(size_t)i * f.L] : &f.lre[(size_t)i * f.L];
            const F &r = part ? v[i].im : v[i].re;
            m.pad = 0;
            if (r.is_zero()) { m.kind = 0; m.exp = 0; for (int k = 0; k < F::N; k++) l[k] = 0; continue; }
            m.kind = r.sign < 0 ? -1 : 1; m.exp = r.exp;
            for (int k = 0; k < F::N; k++) l[k] = r.m[k];
        }
    return f;
}

#endif /* GPU_XFER_CUH */
