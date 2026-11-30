/*
 * bench_main.h -- main() shared by aberth_bench.cu and sts_bench.cu.
 * The including file defines METHOD, DEFAULT_FIXED_ITERS, DEFAULT_MAX_ITERS,
 *   run_cpu(A, a, x0, x, tol_d, S)  and  run_gpu(A, impl, fa, fx, tol_d, S).
 */
int main(int argc, char **argv)
{
    Args A = rc_parse(argc, argv, DEFAULT_FIXED_ITERS, DEFAULT_MAX_ITERS);
    int n = A.n; long p = A.prec;

    /* ---- the one and only data set: rounded coefficients + initial values ---- */
    mpc_t *a = rc_alloc(n + 1, p), *x0 = rc_alloc(n, p), *x = rc_alloc(n, p);
    int ninexact = rc_build_coeffs(A.example, n, p, a);
    rc_build_init(A.example, n, p, A.init, x0);
    FlatVec fa = rc_to_flat(a, n + 1, p), fx = rc_to_flat(x0, n, p);
    uint64_t coeff_hash = rc_hash(fa), init_hash = rc_hash(fx);
    double tol_d = rc_tol(p);

    printf("== %s  problem=%s n=%d prec=%ld mode=%s iters=%d reps=%d impl=%s init=%s\n", METHOD,
           A.problem.c_str(), n, p, A.mode.c_str(), A.iters, A.reps, A.impl.c_str(), A.init.c_str());
    printf("   coefficients: %d of %d rounded (inexact) at %ld bits; log2(n!) = %.1f; hash %016llx\n",
           ninexact, n + 1, p, lgamma(n + 1.0) / log(2.0), (unsigned long long)coeff_hash);
    printf("   CPU: %d OpenMP threads, OMP_PROC_BIND=%s OMP_PLACES=%s (cfg %s); GPU: %d threads/block; MPFR state on GPU: %s\n",
           omp_get_max_threads(), getenv("OMP_PROC_BIND") ? getenv("OMP_PROC_BIND") : "unset",
           getenv("OMP_PLACES") ? getenv("OMP_PLACES") : "unset", A.cpucfg.c_str(), A.tpb, xf_tstate_status());

    /* ---- reference roots of the rounded-coefficient polynomial ---- */
    Reference R; Reference *Rp = NULL;
    if (A.acc) {
        double t0 = omp_get_wtime();
        R = rc_reference(A, a, ninexact, coeff_hash);
        Rp = &R;
        printf("   reference: %s, %ld bits, %d iterations, bound n|p/p'|/max(1,|xi|) = %s, ok=%d (%.1f s)\n",
               R.exact ? "exact integers" : "Ehrlich-Aberth (system MPC)", R.prec, R.iters,
               rc_fmt(R.bound).c_str(), R.ok, omp_get_wtime() - t0);
    }

    /* device limits (as in the earlier programs): 256 KB stack per thread; 1 GB
     * device heap, which holds the persistent cu_mpc slots (allocated with the
     * arena off) and any allocation that does not fit in an arena slab */
    CUCHECK(cudaDeviceSetLimit(cudaLimitStackSize, (size_t)256 * 1024));
    CUCHECK(cudaDeviceSetLimit(cudaLimitMallocHeapSize, (size_t)1024 * 1024 * 1024));

    int bad_hash = 0;
    const char *impls[3] = {"cpu", "mpc", "fc"};
    for (int k = 0; k < 3; k++) {
        const char *impl = impls[k];
        if (!A.has(impl)) continue;
        RunStat S; Metrics M;
        uint64_t ch = coeff_hash, ih = init_hash;
        if (k == 0) {
            run_cpu(A, a, x0, x, tol_d, S);
            ch = rc_hash(rc_to_flat(a, n + 1, p)); ih = rc_hash(rc_to_flat(x0, n, p));
        } else {
            gpu_out G = run_gpu(A, impl, fa, fx, tol_d, S);
            rc_from_flat(x, G.roots);
            ch = G.coeff_hash; ih = G.init_hash;
        }
        if (ch != coeff_hash || ih != init_hash) {
            bad_hash = 1;
            fprintf(stderr, "!! %s: input data differ from the common data set (coeff %016llx init %016llx)\n",
                    impl, (unsigned long long)ch, (unsigned long long)ih);
        }
        if (A.acc) M = rc_metrics(n, p, a, x, Rp);
        rc_dump_roots(A, METHOD, impl, x);
        printf("   %-3s: iters %d conv %d  time %.3f ms (min of %d)  delta %.3e  fwd %s  nres %s  maxres %s  matched %d\n",
               impl, S.iters, S.converged, S.minv(), (int)S.ms.size(), S.final_delta,
               M.fwd.c_str(), M.nres.c_str(), M.maxres.c_str(), M.matched);
        rc_emit(A, METHOD, impl, S, M, Rp, ninexact, ch, ih);
    }
    rc_free(a, n + 1); rc_free(x0, n); rc_free(x, n);
    return bad_hash ? 3 : 0;
}
