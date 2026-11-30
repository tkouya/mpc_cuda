/*
 * root_common.h -- host-side code shared by aberth_bench.cu and sts_bench.cu
 *
 * Everything that must be IDENTICAL for the three implementations
 * (CPU system MPC, GPU cu_mpc, GPU cu_fcomplex) lives here:
 *
 *   - the test polynomial: coefficients are generated EXACTLY on the host
 *     (Wilkinson: integers via mpz; Chebyshev nodes: rationals via mpq),
 *     rounded ONCE to the working precision p with MPFR_RNDN, and that single
 *     rounded set is handed to every implementation in a flat (kind, exponent,
 *     limbs) interchange format;
 *   - the initial values (MPFR, p bits);
 *   - the convergence criterion  max_i |correction_i| < 2^-floor(0.75 p),
 *     evaluated by every implementation on the binary64 rounding of
 *     |correction_i|;
 *   - the reference roots of the ROUNDED-coefficient polynomial (system
 *     MPFR/MPC at >= 4p bits, validated a posteriori) and the accuracy metrics,
 *     which are computed on the host from the full-precision roots returned by
 *     each implementation (no conversion to binary64 anywhere).
 *
 * Host-only; uses system GMP/MPFR/MPC.
 */
#ifndef ROOT_COMMON_H
#define ROOT_COMMON_H

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <sys/stat.h>
#include <omp.h>
#include <gmp.h>
#include <mpfr.h>
#include <mpc.h>

#define RC_MPC_RND  MPC_RNDNN
#define RC_MPFR_RND MPFR_RNDN

static int rc_stall = 0;              /* stagnation window (iterations); 0 = off */
static int rc_last_stop = 0;          /* 0 iteration limit, 1 converged, 2 stagnated */

#define PROB_WILKINSON 2
#define PROB_CHEBYSHEV 3

/* ------------------------------------------------------------------------ *
 *  flat interchange format: value = sign * M * 2^(exp - 64 L),             *
 *  M = the L 64-bit limbs (little endian), MSB of the top limb set.         *
 *  This is the significand layout of MPFR, cu_mpfr and cu_freal alike.      *
 * ------------------------------------------------------------------------ */
struct FlatMeta { int kind; int pad; long exp; };   /* kind: 0 zero, +1/-1 regular, 2 inf, 3 nan */

static inline int rc_limbs(long prec) { return (int)((prec + 63) / 64); }

static void rc_mpfr_to_flat(mpfr_srcptr x, int L, FlatMeta *m, uint64_t *l)
{
    m->pad = 0; m->exp = 0;
    for (int k = 0; k < L; k++) l[k] = 0;
    if (mpfr_nan_p(x)) { m->kind = 3; return; }
    if (mpfr_inf_p(x)) { m->kind = 2; return; }
    if (mpfr_zero_p(x)) { m->kind = 0; return; }
    if (rc_limbs(mpfr_get_prec(x)) != L) { fprintf(stderr, "rc_mpfr_to_flat: limb count mismatch\n"); exit(1); }
    m->kind = mpfr_sgn(x) < 0 ? -1 : 1;
    m->exp = (long)mpfr_get_exp(x);
    memcpy(l, x->_mpfr_d, (size_t)L * sizeof(uint64_t));
}

/* x must have a precision of exactly L limbs' worth (p = 64 L here). */
static void rc_flat_to_mpfr(mpfr_ptr x, int L, const FlatMeta *m, const uint64_t *l)
{
    if (m->kind == 3) { mpfr_set_nan(x); return; }
    if (m->kind == 2) { mpfr_set_inf(x, 1); return; }
    if (m->kind == 0) { mpfr_set_zero(x, 1); return; }
    if (rc_limbs(mpfr_get_prec(x)) != L) { fprintf(stderr, "rc_flat_to_mpfr: limb count mismatch\n"); exit(1); }
    /* a malformed value (unnormalised significand, exponent out of range) can
     * only come from a broken computation: report it as NaN */
    if (!(l[L - 1] >> 63) || m->exp < mpfr_get_emin() || m->exp > mpfr_get_emax()) { mpfr_set_nan(x); return; }
    mpfr_set_ui(x, 1, RC_MPFR_RND);
    memcpy(x->_mpfr_d, l, (size_t)L * sizeof(uint64_t));
    mpfr_set_exp(x, (mpfr_exp_t)m->exp);
    if (m->kind < 0) mpfr_neg(x, x, RC_MPFR_RND);
}

/* a flat complex vector: cnt elements, L limbs per component */
struct FlatVec {
    int cnt, L;
    std::vector<FlatMeta> mre, mim;
    std::vector<uint64_t> lre, lim;
    FlatVec() : cnt(0), L(0) {}
    FlatVec(int c, int l) : cnt(c), L(l), mre(c), mim(c), lre((size_t)c * l), lim((size_t)c * l) {}
};

static FlatVec rc_to_flat(const mpc_t *v, int cnt, long prec)
{
    FlatVec f(cnt, rc_limbs(prec));
    for (int i = 0; i < cnt; i++) {
        rc_mpfr_to_flat(mpc_realref(v[i]), f.L, &f.mre[i], &f.lre[(size_t)i * f.L]);
        rc_mpfr_to_flat(mpc_imagref(v[i]), f.L, &f.mim[i], &f.lim[(size_t)i * f.L]);
    }
    return f;
}
static void rc_from_flat(mpc_t *v, const FlatVec &f)
{
    for (int i = 0; i < f.cnt; i++) {
        rc_flat_to_mpfr(mpc_realref(v[i]), f.L, &f.mre[i], &f.lre[(size_t)i * f.L]);
        rc_flat_to_mpfr(mpc_imagref(v[i]), f.L, &f.mim[i], &f.lim[(size_t)i * f.L]);
    }
}

/* FNV-1a over the canonical (kind, exp, limbs) of every component: two
 * implementations hold the same data iff the hashes of what they read back
 * from their own storage coincide. */
static uint64_t rc_hash(const FlatVec &f)
{
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&h](const void *p, size_t nb) {
        const unsigned char *c = (const unsigned char *)p;
        for (size_t i = 0; i < nb; i++) { h ^= c[i]; h *= 1099511628211ULL; }
    };
    for (int i = 0; i < f.cnt; i++) {
        for (int part = 0; part < 2; part++) {
            const FlatMeta &m = part ? f.mim[i] : f.mre[i];
            const uint64_t *l = part ? &f.lim[(size_t)i * f.L] : &f.lre[(size_t)i * f.L];
            int kind = m.kind; long e = (kind == 1 || kind == -1) ? m.exp : 0;
            mix(&kind, sizeof kind); mix(&e, sizeof e);
            if (kind == 1 || kind == -1) mix(l, (size_t)f.L * sizeof(uint64_t));
        }
    }
    return h;
}

/* ------------------------------------------------------------------------ *
 *  command line                                                             *
 * ------------------------------------------------------------------------ */
struct Args {
    std::string problem = "wilkinson";
    int example = PROB_WILKINSON;
    int n = 32;
    long prec = 256;
    std::string impl = "cpu,mpc,fc";
    std::string mode = "conv";      /* conv: run to convergence; fixed: exactly `iters` iterations */
    int iters = 0;                  /* conv: iteration limit; fixed: iteration count */
    int reps = 1;
    int tpb = 32;
    int threads = 0;                /* 0 = OpenMP default (OMP_NUM_THREADS) */
    std::string csv = "";
    std::string machine = "unknown";
    std::string refdir = "refcache";
    std::string init = "sym";       /* sym: angles 2pi(i+1/2)/n (as in the submitted version)
                                       asym: angles 2pi i/n + pi/(2n) (Aberth) */
    std::string cpucfg = "default"; /* label of the CPU thread configuration (set by run.sh) */
    int acc = 1;                    /* compute accuracy metrics (needs the reference) */
    int stall = 0;                  /* conv mode: stop (not converged) when the smallest max|correction|
                                       seen so far has not halved during the last `stall` iterations; 0 = off */
    std::string dumproots = "";     /* optional: write the roots of each implementation */
    bool has(const char *name) const {
        std::string s = "," + impl + ",";
        return s.find(std::string(",") + name + ",") != std::string::npos;
    }
};

static Args rc_parse(int argc, char **argv, int default_fixed_iters, int default_max_iters)
{
    Args A;
    for (int i = 1; i < argc; i++) {
        std::string k = argv[i];
        auto val = [&]() -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", k.c_str()); exit(2); }
            return argv[++i];
        };
        if (k == "--problem") A.problem = val();
        else if (k == "--n") A.n = atoi(val());
        else if (k == "--prec") A.prec = atol(val());
        else if (k == "--impl") A.impl = val();
        else if (k == "--mode") A.mode = val();
        else if (k == "--iters") A.iters = atoi(val());
        else if (k == "--reps") A.reps = atoi(val());
        else if (k == "--tpb") A.tpb = atoi(val());
        else if (k == "--threads") A.threads = atoi(val());
        else if (k == "--csv") A.csv = val();
        else if (k == "--machine") A.machine = val();
        else if (k == "--refdir") A.refdir = val();
        else if (k == "--init") A.init = val();
        else if (k == "--cpucfg") A.cpucfg = val();
        else if (k == "--noacc") A.acc = 0;
        else if (k == "--stall") A.stall = atoi(val());
        else if (k == "--dumproots") A.dumproots = val();
        else { fprintf(stderr, "unknown option %s\n", k.c_str()); exit(2); }
    }
    if (A.problem == "wilkinson") A.example = PROB_WILKINSON;
    else if (A.problem == "chebyshev") A.example = PROB_CHEBYSHEV;
    else { fprintf(stderr, "problem must be wilkinson|chebyshev\n"); exit(2); }
    if (A.prec != 128 && A.prec != 256 && A.prec != 512 && A.prec != 1024) {
        fprintf(stderr, "prec must be one of 128,256,512,1024 (instantiated cu_fcomplex widths)\n"); exit(2);
    }
    if (A.mode != "conv" && A.mode != "fixed") { fprintf(stderr, "mode must be conv|fixed\n"); exit(2); }
    if (A.iters <= 0) A.iters = (A.mode == "fixed") ? default_fixed_iters : default_max_iters;
    if (A.reps < 1) A.reps = 1;
    if (A.tpb < 32) A.tpb = 32;
    if (A.tpb > 256) A.tpb = 256;
    if (A.threads > 0) omp_set_num_threads(A.threads);
    if (A.mode == "fixed") A.acc = 0;
    rc_stall = (A.mode == "conv") ? A.stall : 0;
    return A;
}

/* ------------------------------------------------------------------------ *
 *  problems                                                                 *
 * ------------------------------------------------------------------------ */
static void rc_problem_circle(int example, int n, double *cx, double *rad)
{
    if (example == PROB_WILKINSON) { *cx = 0.5 * (n + 1.0); *rad = 0.5 * n + 1.0; }
    else                           { *cx = 0.0;             *rad = 1.1; }
}

/* Exact coefficients (descending: a[0] z^n + ... + a[n]) as rationals. */
static void rc_exact_coeffs(int example, int n, mpq_t *q)
{
    for (int k = 0; k <= n; k++) mpq_set_ui(q[k], 0, 1);
    mpq_set_ui(q[0], 1, 1);
    if (example == PROB_WILKINSON) {
        mpz_t *c = (mpz_t *)malloc((size_t)(n + 1) * sizeof(mpz_t));
        for (int k = 0; k <= n; k++) mpz_init_set_ui(c[k], 0);
        mpz_set_ui(c[0], 1);
        for (int r = 1; r <= n; r++)                 /* multiply by (z - r) */
            for (int j = r; j >= 1; j--) mpz_submul_ui(c[j], c[j - 1], (unsigned long)r);
        for (int k = 0; k <= n; k++) { mpq_set_z(q[k], c[k]); mpz_clear(c[k]); }
        free(c);
    } else {
        /* a_{2i} = -(n/(2i)) sum_{j=1..i} a_{2(i-j)}/(2j+1),  a_odd = 0 */
        mpq_t sum, t, f;
        mpq_init(sum); mpq_init(t); mpq_init(f);
        for (int i = 1; i <= n / 2; i++) {
            mpq_set_ui(sum, 0, 1);
            for (int j = 1; j <= i; j++) {
                mpq_set_ui(f, 1, (unsigned long)(2 * j + 1));
                mpq_mul(t, q[2 * (i - j)], f);
                mpq_add(sum, sum, t);
            }
            mpq_set_si(f, -(long)n, (unsigned long)(2 * i));
            mpq_canonicalize(f);
            mpq_mul(q[2 * i], sum, f);
        }
        mpq_clear(sum); mpq_clear(t); mpq_clear(f);
    }
}

/* a[k] (p bits) = RNDN(exact a_k): ONE rounding.  Returns the number of
 * coefficients that were inexact (0 => the rounded polynomial is the exact one). */
static int rc_build_coeffs(int example, int n, long prec, mpc_t *a)
{
    mpq_t *q = (mpq_t *)malloc((size_t)(n + 1) * sizeof(mpq_t));
    for (int k = 0; k <= n; k++) mpq_init(q[k]);
    rc_exact_coeffs(example, n, q);
    int inexact = 0;
    for (int k = 0; k <= n; k++) {
        if (mpfr_set_q(mpc_realref(a[k]), q[k], RC_MPFR_RND) != 0) inexact++;
        mpfr_set_zero(mpc_imagref(a[k]), 1);
        mpq_clear(q[k]);
    }
    free(q);
    return inexact;
}

/* initial values on the problem's circle, computed with MPFR at `prec` bits */
static void rc_build_init(int example, int n, long prec, const std::string &init, mpc_t *x)
{
    double cx, rad; rc_problem_circle(example, n, &cx, &rad);
    mpfr_t pi, theta, c, s;
    mpfr_inits2(prec, pi, theta, c, s, (mpfr_ptr)0);
    mpfr_const_pi(pi, RC_MPFR_RND);
    for (int i = 0; i < n; i++) {
        if (init == "asym") {              /* 2 pi i/n + pi/(2n) = pi (4i+1)/(2n) */
            mpfr_mul_ui(theta, pi, (unsigned long)(4 * i + 1), RC_MPFR_RND);
            mpfr_div_ui(theta, theta, (unsigned long)(2 * n), RC_MPFR_RND);
        } else {                           /* 2 pi (i+1/2)/n = pi (2i+1)/n */
            mpfr_mul_ui(theta, pi, (unsigned long)(2 * i + 1), RC_MPFR_RND);
            mpfr_div_ui(theta, theta, (unsigned long)n, RC_MPFR_RND);
        }
        mpfr_cos(c, theta, RC_MPFR_RND);
        mpfr_sin(s, theta, RC_MPFR_RND);
        mpfr_mul_d(c, c, rad, RC_MPFR_RND);
        mpfr_mul_d(s, s, rad, RC_MPFR_RND);
        mpfr_add_d(c, c, cx, RC_MPFR_RND);
        mpc_set_fr_fr(x[i], c, s, RC_MPC_RND);
    }
    mpfr_clears(pi, theta, c, s, (mpfr_ptr)0);
}

/* tol = 2^-floor(0.75 p), exactly representable in binary64 for p <= 1024 */
static double rc_tol(long prec) { return ldexp(1.0, -(int)(0.75 * (double)prec)); }

/* ------------------------------------------------------------------------ *
 *  stopping rule: ONE function called by the host loop of every             *
 *  implementation after each iteration with md = max_i |correction_i|       *
 *  (binary64).  Returns 0 continue, 1 converged (md < tol), 2 stagnated.    *
 *  Stagnation (only if rc_stall > 0): the smallest md seen so far has not   *
 *  decreased by a factor of 2 during the last rc_stall iterations; such a   *
 *  run is reported as NOT converged.  In fixed mode the caller ignores the  *
 *  return value except to record that the criterion was met.                *
 * ------------------------------------------------------------------------ */
static int rc_stop(int iter, double md, double tol_d, int fixed)
{
    static double best; static int since;
    if (iter == 0) { best = INFINITY; since = 0; rc_last_stop = 0; }
    if (md < tol_d) { if (!fixed || rc_last_stop == 0) rc_last_stop = 1; return 1; }
    if (fixed || rc_stall <= 0) return 0;
    if (md < 0.5 * best) { best = md; since = 0; return 0; }
    if (++since >= rc_stall) { rc_last_stop = 2; return 2; }
    return 0;
}

/* ------------------------------------------------------------------------ *
 *  high-precision helpers                                                   *
 * ------------------------------------------------------------------------ */
static mpc_t *rc_alloc(int cnt, long prec)
{
    mpc_t *v = (mpc_t *)malloc((size_t)cnt * sizeof(mpc_t));
    for (int i = 0; i < cnt; i++) mpc_init2(v[i], prec);
    return v;
}
static void rc_free(mpc_t *v, int cnt)
{
    for (int i = 0; i < cnt; i++) mpc_clear(v[i]);
    free(v);
}

static int rc_finite(const mpc_t z)
{
    return mpfr_number_p(mpc_realref(z)) && mpfr_number_p(mpc_imagref(z));
}

/* p(z) and p'(z) by Horner at the precision of the outputs */
static void rc_horner(int n, const mpc_t *a, const mpc_t z, mpc_t p, mpc_t dp, mpc_t tmp)
{
    mpc_set(p, a[0], RC_MPC_RND);
    mpc_set_ui(dp, 0, RC_MPC_RND);
    for (int k = 1; k <= n; k++) {
        mpc_mul(tmp, dp, z, RC_MPC_RND);
        mpc_add(dp, tmp, p, RC_MPC_RND);
        mpc_mul(tmp, p, z, RC_MPC_RND);
        mpc_add(p, tmp, a[k], RC_MPC_RND);
    }
}

/* ------------------------------------------------------------------------ *
 *  reference roots of the rounded-coefficient polynomial                    *
 * ------------------------------------------------------------------------ */
struct Reference {
    int ok = 0;              /* 1: validated */
    long prec = 0;           /* precision the reference was computed with */
    int exact = 0;           /* 1: roots known exactly (Wilkinson, coefficients exact) */
    int iters = 0;
    mpc_t *xi = NULL;        /* n reference roots */
    mpfr_t bound;            /* max_i n |p(xi_i)/p'(xi_i)| / max(1,|xi_i|)  (Newton-correction bound) */
};

/* plain Ehrlich--Aberth (level 1) on the CPU at precision P; returns iterations,
 * stops when max |correction| < 2^-stopbits. */
static int rc_ref_aberth(int n, const mpc_t *a, mpc_t *x, long P, long stopbits, int max_iter)
{
    mpc_t *pv = rc_alloc(n, P), *dv = rc_alloc(n, P), *xn = rc_alloc(n, P);
    std::vector<double> lg(n);
    int it;
    for (it = 0; it < max_iter; it++) {
        #pragma omp parallel
        {
            mpc_t s, d, t, den; mpfr_t ab;
            mpc_init2(s, P); mpc_init2(d, P); mpc_init2(t, P); mpc_init2(den, P); mpfr_init2(ab, 64);
            #pragma omp for schedule(static)
            for (int i = 0; i < n; i++) rc_horner(n, a, x[i], pv[i], dv[i], t);
            #pragma omp for schedule(static)
            for (int i = 0; i < n; i++) {
                mpc_set_ui(s, 0, RC_MPC_RND);
                for (int j = 0; j < n; j++) {
                    if (j == i) continue;
                    mpc_sub(d, x[i], x[j], RC_MPC_RND);
                    if (mpfr_zero_p(mpc_realref(d)) && mpfr_zero_p(mpc_imagref(d))) continue;
                    mpc_ui_div(t, 1, d, RC_MPC_RND);
                    mpc_add(s, s, t, RC_MPC_RND);
                }
                mpc_mul(den, pv[i], s, RC_MPC_RND);
                mpc_sub(den, dv[i], den, RC_MPC_RND);
                if (mpfr_zero_p(mpc_realref(den)) && mpfr_zero_p(mpc_imagref(den))) {
                    mpc_set(xn[i], x[i], RC_MPC_RND); lg[i] = -1e300;
                } else {
                    mpc_div(t, pv[i], den, RC_MPC_RND);
                    mpc_sub(xn[i], x[i], t, RC_MPC_RND);
                    mpc_abs(ab, t, MPFR_RNDU);
                    lg[i] = mpfr_zero_p(ab) ? -1e300 : (double)mpfr_get_exp(ab);   /* |cor| < 2^lg */
                }
            }
            mpc_clear(s); mpc_clear(d); mpc_clear(t); mpc_clear(den); mpfr_clear(ab);
        }
        double mx = -1e300;
        for (int i = 0; i < n; i++) { mpc_set(x[i], xn[i], RC_MPC_RND); if (lg[i] > mx) mx = lg[i]; }
        if (mx < -(double)stopbits) { it++; break; }
    }
    rc_free(pv, n); rc_free(dv, n); rc_free(xn, n);
    return it;
}

/* bound = max_i n |p(xi)/p'(xi)| / max(1,|xi|), evaluated at precision P */
static void rc_ref_bound(int n, const mpc_t *a, const mpc_t *xi, long P, mpfr_t bound)
{
    mpfr_set_zero(bound, 1);
    mpc_t p, dp, t; mpfr_t r, m;
    mpc_init2(p, P); mpc_init2(dp, P); mpc_init2(t, P); mpfr_init2(r, 128); mpfr_init2(m, 128);
    for (int i = 0; i < n; i++) {
        rc_horner(n, a, xi[i], p, dp, t);
        if (mpfr_zero_p(mpc_realref(p)) && mpfr_zero_p(mpc_imagref(p))) continue;
        mpc_div(t, p, dp, RC_MPC_RND);
        mpc_abs(r, t, MPFR_RNDU);
        mpfr_mul_ui(r, r, (unsigned long)n, MPFR_RNDU);
        mpc_abs(m, xi[i], MPFR_RNDD);
        if (mpfr_cmp_ui(m, 1) > 0) mpfr_div(r, r, m, MPFR_RNDU);
        if (mpfr_nan_p(r) || mpfr_cmp(r, bound) > 0) mpfr_set(bound, r, MPFR_RNDU);
    }
    mpc_clear(p); mpc_clear(dp); mpc_clear(t); mpfr_clear(r); mpfr_clear(m);
}

static std::string rc_ref_path(const Args &A, uint64_t coeff_hash)
{
    char buf[512];
    snprintf(buf, sizeof buf, "%s/%s_n%d_p%ld_%016llx.ref", A.refdir.c_str(), A.problem.c_str(),
             A.n, A.prec, (unsigned long long)coeff_hash);
    return buf;
}

static int rc_ref_load(const std::string &path, int n, Reference &R)
{
    FILE *fp = fopen(path.c_str(), "r");
    if (!fp) return 0;
    long P; int exact, iters, nn, ok;
    if (fscanf(fp, "REF %ld %d %d %d %d\n", &P, &exact, &iters, &nn, &ok) != 5 || nn != n) { fclose(fp); return 0; }
    R.prec = P; R.exact = exact; R.iters = iters; R.ok = ok;
    mpfr_init2(R.bound, 128);
    if (mpfr_inp_str(R.bound, fp, 16, MPFR_RNDU) == 0) { fclose(fp); return 0; }
    R.xi = rc_alloc(n, P);
    for (int i = 0; i < n; i++) {
        if (mpfr_inp_str(mpc_realref(R.xi[i]), fp, 16, MPFR_RNDN) == 0 ||
            mpfr_inp_str(mpc_imagref(R.xi[i]), fp, 16, MPFR_RNDN) == 0) { fclose(fp); return 0; }
    }
    fclose(fp);
    return 1;
}

static void rc_ref_save(const std::string &path, int n, const Reference &R)
{
    std::string tmp = path + ".tmp";
    FILE *fp = fopen(tmp.c_str(), "w");
    if (!fp) return;
    fprintf(fp, "REF %ld %d %d %d %d\n", R.prec, R.exact, R.iters, n, R.ok);
    mpfr_out_str(fp, 16, 0, R.bound, MPFR_RNDU); fputc('\n', fp);
    for (int i = 0; i < n; i++) {
        mpfr_out_str(fp, 16, 0, mpc_realref(R.xi[i]), MPFR_RNDN); fputc(' ', fp);
        mpfr_out_str(fp, 16, 0, mpc_imagref(R.xi[i]), MPFR_RNDN); fputc('\n', fp);
    }
    fclose(fp);
    rename(tmp.c_str(), path.c_str());
}

/* Reference roots of the polynomial with the p-bit coefficients a[].
 *  - If no coefficient was rounded and the problem is Wilkinson, the roots are
 *    the integers 1..n exactly.
 *  - Otherwise: Ehrlich--Aberth with system MPC at P = max(4p, 2048) bits from
 *    asymmetric initial values until max|correction| < 2^-(P/2); accepted when
 *    the Newton-correction bound n|p/p'|/max(1,|xi|) (evaluated at P bits) is
 *    below 2^-(p+32); else P is doubled (up to 32768 bits) and the solve is
 *    repeated.  If no P passes the test the reference is marked not ok and no
 *    forward error is reported. */
static Reference rc_reference(const Args &A, const mpc_t *a, int ninexact, uint64_t coeff_hash)
{
    Reference R;
    int n = A.n; long p = A.prec;
    mkdir(A.refdir.c_str(), 0777);
    std::string path = rc_ref_path(A, coeff_hash);
    if (rc_ref_load(path, n, R)) return R;

    mpfr_init2(R.bound, 128);
    if (A.example == PROB_WILKINSON && ninexact == 0) {
        R.prec = 64; R.exact = 1; R.ok = 1; R.iters = 0;
        R.xi = rc_alloc(n, R.prec);
        for (int i = 0; i < n; i++) mpc_set_ui(R.xi[i], (unsigned long)(i + 1), RC_MPC_RND);
        mpfr_set_zero(R.bound, 1);
        rc_ref_save(path, n, R);
        return R;
    }
    mpfr_t lim; mpfr_init2(lim, 64);
    mpfr_set_ui_2exp(lim, 1, -(p + 32), RC_MPFR_RND);
    long P = 4 * p; if (P < 2048) P = 2048;
    for (; P <= 32768; P *= 2) {
        mpc_t *ah = rc_alloc(n + 1, P);
        for (int k = 0; k <= n; k++) mpc_set(ah[k], a[k], RC_MPC_RND);      /* exact */
        mpc_t *x = rc_alloc(n, P);
        rc_build_init(A.example, n, P, "asym", x);
        int it = rc_ref_aberth(n, ah, x, P, P / 2, 3000);
        rc_ref_bound(n, ah, x, P, R.bound);
        rc_free(ah, n + 1);
        if (R.xi) rc_free(R.xi, n);
        R.xi = x; R.prec = P; R.iters = it; R.exact = 0;
        R.ok = (mpfr_number_p(R.bound) && mpfr_cmp(R.bound, lim) < 0) ? 1 : 0;
        if (R.ok) break;
    }
    mpfr_clear(lim);
    rc_ref_save(path, n, R);
    return R;
}

/* ------------------------------------------------------------------------ *
 *  accuracy metrics of one implementation's roots x[] (p bits)              *
 * ------------------------------------------------------------------------ */
struct Metrics {
    std::string fwd = "nan", relfwd = "nan", nres = "nan", maxres = "nan";
    int matched = 0;        /* 1: nearest-reference map is a bijection */
    int finite = 1;
};

static std::string rc_fmt(mpfr_srcptr v)
{
    char buf[64];
    if (mpfr_nan_p(v)) return "nan";
    if (mpfr_inf_p(v)) return "inf";
    mpfr_snprintf(buf, sizeof buf, "%.3Re", v);
    return buf;
}

static Metrics rc_metrics(int n, long p, const mpc_t *a, const mpc_t *x, const Reference *R)
{
    Metrics M;
    for (int i = 0; i < n; i++) if (!rc_finite(x[i])) M.finite = 0;
    long W = 2 * p + 64;

    /* residuals: max |p(x_i)| and max |p(x_i)| / sum_k |a_k||x_i|^(n-k), at 2p+64 bits */
    if (M.finite) {
        mpfr_t mr, mn; mpfr_init2(mr, 64); mpfr_init2(mn, 64);
        mpfr_set_zero(mr, 1); mpfr_set_zero(mn, 1);
        #pragma omp parallel
        {
            mpc_t pv, t; mpfr_t ax, den, ak, r, q, lmr, lmn;
            mpc_init2(pv, W); mpc_init2(t, W);
            mpfr_inits2(W, ax, den, ak, (mpfr_ptr)0);
            mpfr_inits2(64, r, q, lmr, lmn, (mpfr_ptr)0);
            mpfr_set_zero(lmr, 1); mpfr_set_zero(lmn, 1);
            #pragma omp for schedule(static)
            for (int i = 0; i < n; i++) {
                mpc_set(pv, a[0], RC_MPC_RND);
                mpc_abs(ax, x[i], MPFR_RNDU);
                mpc_abs(den, a[0], MPFR_RNDU);
                for (int k = 1; k <= n; k++) {
                    mpc_mul(t, pv, x[i], RC_MPC_RND);
                    mpc_add(pv, t, a[k], RC_MPC_RND);
                    mpfr_mul(den, den, ax, MPFR_RNDU);
                    mpc_abs(ak, a[k], MPFR_RNDU);
                    mpfr_add(den, den, ak, MPFR_RNDU);
                }
                mpc_abs(r, pv, MPFR_RNDU);
                if (mpfr_cmp(r, lmr) > 0) mpfr_set(lmr, r, MPFR_RNDU);
                if (!mpfr_zero_p(den)) {
                    mpfr_div(q, r, den, MPFR_RNDU);
                    if (mpfr_cmp(q, lmn) > 0) mpfr_set(lmn, q, MPFR_RNDU);
                }
            }
            #pragma omp critical
            {
                if (mpfr_cmp(lmr, mr) > 0) mpfr_set(mr, lmr, MPFR_RNDU);
                if (mpfr_cmp(lmn, mn) > 0) mpfr_set(mn, lmn, MPFR_RNDU);
            }
            mpc_clear(pv); mpc_clear(t);
            mpfr_clears(ax, den, ak, r, q, lmr, lmn, (mpfr_ptr)0);
        }
        M.maxres = rc_fmt(mr); M.nres = rc_fmt(mn);
        mpfr_clear(mr); mpfr_clear(mn);
    }

    /* forward error against the reference roots: nearest-reference matching */
    if (M.finite && R && R->ok) {
        long Wd = (R->prec > p ? R->prec : p) + 64;
        std::vector<int> owner(n, -1);
        std::vector<int> hit(n, 0);
        mpfr_t mf, mrel; mpfr_init2(mf, 64); mpfr_init2(mrel, 64);
        mpfr_set_zero(mf, 1); mpfr_set_zero(mrel, 1);
        #pragma omp parallel
        {
            mpc_t d; mpfr_t r, best, ab, rel, lmf, lmrel;
            mpc_init2(d, Wd);
            mpfr_inits2(64, r, best, ab, rel, lmf, lmrel, (mpfr_ptr)0);
            mpfr_set_zero(lmf, 1); mpfr_set_zero(lmrel, 1);
            #pragma omp for schedule(static)
            for (int i = 0; i < n; i++) {
                int bj = -1;
                for (int j = 0; j < n; j++) {
                    mpc_sub(d, x[i], R->xi[j], RC_MPC_RND);
                    mpc_abs(r, d, MPFR_RNDU);
                    if (bj < 0 || mpfr_cmp(r, best) < 0) { mpfr_set(best, r, MPFR_RNDU); bj = j; }
                }
                owner[i] = bj;
                if (mpfr_cmp(best, lmf) > 0) mpfr_set(lmf, best, MPFR_RNDU);
                mpc_abs(ab, R->xi[bj], MPFR_RNDD);
                if (!mpfr_zero_p(ab)) {
                    mpfr_div(rel, best, ab, MPFR_RNDU);
                    if (mpfr_cmp(rel, lmrel) > 0) mpfr_set(lmrel, rel, MPFR_RNDU);
                }
            }
            #pragma omp critical
            {
                if (mpfr_cmp(lmf, mf) > 0) mpfr_set(mf, lmf, MPFR_RNDU);
                if (mpfr_cmp(lmrel, mrel) > 0) mpfr_set(mrel, lmrel, MPFR_RNDU);
            }
            mpc_clear(d);
            mpfr_clears(r, best, ab, rel, lmf, lmrel, (mpfr_ptr)0);
        }
        M.matched = 1;
        for (int i = 0; i < n; i++) { if (hit[owner[i]]) M.matched = 0; hit[owner[i]] = 1; }
        M.fwd = rc_fmt(mf); M.relfwd = rc_fmt(mrel);
        mpfr_clear(mf); mpfr_clear(mrel);
    }
    return M;
}

/* ------------------------------------------------------------------------ *
 *  run record + CSV                                                         *
 * ------------------------------------------------------------------------ */
struct RunStat {             /* timing of one implementation over `reps` repetitions */
    std::vector<double> ms;
    int iters = 0;
    int converged = 0;
    int stop = 0;            /* 0 iteration limit, 1 converged, 2 stagnated */
    double final_delta = NAN;
    double mean() const { double s = 0; for (double v : ms) s += v; return ms.empty() ? NAN : s / ms.size(); }
    double minv() const { double m = INFINITY; for (double v : ms) if (v < m) m = v; return ms.empty() ? NAN : m; }
    double maxv() const { double m = 0; for (double v : ms) if (v > m) m = v; return ms.empty() ? NAN : m; }
    double sd() const {
        if (ms.size() < 2) return 0.0;
        double mu = mean(), s = 0; for (double v : ms) s += (v - mu) * (v - mu);
        return sqrt(s / (ms.size() - 1));
    }
};

static const char *RC_CSV_HEADER =
    "machine,method,problem,n,prec,impl,mode,init,cpucfg,cpu_threads,omp_proc_bind,omp_places,tpb,"
    "iter_limit,stall,iters,converged,stop,reps,time_ms_mean,time_ms_min,time_ms_max,time_ms_sd,ms_per_iter_min,"
    "final_delta,fwd_err,rel_fwd_err,matched,norm_res,max_res,"
    "ref_ok,ref_prec,ref_exact,ref_bound,coeff_inexact,coeff_hash,init_hash,log2_nfact";

static void rc_emit(const Args &A, const char *method, const char *impl, const RunStat &S,
                    const Metrics &M, const Reference *R, int ninexact,
                    uint64_t coeff_hash, uint64_t init_hash)
{
    const char *bind = getenv("OMP_PROC_BIND"), *places = getenv("OMP_PLACES");
    std::string pl = places ? places : "unset";
    for (auto &c : pl) if (c == ',') c = ';';
    int is_cpu = (strcmp(impl, "cpu") == 0);
    char row[2048];
    snprintf(row, sizeof row,
        "%s,%s,%s,%d,%ld,%s,%s,%s,%s,%d,%s,%s,%d,"
        "%d,%d,%d,%d,%s,%d,%.6f,%.6f,%.6f,%.6f,%.6f,"
        "%.3e,%s,%s,%d,%s,%s,"
        "%d,%ld,%d,%s,%d,%016llx,%016llx,%.1f",
        A.machine.c_str(), method, A.problem.c_str(), A.n, A.prec, impl, A.mode.c_str(), A.init.c_str(),
        is_cpu ? A.cpucfg.c_str() : "-", is_cpu ? omp_get_max_threads() : 0,
        is_cpu ? (bind ? bind : "unset") : "-", is_cpu ? pl.c_str() : "-", is_cpu ? 0 : A.tpb,
        A.iters, rc_stall, S.iters, S.converged, S.stop == 1 ? "conv" : S.stop == 2 ? "stall" : "limit",
        (int)S.ms.size(), S.mean(), S.minv(), S.maxv(), S.sd(),
        S.iters > 0 ? S.minv() / S.iters : NAN,
        S.final_delta, M.fwd.c_str(), M.relfwd.c_str(), M.matched, M.nres.c_str(), M.maxres.c_str(),
        R ? R->ok : 0, R ? R->prec : 0L, R ? R->exact : 0, R ? rc_fmt(R->bound).c_str() : "nan",
        ninexact, (unsigned long long)coeff_hash, (unsigned long long)init_hash,
        lgamma((double)A.n + 1.0) / log(2.0));
    printf("ROW %s\n", row);
    if (!A.csv.empty()) {
        struct stat st;
        int fresh = (stat(A.csv.c_str(), &st) != 0 || st.st_size == 0);
        FILE *fp = fopen(A.csv.c_str(), "a");
        if (fp) {
            if (fresh) fprintf(fp, "%s\n", RC_CSV_HEADER);
            fprintf(fp, "%s\n", row);
            fclose(fp);
        }
    }
}

static void rc_dump_roots(const Args &A, const char *method, const char *impl, const mpc_t *x)
{
    if (A.dumproots.empty()) return;
    FILE *fp = fopen(A.dumproots.c_str(), "a");
    if (!fp) return;
    for (int i = 0; i < A.n; i++)
        mpfr_fprintf(fp, "%s,%s,%s,%d,%ld,%d,%.40Re,%.40Re\n", method, impl, A.problem.c_str(), A.n, A.prec, i,
                     mpc_realref(x[i]), mpc_imagref(x[i]));
    fclose(fp);
}

#endif /* ROOT_COMMON_H */
