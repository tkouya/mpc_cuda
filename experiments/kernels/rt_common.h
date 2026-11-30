/* rt_common.h -- shared between rt_bench.cu (GPU + mpc_cuda host path) and
 * rt_cpu.cpp (system GMP/MPFR/MPC).  Plain C types only.
 *
 * A vector of multiple-precision reals is stored as structure-of-arrays:
 * L = ceil(prec/64) limbs per element (MPFR significand layout), one exponent
 * and one sign (-1, 0, +1; 0 = zero) per element.  Both sides wrap these
 * buffers through the MPFR custom interface, so GPU, host path and system
 * library all see bit-identical operands and results are compared bit by bit. */
#ifndef RT_COMMON_H
#define RT_COMMON_H
#include <stdint.h>
#include <stddef.h>

typedef struct { uint64_t *m; long *e; int *s; int L; } rvec;   /* real vector view */

enum { RF_SQRT, RF_CBRT, RF_EXP, RF_EXPM1, RF_LOG, RF_LOG1P, RF_SIN, RF_COS, RF_TAN,
       RF_ATAN, RF_SINH, RF_COSH, RF_COUNT };
enum { CF_SQR, CF_SQRT, CF_EXP, CF_LOG, CF_SIN, CF_COS, CF_TAN, CF_SINH, CF_COSH,
       CF_ASIN, CF_ACOS, CF_ATAN, CF_COUNT };

#ifdef __cplusplus
extern "C" {
#endif
/* ---- system GMP/MPFR/MPC side (rt_cpu.cpp) ---- */
const char *sys_versions (void);
int  sys_max_threads (void);
/* n random prec-bit values, uniform in [lo, hi) (lo, hi given as doubles) */
void sys_gen_uniform (rvec v, int n, int prec, double lo, double hi, unsigned long seed);
/* each returns the wall-clock time in ms; nt = number of OpenMP threads */
double sys_elem_real (int fid, int prec, int n, rvec x, rvec r, int nt);
double sys_elem_cplx (int fid, int prec, int n, rvec xr, rvec xi, rvec rr, rvec ri, int nt);
double sys_axpy_real (int prec, int n, rvec a, rvec x, rvec y, rvec o, int nt);
double sys_axpy_cplx (int prec, int n, rvec ar, rvec ai, rvec xr, rvec xi, rvec yr, rvec yi,
                      rvec outr, rvec outi, int nt);
/* y = A x; B == 0: sequential sum per row; B > 0: B strided partial sums + pairwise tree */
double sys_matvec_real (int prec, int n, rvec A, rvec x, rvec y, int B, int nt);
double sys_matvec_cplx (int prec, int n, rvec Ar, rvec Ai, rvec xr, rvec xi, rvec yr, rvec yi,
                        int B, int nt);
double sys_matmul_real (int prec, int n, rvec A, rvec Bm, rvec C, int nt);
double sys_matmul_cplx (int prec, int n, rvec Ar, rvec Ai, rvec Br, rvec Bi, rvec Cr, rvec Ci, int nt);
#ifdef __cplusplus
}
#endif
#endif
