/* verify_common.h -- data exchanged between the GPU half (verify_gpu.cu, which
 * sees only mpc_cuda's cu_* API) and the CPU half (verify_main.cpp, which sees
 * only the independently built system GMP/MPFR/MPC).  Plain C types only. */
#ifndef VERIFY_COMMON_H
#define VERIFY_COMMON_H
#include <stdint.h>
#include <stddef.h>

#define VF_LIN  64   /* limbs reserved per input number  (4096 bits) */
#define VF_LOUT 32   /* limbs reserved per output number (2048 bits) */

/* kinds follow the MPFR custom interface: sign * {NAN 0, INF 1, ZERO 2, REGULAR 3} */
#define VF_NAN 0
#define VF_INF 1
#define VF_ZERO 2
#define VF_REG 3

enum vf_op {
  /* real, two operands */
  OP_ADD, OP_SUB, OP_MUL, OP_DIV,
  /* real, one operand */
  OP_SQRT, OP_SQR, OP_CBRT, OP_EXP, OP_EXPM1, OP_LOG, OP_LOG1P,
  OP_SIN, OP_COS, OP_TAN, OP_ATAN, OP_SINH, OP_COSH,
  /* complex, two operands */
  OP_CADD, OP_CSUB, OP_CMUL, OP_CDIV,
  /* complex, one operand */
  OP_CSQR, OP_CSQRT, OP_CEXP, OP_CLOG, OP_CSIN, OP_CCOS, OP_CTAN,
  OP_CSINH, OP_CCOSH, OP_CASIN, OP_CACOS, OP_CATAN,
  OP_COUNT
};
#define OP_IS_COMPLEX(op) ((op) >= OP_CADD)

/* One test case.  Inputs: real ops use in[0] (and in[1]); complex ops use
 * in[0],in[1] = Re,Im of the first operand and in[2],in[3] of the second. */
typedef struct {
  int32_t op;
  int32_t rnd;        /* MPFR rounding mode of the real part / real result (0..5) */
  int32_t rnd2;       /* rounding mode of the imaginary part (complex ops)        */
  int32_t prec_out;   /* precision of the result (both parts)                     */
  int32_t prec_in[4];
  int32_t kind_in[4]; /* signed kind                                              */
  int64_t exp_in[4];
  int64_t emin, emax; /* exponent range for this case; emin == emax == 0: default */
  int32_t cls;        /* input class (statistics only)                            */
  int32_t row;        /* table row   (statistics only)                            */
} vf_case;

typedef struct {
  int32_t  kind[2];   /* signed kind of the result (Re, Im)   */
  int64_t  exp[2];
  int32_t  tern;      /* ternary value as returned            */
  uint32_t flags;     /* MPFR flags raised by this operation  */
  int64_t  emin_after, emax_after; /* range seen by the thread after restoring */
} vf_res;

#ifdef __cplusplus
extern "C" {
#endif
/* GPU half */
int  vf_gpu_init (int blocks, int threads, size_t slab_bytes, size_t stack_bytes,
                  size_t heap_bytes);
int  vf_gpu_set_tstate (int per_thread);   /* 1: per-thread MPFR state, 0: shared */
int  vf_gpu_run (int n, const vf_case *c, const uint64_t *in, vf_res *res,
                 uint64_t *out, double *ms);
/* after a run with per-thread state: state of every launched thread */
int  vf_gpu_thread_states (int n, uint32_t *flags, int64_t *emin, int64_t *emax);
int  vf_gpu_nthreads (void);
const char *vf_gpu_versions (void);
void vf_gpu_fini (void);
#ifdef __cplusplus
}
#endif
#endif
