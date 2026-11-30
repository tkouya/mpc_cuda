/* verify_gpu.cu -- GPU half of the full-significand verification.
 *
 * Every launched thread processes its own sequence of test cases; each case
 * selects its own operation, precisions, rounding mode(s) and exponent range,
 * so that within one kernel (and within one warp) different threads execute
 * different operations at different precisions with different exponent ranges
 * at the same time.  Operands are wrapped through the MPFR custom interface
 * (exact sign, exponent and limbs, no conversion); the result's kind, sign,
 * exponent and all limbs, the ternary value and the MPFR flags raised by the
 * operation are exported.  Nothing passes through binary64. */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "mpc_cuda.cuh"
#include "verify_common.h"

__device__ static inline void
put (cu_mpfr_srcptr r, int prec, vf_res *res, int part, uint64_t *out)
{
  int L = (prec + 63) / 64;
  int k = cu_mpfr_custom_get_kind (r);
  res->kind[part] = k;
  res->exp[part] = 0;
  if (k == CU_MPFR_REGULAR_KIND || k == -CU_MPFR_REGULAR_KIND)
    {
      const cu_mp_limb_t *d = (const cu_mp_limb_t *) cu_mpfr_custom_get_significand (r);
      res->exp[part] = cu_mpfr_custom_get_exp (r);
      for (int j = 0; j < L; ++j) out[j] = d[j];
    }
  else
    for (int j = 0; j < L; ++j) out[j] = 0;
}

__global__ void
vf_kernel (int n, const vf_case *cs, const uint64_t *in, vf_res *res, uint64_t *out)
{
  int stride = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
    {
      const vf_case *c = cs + i;
      vf_res *o = res + i;
      uint64_t *ob = out + (size_t) i * 2 * VF_LOUT;
      const uint64_t *ib = in + (size_t) i * 4 * VF_LIN;
      cu_mpfr_t a[4];
      cu_mpfr_rnd_t rnd = (cu_mpfr_rnd_t) c->rnd;
      cu_mpfr_exp_t emin0 = cu_mpfr_get_emin (), emax0 = cu_mpfr_get_emax ();
      int t = 0;

      mpc_cuda_arena_reset ();
      for (int j = 0; j < 4; ++j)
        cu_mpfr_custom_init_set (a[j], c->kind_in[j], c->exp_in[j], c->prec_in[j],
                                 (cu_mp_limb_t *) (ib + (size_t) j * VF_LIN));
      if (c->emin != 0 || c->emax != 0)
        {
          cu_mpfr_set_emin (c->emin);
          cu_mpfr_set_emax (c->emax);
        }
      cu_mpfr_clear_flags ();

      if (!OP_IS_COMPLEX (c->op))
        {
          cu_mpfr_t r;
          cu_mpfr_init2 (r, c->prec_out);
          switch (c->op)
            {
            case OP_ADD:   t = cu_mpfr_add (r, a[0], a[1], rnd); break;
            case OP_SUB:   t = cu_mpfr_sub (r, a[0], a[1], rnd); break;
            case OP_MUL:   t = cu_mpfr_mul (r, a[0], a[1], rnd); break;
            case OP_DIV:   t = cu_mpfr_div (r, a[0], a[1], rnd); break;
            case OP_SQRT:  t = cu_mpfr_sqrt (r, a[0], rnd); break;
            case OP_SQR:   t = cu_mpfr_sqr (r, a[0], rnd); break;
            case OP_CBRT:  t = cu_mpfr_cbrt (r, a[0], rnd); break;
            case OP_EXP:   t = cu_mpfr_exp (r, a[0], rnd); break;
            case OP_EXPM1: t = cu_mpfr_expm1 (r, a[0], rnd); break;
            case OP_LOG:   t = cu_mpfr_log (r, a[0], rnd); break;
            case OP_LOG1P: t = cu_mpfr_log1p (r, a[0], rnd); break;
            case OP_SIN:   t = cu_mpfr_sin (r, a[0], rnd); break;
            case OP_COS:   t = cu_mpfr_cos (r, a[0], rnd); break;
            case OP_TAN:   t = cu_mpfr_tan (r, a[0], rnd); break;
            case OP_ATAN:  t = cu_mpfr_atan (r, a[0], rnd); break;
            case OP_SINH:  t = cu_mpfr_sinh (r, a[0], rnd); break;
            case OP_COSH:  t = cu_mpfr_cosh (r, a[0], rnd); break;
            default: break;
            }
          o->flags = cu_mpfr_flags_save ();
          o->tern = t;
          put (r, c->prec_out, o, 0, ob);
          o->kind[1] = 0; o->exp[1] = 0;
        }
      else
        {
          cu_mpc_t x, y, z;
          cu_mpc_rnd_t crnd = CU_MPC_RND (c->rnd, c->rnd2);
          x->re[0] = a[0][0]; x->im[0] = a[1][0];
          y->re[0] = a[2][0]; y->im[0] = a[3][0];
          cu_mpc_init2 (z, c->prec_out);
          switch (c->op)
            {
            case OP_CADD:  t = cu_mpc_add (z, x, y, crnd); break;
            case OP_CSUB:  t = cu_mpc_sub (z, x, y, crnd); break;
            case OP_CMUL:  t = cu_mpc_mul (z, x, y, crnd); break;
            case OP_CDIV:  t = cu_mpc_div (z, x, y, crnd); break;
            case OP_CSQR:  t = cu_mpc_sqr (z, x, crnd); break;
            case OP_CSQRT: t = cu_mpc_sqrt (z, x, crnd); break;
            case OP_CEXP:  t = cu_mpc_exp (z, x, crnd); break;
            case OP_CLOG:  t = cu_mpc_log (z, x, crnd); break;
            case OP_CSIN:  t = cu_mpc_sin (z, x, crnd); break;
            case OP_CCOS:  t = cu_mpc_cos (z, x, crnd); break;
            case OP_CTAN:  t = cu_mpc_tan (z, x, crnd); break;
            case OP_CSINH: t = cu_mpc_sinh (z, x, crnd); break;
            case OP_CCOSH: t = cu_mpc_cosh (z, x, crnd); break;
            case OP_CASIN: t = cu_mpc_asin (z, x, crnd); break;
            case OP_CACOS: t = cu_mpc_acos (z, x, crnd); break;
            case OP_CATAN: t = cu_mpc_atan (z, x, crnd); break;
            default: break;
            }
          o->flags = cu_mpfr_flags_save ();
          o->tern = t;
          put (cu_mpc_realref (z), c->prec_out, o, 0, ob);
          put (cu_mpc_imagref (z), c->prec_out, o, 1, ob + VF_LOUT);
        }
      if (c->emin != 0 || c->emax != 0)
        {
          cu_mpfr_set_emin (emin0);
          cu_mpfr_set_emax (emax0);
        }
      o->emin_after = cu_mpfr_get_emin ();
      o->emax_after = cu_mpfr_get_emax ();
    }
}

static int g_blocks, g_threads;
static char *g_arena; static size_t *g_top; static size_t g_slab;

extern "C" int vf_gpu_nthreads (void) { return g_blocks * g_threads; }

extern "C" const char *
vf_gpu_versions (void)
{
  static char buf[256];
  snprintf (buf, sizeof buf, "port: MPFR %s, MPC %s (mini-gmp)",
            cu_mpfr_get_version (), cu_mpc_get_version ());
  return buf;
}

extern "C" int
vf_gpu_init (int blocks, int threads, size_t slab, size_t stack, size_t heap)
{
  size_t nt = (size_t) blocks * threads;
  g_blocks = blocks; g_threads = threads; g_slab = slab;
  if (cudaDeviceSetLimit (cudaLimitMallocHeapSize, heap) != cudaSuccess) return -1;
  if (cudaDeviceSetLimit (cudaLimitStackSize, stack) != cudaSuccess) return -1;
  if (cudaMalloc (&g_arena, nt * slab) != cudaSuccess) return -2;
  if (cudaMalloc (&g_top, nt * sizeof (size_t)) != cudaSuccess) return -2;
  cudaMemset (g_top, 0, nt * sizeof (size_t));
  mpc_cuda_arena_base = g_arena; mpc_cuda_arena_slab = slab; mpc_cuda_arena_top = g_top;
  return 0;
}

extern "C" int
vf_gpu_set_tstate (int per_thread)
{
  if (per_thread)
    return mpc_cuda_tstate_install ((size_t) g_blocks * g_threads);
  mpc_cuda_tstate_uninstall ();
  return 0;
}

extern "C" int
vf_gpu_thread_states (int n, uint32_t *flags, int64_t *emin, int64_t *emax)
{
  mpc_cuda_tstate_t *s = (mpc_cuda_tstate_t *) malloc ((size_t) n * sizeof *s);
  if (mpc_cuda_tstate_download (s, (size_t) n) != 0) { free (s); return -1; }
  for (int i = 0; i < n; ++i)
    { flags[i] = s[i].flags; emin[i] = s[i].emin; emax[i] = s[i].emax; }
  free (s);
  return 0;
}

extern "C" int
vf_gpu_run (int n, const vf_case *c, const uint64_t *in, vf_res *res,
            uint64_t *out, double *ms)
{
  vf_case *dc; uint64_t *din, *dout; vf_res *dres;
  size_t bin = (size_t) n * 4 * VF_LIN * sizeof (uint64_t);
  size_t bout = (size_t) n * 2 * VF_LOUT * sizeof (uint64_t);
  cudaError_t e;
  cudaEvent_t t0, t1; float fms = 0;
  if (cudaMalloc (&dc, (size_t) n * sizeof (vf_case)) != cudaSuccess
      || cudaMalloc (&din, bin) != cudaSuccess
      || cudaMalloc (&dout, bout) != cudaSuccess
      || cudaMalloc (&dres, (size_t) n * sizeof (vf_res)) != cudaSuccess)
    { fprintf (stderr, "vf_gpu_run: cudaMalloc failed\n"); return -2; }
  cudaMemcpy (dc, c, (size_t) n * sizeof (vf_case), cudaMemcpyHostToDevice);
  cudaMemcpy (din, in, bin, cudaMemcpyHostToDevice);
  cudaMemset (dout, 0, bout);
  cudaMemset (g_top, 0, (size_t) g_blocks * g_threads * sizeof (size_t));
  mpc_cuda_tstate_reset ();
  cudaEventCreate (&t0); cudaEventCreate (&t1);
  cudaEventRecord (t0);
  vf_kernel<<<g_blocks, g_threads>>> (n, dc, din, dres, dout);
  cudaEventRecord (t1);
  e = cudaDeviceSynchronize ();
  if (e != cudaSuccess)
    {
      fprintf (stderr, "vf_gpu_run: kernel failed: %s\n", cudaGetErrorString (e));
      return -1;
    }
  cudaEventElapsedTime (&fms, t0, t1);
  if (ms) *ms = fms;
  cudaMemcpy (res, dres, (size_t) n * sizeof (vf_res), cudaMemcpyDeviceToHost);
  cudaMemcpy (out, dout, bout, cudaMemcpyDeviceToHost);
  cudaFree (dc); cudaFree (din); cudaFree (dout); cudaFree (dres);
  cudaEventDestroy (t0); cudaEventDestroy (t1);
  return 0;
}

extern "C" void
vf_gpu_fini (void)
{
  mpc_cuda_tstate_uninstall ();
  mpc_cuda_arena_base = 0; mpc_cuda_arena_slab = 0; mpc_cuda_arena_top = 0;
  cudaFree (g_arena); cudaFree (g_top);
}
