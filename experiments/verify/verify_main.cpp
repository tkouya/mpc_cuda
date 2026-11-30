/* verify_main.cpp -- CPU half of the full-significand verification of the
 * run-time-precision layer (cu_mpfr / cu_mpc) of mpc_cuda.
 *
 * Generates test cases, runs them on the GPU (verify_gpu.cu) and with the
 * independently built system GMP/MPFR/MPC, and compares, for every case,
 *   - the value: kind (NaN/Inf/zero/regular), sign, exponent and ALL limbs,
 *   - the ternary return value,
 *   - the MPFR flags raised by the operation.
 * Nothing is compared through binary64 and no tolerance is used.
 *
 * Passes:
 *   row    : one launch sequence per table row (per-thread MPFR state on)
 *   mixed  : all rows shuffled into the same launches, so that the threads of
 *            one warp run different operations/precisions/rounding modes/
 *            exponent ranges concurrently (per-thread MPFR state on); also
 *            checks every thread's state block after the kernel
 *   shared : the same kind of mixed launches with the per-thread state
 *            switched off (all threads share one state block, as in the
 *            library version used for the submitted manuscript)
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <map>
#include <algorithm>
#include <omp.h>
#include <gmp.h>
#include <mpfr.h>
#include <mpc.h>
#include "verify_common.h"

enum { R_ARITH, R_ARITH_F, R_ELEM, R_CARITH, R_CELEM, R_COUNT };
static const char *row_name[R_COUNT] = {
  "mpfr_arith", "mpfr_arith_rndf", "mpfr_elem", "mpc_arith", "mpc_elem" };
enum { C_RANDOM, C_MIXED, C_RUNS, C_TIE, C_SPECIAL, C_RANGE, C_SMALL, C_LARGE, C_COUNT };
static const char *cls_name[C_COUNT] = {
  "random", "mixed_prec", "bit_runs", "exact_or_midpoint", "special", "exp_range",
  "tiny_arg", "large_arg" };
static const char *op_name[OP_COUNT] = {
  "add", "sub", "mul", "div", "sqrt", "sqr", "cbrt", "exp", "expm1", "log", "log1p",
  "sin", "cos", "tan", "atan", "sinh", "cosh",
  "cadd", "csub", "cmul", "cdiv", "csqr", "csqrt", "cexp", "clog", "csin", "ccos",
  "ctan", "csinh", "ccosh", "casin", "cacos", "catan" };
static const char *rnd_name[6] = { "N", "Z", "U", "D", "A", "F" };

static gmp_randstate_t RS;
static long urand (long n) { return (long) gmp_urandomm_ui (RS, (unsigned long) n); }
static long urange (long lo, long hi) { return lo + urand (hi - lo + 1); }

static const int PL_ARITH[] = { 2, 3, 24, 53, 63, 64, 65, 100, 113, 127, 128, 129, 192,
                                255, 256, 257, 384, 512, 1000, 1024, 2048 };
static const int PL_ELEM[]  = { 24, 53, 64, 113, 128, 128, 200, 256, 256, 512, 512,
                                1024, 1024, 2048 };
static const int PL_CAR[]   = { 2, 53, 64, 65, 113, 128, 256, 512, 1000, 1024, 2048 };
static const int PL_CEL[]   = { 53, 64, 113, 128, 128, 256, 256, 512, 1024 };
#define PICK(L) (L[urand ((long) (sizeof (L) / sizeof (L[0])))])

static const long DEF_E = 1073741823L;   /* default |emin| = emax of MPFR */

/* ---------------------------------------------------------------- inputs */
static void
gen_reg (mpfr_t x, int prec, long e, int runs)
{
  mpz_t m; mpz_init (m);
  if (runs) mpz_rrandomb (m, RS, prec); else mpz_urandomb (m, RS, prec);
  mpz_setbit (m, prec - 1);
  mpfr_set_prec (x, prec);
  mpfr_set_z (x, m, MPFR_RNDN);            /* exact: prec bits */
  mpfr_set_exp (x, e);
  if (urand (2)) mpfr_neg (x, x, MPFR_RNDN);
  mpz_clear (m);
}

static void
gen_special (mpfr_t x, int prec)
{
  mpfr_set_prec (x, prec);
  switch (urand (10))
    {
    case 0: mpfr_set_zero (x, +1); break;
    case 1: mpfr_set_zero (x, -1); break;
    case 2: mpfr_set_inf (x, +1); break;
    case 3: mpfr_set_inf (x, -1); break;
    case 4: mpfr_set_nan (x); break;
    case 5: mpfr_set_si (x, urand (2) ? 1 : -1, MPFR_RNDN); break;
    case 6: mpfr_set_si_2exp (x, urand (2) ? 1 : -1, urange (-70, 70), MPFR_RNDN); break;
    default: gen_reg (x, prec, urange (-8, 8), (int) urand (2)); break;
    }
}

static void
store (vf_case &c, uint64_t *in, int j, mpfr_srcptr x)
{
  int prec = (int) mpfr_get_prec (x);
  int L = (prec + 63) / 64;
  if (L > VF_LIN) { fprintf (stderr, "store: precision %d too large\n", prec); exit (2); }
  uint64_t *d = in + (size_t) j * VF_LIN;
  memset (d, 0, VF_LIN * sizeof (uint64_t));
  c.prec_in[j] = prec;
  c.kind_in[j] = mpfr_custom_get_kind (x);
  c.exp_in[j] = 0;
  if (mpfr_regular_p (x))
    {
      c.exp_in[j] = mpfr_get_exp (x);
      memcpy (d, x->_mpfr_d, (size_t) L * sizeof (uint64_t));
    }
}

static long clampl (long v, long lo, long hi) { return v < lo ? lo : v > hi ? hi : v; }

/* exponent pairs that push the result of a two-operand operation to an end of
   the range [-E, E] */
static void
edge_exps (int op, long E, long *ea, long *eb)
{
  int hi = (int) urand (2);
  long s = hi ? E : -E;
  switch (op)
    {
    case OP_MUL: case OP_CMUL:
      *ea = s / 2 + urange (-2, 2); *eb = s - *ea + urange (-3, 3); break;
    case OP_DIV: case OP_CDIV:
      *ea = s / 2 + urange (-2, 2); *eb = *ea - (s + urange (-3, 3)); break;
    default:
      *ea = hi ? E - urand (2) : -E + 1 + urand (3); *eb = *ea + urange (-2, 2); break;
    }
  *ea = clampl (*ea, -E + 1, E); *eb = clampl (*eb, -E + 1, E);
}

static void
make_arith (vf_case &c, uint64_t *in)
{
  static const int ops[] = { OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_SQRT };
  static const int cw[] = { C_RANDOM, C_RANDOM, C_MIXED, C_MIXED, C_RUNS, C_RUNS,
                            C_TIE, C_TIE, C_TIE, C_SPECIAL, C_RANGE, C_RANGE };
  mpfr_t a, b, t; mpfr_inits2 (64, a, b, t, (mpfr_ptr) 0);
  int p = PICK (PL_ARITH);
  c.op = PICK (ops); c.cls = PICK (cw); c.prec_out = p;
  c.emin = c.emax = 0;
  c.rnd = (int) urand (5); c.rnd2 = 0; c.row = R_ARITH;
  if (urand (8) == 0) { c.rnd = 5; c.row = R_ARITH_F; }
  int pa = p, pb = p, runs = 0;
  long ea = urange (-64, 64), eb = urange (-64, 64);
  if ((c.op == OP_ADD || c.op == OP_SUB) && urand (10) < 7)
    eb = ea + (urand (4) == 0 ? 0 : urange (-(p + 4), p + 4));
  switch (c.cls)
    {
    case C_MIXED: pa = PICK (PL_ARITH); pb = PICK (PL_ARITH); break;
    case C_RUNS: runs = 1;
      if (urand (2)) { pa = PICK (PL_ARITH); pb = PICK (PL_ARITH); }
      break;
    default: break;
    }
  if (c.cls == C_RANDOM || c.cls == C_MIXED || c.cls == C_RUNS)
    { gen_reg (a, pa, ea, runs); gen_reg (b, pb, eb, runs); }
  else if (c.cls == C_SPECIAL)
    { gen_special (a, pa); gen_special (b, pb); }
  else if (c.cls == C_RANGE)
    {
      static const long Es[] = { 16, 64, 1000, DEF_E, DEF_E };
      long E = PICK (Es);
      edge_exps (c.op, E, &ea, &eb);
      gen_reg (a, pa, ea, (int) urand (2)); gen_reg (b, pb, eb, (int) urand (2));
      if (E != DEF_E) { c.emin = -E; c.emax = E; }
    }
  else /* C_TIE: results that are exactly representable or exact midpoints, and
          their immediate neighbours */
    {
      runs = (int) urand (2);
      int v = (int) urand (4);
      switch (c.op)
        {
        case OP_ADD: case OP_SUB:
          gen_reg (a, p, ea, runs);
          if (v == 0)                      /* exactly half an ulp of a */
            { mpfr_set_prec (b, 2); mpfr_set_ui_2exp (b, 1, ea - p - 1, MPFR_RNDN); }
          else if (v == 1)                 /* half an ulp plus a tiny bit */
            { mpfr_set_prec (b, p + 8); mpfr_set_ui_2exp (b, 1, ea - p - 1, MPFR_RNDN);
              mpfr_nextabove (b); }
          else if (v == 2)                 /* half an ulp minus a tiny bit */
            { mpfr_set_prec (b, p + 8); mpfr_set_ui_2exp (b, 1, ea - p - 1, MPFR_RNDN);
              mpfr_nextbelow (b); }
          else                             /* a few random bits around the last place */
            gen_reg (b, 1 + (int) urand (6), ea - p + urange (-2, 3), 0);
          if (urand (2)) mpfr_neg (b, b, MPFR_RNDN);
          break;
        case OP_MUL:
          pa = 1 + (int) urand (p); pb = p + 1 - pa + (v == 3 ? (int) urand (3) : 0);
          gen_reg (a, pa, ea, runs); gen_reg (b, pb, eb, runs);
          break;
        case OP_DIV:
          {
            int pc = p + (v == 0 ? 0 : v == 1 ? 1 : (int) urand (3));
            int pv = PICK (PL_ARITH); if (pv > 1024) pv = 1024;
            gen_reg (t, pc, ea, runs);              /* quotient */
            if (urand (10) < 7) t->_mpfr_d[0] |= ((mp_limb_t) 1 << ((64 - pc % 64) % 64));
            gen_reg (b, pv, eb, runs);              /* divisor  */
            mpfr_set_prec (a, pv + pc + (v == 3 ? 16 : 0));
            mpfr_mul (a, b, t, MPFR_RNDN);          /* exact */
            if (v == 3) { if (urand (2)) mpfr_nextabove (a); else mpfr_nextbelow (a); }
          }
          break;
        default: /* OP_SQRT */
          {
            int pc = p + (int) urand (2);
            if (2 * pc + 16 > 64 * VF_LIN) pc = p > 2000 ? 2000 : p;
            gen_reg (t, pc, ea, runs); mpfr_abs (t, t, MPFR_RNDN);
            if (urand (10) < 7) t->_mpfr_d[0] |= ((mp_limb_t) 1 << ((64 - pc % 64) % 64));
            mpfr_set_prec (a, 2 * pc + (v == 3 ? 16 : 0));
            mpfr_sqr (a, t, MPFR_RNDN);             /* exact */
            if (v == 3) { if (urand (2)) mpfr_nextabove (a); else mpfr_nextbelow (a); }
            mpfr_set_ui (b, 0, MPFR_RNDN);
          }
          break;
        }
    }
  if (c.op == OP_SQRT && c.cls != C_SPECIAL && c.cls != C_TIE && urand (20) != 0)
    mpfr_abs (a, a, MPFR_RNDN);
  store (c, in, 0, a); store (c, in, 1, b);
  mpfr_set_prec (t, 2); mpfr_set_ui (t, 0, MPFR_RNDN);
  store (c, in, 2, t); store (c, in, 3, t);
  mpfr_clears (a, b, t, (mpfr_ptr) 0);
}

static void
make_elem (vf_case &c, uint64_t *in)
{
  static const int ops[] = { OP_CBRT, OP_EXP, OP_EXPM1, OP_LOG, OP_LOG1P, OP_SIN,
                             OP_COS, OP_TAN, OP_ATAN, OP_SINH, OP_COSH, OP_SQRT };
  static const int cw[] = { C_RANDOM, C_RANDOM, C_RANDOM, C_RANDOM, C_MIXED, C_MIXED,
                            C_RUNS, C_RUNS, C_RUNS, C_SMALL, C_SMALL, C_LARGE,
                            C_SPECIAL, C_RANGE, C_RANGE };
  mpfr_t a, t; mpfr_inits2 (64, a, t, (mpfr_ptr) 0);
  int p = PICK (PL_ELEM), pa = p;
  c.op = PICK (ops); c.cls = PICK (cw); c.prec_out = p;
  c.emin = c.emax = 0; c.rnd = (int) urand (5); c.rnd2 = 0; c.row = R_ELEM;
  if (c.cls == C_MIXED) pa = PICK (PL_ELEM);
  switch (c.cls)
    {
    case C_RANDOM: case C_MIXED: gen_reg (a, pa, urange (-8, 8), 0); break;
    case C_RUNS: gen_reg (a, pa, urange (-8, 8), 1); break;
    case C_SMALL: gen_reg (a, pa, urange (-2 * p - 10, -p / 4 - 1), (int) urand (2)); break;
    case C_LARGE: gen_reg (a, pa, urange (9, 31), (int) urand (2)); break;
    case C_SPECIAL: gen_special (a, pa); break;
    default:
      {
        static const long Es[] = { 16, 64, 1000 };
        long E = PICK (Es);
        long hi = E < 12 ? E : 12;
        gen_reg (a, pa, urand (3) ? urange (-6, hi) : urange (-E + 1, -E + 6), (int) urand (2));
        c.emin = -E; c.emax = E;
      }
      break;
    }
  /* keep most arguments inside the domain of log, log1p and sqrt */
  if (c.cls != C_SPECIAL && urand (10) != 0)
    {
      if (c.op == OP_LOG || c.op == OP_SQRT) mpfr_abs (a, a, MPFR_RNDN);
      if (c.op == OP_LOG1P && mpfr_cmp_si (a, -1) <= 0) mpfr_abs (a, a, MPFR_RNDN);
    }
  store (c, in, 0, a);
  mpfr_set_prec (t, 2); mpfr_set_ui (t, 0, MPFR_RNDN);
  store (c, in, 1, t); store (c, in, 2, t); store (c, in, 3, t);
  mpfr_clears (a, t, (mpfr_ptr) 0);
}

static void
make_complex (vf_case &c, uint64_t *in, int elem)
{
  static const int aops[] = { OP_CADD, OP_CSUB, OP_CMUL, OP_CDIV };
  static const int eops[] = { OP_CSQR, OP_CSQRT, OP_CEXP, OP_CLOG, OP_CSIN, OP_CCOS,
                              OP_CTAN, OP_CSINH, OP_CCOSH, OP_CASIN, OP_CACOS, OP_CATAN };
  static const int acw[] = { C_RANDOM, C_RANDOM, C_RANDOM, C_MIXED, C_MIXED, C_RUNS,
                             C_RUNS, C_RUNS, C_SPECIAL, C_RANGE };
  static const int ecw[] = { C_RANDOM, C_RANDOM, C_RANDOM, C_RANDOM, C_MIXED, C_RUNS,
                             C_RUNS, C_SMALL, C_LARGE, C_SPECIAL, C_RANGE };
  mpfr_t x[4]; for (int j = 0; j < 4; ++j) mpfr_init2 (x[j], 64);
  int p = elem ? PICK (PL_CEL) : PICK (PL_CAR);
  c.op = elem ? PICK (eops) : PICK (aops);
  c.cls = elem ? PICK (ecw) : PICK (acw);
  c.prec_out = p; c.emin = c.emax = 0;
  c.rnd = (int) urand (5); c.rnd2 = (int) urand (5);
  c.row = elem ? R_CELEM : R_CARITH;
  for (int j = 0; j < 4; ++j)
    {
      int pj = p;
      if (c.cls == C_MIXED || (c.cls == C_RUNS && urand (2)))
        pj = elem ? PICK (PL_CEL) : PICK (PL_CAR);
      long e = elem ? urange (-6, 6) : urange (-64, 64);
      switch (c.cls)
        {
        case C_RANDOM: case C_MIXED: gen_reg (x[j], pj, e, 0); break;
        case C_RUNS: gen_reg (x[j], pj, e, 1); break;
        case C_SMALL:
          gen_reg (x[j], pj, urand (3) ? urange (-p - 10, -p / 4 - 1) : e, (int) urand (2));
          break;
        case C_LARGE:
          gen_reg (x[j], pj, urand (2) ? urange (7, 20) : e, (int) urand (2));
          break;
        case C_SPECIAL: gen_special (x[j], pj); break;
        default: gen_reg (x[j], pj, e, (int) urand (2)); break;
        }
    }
  if (c.cls == C_RANGE)
    {
      static const long Es[] = { 1000, 100000, DEF_E };
      long E = PICK (Es);
      if (!elem)
        {
          long ea, eb;
          edge_exps (c.op, E, &ea, &eb);
          mpfr_set_exp (x[0], clampl (ea + urange (-1, 1), -E + 1, E));
          mpfr_set_exp (x[1], clampl (ea + urange (-1, 1), -E + 1, E));
          mpfr_set_exp (x[2], clampl (eb + urange (-1, 1), -E + 1, E));
          mpfr_set_exp (x[3], clampl (eb + urange (-1, 1), -E + 1, E));
        }
      else if (E == DEF_E)
        E = 1000;
      if (E != DEF_E) { c.emin = -E; c.emax = E; }
    }
  for (int j = 0; j < 4; ++j) { store (c, in, j, x[j]); mpfr_clear (x[j]); }
}

/* optional filters (debugging aid): VF_OP=<op name>, VF_CLS=<class name>, VF_PREC=<bits> */
static int f_op = -1, f_cls = -1, f_prec = -1;

static void
make_case (int row, vf_case &c, uint64_t *in)
{
  for (long tries = 0;; ++tries)
    {
      if (tries > 200000)
        throw 3;   /* filter matches nothing in this row */
      memset (&c, 0, sizeof c);
      switch (row)
        {
        case R_ARITH: case R_ARITH_F: make_arith (c, in); break;
        case R_ELEM: make_elem (c, in); break;
        case R_CARITH: make_complex (c, in, 0); break;
        default: make_complex (c, in, 1); break;
        }
      if ((f_op < 0 || c.op == f_op) && (f_cls < 0 || c.cls == f_cls)
          && (f_prec < 0 || c.prec_out == f_prec))
        return;
    }
}

/* -------------------------------------------------------------- reference */
static void
put (mpfr_srcptr r, int prec, vf_res &o, int part, uint64_t *out)
{
  int L = (prec + 63) / 64;
  o.kind[part] = mpfr_custom_get_kind (r);
  o.exp[part] = 0;
  memset (out, 0, (size_t) L * sizeof (uint64_t));
  if (mpfr_regular_p (r))
    {
      o.exp[part] = mpfr_get_exp (r);
      memcpy (out, r->_mpfr_d, (size_t) L * sizeof (uint64_t));
    }
}

static void
ref_eval (const vf_case &c, const uint64_t *ib, int rnd_override, vf_res &o, uint64_t *ob)
{
  mpfr_t a[4];
  mpfr_rnd_t rnd = (mpfr_rnd_t) (rnd_override >= 0 ? rnd_override : c.rnd);
  mpfr_exp_t emin0 = mpfr_get_emin (), emax0 = mpfr_get_emax ();
  int t = 0;
  for (int j = 0; j < 4; ++j)
    mpfr_custom_init_set (a[j], c.kind_in[j], c.exp_in[j], c.prec_in[j],
                          (void *) (ib + (size_t) j * VF_LIN));
  if (c.emin != 0 || c.emax != 0) { mpfr_set_emin (c.emin); mpfr_set_emax (c.emax); }
  mpfr_clear_flags ();
  memset (&o, 0, sizeof o);
  if (!OP_IS_COMPLEX (c.op))
    {
      mpfr_t r; mpfr_init2 (r, c.prec_out);
      switch (c.op)
        {
        case OP_ADD:   t = mpfr_add (r, a[0], a[1], rnd); break;
        case OP_SUB:   t = mpfr_sub (r, a[0], a[1], rnd); break;
        case OP_MUL:   t = mpfr_mul (r, a[0], a[1], rnd); break;
        case OP_DIV:   t = mpfr_div (r, a[0], a[1], rnd); break;
        case OP_SQRT:  t = mpfr_sqrt (r, a[0], rnd); break;
        case OP_SQR:   t = mpfr_sqr (r, a[0], rnd); break;
        case OP_CBRT:  t = mpfr_cbrt (r, a[0], rnd); break;
        case OP_EXP:   t = mpfr_exp (r, a[0], rnd); break;
        case OP_EXPM1: t = mpfr_expm1 (r, a[0], rnd); break;
        case OP_LOG:   t = mpfr_log (r, a[0], rnd); break;
        case OP_LOG1P: t = mpfr_log1p (r, a[0], rnd); break;
        case OP_SIN:   t = mpfr_sin (r, a[0], rnd); break;
        case OP_COS:   t = mpfr_cos (r, a[0], rnd); break;
        case OP_TAN:   t = mpfr_tan (r, a[0], rnd); break;
        case OP_ATAN:  t = mpfr_atan (r, a[0], rnd); break;
        case OP_SINH:  t = mpfr_sinh (r, a[0], rnd); break;
        case OP_COSH:  t = mpfr_cosh (r, a[0], rnd); break;
        default: break;
        }
      o.flags = mpfr_flags_save (); o.tern = t;
      put (r, c.prec_out, o, 0, ob);
      mpfr_clear (r);
    }
  else
    {
      mpc_t x, y, z;
      mpc_rnd_t crnd = MPC_RND (c.rnd, c.rnd2);
      x->re[0] = a[0][0]; x->im[0] = a[1][0];
      y->re[0] = a[2][0]; y->im[0] = a[3][0];
      mpc_init2 (z, c.prec_out);
      switch (c.op)
        {
        case OP_CADD:  t = mpc_add (z, x, y, crnd); break;
        case OP_CSUB:  t = mpc_sub (z, x, y, crnd); break;
        case OP_CMUL:  t = mpc_mul (z, x, y, crnd); break;
        case OP_CDIV:  t = mpc_div (z, x, y, crnd); break;
        case OP_CSQR:  t = mpc_sqr (z, x, crnd); break;
        case OP_CSQRT: t = mpc_sqrt (z, x, crnd); break;
        case OP_CEXP:  t = mpc_exp (z, x, crnd); break;
        case OP_CLOG:  t = mpc_log (z, x, crnd); break;
        case OP_CSIN:  t = mpc_sin (z, x, crnd); break;
        case OP_CCOS:  t = mpc_cos (z, x, crnd); break;
        case OP_CTAN:  t = mpc_tan (z, x, crnd); break;
        case OP_CSINH: t = mpc_sinh (z, x, crnd); break;
        case OP_CCOSH: t = mpc_cosh (z, x, crnd); break;
        case OP_CASIN: t = mpc_asin (z, x, crnd); break;
        case OP_CACOS: t = mpc_acos (z, x, crnd); break;
        case OP_CATAN: t = mpc_atan (z, x, crnd); break;
        default: break;
        }
      o.flags = mpfr_flags_save (); o.tern = t;
      put (mpc_realref (z), c.prec_out, o, 0, ob);
      put (mpc_imagref (z), c.prec_out, o, 1, ob + VF_LOUT);
      mpc_clear (z);
    }
  if (c.emin != 0 || c.emax != 0) { mpfr_set_emin (emin0); mpfr_set_emax (emax0); }
}

static bool
same_value (const vf_case &c, const vf_res &g, const uint64_t *gb,
            const vf_res &r, const uint64_t *rb)
{
  int parts = OP_IS_COMPLEX (c.op) ? 2 : 1;
  int L = (c.prec_out + 63) / 64;
  for (int k = 0; k < parts; ++k)
    {
      if (g.kind[k] != r.kind[k]) return false;
      int ak = g.kind[k] < 0 ? -g.kind[k] : g.kind[k];
      if (ak != VF_REG) continue;
      if (g.exp[k] != r.exp[k]) return false;
      if (memcmp (gb + (size_t) k * VF_LOUT, rb + (size_t) k * VF_LOUT,
                  (size_t) L * sizeof (uint64_t)) != 0)
        return false;
    }
  return true;
}

static int sgn (int t) { return (t > 0) - (t < 0); }

/* Arbiter for division, independent of mpfr_div: the correctly rounded
   quotient of two regular numbers from exact integer arithmetic (GMP mpz).
   Returns false when it does not apply (singular operand, result outside the
   default exponent range, reduced range, MPFR_RNDF). */
static bool
exact_div (const vf_case &c, const uint64_t *ib, vf_res &o, uint64_t *ob)
{
  if (c.op != OP_DIV || c.rnd == 5 || c.emin != 0 || c.emax != 0) return false;
  if (abs (c.kind_in[0]) != VF_REG || abs (c.kind_in[1]) != VF_REG) return false;
  int p = c.prec_out, L = (p + 63) / 64;
  int Lu = (c.prec_in[0] + 63) / 64, Lv = (c.prec_in[1] + 63) / 64;
  int sg = (c.kind_in[0] < 0) != (c.kind_in[1] < 0) ? -1 : 1;
  mpz_t N, D, Q, R, low;
  mpz_inits (N, D, Q, R, low, (mpz_ptr) 0);
  mpz_import (N, Lu, -1, 8, 0, 0, ib);
  mpz_import (D, Lv, -1, 8, 0, 0, ib + VF_LIN);
  long k = p + 3 + (long) mpz_sizeinbase (D, 2) - (long) mpz_sizeinbase (N, 2);
  if (k < 0) k = 0;
  mpz_mul_2exp (N, N, k);
  mpz_tdiv_qr (Q, R, N, D);
  long nb = (long) mpz_sizeinbase (Q, 2), drop = nb - p;      /* drop >= 2 */
  int rb = mpz_tstbit (Q, drop - 1);
  mpz_tdiv_r_2exp (low, Q, drop - 1);
  int sb = mpz_sgn (low) != 0 || mpz_sgn (R) != 0;
  mpz_tdiv_q_2exp (Q, Q, drop);
  long e = p + drop - k + (c.exp_in[0] - 64L * Lu) - (c.exp_in[1] - 64L * Lv);
  int inc = 0;
  switch (c.rnd)
    {
    case 0: inc = rb && (sb || mpz_tstbit (Q, 0)); break;      /* RNDN */
    case 1: inc = 0; break;                                    /* RNDZ */
    case 2: inc = (rb || sb) && sg > 0; break;                 /* RNDU */
    case 3: inc = (rb || sb) && sg < 0; break;                 /* RNDD */
    default: inc = rb || sb; break;                            /* RNDA */
    }
  int t = (rb || sb) ? (inc ? sg : -sg) : 0;
  if (inc)
    {
      mpz_add_ui (Q, Q, 1);
      if ((long) mpz_sizeinbase (Q, 2) > p) { mpz_tdiv_q_2exp (Q, Q, 1); e++; }
    }
  bool ok = e >= -DEF_E && e <= DEF_E;
  if (ok)
    {
      mpz_mul_2exp (Q, Q, 64L * L - p);
      memset (&o, 0, sizeof o); memset (ob, 0, (size_t) L * 8);
      mpz_export (ob, 0, -1, 8, 0, 0, Q);
      o.kind[0] = sg * VF_REG; o.exp[0] = e; o.tern = t; o.flags = t ? 8u : 0u;
    }
  mpz_clears (N, D, Q, R, low, (mpz_ptr) 0);
  return ok;
}

static void
print_num (FILE *f, const char *tag, int kind, long e, int prec, const uint64_t *d)
{
  mpfr_t x; mpfr_init2 (x, prec);
  mpfr_custom_init_set (x, kind, e, prec, x->_mpfr_d);
  int ak = kind < 0 ? -kind : kind;
  if (ak == VF_REG) memcpy (x->_mpfr_d, d, (size_t) ((prec + 63) / 64) * sizeof (uint64_t));
  mpfr_fprintf (f, "      %s [%d] = %Ra\n", tag, prec, x);
  mpfr_clear (x);
}

struct Stat { long cases = 0, val = 0, tern = 0, flag = 0, range = 0, refbad = 0; };
typedef std::map<std::string, Stat> StatMap;

int
main (int argc, char **argv)
{
  double scale = 1.0; unsigned long seed = 20261130UL;
  int blocks = 32, threads = 256, batch = 65536, maxprint = 12;
  size_t slab_mb = 2, stack_kb = 256, heap_mb = 1024;
  const char *csv = "verify.csv"; const char *machine = "unknown";
  std::string passes = "row,mixed";
  for (int i = 1; i < argc; ++i)
    {
      std::string a = argv[i];
      if (a == "--scale") scale = atof (argv[++i]);
      else if (a == "--seed") seed = strtoul (argv[++i], 0, 10);
      else if (a == "--blocks") blocks = atoi (argv[++i]);
      else if (a == "--threads") threads = atoi (argv[++i]);
      else if (a == "--batch") batch = atoi (argv[++i]);
      else if (a == "--slab-mb") slab_mb = (size_t) atol (argv[++i]);
      else if (a == "--stack-kb") stack_kb = (size_t) atol (argv[++i]);
      else if (a == "--heap-mb") heap_mb = (size_t) atol (argv[++i]);
      else if (a == "--csv") csv = argv[++i];
      else if (a == "--machine") machine = argv[++i];
      else if (a == "--passes") passes = argv[++i];
      else if (a == "--maxprint") maxprint = atoi (argv[++i]);
      else { fprintf (stderr, "unknown option %s\n", argv[i]); return 2; }
    }
  gmp_randinit_mt (RS); gmp_randseed_ui (RS, seed);
  if (getenv ("VF_OP"))
    for (int k = 0; k < OP_COUNT; ++k) if (!strcmp (getenv ("VF_OP"), op_name[k])) f_op = k;
  if (getenv ("VF_CLS"))
    for (int k = 0; k < C_COUNT; ++k) if (!strcmp (getenv ("VF_CLS"), cls_name[k])) f_cls = k;
  if (getenv ("VF_PREC")) f_prec = atoi (getenv ("VF_PREC"));

  printf ("# full-significand verification of cu_mpfr/cu_mpc\n");
  printf ("# reference: GMP %s, MPFR %s, MPC %s (system build, %d OpenMP threads, TLS=%d)\n",
          gmp_version, mpfr_get_version (), mpc_get_version (), omp_get_max_threads (),
          mpfr_buildopt_tls_p ());
  printf ("# %s\n", vf_gpu_versions ());
  printf ("# launch: %d blocks x %d threads, arena slab %zu MB, stack %zu KB, heap %zu MB\n",
          blocks, threads, slab_mb, stack_kb, heap_mb);
  printf ("# seed %lu, scale %g, machine %s\n", seed, scale, machine);
  if (vf_gpu_init (blocks, threads, slab_mb << 20, stack_kb << 10, heap_mb << 20) != 0)
    { fprintf (stderr, "vf_gpu_init failed\n"); return 1; }
  int nthreads = vf_gpu_nthreads ();

  std::vector<vf_case> cs (batch);
  std::vector<uint64_t> in ((size_t) batch * 4 * VF_LIN);
  std::vector<vf_res> gres (batch), rres (batch), rres2 (batch);
  std::vector<uint64_t> gout ((size_t) batch * 2 * VF_LOUT), rout ((size_t) batch * 2 * VF_LOUT),
                        rout2 ((size_t) batch * 2 * VF_LOUT);
  StatMap stats; std::map<std::string, int> printed;
  std::map<std::string, long> thread_state_bad, thread_state_checked;
  std::map<std::string, double> gpu_ms;
  FILE *fc = fopen (csv, "w");
  fprintf (fc, "machine,pass,row,class,cases,value_mismatch,ternary_mismatch,flag_mismatch,range_not_restored,reference_wrong\n");

  struct Job { const char *pass; int row; long n; int per_thread; };
  std::vector<Job> jobs;
  if (passes.find ("row") != std::string::npos)
    {
      jobs.push_back ({ "row", R_ARITH, (long) (2000000 * scale), 1 });
      jobs.push_back ({ "row", R_ELEM, (long) (400000 * scale), 1 });
      jobs.push_back ({ "row", R_CARITH, (long) (200000 * scale), 1 });
      jobs.push_back ({ "row", R_CELEM, (long) (200000 * scale), 1 });
    }
  if (passes.find ("mixed") != std::string::npos)
    jobs.push_back ({ "mixed", -1, (long) (500000 * scale), 1 });
  if (passes.find ("shared,") != std::string::npos || passes.size () >= 6
      && passes.compare (passes.size () - 6, 6, "shared") == 0)
    jobs.push_back ({ "shared", -1, (long) (200000 * scale), 0 });
  if (passes.find ("sharedrange") != std::string::npos)
    jobs.push_back ({ "sharedrange", -1, (long) (200000 * scale), 0 });

  int rc = 0;
  for (const Job &job : jobs)
    try {
      if (vf_gpu_set_tstate (job.per_thread) != 0)
        { fprintf (stderr, "cannot set thread-state mode\n"); return 1; }
      for (long done = 0; done < job.n; done += batch)
        {
          int n = (int) std::min ((long) batch, job.n - done);
          for (int i = 0; i < n; ++i)
            {
              int row = job.row;
              if (row < 0)
                {
                  long u = urand (10);   /* 5:2:1:2 */
                  row = u < 5 ? R_ARITH : u < 7 ? R_ELEM : u < 8 ? R_CARITH : R_CELEM;
                }
              /* pass "shared": only cases in the default exponent range, i.e.
                 no thread asks for another range; the remaining races are those
                 of the library itself (flags, MPFR_SAVE_EXPO).  Pass
                 "sharedrange" keeps the reduced-range cases as well. */
              do make_case (row, cs[i], &in[(size_t) i * 4 * VF_LIN]);
              while (!strcmp (job.pass, "shared") && (cs[i].emin != 0 || cs[i].emax != 0));
            }
          double ms = 0;
          if (vf_gpu_run (n, cs.data (), in.data (), gres.data (), gout.data (), &ms) != 0)
            {
              fprintf (stderr, "GPU run failed (pass %s, row %d, offset %ld)\n",
                       job.pass, job.row, done);
              return 1;
            }
          gpu_ms[job.pass] += ms;
#pragma omp parallel for schedule(dynamic, 64)
          for (int i = 0; i < n; ++i)
            {
              const uint64_t *ib = &in[(size_t) i * 4 * VF_LIN];
              if (cs[i].rnd == 5)          /* RNDF: either directed result is valid */
                {
                  ref_eval (cs[i], ib, MPFR_RNDD, rres[i], &rout[(size_t) i * 2 * VF_LOUT]);
                  ref_eval (cs[i], ib, MPFR_RNDU, rres2[i], &rout2[(size_t) i * 2 * VF_LOUT]);
                }
              else
                ref_eval (cs[i], ib, -1, rres[i], &rout[(size_t) i * 2 * VF_LOUT]);
            }
          for (int i = 0; i < n; ++i)
            {
              const vf_case &c = cs[i];
              const uint64_t *gb = &gout[(size_t) i * 2 * VF_LOUT];
              const uint64_t *rb = &rout[(size_t) i * 2 * VF_LOUT];
              std::string key = std::string (job.pass) + "," + row_name[c.row] + "," + cls_name[c.cls];
              Stat &s = stats[key];
              bool vbad, tbad = false, fbad = false;
              s.cases++;
              if (c.rnd == 5)
                vbad = !same_value (c, gres[i], gb, rres[i], rb)
                       && !same_value (c, gres[i], gb, rres2[i], &rout2[(size_t) i * 2 * VF_LOUT]);
              else
                {
                  vbad = !same_value (c, gres[i], gb, rres[i], rb);
                  tbad = OP_IS_COMPLEX (c.op) ? gres[i].tern != rres[i].tern
                                              : sgn (gres[i].tern) != sgn (rres[i].tern);
                  fbad = gres[i].flags != rres[i].flags;
                }
              bool rbad = gres[i].emin_after != -DEF_E || gres[i].emax_after != DEF_E;
              if ((vbad || tbad || fbad) && c.op == OP_DIV)
                {
                  /* decide by exact integer arithmetic which side is wrong */
                  vf_res xr; uint64_t xb[2 * VF_LOUT];
                  if (exact_div (c, &in[(size_t) i * 4 * VF_LIN], xr, xb)
                      && same_value (c, gres[i], gb, xr, xb)
                      && sgn (gres[i].tern) == sgn (xr.tern) && gres[i].flags == xr.flags
                      && (!same_value (c, rres[i], rb, xr, xb) || sgn (rres[i].tern) != sgn (xr.tern)))
                    {
                      s.refbad++;
                      if (printed["refbad"] < 3)
                        {
                          printed["refbad"]++;
                          printf ("  NOTE: reference mpfr_div differs from the exactly rounded quotient"
                                  " (GPU agrees with it): prec=%d rnd=%s\n", c.prec_out, rnd_name[c.rnd]);
                          print_num (stdout, "u  ", c.kind_in[0], c.exp_in[0], c.prec_in[0], &in[((size_t) i * 4) * VF_LIN]);
                          print_num (stdout, "v  ", c.kind_in[1], c.exp_in[1], c.prec_in[1], &in[((size_t) i * 4 + 1) * VF_LIN]);
                          print_num (stdout, "gpu", gres[i].kind[0], gres[i].exp[0], c.prec_out, gb);
                          print_num (stdout, "ref", rres[i].kind[0], rres[i].exp[0], c.prec_out, rb);
                        }
                      vbad = tbad = fbad = false;
                    }
                }
              s.val += vbad; s.tern += tbad; s.flag += fbad; s.range += rbad;
              std::string pk = std::string (job.pass) + "," + row_name[c.row];
              if ((vbad || tbad || fbad) && printed[pk] < maxprint)
                {
                  printed[pk]++;
                  printf ("  MISMATCH pass=%s row=%s class=%s op=%s prec=%d rnd=%s%s%s emin=%ld emax=%ld%s%s%s\n",
                          job.pass, row_name[c.row], cls_name[c.cls], op_name[c.op], c.prec_out,
                          rnd_name[c.rnd], OP_IS_COMPLEX (c.op) ? "," : "",
                          OP_IS_COMPLEX (c.op) ? rnd_name[c.rnd2] : "",
                          (long) c.emin, (long) c.emax,
                          vbad ? " VALUE" : "", tbad ? " TERNARY" : "", fbad ? " FLAGS" : "");
                  int nin = OP_IS_COMPLEX (c.op) ? 4 : 2;
                  for (int j = 0; j < nin; ++j)
                    print_num (stdout, "in ", c.kind_in[j], c.exp_in[j], c.prec_in[j],
                               &in[((size_t) i * 4 + j) * VF_LIN]);
                  for (int k = 0; k < (OP_IS_COMPLEX (c.op) ? 2 : 1); ++k)
                    {
                      print_num (stdout, "gpu", gres[i].kind[k], gres[i].exp[k], c.prec_out, gb + (size_t) k * VF_LOUT);
                      print_num (stdout, "ref", rres[i].kind[k], rres[i].exp[k], c.prec_out, rb + (size_t) k * VF_LOUT);
                    }
                  printf ("      ternary gpu=%d ref=%d   flags gpu=0x%x ref=0x%x\n",
                          gres[i].tern, rres[i].tern, gres[i].flags, rres[i].flags);
                }
            }
          if (job.per_thread)
            {
              /* every thread's state block after the kernel: the flags must be
                 those of the last case the thread executed, and the exponent
                 range must be the default again */
              int m = std::min (n, nthreads);
              std::vector<uint32_t> tf (m); std::vector<int64_t> te0 (m), te1 (m);
              if (vf_gpu_thread_states (m, tf.data (), te0.data (), te1.data ()) != 0)
                { fprintf (stderr, "cannot download thread states\n"); return 1; }
              for (int t = 0; t < m; ++t)
                {
                  int last = t + ((n - 1 - t) / nthreads) * nthreads;
                  bool bad = te0[t] != -DEF_E || te1[t] != DEF_E;
                  if (cs[last].rnd != 5 && tf[t] != rres[last].flags) bad = true;
                  thread_state_checked[job.pass]++;
                  thread_state_bad[job.pass] += bad;
                }
            }
        }
    } catch (int) { fprintf (stderr, "(row skipped: filter matches nothing)\n"); }

  printf ("\n%-8s %-16s %-18s %10s %8s %8s %8s %8s\n", "pass", "row", "class", "cases",
          "value", "ternary", "flags", "range ref_wrong");
  std::map<std::string, Stat> tot;
  for (auto &kv : stats)
    {
      const Stat &s = kv.second;
      std::string k = kv.first;
      size_t p1 = k.find (','), p2 = k.find (',', p1 + 1);
      std::string pass = k.substr (0, p1), row = k.substr (p1 + 1, p2 - p1 - 1), cls = k.substr (p2 + 1);
      printf ("%-8s %-16s %-18s %10ld %8ld %8ld %8ld %8ld %8ld\n", pass.c_str (), row.c_str (),
              cls.c_str (), s.cases, s.val, s.tern, s.flag, s.range, s.refbad);
      fprintf (fc, "%s,%s,%s,%s,%ld,%ld,%ld,%ld,%ld,%ld\n", machine, pass.c_str (), row.c_str (),
               cls.c_str (), s.cases, s.val, s.tern, s.flag, s.range, s.refbad);
      Stat &t = tot[pass + "," + row];
      t.cases += s.cases; t.val += s.val; t.tern += s.tern; t.flag += s.flag; t.range += s.range; t.refbad += s.refbad;
    }
  printf ("\n%-8s %-16s %10s %8s %8s %8s %8s\n", "pass", "row", "cases", "value", "ternary", "flags", "range ref_wrong");
  for (auto &kv : tot)
    {
      const Stat &s = kv.second;
      size_t p1 = kv.first.find (',');
      std::string pass = kv.first.substr (0, p1), row = kv.first.substr (p1 + 1);
      printf ("%-8s %-16s %10ld %8ld %8ld %8ld %8ld %8ld\n", pass.c_str (), row.c_str (), s.cases,
              s.val, s.tern, s.flag, s.range, s.refbad);
      fprintf (fc, "%s,%s,%s,ALL,%ld,%ld,%ld,%ld,%ld,%ld\n", machine, pass.c_str (), row.c_str (),
               s.cases, s.val, s.tern, s.flag, s.range, s.refbad);
      if (pass.compare (0, 6, "shared") != 0 && (s.val || s.tern || s.flag || s.range)) rc = 1;
    }
  for (auto &kv : thread_state_checked)
    {
      printf ("thread state blocks after kernel (pass %s): %ld checked, %ld wrong\n",
              kv.first.c_str (), kv.second, thread_state_bad[kv.first]);
      fprintf (fc, "%s,%s,thread_state,ALL,%ld,%ld,0,0,0,0\n", machine, kv.first.c_str (),
               kv.second, thread_state_bad[kv.first]);
      if (thread_state_bad[kv.first]) rc = 1;
    }
  for (auto &kv : gpu_ms)
    printf ("GPU kernel time, pass %s: %.1f ms\n", kv.first.c_str (), kv.second);
  fclose (fc);
  vf_gpu_fini ();
  printf (rc == 0 ? "\nRESULT: all per-thread-state passes agree with the reference\n"
                  : "\nRESULT: MISMATCHES FOUND\n");
  return rc;
}
