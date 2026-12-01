/* div_check.c -- differential test of mpfr_div against exact integer arithmetic.
   For exact integer inputs u (pu bits) and v (pv bits) and a p-bit quotient, the
   correctly rounded result and the sign of the ternary value are computed with
   mpz only and compared with mpfr_div, in the five rounding modes.
   Input classes: 0 random u; 1 u = v*c, c odd with p+1 bits (exact midpoint);
   2 u = v*c, c with p bits (exact quotient); 3 u = v*c +- d, d tiny (near midpoint);
   4/5 as 1/2 with a "worst-case" divisor (high limb 100..0, low limbs 11..1).
   cc -O2 div_check.c -lmpfr -lgmp && ./a.out [cases per (p,pv,class), default 2000] */
#include <stdio.h>
#include <stdlib.h>
#include <gmp.h>
#include <mpfr.h>

/* q = u/v rounded to p bits in mode r (u, v > 0); returns sign of (q - u/v); *e2: q = Q * 2^e2 */
static int ref_div (mpz_t Q, long *e2, const mpz_t u, const mpz_t v, long p, mpfr_rnd_t r)
{
  mpz_t n, d, rem, t; long s, k; int inex, up;
  mpz_inits (n, d, rem, t, NULL);
  s = (long) mpz_sizeinbase (v, 2) - (long) mpz_sizeinbase (u, 2) + p + 2;   /* quotient gets >= p+1 bits */
  if (s >= 0) { mpz_mul_2exp (n, u, s); mpz_set (d, v); } else { mpz_set (n, u); mpz_mul_2exp (d, v, -s); }
  mpz_fdiv_qr (Q, rem, n, d);
  k = (long) mpz_sizeinbase (Q, 2) - p;            /* bits to drop, k >= 1 */
  mpz_fdiv_r_2exp (t, Q, k);                       /* dropped bits */
  mpz_fdiv_q_2exp (Q, Q, k);
  { int rb = mpz_tstbit (t, k - 1); int st; mpz_clrbit (t, k - 1); st = mpz_sgn (t) != 0 || mpz_sgn (rem) != 0;
    if (!rb && !st) { inex = 0; up = 0; }
    else switch (r) {
      case MPFR_RNDN: up = rb && (st || mpz_odd_p (Q)); break;
      case MPFR_RNDZ: case MPFR_RNDD: up = 0; break;
      default: up = 1; }
    if (rb || st) inex = up ? 1 : -1; }
  if (up) mpz_add_ui (Q, Q, 1);
  *e2 = k - s;
  mpz_clears (n, d, rem, t, NULL);
  return inex;
}

int main (int argc, char **argv)
{
  long N = argc > 1 ? atol (argv[1]) : 2000, total = 0, bad = 0;
  static const int ps[] = {2, 31, 53, 61, 62, 63, 64, 65, 66, 113, 125, 126, 127, 128, 129, 190, 191, 192, 255, 256, 319};
  static const int pvs[] = {2, 53, 63, 64, 65, 100, 113, 127, 128, 129, 190, 200, 256, 500, 1000};
  static const mpfr_rnd_t rn[] = {MPFR_RNDN, MPFR_RNDZ, MPFR_RNDU, MPFR_RNDD, MPFR_RNDA};
  gmp_randstate_t rs; gmp_randinit_mt (rs); gmp_randseed_ui (rs, 20261201);
  mpz_t u, v, c, Q, d; mpz_inits (u, v, c, Q, d, NULL);
  printf ("MPFR %s, patches \"%s\", GMP %s, %d-bit limbs\n", mpfr_get_version (), mpfr_get_patches (), gmp_version, (int) mp_bits_per_limb);
  for (unsigned ip = 0; ip < sizeof ps / sizeof *ps; ip++) for (unsigned iv = 0; iv < sizeof pvs / sizeof *pvs; iv++)
    for (int cls = 0; cls < 6; cls++)
      {
        long p = ps[ip], pv = pvs[iv], nb[5] = {0,0,0,0,0}, nbt = 0; int shown = 0;
        for (long i = 0; i < N; i++)
          {
            if (cls >= 4 && pv > 66)
              { /* high limb 100..0, then ones, random tail */
                mpz_set_ui (v, 0); mpz_setbit (v, pv - 1); mpz_setbit (v, pv - 64); mpz_sub_ui (v, v, 1); mpz_setbit (v, pv - 1);
                mpz_urandomb (d, rs, pv > 130 ? pv - 130 : 1); mpz_sub (v, v, d);
              }
            else { mpz_urandomb (v, rs, pv); mpz_setbit (v, pv - 1); }
            if (cls == 0) { long pu = 1 + gmp_urandomm_ui (rs, 2 * p + pv + 64); mpz_urandomb (u, rs, pu); mpz_setbit (u, pu - 1); }
            else
              {
                long pc = (cls == 2 || cls == 5) ? p : p + 1;
                mpz_urandomb (c, rs, pc); mpz_setbit (c, pc - 1); mpz_setbit (c, 0);
                if (cls >= 4 && (i & 1) && pc > 10) { mpz_set_ui (c, 0); mpz_setbit (c, pc); mpz_urandomb (d, rs, 8); mpz_sub (c, c, d); mpz_sub_ui (c, c, 1); mpz_setbit (c, 0); }
                mpz_mul (u, v, c);
                if (cls == 3) { mpz_urandomb (d, rs, 3); mpz_add_ui (d, d, 1); if (i & 1) mpz_add (u, u, d); else mpz_sub (u, u, d); }
              }
            mpfr_t fu, fv, fq; mpfr_init2 (fu, mpz_sizeinbase (u, 2) < 2 ? 2 : mpz_sizeinbase (u, 2)); mpfr_init2 (fv, pv); mpfr_init2 (fq, p);
            if (mpfr_set_z (fu, u, MPFR_RNDN) || mpfr_set_z (fv, v, MPFR_RNDN)) { printf ("inexact input\n"); return 2; }
            for (int ir = 0; ir < 5; ir++)
              {
                long e2; int t = mpfr_div (fq, fu, fv, rn[ir]);
                int rt = ref_div (Q, &e2, u, v, p, rn[ir]);
                mpfr_t fr; mpfr_init2 (fr, p + 1); mpfr_set_z_2exp (fr, Q, e2, MPFR_RNDN);
                int vbad = !mpfr_equal_p (fr, fq), tbad = (t > 0) - (t < 0) != rt;
                total++;
                if (vbad || tbad)
                  { bad++; nb[ir] += vbad; nbt += tbad && !vbad;
                    if (!shown && getenv ("SHOW")) { shown = 1; gmp_printf ("  e.g. rnd=%s u=0x%Zx v=0x%Zx\n", mpfr_print_rnd_mode (rn[ir]), u, v); } }
                mpfr_clear (fr);
              }
            mpfr_clears (fu, fv, fq, (mpfr_ptr) 0);
          }
        if (nb[0] + nb[1] + nb[2] + nb[3] + nb[4] + nbt)
          printf ("p=%ld pv=%ld class %d: wrong value N/Z/U/D/A = %ld/%ld/%ld/%ld/%ld, wrong ternary only = %ld (of %ld each)\n",
                  p, pv, cls, nb[0], nb[1], nb[2], nb[3], nb[4], nbt, N);
      }
  printf ("%ld divisions, %ld wrong\n", total, bad);
  return bad != 0;
}
