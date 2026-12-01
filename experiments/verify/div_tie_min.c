/* mpfr_div: an exact midpoint that is not rounded to even (MPFR 4.2.2, 64-bit limbs).
   u = v * c exactly, c odd with 64 bits, quotient precision 63 bits.
   cc div_tie_min.c -lmpfr -lgmp && ./a.out */
#include <stdio.h>
#include <gmp.h>
#include <mpfr.h>

int main (void)
{
  mpz_t zu, zv, zc, zq;
  mpfr_t u, v, q;
  int inex;

  mpz_init_set_str (zv, "1782a2d35dad808a9ef1e5877dfba", 16);   /* 113 bits */
  mpz_init_set_str (zc, "d3b5207c4011ba35", 16);                /* 64 bits, odd */
  mpz_init (zu); mpz_init (zq);
  mpz_mul (zu, zv, zc);                                         /* 177 bits */

  mpfr_init2 (u, 177); mpfr_init2 (v, 113); mpfr_init2 (q, 63);
  if (mpfr_set_z (u, zu, MPFR_RNDN) || mpfr_set_z (v, zv, MPFR_RNDN))
    { printf ("inputs not exact\n"); return 2; }

  inex = mpfr_div (q, u, v, MPFR_RNDN);
  mpfr_get_z (zq, q, MPFR_RNDN);                                /* q is an integer */

  printf ("MPFR %s, patches \"%s\", GMP %s, %d-bit limbs\n",
          mpfr_get_version (), mpfr_get_patches (), gmp_version, (int) mp_bits_per_limb);
  gmp_printf ("u       = 0x%Zx\nv       = 0x%Zx\nu/v     = 0x%Zx (exact)\n", zu, zv, zc);
  gmp_printf ("got     = 0x%Zx, ternary %d\n", zq, inex);
  printf     ("expected= 0xd3b5207c4011ba34, ternary < 0 (63-bit significand 0x69da903e2008dd1a is even)\n");
  return mpz_cmp_ui (zq, 0xd3b5207c4011ba34UL) != 0;
}
