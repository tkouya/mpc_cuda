/* c4_probe.cpp -- what cu_freal does at the edges (zero, sign of zero, overflow,
 * underflow, division by zero, domain errors).  Host build of the header-only layer. */
#include <cstdio>
#include <climits>
#include "mpc_cuda_host.h"
using namespace cu_fp;
typedef cu_freal<128> F;
static void show (const char *tag, const F &x)
{ printf ("%-34s zero=%d sign=%+d exp=%ld m[1]=%016llx m[0]=%016llx  (double %g)\n", tag, (int) x.is_zero (),
          x.sign, x.exp, (unsigned long long) x.m[1], (unsigned long long) x.m[0], x.is_zero () ? 0.0 : (x.exp > -1000 && x.exp < 1000 ? x.to_double () : 0.0/0.0)); }
int main ()
{
  printf ("sizeof(sign)=%zu sizeof(exp)=%zu sizeof(cu_freal<128>)=%zu sizeof(cu_freal<1024>)=%zu sizeof(cu_freal<96>)=%zu\n",
          sizeof (((F *) 0)->sign), sizeof (((F *) 0)->exp), sizeof (F), sizeof (cu_freal<1024>), sizeof (cu_freal<96>));
  printf ("CU_FREAL_ZERO_EXP=%lld  LONG_MIN=%ld LONG_MAX=%ld\n", (long long) CU_FREAL_ZERO_EXP, LONG_MIN, LONG_MAX);
  F one = 1.0, two = 2.0, z; z.set_zero ();
  show ("1.0", one);
  show ("1-1", one - one);
  show ("(-1)*0", cu_neg<128> (one) * z);
  show ("0-0", z - z);
  show ("neg(0)", cu_neg<128> (z));
  F big = one; big.exp = LONG_MAX - 2;
  show ("big (exp=LONG_MAX-2)", big);
  show ("big*big", big * big);
  show ("big+big", big + big);
  show ("(big+big)+(big+big)", (big + big) + (big + big));
  F tiny = one; tiny.exp = LONG_MIN + 3;
  show ("tiny (exp=LONG_MIN+3)", tiny);
  show ("tiny*tiny", tiny * tiny);
  F nz = one; nz.exp = CU_FREAL_ZERO_EXP + 1;
  show ("x with exp=ZERO_EXP+1", nz);
  show ("that * 0.5 (exp hits ZERO_EXP)", nz * F (0.5));
  show ("1/0", cu_fdiv<128> (one, z));
  show ("0/0", cu_fdiv<128> (z, z));
  show ("sqrt(-2)", cu_sqrt<128> (cu_neg<128> (two)));
  show ("log(0)", cu_log<128> (z));
  show ("log(-2)", cu_log<128> (cu_neg<128> (two)));
  show ("asin(2)", cu_asin<128> (two));
  show ("acos(2)", cu_acos<128> (two));
  show ("atanh(1)", cu_atanh<128> (one));
  show ("pow(-2,0.5)", cu_pow<128> (cu_neg<128> (two), F (0.5)));
  show ("from_double(inf)", F (1.0 / 0.0));
  show ("from_double(nan)", F (0.0 / 0.0));
  show ("from_double(-0.0)", F (-0.0));
  F e = 800.0; show ("exp(800)", cu_exp<128> (e));
  F e2 = one; e2.exp = 70; show ("exp(2^69) [k exceeds long]", cu_exp<128> (e2));
  return 0;
}
