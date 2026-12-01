/* Minimal, self-contained check of mpfr_div on exact midpoints (uses only GMP and MPFR). */
#include <stdio.h>
#include <gmp.h>
#include <mpfr.h>
int main(int argc,char**argv){ gmp_randstate_t rs; gmp_randinit_mt(rs); gmp_randseed_ui(rs,1);
 printf("mpfr %s patches [%s] gmp %s limb bits %d tls %d\n",mpfr_get_version(),mpfr_get_patches(),gmp_version,(int)mp_bits_per_limb,mpfr_buildopt_tls_p());
 int ps[]={31,62,63,64,65,126,127,128,191,255,319}; int pvs[]={53,63,64,65,113,127,128,129,200,256,1000};
 int shown=0;
 for(int ip=0;ip<11;ip++) for(int iv=0;iv<11;iv++){ int p=ps[ip],pv=pvs[iv]; long bad=0,n=20000;
  mpz_t c,v,u,e,q; mpz_inits(c,v,u,e,q,NULL); mpfr_t fu,fv,fq,fe; mpfr_init2(fu,p+1+pv); mpfr_init2(fv,pv); mpfr_init2(fq,p); mpfr_init2(fe,p);
  for(long i=0;i<n;i++){ mpz_urandomb(c,rs,p+1); mpz_setbit(c,p); mpz_setbit(c,0); mpz_urandomb(v,rs,pv); mpz_setbit(v,pv-1);
   mpz_mul(u,v,c); int t1=mpfr_set_z(fu,u,MPFR_RNDN); int t2=mpfr_set_z(fv,v,MPFR_RNDN); if(t1||t2){printf("inexact input!\n");return 1;}
   int t=mpfr_div(fq,fu,fv,MPFR_RNDN);
   mpz_tdiv_q_2exp(e,c,1); if(mpz_odd_p(e)) mpz_add_ui(e,e,1); mpfr_set_z_2exp(fe,e,1,MPFR_RNDN);
   if(!mpfr_equal_p(fq,fe)){ bad++;
     if(p==63 && pv==113 && shown<2){ shown++; mpfr_get_z(q,fq,MPFR_RNDN);
       gmp_printf("example p=%d pv=%d\n u=0x%Zx\n v=0x%Zx\n u/v=c=0x%Zx (exact, %d bits, odd)\n mpfr_div RNDN=0x%Zx ternary %d\n ties-to-even=0x%Zx\n",p,pv,u,v,c,p+1,q,t,(mpz_mul_2exp(e,e,1),e)); } } }
  if(bad) printf("p=%d pv=%d: %ld / %ld ties not rounded to even\n",p,pv,bad,n);
 }
 printf("done\n"); return 0;}
