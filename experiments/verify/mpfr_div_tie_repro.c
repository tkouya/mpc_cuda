#include <stdio.h>
#include <gmp.h>
#include <mpfr.h>
int main(){ gmp_randstate_t rs; gmp_randinit_mt(rs); gmp_randseed_ui(rs,1);
 int ps[]={2,3,24,53,63,64,65,100,127,128,129,255,256}; int pvs[]={2,53,64,65,113,128,200,1000};
 for(int ip=0;ip<13;ip++) for(int iv=0;iv<8;iv++){ int p=ps[ip],pv=pvs[iv]; long bad=0,n=20000;
  mpz_t c,v,u,e; mpz_inits(c,v,u,e,NULL); mpfr_t fu,fv,fq,fe; mpfr_init2(fu,p+1+pv); mpfr_init2(fv,pv); mpfr_init2(fq,p); mpfr_init2(fe,p);
  for(long i=0;i<n;i++){ mpz_urandomb(c,rs,p+1); mpz_setbit(c,p); mpz_setbit(c,0); mpz_urandomb(v,rs,pv); mpz_setbit(v,pv-1);
   mpz_mul(u,v,c); mpfr_set_z(fu,u,MPFR_RNDN); mpfr_set_z(fv,v,MPFR_RNDN);
   mpfr_div(fq,fu,fv,MPFR_RNDN);
   mpz_tdiv_q_2exp(e,c,1); if(mpz_odd_p(e)) mpz_add_ui(e,e,1); mpfr_set_z_2exp(fe,e,1,MPFR_RNDN);
   if(!mpfr_equal_p(fq,fe)) bad++; }
  if(bad) printf("p=%d pv=%d: %ld / %ld ties rounded wrongly\n",p,pv,bad,n);
 }
 printf("done (mpfr %s)\n",mpfr_get_version()); return 0;}
