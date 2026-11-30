/* CUDA-adapted from MPC by tools/cudafy_mpc.py. */
/* balls -- Functions for complex ball arithmetic.

Copyright (C) 2018, 2020, 2021, 2022, 2023 INRIA

This file is part of GNU MPC.

GNU MPC is free software; you can redistribute it and/or modify it under
the terms of the GNU Lesser General Public License as published by the
Free Software Foundation; either version 3 of the License, or (at your
option) any later version.

GNU MPC is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License for
more details.

You should have received a copy of the GNU Lesser General Public License
along with this program. If not, see http://www.gnu.org/licenses/ .
*/

#include <limits.h> /* for CHAR_BIT */
#include <stdio.h>  /* for FILE */
#include "mpc-impl.h"

void mpcb_out_str (FILE *f, mpcb_srcptr op)
{
   mpc_out_str (f, 10, 0, op->c, MPC_RNDNN);
   mpcr_out_str (f, op->r);
}

__host__ __device__
void
mpcb_init (mpcb_ptr rop)
{
   cu_mpc_init2 (rop->c, 2);
   cu_mpcr_set_inf (rop->r);
}


__host__ __device__
void
mpcb_clear (mpcb_ptr rop)
{
   cu_mpc_clear (rop->c);
}


__host__ __device__
mpfr_prec_t
mpcb_get_prec (mpcb_srcptr op)
{
   return cu_mpc_get_prec (op->c);
}


__host__ __device__
void
mpcb_set_prec (mpcb_ptr rop, mpfr_prec_t prec)
{
   cu_mpc_set_prec (rop->c, prec);
   cu_mpcr_set_inf (rop->r);
}


__host__ __device__
void
mpcb_set (mpcb_ptr rop, mpcb_srcptr op)
{
   if (rop != op) {
      cu_mpc_set_prec (rop->c, cu_mpc_get_prec (op->c));
      cu_mpc_set (rop->c, op->c, MPC_RNDNN);
      cu_mpcr_set (rop->r, op->r);
   }
}


__host__ __device__
void
mpcb_set_inf (mpcb_ptr rop)
{
   cu_mpc_set_prec (rop->c, 2);
   cu_mpc_set_ui_ui (rop->c, 0, 0, MPC_RNDNN);
   cu_mpcr_set_inf (rop->r);
}


__host__ __device__
void
mpcb_set_c (mpcb_ptr rop, mpc_srcptr op, mpfr_prec_t prec,
   unsigned long int err_re, unsigned long int err_im)
   /* Set the precision of rop to prec and assign a ball with centre op
      to it. err_re and err_im contain potential errors in the real and
      imaginary parts of op as multiples of a half ulp. For instance,
      if the real part of op is exact, err_re should be set to 0;
      if it is the result of rounding to nearest, it should be set to 1;
      if it is the result of directed rounding, it should be set to 2.
      The radius of the ball reflects err_re and err_im and the potential
      additional rounding error that can occur when the precision of op
      is higher than prec. If the real part of op is 0, then err_re
      should be 0, since then ulp notation makes no sense, and similarly
      for the imaginary part; otherwise the radius is set to infinity.
      The implementation takes potential different precisions in the real
      and imaginary parts of op into account. */
{
   int inex;
   mpcr_t relerr_re, relerr_im;

   cu_mpc_set_prec (rop->c, prec);
   inex = cu_mpc_set (rop->c, op, MPC_RNDNN);

   if (   (cu_mpfr_zero_p (mpc_realref (op)) && err_re > 0)
       || (cu_mpfr_zero_p (mpc_imagref (op)) && err_im > 0)
       || !mpc_fin_p (op))
       cu_mpcr_set_inf (rop->r);
   else {
      cu_mpcr_set_ui64_2si64 (relerr_re, (uint64_t) err_re,
         (int64_t) (-cu_mpfr_get_prec (mpc_realref (op))));
         /* prop:relerror of algorithms.tex */
      if (MPC_INEX_RE (inex))
         cu_mpcr_add_rounding_error (relerr_re, prec, MPFR_RNDN);
      cu_mpcr_set_ui64_2si64 (relerr_im, (uint64_t) err_im,
         (int64_t) (-cu_mpfr_get_prec (mpc_imagref (op))));
      if (MPC_INEX_IM (inex))
         cu_mpcr_add_rounding_error (relerr_im, prec, MPFR_RNDN);
      cu_mpcr_max (rop->r, relerr_re, relerr_im);
         /* prop:comrelerror in algorithms.tex */
   }
}


__host__ __device__
void
mpcb_set_ui_ui (mpcb_ptr z, unsigned long int re, unsigned long int im,
   mpfr_prec_t prec)
   /* Set the precision of z to prec and assign a ball with centre
      re+I*im to it. If prec is too small to hold the centre coordinates
      without rounding, use the minimal possible precision instead. */
{
   prec = MPC_MAX (prec,
      (mpfr_prec_t) (CHAR_BIT * sizeof (unsigned long int)));
   cu_mpc_set_prec (z->c, prec);
   cu_mpc_set_ui_ui (z->c, re, im, MPC_RNDNN);
   cu_mpcr_set_zero (z->r);
}


__host__ __device__
void
mpcb_neg (mpcb_ptr z, mpcb_srcptr z1)
{
   mpfr_prec_t p;
   int overlap = (z == z1);

   if (!overlap) {
      p = mpcb_get_prec (z1);
      if (mpcb_get_prec (z) != p)
         mpcb_set_prec (z, p);
   }

   cu_mpc_neg (z->c, z1->c, MPC_RNDNN); /* exact */
   cu_mpcr_set (z->r, z1->r);
}


__host__ __device__
void
mpcb_mul (mpcb_ptr z, mpcb_srcptr z1, mpcb_srcptr z2)
{
   mpcr_t r;
   mpfr_prec_t p = MPC_MIN (mpcb_get_prec (z1), mpcb_get_prec (z2));
   int overlap = (z == z1 || z == z2);
   mpc_t zc;

   if (overlap)
      cu_mpc_init2 (zc, p);
   else {
      zc [0] = z->c [0];
      cu_mpc_set_prec (zc, p);
   }
   cu_mpc_mul (zc, z1->c, z2->c, MPC_RNDNN);
   if (overlap)
      cu_mpc_clear (z->c);
   z->c [0] = zc [0];

   /* generic error of multiplication */
   cu_mpcr_mul (r, z1->r, z2->r);
   cu_mpcr_add (r, r, z1->r);
   cu_mpcr_add (r, r, z2->r);
   /* error of rounding to nearest */
   cu_mpcr_add_rounding_error (r, p, MPFR_RNDN);
   cu_mpcr_set (z->r, r);
}


__host__ __device__
void
mpcb_sqr (mpcb_ptr z, mpcb_srcptr z1)
{
   mpcr_t r, r2;
   mpfr_prec_t p = mpcb_get_prec (z1);
   int overlap = (z == z1);

   /* Compute the error first in case there is overlap. */
   cu_mpcr_mul_2ui (r2, z1->r, 1);
   cu_mpcr_sqr (r, z1->r);
   cu_mpcr_add (r, r, r2);
   cu_mpcr_add_rounding_error (r, p, MPFR_RNDN);

   if (!overlap)
      mpcb_set_prec (z, p);
   cu_mpc_sqr (z->c, z1->c, MPC_RNDNN);
   cu_mpcr_set (z->r, r);
}

__host__ __device__
void
mpcb_pow_ui (mpcb_ptr z, mpcb_srcptr z1, unsigned long int e)
{
   mpcb_t pow;

   if (e == 0)
      mpcb_set_ui_ui (z, 1, 0, mpcb_get_prec (z1));
   else if (e == 1)
     mpcb_set (z, z1);
   else {
      /* Right to left powering is easier to implement, but requires an
         additional variable even when there is no overlap. */
      mpcb_init (pow);
      mpcb_set (pow, z1);
      /* Avoid setting z to 1 and multiplying by it, instead set it to the
         smallest 2-power multiple of z1 that is occurring. */
      while (e % 2 == 0) {
         mpcb_sqr (pow, pow);
         e /= 2;
      }
      mpcb_set (z, pow);
      e /= 2;
      while (e != 0) {
         mpcb_sqr (pow, pow);
         if (e % 2 == 1)
            mpcb_mul (z, z, pow);
         e /= 2;
      }
      mpcb_clear (pow);
   }
}


__host__ __device__
void
mpcb_add (mpcb_ptr z, mpcb_srcptr z1, mpcb_srcptr z2)
{
   mpcr_t r, s, denom;
   mpfr_prec_t p = MPC_MIN (mpcb_get_prec (z1), mpcb_get_prec (z2));
   int overlap = (z == z1 || z == z2);
   mpc_t zc;

   if (overlap)
      cu_mpc_init2 (zc, p);
   else {
      zc [0] = z->c [0];
      cu_mpc_set_prec (zc, p);
   }
   cu_mpc_add (zc, z1->c, z2->c, MPC_RNDZZ);
      /* rounding towards 0 makes the generic error easier to compute,
         but incurs a tiny penalty for the rounding error */

   /* generic error of addition:
      r <= (|z1|*r1 + |z2|*r2) / |z1+z2|
        <= (|z1|*r1 + |z2|*r2) / |z| since we rounded towards 0 */
   cu_mpcr_c_abs_rnd (denom, zc, MPFR_RNDD);
   cu_mpcr_c_abs_rnd (r, z1->c, MPFR_RNDU);
   cu_mpcr_mul (r, r, z1->r);
   cu_mpcr_c_abs_rnd (s, z2->c, MPFR_RNDU);
   cu_mpcr_mul (s, s, z2->r);
   cu_mpcr_add (r, r, s);
   cu_mpcr_div (r, r, denom);
   /* error of directed rounding */
   cu_mpcr_add_rounding_error (r, p, MPFR_RNDZ);

   if (overlap)
      cu_mpc_clear (z->c);
   z->c [0] = zc [0];
   cu_mpcr_set (z->r, r);
}


__host__ __device__
void
mpcb_sqrt (mpcb_ptr z, mpcb_srcptr z1)
   /* The function "glides over" the branch cut on the negative real axis:
      In fact it always returns a ball with centre the square root of the
      centre of z1, and a reasonable radius even when the input ball has a
      crosses the negative real axis. This is inconsistent in a sense: The
      output ball does not contain all the possible outputs of a call to
      cu_mpc_sqrt on an element of the input ball. On the other hand, it does
      contain square roots of all elements of the input ball. This comes
      handy for the alternative implementation of cu_mpc_agm using ball
      arithmetic, but would also cause a potential implementation of
      mpcb_agm to ignore the branch cut. */
{
   mpcr_t r;
   mpfr_prec_t p = mpcb_get_prec (z1);
   int overlap = (z == z1);

   /* Compute the error first in case there is overlap. */
   /* generic error of square root for z1->r <= 0.5:
      0.5*epsilon1 + (sqrt(2)-1) * epsilon1^2
      <= 0.5 * epsilon1 * (1 + epsilon1),
      see eq:propsqrt in algorithms.tex, together with a Taylor
      expansion of 1/sqrt(1-epsilon1) */
   if (!cu_mpcr_lt_half_p (z1->r))
      cu_mpcr_set_inf (r);
   else {
      cu_mpcr_set_one (r);
      cu_mpcr_add (r, r, z1->r);
      cu_mpcr_mul (r, r, z1->r);
      cu_mpcr_div_2ui (r, r, 1);
      /* error of rounding to nearest */
      cu_mpcr_add_rounding_error (r, p, MPFR_RNDN);
   }

   if (!overlap)
      mpcb_set_prec (z, p);
   cu_mpc_sqrt (z->c, z1->c, MPC_RNDNN);
   cu_mpcr_set (z->r, r);
}


__host__ __device__
void
mpcb_div (mpcb_ptr z, mpcb_srcptr z1, mpcb_srcptr z2)
{
   mpcr_t r, s;
   mpfr_prec_t p = MPC_MIN (mpcb_get_prec (z1), mpcb_get_prec (z2));
   int overlap = (z == z1 || z == z2);
   mpc_t zc;

   if (overlap)
      cu_mpc_init2 (zc, p);
   else {
      zc [0] = z->c [0];
      cu_mpc_set_prec (zc, p);
   }
   cu_mpc_div (zc, z1->c, z2->c, MPC_RNDNN);
   if (overlap)
      cu_mpc_clear (z->c);
   z->c [0] = zc [0];

   /* generic error of division */
   cu_mpcr_add (r, z1->r, z2->r);
   cu_mpcr_set_one (s);
   cu_mpcr_sub_rnd (s, s, z2->r, MPFR_RNDD);
   cu_mpcr_div (r, r, s);
   /* error of rounding to nearest */
   cu_mpcr_add_rounding_error (r, p, MPFR_RNDN);
   cu_mpcr_set (z->r, r);
}


__host__ __device__
void
mpcb_div_2ui (mpcb_ptr z, mpcb_srcptr z1, unsigned long int e)
{
   cu_mpc_div_2ui (z->c, z1->c, e, MPC_RNDNN);
   cu_mpcr_set (z->r, z1->r);
}


__host__ __device__
int
mpcb_can_round (mpcb_srcptr op, mpfr_prec_t prec_re, mpfr_prec_t prec_im,
   mpc_rnd_t rnd)
   /* The function returns true if it can decide that rounding the centre
      of op to an mpc_t variable of precision prec_re for the real and
      prec_im for the imaginary part returns a correctly rounded result
      of the ball in direction rnd for which the rounding direction value
      can be determined. The second condition implies that if the centre
      can be represented at the target precisions and the radius is small,
      but non-zero, the function returns false although correct rounding
      would be possible, while the rounding direction value could be
      anything.
      If the return value is true, then using mpcb_round with the same
      rounding mode sets a correct result and returns a correct rounding
      direction value with the usual MPC semantic. */
{
   mpfr_srcptr re, im;
   mpfr_exp_t exp_re, exp_im, exp_err;

   if (cu_mpcr_inf_p (op->r))
      return 0;
   else if (cu_mpcr_zero_p (op->r))
      return 1;

   re = mpc_realref (op->c);
   im = mpc_imagref (op->c);
   /* If the real or the imaginary part of the centre is 0, directed
      rounding is impossible, and rounding to nearest is only possible
      if the absolute error is less than the smallest representable
      number; since rounding only once at precision p introduces an error
      of about 2^-p, this means that the precision needs to be about as
      big as the negative of the minimal exponent, which is astronomically
      large. In any case, even then we could not determine the rounding
      direction value. */
   if (cu_mpfr_zero_p (re) || cu_mpfr_zero_p (im))
      return 0;

   exp_re = cu_mpfr_get_exp (re);
   exp_im = cu_mpfr_get_exp (im);

   /* Absolute error of the real part, as given in the proof of
      prop:comrelerror of algorithms.tex:
      |x-x~|  = |x~*theta_R - y~*theta_I|
             <= (|x~|+|y~|) * epsilon,
                where epsilon is the complex relative error
             <= 2 * max (|x~|, |y~|) * epsilon
      To call cu_mpfr_can_round, we only need the exponent in base 2,
      which is then bounded above by
                1 + max (exp_re, exp_im) + exponent (epsilon) */
   exp_err = 1 + MPC_MAX (exp_re, exp_im) + cu_mpcr_get_exp (op->r);

   /* To check whether the rounding direction value can be determined
      when rounding to nearest, use the trick described in the
      documentation of cu_mpfr_can_round to check for directed rounding
      at precision larger by 1. */
   return (   cu_mpfr_can_round (re, exp_re - exp_err, MPFR_RNDN,
                 MPFR_RNDZ, prec_re + (MPC_RND_RE (rnd) == MPFR_RNDN))
           && cu_mpfr_can_round (im, exp_im - exp_err, MPFR_RNDN,
                 MPFR_RNDZ, prec_im + (MPC_RND_IM (rnd) == MPFR_RNDN)));
}


__host__ __device__
int
mpcb_round (mpc_ptr rop, mpcb_srcptr op, mpc_rnd_t rnd)
   /* Set rop to the centre of op and return the corresponding rounding
      direction value. To make sure that this corresponds to the MPC
      semantics of returning a correctly rounded result and a correct
      rounding direction value, one needs to call mpcb_can_round first. */
{
   return cu_mpc_set (rop, op->c, rnd);
}

