/* ========================================================================== */
/* === KLU_solve ============================================================ */
/* ========================================================================== */

/* Solve Ax=b using the symbolic and numeric objects from KLU_analyze
 * (or KLU_analyze_given) and KLU_factor.  Note that no iterative refinement is
 * performed.  Uses Numeric->Xwork as workspace (undefined on input and output),
 * of size 4n Entry's (note that columns 2 to 4 of Xwork overlap with
 * Numeric->Iwork).
 */

#include "klu_internal.h"
#include "klu_sptrsv.h"
#include "klu_jit_x64.h"
#if !defined(COMPLEX) && !defined(DLONG)
#include "klu_sptrsv.c"
#endif

#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
#include <stdlib.h>
static inline int klu_use_strict_ieee_div (void)
{
    static int cached = -1 ;
    if (__builtin_expect (cached < 0, 0))
    {
        const char *e = getenv ("NGSPICE_STRICT_IEEE_DIV") ;
        cached = (e != NULL && e [0] != '\0' && e [0] != '0') ? 1 : 0 ;
    }
    return cached ;
}
#endif

Int KLU_solve
(
    /* inputs, not modified */
    KLU_symbolic *Symbolic,
    KLU_numeric *Numeric,
    Int d,                  /* leading dimension of B */
    Int nrhs,               /* number of right-hand-sides */

    /* right-hand-side on input, overwritten with solution to Ax=b on output */
    double B [ ],           /* size n*nrhs, in column-oriented form, with
                             * leading dimension d. */
    /* --------------- */
    KLU_common *Common
)
{
    Entry x [4], offik, s ;
    double rs, *Rs ;
    Entry *Offx, *X, *Bz, *Udiag ;
    Int *Q, *R, *Pnum, *Offp, *Offi, *Lip, *Uip, *Llen, *Ulen ;
    Unit **LUbx ;
    Int k1, k2, nk, k, block, pend, n, p, nblocks, chunk, nr, i ;

    /* ---------------------------------------------------------------------- */
    /* check inputs */
    /* ---------------------------------------------------------------------- */

    if (Common == NULL)
    {
        return (FALSE) ;
    }
    if (Common->status == KLU_EMPTY_MATRIX)
    {
        return (FALSE) ;
    }
    if (Numeric == NULL || Symbolic == NULL || d < Symbolic->n || nrhs < 0 ||
        B == NULL)
    {
        Common->status = KLU_INVALID ;
        return (FALSE) ;
    }
    Common->status = KLU_OK ;

#if defined(KLU_JIT_X64_AVAILABLE)
    if (klu_jit_try_solve (Symbolic, Numeric, d, nrhs, B, Common))
    {
        return (TRUE) ;
    }
#endif

    /* ---------------------------------------------------------------------- */
    /* get the contents of the Symbolic object */
    /* ---------------------------------------------------------------------- */

    Bz = (Entry *) B ;
    n = Symbolic->n ;
    nblocks = Symbolic->nblocks ;
    Q = Symbolic->Q ;
    R = Symbolic->R ;

    /* ---------------------------------------------------------------------- */
    /* get the contents of the Numeric object */
    /* ---------------------------------------------------------------------- */

    ASSERT (nblocks == Numeric->nblocks) ;
    Pnum = Numeric->Pnum ;
    Offp = Numeric->Offp ;
    Offi = Numeric->Offi ;
    Offx = (Entry *) Numeric->Offx ;

    Lip  = Numeric->Lip ;
    Llen = Numeric->Llen ;
    Uip  = Numeric->Uip ;
    Ulen = Numeric->Ulen ;
    LUbx = (Unit **) Numeric->LUbx ;
    Udiag = Numeric->Udiag ;

    Rs = Numeric->Rs ;
    X = (Entry *) Numeric->Xwork ;

    ASSERT (KLU_valid (n, Offp, Offi, Offx)) ;

#if !defined(COMPLEX) && !defined(DLONG) && NGSPICE_OPT_KLU_PAR
    if (nrhs == 1)
    {
        KLUSolveSched *sched = klu_solve_sched_get (Numeric) ;
        if (sched != NULL)
        {
            return klu_solve_parallel_exec (Symbolic, Numeric, (double *) Bz, d, Common, sched) ;
        }
    }
#endif

#if NGSPICE_OPT_GENERAL
    int lu_finite = (Numeric->lu_finite == 1) ? 1 : 0 ;
    if (Numeric->lu_finite < 0)
    {
        int fin = 1 ;
        const double * restrict od = (const double *) Offx ;
        Int n_od = Numeric->nzoff * (Int) (sizeof (Entry) / sizeof (double)) ;
        for (Int q = 0 ; q < n_od ; q++)
        {
            if (!isfinite (od [q])) { fin = 0 ; break ; }
        }
        const double * restrict ud = (const double *) Udiag ;
        Int n_ud = n * (Int) (sizeof (Entry) / sizeof (double)) ;
        for (Int q = 0 ; fin && q < n_ud ; q++)
        {
            if (!isfinite (ud [q])) { fin = 0 ; break ; }
        }
        for (Int b = 0 ; fin && b < nblocks ; b++)
        {
            Int bk1 = R [b], bk2 = R [b + 1], bnk = bk2 - bk1 ;
            if (bnk <= 1) continue ;
            Unit *bLU = LUbx [b] ;
            if (!bLU) continue ;
            Int *bLip = Lip + bk1, *bLlen = Llen + bk1 ;
            Int *bUip = Uip + bk1, *bUlen = Ulen + bk1 ;
            for (Int ck = 0 ; fin && ck < bnk ; ck++)
            {
                Int len_l, len_u ;
                Int *bLi, *bUi ;
                Entry *bLx, *bUx ;
                GET_POINTER (bLU, bLip, bLlen, bLi, bLx, ck, len_l) ;
                (void) bLi ;
                const double * restrict ld = (const double *) bLx ;
                Int n_ld = len_l * (Int) (sizeof (Entry) / sizeof (double)) ;
                for (Int q = 0 ; q < n_ld ; q++)
                    if (!isfinite (ld [q])) { fin = 0 ; break ; }
                if (!fin) break ;
                GET_POINTER (bLU, bUip, bUlen, bUi, bUx, ck, len_u) ;
                (void) bUi ;
                const double * restrict ubd = (const double *) bUx ;
                Int n_ubd = len_u * (Int) (sizeof (Entry) / sizeof (double)) ;
                for (Int q = 0 ; q < n_ubd ; q++)
                    if (!isfinite (ubd [q])) { fin = 0 ; break ; }
            }
        }
        Numeric->lu_finite = fin ;
        lu_finite = fin ;
    }
#else
    int lu_finite = 0 ;
#endif

    /* ---------------------------------------------------------------------- */
    /* solve in chunks of 4 columns at a time */
    /* ---------------------------------------------------------------------- */

    for (chunk = 0 ; chunk < nrhs ; chunk += 4)
    {

        /* ------------------------------------------------------------------ */
        /* get the size of the current chunk */
        /* ------------------------------------------------------------------ */

        nr = MIN (nrhs - chunk, 4) ;

        /* ------------------------------------------------------------------ */
        /* scale and permute the right hand side, X = P*(R\B) */
        /* ------------------------------------------------------------------ */

        if (Rs == NULL)
        {

            /* no scaling */
            switch (nr)
            {

                case 1:

                    for (k = 0 ; k < n ; k++)
                    {
                        X [k] = Bz [Pnum [k]] ;
                    }
                    break ;

                case 2:

                    for (k = 0 ; k < n ; k++)
                    {
                        i = Pnum [k] ;
                        X [2*k    ] = Bz [i      ] ;
                        X [2*k + 1] = Bz  [i + d  ] ;
                    }
                    break ;

                case 3:

                    for (k = 0 ; k < n ; k++)
                    {
                        i = Pnum [k] ;
                        X [3*k    ] = Bz [i      ] ;
                        X [3*k + 1] = Bz [i + d  ] ;
                        X [3*k + 2] = Bz [i + d*2] ;
                    }
                    break ;

                case 4:

                    for (k = 0 ; k < n ; k++)
                    {
                        i = Pnum [k] ;
                        X [4*k    ] = Bz [i      ] ;
                        X [4*k + 1] = Bz [i + d  ] ;
                        X [4*k + 2] = Bz [i + d*2] ;
                        X [4*k + 3] = Bz [i + d*3] ;
                    }
                    break ;
            }

        }
        else
        {

            switch (nr)
            {

                case 1:
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL && !ARCH_ARM64_ANY
                    if (!klu_use_strict_ieee_div () &&
                        Numeric->ref_prev_valid && Numeric->ref_inv_rs_perm != NULL)
                    {
                        const Int * restrict Pnr = Pnum ;
                        const double * restrict iRs = Numeric->ref_inv_rs_perm ;
                        const double * restrict Br = Bz ;
                        double * restrict Xr = X ;
                        for (k = 0 ; k < n ; k++)
                        {
                            Xr [k] = Br [Pnr [k]] * iRs [k] ;
                        }
                    }
                    else
#endif
                    for (k = 0 ; k < n ; k++)
                    {
                        SCALE_DIV_ASSIGN (X [k], Bz  [Pnum [k]], Rs [k]) ;
                    }
                    break ;

                case 2:

                    for (k = 0 ; k < n ; k++)
                    {
                        i = Pnum [k] ;
                        rs = Rs [k] ;
                        SCALE_DIV_ASSIGN (X [2*k], Bz [i], rs) ;
                        SCALE_DIV_ASSIGN (X [2*k + 1], Bz [i + d], rs) ;
                    }
                    break ;

                case 3:

                    for (k = 0 ; k < n ; k++)
                    {
                        i = Pnum [k] ;
                        rs = Rs [k] ;
                        SCALE_DIV_ASSIGN (X [3*k], Bz [i], rs) ;
                        SCALE_DIV_ASSIGN (X [3*k + 1], Bz [i + d], rs) ;
                        SCALE_DIV_ASSIGN (X [3*k + 2], Bz [i + d*2], rs) ;
                    }
                    break ;

                case 4:

                    for (k = 0 ; k < n ; k++)
                    {
                        i = Pnum [k] ;
                        rs = Rs [k] ;
                        SCALE_DIV_ASSIGN (X [4*k], Bz [i], rs) ;
                        SCALE_DIV_ASSIGN (X [4*k + 1], Bz [i + d], rs) ;
                        SCALE_DIV_ASSIGN (X [4*k + 2], Bz [i + d*2], rs) ;
                        SCALE_DIV_ASSIGN (X [4*k + 3], Bz [i + d*3], rs) ;
                    }
                    break ;
            }
        }

        /* ------------------------------------------------------------------ */
        /* solve X = (L*U + Off)\X */
        /* ------------------------------------------------------------------ */

        for (block = nblocks-1 ; block >= 0 ; block--)
        {

            /* -------------------------------------------------------------- */
            /* the block of size nk is from rows/columns k1 to k2-1 */
            /* -------------------------------------------------------------- */

            k1 = R [block] ;
            k2 = R [block+1] ;
            nk = k2 - k1 ;
            PRINTF (("solve %d, k1 %d k2-1 %d nk %d\n", block, k1,k2-1,nk)) ;

            /* solve the block system */
            if (nk == 1)
            {
                s = Udiag [k1] ;
                switch (nr)
                {

                    case 1:
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL && !ARCH_ARM64_ANY
                        if (!klu_use_strict_ieee_div () &&
                            Numeric->ref_inv_udiag_valid && Numeric->ref_inv_udiag != NULL)
                            X [k1] *= Numeric->ref_inv_udiag [k1] ;
                        else
#endif
                        DIV (X [k1], X [k1], s) ;
                        break ;

                    case 2:
                        DIV (X [2*k1], X [2*k1], s) ;
                        DIV (X [2*k1 + 1], X [2*k1 + 1], s) ;
                        break ;

                    case 3:
                        DIV (X [3*k1], X [3*k1], s) ;
                        DIV (X [3*k1 + 1], X [3*k1 + 1], s) ;
                        DIV (X [3*k1 + 2], X [3*k1 + 2], s) ;
                        break ;

                    case 4:
                        DIV (X [4*k1], X [4*k1], s) ;
                        DIV (X [4*k1 + 1], X [4*k1 + 1], s) ;
                        DIV (X [4*k1 + 2], X [4*k1 + 2], s) ;
                        DIV (X [4*k1 + 3], X [4*k1 + 3], s) ;
                        break ;

                }
            }
            else
            {
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL && ARCH_ARM64_ANY
                if (nr == 1)
                {
                    /* Inlined real L + U triangular solve for nrhs=1 (strict IEEE-754 division) */
                    double * restrict Xr = X + k1 ;
                    Unit *LUb = LUbx [block] ;
                    const Int * restrict Lip_b = Lip + k1 ;
                    const Int * restrict Llen_b = Llen + k1 ;
                    const Int * restrict Uip_b = Uip + k1 ;
                    const Int * restrict Ulen_b = Ulen + k1 ;
                    const double * restrict Udr = Udiag + k1 ;
                    Int *Li_b, *Ui_b, len_b ;
                    double *Lx_b, *Ux_b ;
                    for (k = 0 ; k < nk ; k++)
                    {
                        double xk = Xr [k] ;
                        if (lu_finite && xk == 0.0) continue ;
                        GET_POINTER (LUb, Lip_b, Llen_b, Li_b, Lx_b, k, len_b) ;
                        const Int * restrict Lir = Li_b ;
                        const double * restrict Lxr = Lx_b ;
                        for (p = 0 ; p + 3 < len_b ; p += 4)
                        {
                            Int i0 = Lir [p], i1 = Lir [p + 1], i2 = Lir [p + 2], i3 = Lir [p + 3] ;
                            double x0 = Xr [i0], x1 = Xr [i1], x2 = Xr [i2], x3 = Xr [i3] ;
                            x0 -= Lxr [p] * xk ;
                            x1 -= Lxr [p + 1] * xk ;
                            x2 -= Lxr [p + 2] * xk ;
                            x3 -= Lxr [p + 3] * xk ;
                            Xr [i0] = x0 ; Xr [i1] = x1 ; Xr [i2] = x2 ; Xr [i3] = x3 ;
                        }
                        for ( ; p < len_b ; p++)
                            Xr [Lir [p]] -= Lxr [p] * xk ;
                    }
                    for (k = nk - 1 ; k >= 0 ; k--)
                    {
                        double xk = Xr [k] / Udr [k] ;
                        Xr [k] = xk ;
                        if (lu_finite && xk == 0.0) continue ;
                        GET_POINTER (LUb, Uip_b, Ulen_b, Ui_b, Ux_b, k, len_b) ;
                        const Int * restrict Uir = Ui_b ;
                        const double * restrict Uxr = Ux_b ;
                        for (p = 0 ; p + 3 < len_b ; p += 4)
                        {
                            Int i0 = Uir [p], i1 = Uir [p + 1], i2 = Uir [p + 2], i3 = Uir [p + 3] ;
                            double x0 = Xr [i0], x1 = Xr [i1], x2 = Xr [i2], x3 = Xr [i3] ;
                            x0 -= Uxr [p] * xk ;
                            x1 -= Uxr [p + 1] * xk ;
                            x2 -= Uxr [p + 2] * xk ;
                            x3 -= Uxr [p + 3] * xk ;
                            Xr [i0] = x0 ; Xr [i1] = x1 ; Xr [i2] = x2 ; Xr [i3] = x3 ;
                        }
                        for ( ; p < len_b ; p++)
                            Xr [Uir [p]] -= Uxr [p] * xk ;
                    }
                }
                else
                {
                    KLU_lsolve_finite (nk, Lip + k1, Llen + k1, LUbx [block], nr,
                            X + nr*k1, lu_finite) ;
                    KLU_usolve (nk, Uip + k1, Ulen + k1, LUbx [block],
                            Udiag + k1, nr, X + nr*k1) ;
                }
#else
                KLU_lsolve_finite (nk, Lip + k1, Llen + k1, LUbx [block], nr,
                        X + nr*k1, lu_finite) ;
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
                if (nr == 1 && !klu_use_strict_ieee_div () &&
                    Numeric->ref_inv_udiag_valid && Numeric->ref_inv_udiag != NULL)
                    KLU_usolve_inv (nk, Uip + k1, Ulen + k1, LUbx [block],
                            Numeric->ref_inv_udiag + k1, X + k1) ;
                else
#endif
                KLU_usolve (nk, Uip + k1, Ulen + k1, LUbx [block],
                        Udiag + k1, nr, X + nr*k1) ;
#endif
            }

            /* -------------------------------------------------------------- */
            /* block back-substitution for the off-diagonal-block entries */
            /* -------------------------------------------------------------- */

            if (block > 0)
            {
                switch (nr)
                {

                    case 1:
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
                    {
                        double * restrict Xr = X ;
                        const Int * restrict Oir = Offi ;
                        const double * restrict Oxr = Offx ;
                        for (k = k1 ; k < k2 ; k++)
                        {
                            double xk = Xr [k] ;
                            if (lu_finite && xk == 0.0) continue ;
                            pend = Offp [k+1] ;
                            p = Offp [k] ;
                            for ( ; p + 3 < pend ; p += 4)
                            {
                                Int i0 = Oir [p] ;
                                Int i1 = Oir [p + 1] ;
                                Int i2 = Oir [p + 2] ;
                                Int i3 = Oir [p + 3] ;
                                double x0 = Xr [i0] ;
                                double x1 = Xr [i1] ;
                                double x2 = Xr [i2] ;
                                double x3 = Xr [i3] ;
                                x0 -= Oxr [p]     * xk ;
                                x1 -= Oxr [p + 1] * xk ;
                                x2 -= Oxr [p + 2] * xk ;
                                x3 -= Oxr [p + 3] * xk ;
                                Xr [i0] = x0 ;
                                Xr [i1] = x1 ;
                                Xr [i2] = x2 ;
                                Xr [i3] = x3 ;
                            }
                            for ( ; p < pend ; p++)
                            {
                                Xr [Oir [p]] -= Oxr [p] * xk ;
                            }
                        }
                    }
#else
                        for (k = k1 ; k < k2 ; k++)
                        {
                            x [0] = X [k] ;
#if NGSPICE_OPT_GENERAL
                            if (lu_finite && IS_ZERO (x [0])) continue ;
#endif
                            pend = Offp [k+1] ;
                            for (p = Offp [k] ; p < pend ; p++)
                            {
                                MULT_SUB (X [Offi [p]], Offx [p], x [0]) ;
                            }
                        }
#endif
                        break ;

                    case 2:

                        for (k = k1 ; k < k2 ; k++)
                        {
                            pend = Offp [k+1] ;
                            x [0] = X [2*k    ] ;
                            x [1] = X [2*k + 1] ;
                            for (p = Offp [k] ; p < pend ; p++)
                            {
                                i = Offi [p] ;
                                offik = Offx [p] ;
                                MULT_SUB (X [2*i], offik, x [0]) ;
                                MULT_SUB (X [2*i + 1], offik, x [1]) ;
                            }
                        }
                        break ;

                    case 3:

                        for (k = k1 ; k < k2 ; k++)
                        {
                            pend = Offp [k+1] ;
                            x [0] = X [3*k    ] ;
                            x [1] = X [3*k + 1] ;
                            x [2] = X [3*k + 2] ;
                            for (p = Offp [k] ; p < pend ; p++)
                            {
                                i = Offi [p] ;
                                offik = Offx [p] ;
                                MULT_SUB (X [3*i], offik, x [0]) ;
                                MULT_SUB (X [3*i + 1], offik, x [1]) ;
                                MULT_SUB (X [3*i + 2], offik, x [2]) ;
                            }
                        }
                        break ;

                    case 4:

                        for (k = k1 ; k < k2 ; k++)
                        {
                            pend = Offp [k+1] ;
                            x [0] = X [4*k    ] ;
                            x [1] = X [4*k + 1] ;
                            x [2] = X [4*k + 2] ;
                            x [3] = X [4*k + 3] ;
                            for (p = Offp [k] ; p < pend ; p++)
                            {
                                i = Offi [p] ;
                                offik = Offx [p] ;
                                MULT_SUB (X [4*i], offik, x [0]) ;
                                MULT_SUB (X [4*i + 1], offik, x [1]) ;
                                MULT_SUB (X [4*i + 2], offik, x [2]) ;
                                MULT_SUB (X [4*i + 3], offik, x [3]) ;
                            }
                        }
                        break ;
                }
            }
        }

        /* ------------------------------------------------------------------ */
        /* permute the result, Bz  = Q*X */
        /* ------------------------------------------------------------------ */

        switch (nr)
        {

            case 1:

                for (k = 0 ; k < n ; k++)
                {
                    Bz  [Q [k]] = X [k] ;
                }
                break ;

            case 2:

                for (k = 0 ; k < n ; k++)
                {
                    i = Q [k] ;
                    Bz  [i      ] = X [2*k    ] ;
                    Bz  [i + d  ] = X [2*k + 1] ;
                }
                break ;

            case 3:

                for (k = 0 ; k < n ; k++)
                {
                    i = Q [k] ;
                    Bz  [i      ] = X [3*k    ] ;
                    Bz  [i + d  ] = X [3*k + 1] ;
                    Bz  [i + d*2] = X [3*k + 2] ;
                }
                break ;

            case 4:

                for (k = 0 ; k < n ; k++)
                {
                    i = Q [k] ;
                    Bz  [i      ] = X [4*k    ] ;
                    Bz  [i + d  ] = X [4*k + 1] ;
                    Bz  [i + d*2] = X [4*k + 2] ;
                    Bz  [i + d*3] = X [4*k + 3] ;
                }
                break ;
        }

        /* ------------------------------------------------------------------ */
        /* go to the next chunk of B */
        /* ------------------------------------------------------------------ */

        Bz  += d*4 ;
    }



    return (TRUE) ;
}
