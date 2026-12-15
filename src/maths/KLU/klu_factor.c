/* ========================================================================== */
/* === KLU_factor =========================================================== */
/* ========================================================================== */

/* Factor the matrix, after ordering and analyzing it with KLU_analyze
 * or KLU_analyze_given.
 */

#include <string.h>
#include "klu_internal.h"
#if !defined(COMPLEX) && !defined(DLONG) && NGSPICE_OPT_KLU_PAR
#include <omp.h>
#endif

#if !defined(COMPLEX) && !defined(DLONG) && NGSPICE_OPT_KLU_PAR
static void klu_sort_col_pairs (Int *idx, double *val, Int len, Int *ti, double *tv)
{
    if (len <= 1) return ;
    if (len <= 32)
    {
        for (Int a = 1 ; a < len ; a++)
        {
            Int ki = idx [a] ;
            double kv = val [a] ;
            Int b = a - 1 ;
            while (b >= 0 && idx [b] > ki)
            {
                idx [b + 1] = idx [b] ;
                val [b + 1] = val [b] ;
                b-- ;
            }
            idx [b + 1] = ki ;
            val [b + 1] = kv ;
        }
        return ;
    }
    for (Int width = 1 ; width < len ; width *= 2)
    {
        for (Int l = 0 ; l < len ; l += 2 * width)
        {
            Int mid = (l + width < len) ? (l + width) : len ;
            Int r   = (l + 2 * width < len) ? (l + 2 * width) : len ;
            Int ia = l, ib = mid, ko = l ;
            while (ia < mid && ib < r)
            {
                if (idx [ia] <= idx [ib]) { ti [ko] = idx [ia] ; tv [ko] = val [ia] ; ia++ ; }
                else                      { ti [ko] = idx [ib] ; tv [ko] = val [ib] ; ib++ ; }
                ko++ ;
            }
            while (ia < mid) { ti [ko] = idx [ia] ; tv [ko] = val [ia] ; ia++ ; ko++ ; }
            while (ib < r)   { ti [ko] = idx [ib] ; tv [ko] = val [ib] ; ib++ ; ko++ ; }
        }
        memcpy (idx, ti, (size_t) len * sizeof (Int)) ;
        memcpy (val, tv, (size_t) len * sizeof (double)) ;
    }
}
#endif

/* ========================================================================== */
/* === KLU_factor2 ========================================================== */
/* ========================================================================== */

static void factor2
(
    /* inputs, not modified */
    Int Ap [ ],         /* size n+1, column pointers */
    Int Ai [ ],         /* size nz, row indices */
    Entry Ax [ ],
    KLU_symbolic *Symbolic,

    /* inputs, modified on output: */
    KLU_numeric *Numeric,
    KLU_common *Common
)
{
    double lsize ;
    double *Lnz, *Rs ;
    Int *P, *Q, *R, *Pnum, *Offp, *Offi, *Pblock, *Pinv, *Iwork,
        *Lip, *Uip, *Llen, *Ulen ;
    Entry *Offx, *X, s, *Udiag ;
    Unit **LUbx ;
    Int k1, k2, nk, k, block, oldcol, pend, oldrow, n, lnz, unz, p, newrow,
        nblocks, poff, nzoff, lnz_block, unz_block, scale, max_lnz_block,
        max_unz_block ;

    /* ---------------------------------------------------------------------- */
    /* initializations */
    /* ---------------------------------------------------------------------- */

    /* get the contents of the Symbolic object */
    n = Symbolic->n ;
    P = Symbolic->P ;
    Q = Symbolic->Q ;
    R = Symbolic->R ;
    Lnz = Symbolic->Lnz ;
    nblocks = Symbolic->nblocks ;
    nzoff = Symbolic->nzoff ;

    Pnum = Numeric->Pnum ;
    Offp = Numeric->Offp ;
    Offi = Numeric->Offi ;
    Offx = (Entry *) Numeric->Offx ;

    Lip = Numeric->Lip ;
    Uip = Numeric->Uip ;
    Llen = Numeric->Llen ;
    Ulen = Numeric->Ulen ;
    LUbx = (Unit **) Numeric->LUbx ;
    Udiag = Numeric->Udiag ;

    Rs = Numeric->Rs ;
    Pinv = Numeric->Pinv ;
    X = (Entry *) Numeric->Xwork ;              /* X is of size n */
    Iwork = Numeric->Iwork ;                    /* 5*maxblock for KLU_factor */
                                                /* 1*maxblock for Pblock */
    Pblock = Iwork + 5*((size_t) Symbolic->maxblock) ;
    Common->nrealloc = 0 ;
    scale = Common->scale ;
    max_lnz_block = 1 ;
    max_unz_block = 1 ;

    /* compute the inverse of P from symbolic analysis.  Will be updated to
     * become the inverse of the numerical factorization when the factorization
     * is done, for use in KLU_refactor */
#ifndef NDEBUG
    for (k = 0 ; k < n ; k++)
    {
        Pinv [k] = EMPTY ;
    }
#endif
#if !defined(COMPLEX) && !defined(DLONG) && NGSPICE_OPT_KLU_PAR
    #pragma omp parallel for schedule(static) if(n >= 16384)
#endif
    for (k = 0 ; k < n ; k++)
    {
        ASSERT (P [k] >= 0 && P [k] < n) ;
        Pinv [P [k]] = k ;
    }
#ifndef NDEBUG
    for (k = 0 ; k < n ; k++) ASSERT (Pinv [k] != EMPTY) ;
#endif

    lnz = 0 ;
    unz = 0 ;
    Common->noffdiag = 0 ;
    Offp [0] = 0 ;

    /* ---------------------------------------------------------------------- */
    /* optionally check input matrix and compute scale factors */
    /* ---------------------------------------------------------------------- */

    if (scale >= 0)
    {
        /* use Pnum as workspace. NOTE: scale factors are not yet permuted
         * according to the final pivot row ordering, so Rs [oldrow] is the
         * scale factor for A (oldrow,:), for the user's matrix A.  Pnum is
         * used as workspace in KLU_scale.  When the factorization is done,
         * the scale factors are permuted according to the final pivot row
         * permutation, so that Rs [k] is the scale factor for the kth row of
         * A(p,q) where p and q are the final row and column permutations. */
        KLU_scale (scale, n, Ap, Ai, (double *) Ax, Rs, Pnum, Common) ;
        if (Common->status < KLU_OK)
        {
            /* matrix is invalid */
            return ;
        }
    }

#ifndef NDEBUG
    if (scale > 0)
    {
        for (k = 0 ; k < n ; k++) PRINTF (("Rs [%d] %g\n", k, Rs [k])) ;
    }
#endif

    /* ---------------------------------------------------------------------- */
    /* factor each block using klu */
    /* ---------------------------------------------------------------------- */

#if !defined(COMPLEX) && !defined(DLONG) && NGSPICE_OPT_KLU_PAR
    int fac_max_t = omp_get_max_threads () ;
    if (n >= 16384 && nblocks >= 64 && fac_max_t > 1 && !omp_in_parallel () &&
        !Common->halt_if_singular)
    {
        /* handled below only when halt_if_singular is FALSE or via safe check */
    }
    if (n >= 16384 && nblocks >= 64 && fac_max_t > 1 && !omp_in_parallel ())
    {
        int fac_t = (fac_max_t > 32) ? 32 : fac_max_t ;

        /* 1. Precompute Offp[0..n] in parallel across blocks */
        #pragma omp parallel for num_threads(fac_t) schedule(dynamic, 256)
        for (Int b = 0 ; b < nblocks ; b++)
        {
            Int bk1 = R [b], bk2 = R [b + 1] ;
            for (Int kk = bk1 ; kk < bk2 ; kk++)
            {
                Int oc = Q [kk], pe = Ap [oc + 1], cnt = 0 ;
                for (Int q = Ap [oc] ; q < pe ; q++)
                {
                    if (Pinv [Ai [q]] < bk1) cnt++ ;
                }
                Offp [kk + 1] = cnt ;
            }
        }
        Offp [0] = 0 ;
        for (Int kk = 0 ; kk < n ; kk++)
        {
            Offp [kk + 1] += Offp [kk] ;
        }

        Int min_sing_blk = nblocks ;
        Int *sing_k1_arr = (Int *) malloc ((size_t) nblocks * sizeof (Int)) ;
        Int *sing_oc_arr = (Int *) malloc ((size_t) nblocks * sizeof (Int)) ;
        Int *lnz_arr     = (Int *) calloc ((size_t) nblocks, sizeof (Int)) ;
        Int *unz_arr     = (Int *) calloc ((size_t) nblocks, sizeof (Int)) ;

        if (sing_k1_arr && sing_oc_arr && lnz_arr && unz_arr)
        {
            volatile int oom_err = 0 ;

            #pragma omp parallel num_threads(fac_t) reduction(min:min_sing_blk)
            {
                Entry *X_tls    = (Entry *) calloc (4096, sizeof (Entry)) ;
                Int *Iw_tls     = (Int *) malloc (6 * 4096 * sizeof (Int)) ;
                KLU_common C_tls = *Common ;
                C_tls.status   = KLU_OK ;
                C_tls.memusage = 0 ;
                C_tls.mempeak  = 0 ;
                C_tls.noffdiag = 0 ;
                C_tls.nrealloc = 0 ;

                if (!X_tls || !Iw_tls)
                    __atomic_store_n (&oom_err, 1, __ATOMIC_RELAXED) ;

                /* Pass A: all nk == 1 singletons in parallel */
                #pragma omp for schedule(static, 256)
                for (Int b = 0 ; b < nblocks ; b++)
                {
                    Int bk1 = R [b], bk2 = R [b + 1] ;
                    if (bk2 - bk1 != 1) continue ;

                    Int pf = Offp [bk1] ;
                    Int oc = Q [bk1], pe = Ap [oc + 1] ;
                    double sv = 0.0 ;
                    if (scale <= 0)
                    {
                        for (Int q = Ap [oc] ; q < pe ; q++)
                        {
                            Int orow = Ai [q] ;
                            if (Pinv [orow] < bk1)
                            {
                                Offi [pf] = orow ;
                                Offx [pf] = Ax [q] ;
                                pf++ ;
                            }
                            else
                            {
                                sv = Ax [q] ;
                            }
                        }
                    }
                    else
                    {
                        for (Int q = Ap [oc] ; q < pe ; q++)
                        {
                            Int orow = Ai [q] ;
                            if (Pinv [orow] < bk1)
                            {
                                Offi [pf] = orow ;
                                Offx [pf] = Ax [q] / Rs [orow] ;
                                pf++ ;
                            }
                            else
                            {
                                sv = Ax [q] / Rs [orow] ;
                            }
                        }
                    }
                    Udiag [bk1] = sv ;
                    Pnum [bk1]  = P [bk1] ;
                    lnz_arr [b] = 1 ;
                    unz_arr [b] = 1 ;
                    if (sv == 0.0)
                    {
                        sing_k1_arr [b] = bk1 ;
                        sing_oc_arr [b] = oc ;
                        if (b < min_sing_blk) min_sing_blk = b ;
                    }
                }

                /* Pass B: 2 <= nk <= 4096 blocks in even/odd parity so Offp[k1..k2] never touch */
                for (int parity = 0 ; parity < 2 ; parity++)
                {
                    #pragma omp for schedule(dynamic, 16)
                    for (Int idx = 0 ; idx < (nblocks + 1 - parity) / 2 ; idx++)
                    {
                        Int b = idx * 2 + parity ;
                        if (b >= nblocks) continue ;
                        Int bk1 = R [b], bk2 = R [b + 1], bnk = bk2 - bk1 ;
                        if (bnk <= 1 || bnk > 4096) continue ;
                        if (__atomic_load_n (&oom_err, __ATOMIC_RELAXED)) continue ;
                        if (Common->halt_if_singular && b > min_sing_blk) continue ;

                        double blsize = (Lnz [b] < 0)
                                        ? (-(Common->initmem))
                                        : (Common->initmem_amd * Lnz [b] + bnk) ;
                        Int *Pb_tls = Iw_tls ;
                        Int *Kw_tls = Iw_tls + bnk ;
                        Int lnz_b = 0, unz_b = 0 ;
                        C_tls.status = KLU_OK ;

                        Numeric->LUsize [b] = KLU_kernel_factor (bnk, Ap, Ai, Ax, Q,
                            blsize, &LUbx [b], Udiag + bk1, Llen + bk1, Ulen + bk1,
                            Lip + bk1, Uip + bk1, Pb_tls, &lnz_b, &unz_b,
                            X_tls, Kw_tls, bk1, Pinv, Rs, Offp, Offi, Offx, &C_tls) ;

                        if (C_tls.status < KLU_OK)
                        {
                            __atomic_store_n (&oom_err, 1, __ATOMIC_RELAXED) ;
                            continue ;
                        }
                        if (C_tls.status == KLU_SINGULAR)
                        {
                            sing_k1_arr [b] = C_tls.numerical_rank ;
                            sing_oc_arr [b] = C_tls.singular_col ;
                            if (b < min_sing_blk) min_sing_blk = b ;
                            if (Common->halt_if_singular) continue ;
                        }

                        lnz_arr [b] = lnz_b ;
                        unz_arr [b] = unz_b ;
                        if (Lnz [b] == EMPTY)
                            Lnz [b] = MAX (lnz_b, unz_b) ;
                        for (Int kk = 0 ; kk < bnk ; kk++)
                            Pnum [kk + bk1] = P [Pb_tls [kk] + bk1] ;
                    }
                }

                #pragma omp critical
                {
                    Common->memusage += C_tls.memusage ;
                    if (Common->memusage + C_tls.mempeak > Common->mempeak)
                        Common->mempeak = Common->memusage + C_tls.mempeak ;
                    Common->noffdiag += C_tls.noffdiag ;
                    Common->nrealloc += C_tls.nrealloc ;
                }

                free (X_tls) ;
                free (Iw_tls) ;
            }

            if (oom_err)
            {
                Common->status = KLU_OUT_OF_MEMORY ;
                free (sing_k1_arr) ; free (sing_oc_arr) ;
                free (lnz_arr) ;     free (unz_arr) ;
                return ;
            }

            /* Pass C: factor any giant blocks (nk > 4096) sequentially */
            for (Int b = 0 ; b < nblocks ; b++)
            {
                if (Common->halt_if_singular && b >= min_sing_blk)
                {
                    if (b == min_sing_blk)
                    {
                        Common->status = KLU_SINGULAR ;
                        Common->numerical_rank = sing_k1_arr [b] ;
                        Common->singular_col   = sing_oc_arr [b] ;
                        free (sing_k1_arr) ; free (sing_oc_arr) ;
                        free (lnz_arr) ;     free (unz_arr) ;
                        return ;
                    }
                    break ;
                }
                Int bk1 = R [b], bk2 = R [b + 1], bnk = bk2 - bk1 ;
                if (bnk <= 4096) continue ;

                double blsize = (Lnz [b] < 0)
                                ? (-(Common->initmem))
                                : (Common->initmem_amd * Lnz [b] + bnk) ;
                Numeric->LUsize [b] = KLU_kernel_factor (bnk, Ap, Ai, Ax, Q,
                    blsize, &LUbx [b], Udiag + bk1, Llen + bk1, Ulen + bk1,
                    Lip + bk1, Uip + bk1, Pblock, &lnz_block, &unz_block,
                    X, Iwork, bk1, Pinv, Rs, Offp, Offi, Offx, Common) ;

                if (Common->status < KLU_OK ||
                   (Common->status == KLU_SINGULAR && Common->halt_if_singular))
                {
                    free (sing_k1_arr) ; free (sing_oc_arr) ;
                    free (lnz_arr) ;     free (unz_arr) ;
                    return ;
                }
                if (Common->status == KLU_SINGULAR && b < min_sing_blk)
                {
                    min_sing_blk    = b ;
                    sing_k1_arr [b] = Common->numerical_rank ;
                    sing_oc_arr [b] = Common->singular_col ;
                }
                lnz_arr [b] = lnz_block ;
                unz_arr [b] = unz_block ;
                if (Lnz [b] == EMPTY)
                    Lnz [b] = MAX (lnz_block, unz_block) ;
                for (Int kk = 0 ; kk < bnk ; kk++)
                    Pnum [kk + bk1] = P [Pblock [kk] + bk1] ;
            }

            if (min_sing_blk < nblocks)
            {
                Common->status = KLU_SINGULAR ;
                Common->numerical_rank = sing_k1_arr [min_sing_blk] ;
                Common->singular_col   = sing_oc_arr [min_sing_blk] ;
                if (Common->halt_if_singular)
                {
                    free (sing_k1_arr) ; free (sing_oc_arr) ;
                    free (lnz_arr) ;     free (unz_arr) ;
                    return ;
                }
            }

            for (Int b = 0 ; b < nblocks ; b++)
            {
                lnz += lnz_arr [b] ;
                unz += unz_arr [b] ;
                if (R [b + 1] - R [b] > 1)
                {
                    max_lnz_block = MAX (max_lnz_block, lnz_arr [b]) ;
                    max_unz_block = MAX (max_unz_block, unz_arr [b]) ;
                }
            }

            free (sing_k1_arr) ; free (sing_oc_arr) ;
            free (lnz_arr) ;     free (unz_arr) ;
            goto factor_blocks_done ;
        }
        free (sing_k1_arr) ; free (sing_oc_arr) ;
        free (lnz_arr) ;     free (unz_arr) ;
        Offp [0] = 0 ;
    }
#endif

    for (block = 0 ; block < nblocks ; block++)
    {

        /* ------------------------------------------------------------------ */
        /* the block is from rows/columns k1 to k2-1 */
        /* ------------------------------------------------------------------ */

        k1 = R [block] ;
        k2 = R [block+1] ;
        nk = k2 - k1 ;
        PRINTF (("FACTOR BLOCK %d, k1 %d k2-1 %d nk %d\n", block, k1,k2-1,nk)) ;

        if (nk == 1)
        {

            /* -------------------------------------------------------------- */
            /* singleton case */
            /* -------------------------------------------------------------- */

            poff = Offp [k1] ;
            oldcol = Q [k1] ;
            pend = Ap [oldcol+1] ;
            CLEAR (s) ;

            if (scale <= 0)
            {
                /* no scaling */
                for (p = Ap [oldcol] ; p < pend ; p++)
                {
                    oldrow = Ai [p] ;
                    newrow = Pinv [oldrow] ;
                    if (newrow < k1)
                    {
                        Offi [poff] = oldrow ;
                        Offx [poff] = Ax [p] ;
                        poff++ ;
                    }
                    else
                    {
                        ASSERT (newrow == k1) ;
                        PRINTF (("singleton block %d", block)) ;
                        PRINT_ENTRY (Ax [p]) ;
                        s = Ax [p] ;
                    }
                }
            }
            else
            {
                /* row scaling.  NOTE: scale factors are not yet permuted
                 * according to the pivot row permutation, so Rs [oldrow] is
                 * used below.  When the factorization is done, the scale
                 * factors are permuted, so that Rs [newrow] will be used in
                 * klu_solve, klu_tsolve, and klu_rgrowth */
                for (p = Ap [oldcol] ; p < pend ; p++)
                {
                    oldrow = Ai [p] ;
                    newrow = Pinv [oldrow] ;
                    if (newrow < k1)
                    {
                        Offi [poff] = oldrow ;
                        /* Offx [poff] = Ax [p] / Rs [oldrow] ; */
                        SCALE_DIV_ASSIGN (Offx [poff], Ax [p], Rs [oldrow]) ;
                        poff++ ;
                    }
                    else
                    {
                        ASSERT (newrow == k1) ;
                        PRINTF (("singleton block %d ", block)) ;
                        PRINT_ENTRY (Ax[p]) ;
                        SCALE_DIV_ASSIGN (s, Ax [p], Rs [oldrow]) ;
                    }
                }
            }

            Udiag [k1] = s ;

            if (IS_ZERO (s))
            {
                /* singular singleton */
                Common->status = KLU_SINGULAR ;
                Common->numerical_rank = k1 ;
                Common->singular_col = oldcol ;
                if (Common->halt_if_singular)
                {
                    return ;
                }
            }

            Offp [k1+1] = poff ;
            Pnum [k1] = P [k1] ;
            lnz++ ;
            unz++ ;

        }
        else
        {

            /* -------------------------------------------------------------- */
            /* construct and factorize the kth block */
            /* -------------------------------------------------------------- */

            if (Lnz [block] < 0)
            {
                /* COLAMD was used - no estimate of fill-in */
                /* use 10 times the nnz in A, plus n */
                lsize = -(Common->initmem) ;
            }
            else
            {
                lsize = Common->initmem_amd * Lnz [block] + nk ;
            }

            /* allocates 1 arrays: LUbx [block] */
            Numeric->LUsize [block] = KLU_kernel_factor (nk, Ap, Ai, Ax, Q,
                    lsize, &LUbx [block], Udiag + k1, Llen + k1, Ulen + k1,
                    Lip + k1, Uip + k1, Pblock, &lnz_block, &unz_block,
                    X, Iwork, k1, Pinv, Rs, Offp, Offi, Offx, Common) ;

            if (Common->status < KLU_OK ||
               (Common->status == KLU_SINGULAR && Common->halt_if_singular))
            {
                /* out of memory, invalid inputs, or singular */
                return ;
            }

            PRINTF (("\n----------------------- L %d:\n", block)) ;
            ASSERT (KLU_valid_LU (nk, TRUE, Lip+k1, Llen+k1, LUbx [block])) ;
            PRINTF (("\n----------------------- U %d:\n", block)) ;
            ASSERT (KLU_valid_LU (nk, FALSE, Uip+k1, Ulen+k1, LUbx [block])) ;

            /* -------------------------------------------------------------- */
            /* get statistics */
            /* -------------------------------------------------------------- */

            lnz += lnz_block ;
            unz += unz_block ;
            max_lnz_block = MAX (max_lnz_block, lnz_block) ;
            max_unz_block = MAX (max_unz_block, unz_block) ;

            if (Lnz [block] == EMPTY)
            {
                /* revise estimate for subsequent factorization */
                Lnz [block] = MAX (lnz_block, unz_block) ;
            }

            /* -------------------------------------------------------------- */
            /* combine the klu row ordering with the symbolic pre-ordering */
            /* -------------------------------------------------------------- */

            PRINTF (("Pnum, 1-based:\n")) ;
            for (k = 0 ; k < nk ; k++)
            {
                ASSERT (k + k1 < n) ;
                ASSERT (Pblock [k] + k1 < n) ;
                Pnum [k + k1] = P [Pblock [k] + k1] ;
                PRINTF (("Pnum (%d + %d + 1 = %d) = %d + 1 = %d\n",
                    k, k1, k+k1+1, Pnum [k+k1], Pnum [k+k1]+1)) ;
            }

            /* the local pivot row permutation Pblock is no longer needed */
        }
    }
#if !defined(COMPLEX) && !defined(DLONG) && NGSPICE_OPT_KLU_PAR
factor_blocks_done: ;
#endif
    ASSERT (nzoff == Offp [n]) ;
    PRINTF (("\n------------------- Off diagonal entries:\n")) ;
    ASSERT (KLU_valid (n, Offp, Offi, Offx)) ;

    Numeric->lnz = lnz ;
    Numeric->unz = unz ;
    Numeric->max_lnz_block = max_lnz_block ;
    Numeric->max_unz_block = max_unz_block ;

    /* compute the inverse of Pnum */
#ifndef NDEBUG
    for (k = 0 ; k < n ; k++)
    {
        Pinv [k] = EMPTY ;
    }
#endif
#if !defined(COMPLEX) && !defined(DLONG) && NGSPICE_OPT_KLU_PAR
    #pragma omp parallel for schedule(static) if(n >= 16384)
#endif
    for (k = 0 ; k < n ; k++)
    {
        ASSERT (Pnum [k] >= 0 && Pnum [k] < n) ;
        Pinv [Pnum [k]] = k ;
    }
#ifndef NDEBUG
    for (k = 0 ; k < n ; k++) ASSERT (Pinv [k] != EMPTY) ;
#endif

    /* permute scale factors Rs according to pivotal row order */
    if (scale > 0)
    {
#if !defined(COMPLEX) && !defined(DLONG) && NGSPICE_OPT_KLU_PAR
        #pragma omp parallel for schedule(static) if(n >= 16384)
#endif
        for (k = 0 ; k < n ; k++)
        {
            REAL (X [k]) = Rs [Pnum [k]] ;
        }
#if !defined(COMPLEX) && !defined(DLONG) && NGSPICE_OPT_KLU_PAR
        #pragma omp parallel for schedule(static) if(n >= 16384)
#endif
        for (k = 0 ; k < n ; k++)
        {
            Rs [k] = REAL (X [k]) ;
        }
    }

    PRINTF (("\n------------------- Off diagonal entries, old:\n")) ;
    ASSERT (KLU_valid (n, Offp, Offi, Offx)) ;

    /* apply the pivot row permutations to the off-diagonal entries */
#if !defined(COMPLEX) && !defined(DLONG) && NGSPICE_OPT_KLU_PAR
    #pragma omp parallel for schedule(static) if(nzoff >= 16384)
#endif
    for (p = 0 ; p < nzoff ; p++)
    {
        ASSERT (Offi [p] >= 0 && Offi [p] < n) ;
        Offi [p] = Pinv [Offi [p]] ;
    }

#if !defined(COMPLEX) && !defined(DLONG) && NGSPICE_OPT_KLU_PAR
    /* Sort (Ui, Ux) and (Li, Lx) in strictly increasing row-index order for
     * large matrices (n >= 2048, lnz+unz >= 100k): improves Lsolve/Usolve/refactor
     * cache locality and places subtree dependencies before monotonic separator
     * dependencies for bit-exact multi-core wavefront refactorization, while
     * keeping small/medium matrices 100% bit-identical to baseline LU order. */
    if (Common->status >= KLU_OK && n >= 2048 &&
        (long long) lnz + (long long) unz >= 100000LL)
    {
        Int max_clen = 0 ;
        for (k = 0 ; k < n ; k++)
        {
            if (Llen [k] > max_clen) max_clen = Llen [k] ;
            if (Ulen [k] > max_clen) max_clen = Ulen [k] ;
        }
        if (max_clen > 1)
        {
            int max_t = omp_get_max_threads () ;
            if ((long long) lnz + (long long) unz >= 100000LL &&
                max_t > 1 && !omp_in_parallel ())
            {
                int sort_t = (max_t > 32) ? 32 : max_t ;
                #pragma omp parallel num_threads(sort_t)
                {
                    Int *ti = (Int *) malloc ((size_t) (max_clen + 1) * sizeof (Int)) ;
                    double *tv = (double *) malloc ((size_t) (max_clen + 1) * sizeof (double)) ;
                    if (ti != NULL && tv != NULL)
                    {
                        for (Int sb = 0 ; sb < nblocks ; sb++)
                        {
                            Int sk1 = R [sb], snk = R [sb + 1] - sk1 ;
                            if (snk <= 1) continue ;
                            Unit *sLU = LUbx [sb] ;
                            Int *sLip = Lip + sk1, *sLlen = Llen + sk1 ;
                            Int *sUip = Uip + sk1, *sUlen = Ulen + sk1 ;
                            if (snk >= 512)
                            {
                                #pragma omp for schedule(dynamic, 128) nowait
                                for (Int sk = 0 ; sk < snk ; sk++)
                                {
                                    Int *Ui_s, *Li_s, ulen_s, llen_s ;
                                    double *Ux_s, *Lx_s ;
                                    GET_POINTER (sLU, sUip, sUlen, Ui_s, Ux_s, sk, ulen_s) ;
                                    klu_sort_col_pairs (Ui_s, Ux_s, ulen_s, ti, tv) ;
                                    GET_POINTER (sLU, sLip, sLlen, Li_s, Lx_s, sk, llen_s) ;
                                    klu_sort_col_pairs (Li_s, Lx_s, llen_s, ti, tv) ;
                                }
                            }
                            else
                            {
                                #pragma omp single nowait
                                {
                                    for (Int sk = 0 ; sk < snk ; sk++)
                                    {
                                        Int *Ui_s, *Li_s, ulen_s, llen_s ;
                                        double *Ux_s, *Lx_s ;
                                        GET_POINTER (sLU, sUip, sUlen, Ui_s, Ux_s, sk, ulen_s) ;
                                        klu_sort_col_pairs (Ui_s, Ux_s, ulen_s, ti, tv) ;
                                        GET_POINTER (sLU, sLip, sLlen, Li_s, Lx_s, sk, llen_s) ;
                                        klu_sort_col_pairs (Li_s, Lx_s, llen_s, ti, tv) ;
                                    }
                                }
                            }
                        }
                    }
                    free (ti) ;
                    free (tv) ;
                }
            }
            else
            {
                Int *ti = Iwork ;
                double *tv = (double *) X ;
                for (block = 0 ; block < nblocks ; block++)
                {
                    k1 = R [block] ;
                    nk = R [block + 1] - k1 ;
                    if (nk <= 1) continue ;
                    Unit *sLU = LUbx [block] ;
                    Int *sLip = Lip + k1, *sLlen = Llen + k1 ;
                    Int *sUip = Uip + k1, *sUlen = Ulen + k1 ;
                    for (k = 0 ; k < nk ; k++)
                    {
                        Int *Ui_s, *Li_s, ulen_s, llen_s ;
                        double *Ux_s, *Lx_s ;
                        GET_POINTER (sLU, sUip, sUlen, Ui_s, Ux_s, k, ulen_s) ;
                        klu_sort_col_pairs (Ui_s, Ux_s, ulen_s, ti, tv) ;
                        GET_POINTER (sLU, sLip, sLlen, Li_s, Lx_s, k, llen_s) ;
                        klu_sort_col_pairs (Li_s, Lx_s, llen_s, ti, tv) ;
                    }
                }
            }
        }
    }
#endif

    PRINTF (("\n------------------- Off diagonal entries, new:\n")) ;
    ASSERT (KLU_valid (n, Offp, Offi, Offx)) ;

#ifndef NDEBUG
    {
        PRINTF (("\n ############# KLU_BTF_FACTOR done, nblocks %d\n",nblocks));
        Entry ss, *Udiag = Numeric->Udiag ;
        for (block = 0 ; block < nblocks && Common->status == KLU_OK ; block++)
        {
            k1 = R [block] ;
            k2 = R [block+1] ;
            nk = k2 - k1 ;
            PRINTF (("\n======================KLU_factor output: k1 %d k2 %d nk %d\n",k1,k2,nk)) ;
            if (nk == 1)
            {
                PRINTF (("singleton  ")) ;
                /* ENTRY_PRINT (singleton [block]) ; */
                ss = Udiag [k1] ;
                PRINT_ENTRY (ss) ;
            }
            else
            {
                Int *Lip, *Uip, *Llen, *Ulen ;
                Unit *LU ;
                Lip = Numeric->Lip + k1 ;
                Llen = Numeric->Llen + k1 ;
                LU = (Unit *) Numeric->LUbx [block] ;
                PRINTF (("\n---- L block %d\n", block));
                ASSERT (KLU_valid_LU (nk, TRUE, Lip, Llen, LU)) ;
                Uip = Numeric->Uip + k1 ;
                Ulen = Numeric->Ulen + k1 ;
                PRINTF (("\n---- U block %d\n", block)) ;
                ASSERT (KLU_valid_LU (nk, FALSE, Uip, Ulen, LU)) ;
            }
        }
    }
#endif
}



/* ========================================================================== */
/* === KLU_factor =========================================================== */
/* ========================================================================== */

KLU_numeric *KLU_factor         /* returns NULL if error, or a valid
                                   KLU_numeric object if successful */
(
    /* --- inputs --- */
    Int Ap [ ],         /* size n+1, column pointers */
    Int Ai [ ],         /* size nz, row indices */
    double Ax [ ],
    KLU_symbolic *Symbolic,
    /* -------------- */
    KLU_common *Common
)
{
    Int n, nzoff, nblocks, maxblock, k, ok = TRUE ;
    Int *R ;
    KLU_numeric *Numeric ;
    size_t n1, nzoff1, s, b6, n3 ;

    if (Common == NULL)
    {
        return (NULL) ;
    }
    if (Common->status == KLU_EMPTY_MATRIX)
    {
        return (NULL) ;
    }
    Common->status = KLU_OK ;
    Common->numerical_rank = EMPTY ;
    Common->singular_col = EMPTY ;

    /* ---------------------------------------------------------------------- */
    /* get the contents of the Symbolic object */
    /* ---------------------------------------------------------------------- */

    /* check for a valid Symbolic object */
    if (Symbolic == NULL)
    {
        Common->status = KLU_INVALID ;
        return (NULL) ;
    }

    n = Symbolic->n ;
    nzoff = Symbolic->nzoff ;
    nblocks = Symbolic->nblocks ;
    maxblock = Symbolic->maxblock ;
    R = Symbolic->R ;
    PRINTF (("KLU_factor:  n %d nzoff %d nblocks %d maxblock %d\n",
        n, nzoff, nblocks, maxblock)) ;

    /* ---------------------------------------------------------------------- */
    /* get control parameters and make sure they are in the proper range */
    /* ---------------------------------------------------------------------- */

    Common->initmem_amd = MAX (1.0, Common->initmem_amd) ;
    Common->initmem = MAX (1.0, Common->initmem) ;
    Common->tol = MIN (Common->tol, 1.0) ;
    Common->tol = MAX (0.0, Common->tol) ;
    Common->memgrow = MAX (1.0, Common->memgrow) ;

    /* ---------------------------------------------------------------------- */
    /* allocate the Numeric object  */
    /* ---------------------------------------------------------------------- */

    /* this will not cause size_t overflow (already checked by KLU_symbolic) */
    n1 = ((size_t) n) + 1 ;
    nzoff1 = ((size_t) nzoff) + 1 ;

    Numeric = KLU_malloc (1, sizeof (KLU_numeric), Common) ;
    if (Common->status < KLU_OK)
    {
        /* out of memory */
        Common->status = KLU_OUT_OF_MEMORY ;
        return (NULL) ;
    }
    Numeric->n = n ;
    Numeric->nblocks = nblocks ;
    Numeric->nzoff = nzoff ;
    Numeric->ref_nz = 0 ;
    Numeric->ref_poff = 0 ;
    Numeric->ref_prev_valid = 0 ;
    Numeric->ref_inv_udiag_valid = 0 ;
    Numeric->ref_off_p = NULL ;
    Numeric->ref_blk_col = NULL ;
    Numeric->ref_blk_p = NULL ;
    Numeric->ref_blk_row = NULL ;
    Numeric->ref_az_prev = NULL ;
    Numeric->ref_inv_rs = NULL ;
    Numeric->ref_inv_rs_perm = NULL ;
    Numeric->ref_inv_udiag = NULL ;
    Numeric->ref_dirty = NULL ;
    Numeric->ref_inv_rs_ver = 0ULL ;
    Numeric->lu_finite = -1 ;
    Numeric->Pnum = KLU_malloc (n, sizeof (Int), Common) ;
    Numeric->Offp = KLU_malloc (n1, sizeof (Int), Common) ;
    Numeric->Offi = KLU_malloc (nzoff1, sizeof (Int), Common) ;
    Numeric->Offx = KLU_malloc (nzoff1, sizeof (Entry), Common) ;

    Numeric->Lip  = KLU_malloc (n, sizeof (Int), Common) ;
    Numeric->Uip  = KLU_malloc (n, sizeof (Int), Common) ;
    Numeric->Llen = KLU_malloc (n, sizeof (Int), Common) ;
    Numeric->Ulen = KLU_malloc (n, sizeof (Int), Common) ;

    Numeric->LUsize = KLU_malloc (nblocks, sizeof (size_t), Common) ;

    Numeric->LUbx = KLU_malloc (nblocks, sizeof (Unit *), Common) ;
    if (Numeric->LUbx != NULL)
    {
        for (k = 0 ; k < nblocks ; k++)
        {
            Numeric->LUbx [k] = NULL ;
        }
    }

    Numeric->Udiag = KLU_malloc (n, sizeof (Entry), Common) ;

    if (Common->scale > 0)
    {
        Numeric->Rs = KLU_malloc (n, sizeof (double), Common) ;
    }
    else
    {
        /* no scaling */
        Numeric->Rs = NULL ;
    }

    Numeric->Pinv = KLU_malloc (n, sizeof (Int), Common) ;

    /* allocate permanent workspace for factorization and solve.  Note that the
     * solver will use an Xwork of size 4n, whereas the factorization codes use
     * an Xwork of size n and integer space (Iwork) of size 6n. KLU_condest
     * uses an Xwork of size 2n.  Total size is:
     *
     *    n*sizeof(Entry) + max (6*maxblock*sizeof(Int), 3*n*sizeof(Entry))
     */
    s = KLU_mult_size_t (n, sizeof (Entry), &ok) ;
    n3 = KLU_mult_size_t (n, 3 * sizeof (Entry), &ok) ;
    b6 = KLU_mult_size_t (maxblock, 6 * sizeof (Int), &ok) ;
    Numeric->worksize = KLU_add_size_t (s, MAX (n3, b6), &ok) ;
    Numeric->Work = KLU_malloc (Numeric->worksize, 1, Common) ;
    Numeric->Xwork = Numeric->Work ;
    Numeric->Iwork = (Int *) ((Entry *) Numeric->Xwork + n) ;
    if (!ok || Common->status < KLU_OK)
    {
        /* out of memory or problem too large */
        Common->status = ok ? KLU_OUT_OF_MEMORY : KLU_TOO_LARGE ;
        KLU_free_numeric (&Numeric, Common) ;
        return (NULL) ;
    }

    /* ---------------------------------------------------------------------- */
    /* factorize the blocks */
    /* ---------------------------------------------------------------------- */

    factor2 (Ap, Ai, (Entry *) Ax, Symbolic, Numeric, Common) ;

    /* ---------------------------------------------------------------------- */
    /* return or free the Numeric object */
    /* ---------------------------------------------------------------------- */

    if (Common->status < KLU_OK)
    {
        /* out of memory or inputs invalid */
        KLU_free_numeric (&Numeric, Common) ;
    }
    else if (Common->status == KLU_SINGULAR)
    {
        if (Common->halt_if_singular)
        {
            /* Matrix is singular, and the Numeric object is only partially
             * defined because we halted early.  This is the default case for
             * a singular matrix. */
            KLU_free_numeric (&Numeric, Common) ;
        }
    }
    else if (Common->status == KLU_OK)
    {
        /* successful non-singular factorization */
        Common->numerical_rank = n ;
        Common->singular_col = n ;
#if !defined(COMPLEX) && !defined(DLONG) && NGSPICE_OPT_KLU_PAR
        klu_solve_sched_build (Numeric, Symbolic, Common) ;
#endif
    }
    return (Numeric) ;
}
