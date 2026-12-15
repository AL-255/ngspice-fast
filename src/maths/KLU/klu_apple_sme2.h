/* ========================================================================== */
/* === Apple Silicon SME2 FMOPA Dense-Tail KLU Refactor Accelerator (v2) ==== */
/* ========================================================================== */
/* Strict IEEE-754 double-precision (FP64) BLAS-3 acceleration for the dense /
 * semi-dense trailing Schur-complement supernode (S x S) of giant VLSI BTF
 * blocks. Uses ARMv9 SME2 8x8 FP64 outer-product tiles (svmops_za64_f64_m)
 * with contiguous 16-row packed A-panels, incremental Schur-complement delta
 * updates (D_prev + dA22 - d(L21*U12)), and all-cluster SME2 scheduling
 * inside the caller's existing OpenMP team, strictly honoring OMP_NUM_THREADS.
 *
 * Exactness proof: KLU_refactor never pivots, preserving the exact symbolic
 * elimination graph of KLU_factor. Therefore every structural zero (i, j)
 * outside L/U's sparsity pattern has zero fill-in paths in D = A22 - L21*U12
 * and evaluates to exact 0.0 during unpivoted dense LU of D(S x S). */

#ifndef KLU_APPLE_SME2_H
#define KLU_APPLE_SME2_H

#include "ngspice/opt_config.h"
#include "ngspice/opt_omp.h"

#if NGSPICE_OPT_KLU_DENSE_TAIL && ACCEL_HAS_SME2 && \
    !defined(COMPLEX) && !defined(DLONG) && defined(USE_OMP)

#define KLU_HAVE_APPLE_SME2 1

#include <arm_sme.h>
#include <arm_neon.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define KLU_SME2_MIN_TAIL      128
#define KLU_SME2_MAX_TAIL      4096
#define KLU_SME2_KC            256
#define KLU_SME2_LU_NB         64
#define KLU_SME2_INC_MAX_STREAK 64

typedef struct
{
    Int S ;                     /* dense/semi-dense trailing block dimension (nk - k_d) */
    Int k_d ;                   /* starting block-local col/row of dense tail */
    Int si_start ;              /* starting index in ss->sep_cols */
    Int K_heavy ;               /* # external cols j < k_d offloaded to SME2 GEMM */
    Int *u_ext_len ;            /* [S] # entries Ui[up] < k_d in column k_d + c */
    Int *j_c21_split ;          /* [k_d] index in L(:,j) where rows >= k_d begin */
    Int *heavy_j_slot ;         /* [k_d] 0..K_heavy-1 if heavy, else -1 */
    Int *heavy_j_list ;         /* [K_heavy] block-local col index j for each heavy slot */
    double *D ;                 /* [S * S] col-major dense trailing submatrix (factored in-place) */
    double *D_prev ;            /* [S * S] cached pre-LU Schur complement A22 - L21*U12 */
    double *Apack ;             /* [((S+15)/16) * KLU_SME2_KC * 16] contiguous 16-row SME2 A-panel */
    double *U12_heavy ;         /* [K_heavy * S] col-major U12_heavy[c * K_heavy + h] */
    double *dU_heavy ;          /* [K_heavy * S] col-major delta-U12 (maintained zeroed) */
    double *B_pack_all ;        /* [max_threads * KLU_SME2_KC * 16] per-thread B pack */
    Int *dl_list ;              /* [K_heavy] active heavy slots with dirty L21 */
    uint8_t *du_h_dirty ;       /* [K_heavy] active heavy slots with nonzero dU (maintained 0) */
    Int *du_h_list ;            /* [K_heavy] compacted active heavy slots for L21_prev * dU */
    uint8_t *du_c_dirty ;       /* [S] active tail cols with nonzero dU (maintained 0) */
    Int *du_c_list ;            /* [S] compacted active tail cols for L21_prev * dU */
    int d_prev_valid ;          /* 1 iff D_prev & U12_heavy are synchronized with Lx_prev/Ux_prev/A_prev */
    int d_inc_streak ;          /* consecutive incremental D updates since last full refresh */
    int cur_do_inc ;            /* per-call shared decision: 1 = incremental D, 0 = full D */
    Int cur_K_dl ;              /* per-call shared count of dirty-L heavy cols */
    Int cur_K_du ;              /* per-call shared count of dirty-U heavy cols */
    Int cur_N_du ;              /* per-call shared count of dirty-U tail cols */
    Int pad_cur [15] ;
    Int panel_cursor ;          /* 64B-isolated lock-free panel counter */
    Int panel_abort ;           /* shared singularity abort flag */
    double prof_t2b1, prof_t2b2, prof_t2b3, prof_t2b4 ;
    unsigned long long prof_calls, prof_inc_calls ;
    unsigned long long prof_sum_kdl, prof_sum_kdu, prof_sum_ndu ;
} KLUDenseTailSME2 ;

static void *klu_sme2_alloc64 (size_t bytes)
{
    void *p = NULL ;
    size_t sz = (bytes < 64u) ? 64u : ((bytes + 63u) & ~(size_t) 63u) ;
    if (posix_memalign (&p, 64u, sz) != 0) return NULL ;
    return p ;
}

static void klu_sme2_dense_tail_free (KLUDenseTailSME2 *dt)
{
    if (dt == NULL) return ;
    if (dt->prof_calls > 0 && getenv ("NGSPICE_KLU_PROF") != NULL)
    {
        double inv_inc = dt->prof_inc_calls ? (1.0 / (double) dt->prof_inc_calls) : 0.0 ;
        fprintf (stderr,
            "[KLU_SME2_PROF] S=%d K_heavy=%d calls=%llu(inc=%llu,avgKdl=%.0f,avgKdu=%.0f,avgNdu=%.0f) | "
            "2B1(L11+sp)=%.3fs 2B2(L21*U12)=%.3fs 2B3(LU_D)=%.3fs 2B4(copy)=%.3fs (sum=%.3fs)\n",
            (int) dt->S, (int) dt->K_heavy, dt->prof_calls, dt->prof_inc_calls,
            dt->prof_sum_kdl * inv_inc, dt->prof_sum_kdu * inv_inc, dt->prof_sum_ndu * inv_inc,
            dt->prof_t2b1, dt->prof_t2b2, dt->prof_t2b3, dt->prof_t2b4,
            dt->prof_t2b1 + dt->prof_t2b2 + dt->prof_t2b3 + dt->prof_t2b4) ;
    }
    free (dt->u_ext_len) ;
    free (dt->j_c21_split) ;
    free (dt->heavy_j_slot) ;
    free (dt->heavy_j_list) ;
    free (dt->D) ;
    free (dt->D_prev) ;
    free (dt->Apack) ;
    free (dt->U12_heavy) ;
    free (dt->dU_heavy) ;
    free (dt->B_pack_all) ;
    free (dt->dl_list) ;
    free (dt->du_h_dirty) ;
    free (dt->du_h_list) ;
    free (dt->du_c_dirty) ;
    free (dt->du_c_list) ;
    free (dt) ;
}

/* UB-free dense/sparse scatter into D_col[0..S-1] for rows >= row_off */
static inline void klu_scatter_sub_sorted_off
(
    double * restrict D_col, const Int * restrict Lir,
    const double * restrict Lxr, double ujk, Int llen, Int row_off
)
{
    Int p = 0 ;
    while (p + 7 < llen)
    {
        Int i0 = Lir [p] - row_off ;
        if (Lir [p + 7] - Lir [p] == 7)
        {
            while (p + 31 < llen && Lir [p + 31] - Lir [p] == 31)
            {
                double * restrict xp = D_col + (Lir [p] - row_off) ;
                const double * restrict lp = Lxr + p ;
                for (Int m = 0 ; m < 32 ; m++)
                    xp [m] -= lp [m] * ujk ;
                p += 32 ;
            }
            while (p + 7 < llen && Lir [p + 7] - Lir [p] == 7)
            {
                double * restrict xp = D_col + (Lir [p] - row_off) ;
                const double * restrict lp = Lxr + p ;
                for (Int m = 0 ; m < 8 ; m++)
                    xp [m] -= lp [m] * ujk ;
                p += 8 ;
            }
            continue ;
        }
        Int i1 = Lir [p + 1] - row_off, i2 = Lir [p + 2] - row_off, i3 = Lir [p + 3] - row_off ;
        Int i4 = Lir [p + 4] - row_off, i5 = Lir [p + 5] - row_off, i6 = Lir [p + 6] - row_off, i7 = Lir [p + 7] - row_off ;
        D_col [i0] -= Lxr [p]     * ujk ;
        D_col [i1] -= Lxr [p + 1] * ujk ;
        D_col [i2] -= Lxr [p + 2] * ujk ;
        D_col [i3] -= Lxr [p + 3] * ujk ;
        D_col [i4] -= Lxr [p + 4] * ujk ;
        D_col [i5] -= Lxr [p + 5] * ujk ;
        D_col [i6] -= Lxr [p + 6] * ujk ;
        D_col [i7] -= Lxr [p + 7] * ujk ;
        p += 8 ;
    }
    for ( ; p < llen ; p++)
    {
        D_col [Lir [p] - row_off] -= Lxr [p] * ujk ;
    }
}

/* UB-free dense/sparse delta scatter into D_col[0..S-1] for rows >= row_off */
static inline void klu_scatter_delta_sorted_off
(
    double * restrict D_col, const Int * restrict Lir,
    const double * restrict Lx_new, const double * restrict Lx_old,
    double u_new, double u_old, Int llen, Int row_off
)
{
    Int p = 0 ;
    while (p + 7 < llen)
    {
        Int i0 = Lir [p] - row_off ;
        if (Lir [p + 7] - Lir [p] == 7)
        {
            while (p + 31 < llen && Lir [p + 31] - Lir [p] == 31)
            {
                double * restrict xp = D_col + (Lir [p] - row_off) ;
                const double * restrict ln = Lx_new + p ;
                const double * restrict lo = Lx_old + p ;
                for (Int m = 0 ; m < 32 ; m++)
                    xp [m] -= (ln [m] * u_new - lo [m] * u_old) ;
                p += 32 ;
            }
            while (p + 7 < llen && Lir [p + 7] - Lir [p] == 7)
            {
                double * restrict xp = D_col + (Lir [p] - row_off) ;
                const double * restrict ln = Lx_new + p ;
                const double * restrict lo = Lx_old + p ;
                for (Int m = 0 ; m < 8 ; m++)
                    xp [m] -= (ln [m] * u_new - lo [m] * u_old) ;
                p += 8 ;
            }
            continue ;
        }
        Int i1 = Lir [p + 1] - row_off, i2 = Lir [p + 2] - row_off, i3 = Lir [p + 3] - row_off ;
        Int i4 = Lir [p + 4] - row_off, i5 = Lir [p + 5] - row_off, i6 = Lir [p + 6] - row_off, i7 = Lir [p + 7] - row_off ;
        D_col [i0] -= (Lx_new [p]     * u_new - Lx_old [p]     * u_old) ;
        D_col [i1] -= (Lx_new [p + 1] * u_new - Lx_old [p + 1] * u_old) ;
        D_col [i2] -= (Lx_new [p + 2] * u_new - Lx_old [p + 2] * u_old) ;
        D_col [i3] -= (Lx_new [p + 3] * u_new - Lx_old [p + 3] * u_old) ;
        D_col [i4] -= (Lx_new [p + 4] * u_new - Lx_old [p + 4] * u_old) ;
        D_col [i5] -= (Lx_new [p + 5] * u_new - Lx_old [p + 5] * u_old) ;
        D_col [i6] -= (Lx_new [p + 6] * u_new - Lx_old [p + 6] * u_old) ;
        D_col [i7] -= (Lx_new [p + 7] * u_new - Lx_old [p + 7] * u_old) ;
        p += 8 ;
    }
    for ( ; p < llen ; p++)
    {
        D_col [Lir [p] - row_off] -= (Lx_new [p] * u_new - Lx_old [p] * u_old) ;
    }
}

/* 16x16 Packed-A SME2 FP64 micro-kernel:
 * C(M x nb, col-major, ldc) -= Apack(m_panels x K x 16) * B_pack(K x 16) */
__arm_locally_streaming __arm_new("za") __attribute__((noinline))
static void klu_sme2_dgemm_packA_contig
(
    double * restrict C, Int ldc,
    const double * restrict Apack,
    const double * restrict B_pack,
    Int M, Int K, Int nb
)
{
    svbool_t pg_n0 = svwhilelt_b64 ((int64_t) 0, (int64_t) nb) ;
    svbool_t pg_n1 = svwhilelt_b64 ((int64_t) 8, (int64_t) nb) ;
    Int n0 = (nb < 8) ? nb : 8 ;
    Int mb = 0 ;

    for (Int i = 0 ; i < M ; i += 16, mb++)
    {
        svbool_t pg_m0 = svwhilelt_b64 ((int64_t) i, (int64_t) M) ;
        svbool_t pg_m1 = svwhilelt_b64 ((int64_t) (i + 8), (int64_t) M) ;
        svzero_za () ;

        const double *ap = Apack + (size_t) mb * (size_t) K * 16u ;
        const double *bp = B_pack ;
        Int k = 0 ;
        for ( ; k + 3 < K ; k += 4)
        {
            svfloat64_t a0 = svld1_f64 (pg_m0, ap) ;      svfloat64_t a1 = svld1_f64 (pg_m1, ap + 8) ;
            svfloat64_t b0 = svld1_f64 (pg_n0, bp) ;      svfloat64_t b1 = svld1_f64 (pg_n1, bp + 8) ;
            svmops_za64_f64_m (0, pg_m0, pg_n0, a0, b0) ; svmops_za64_f64_m (1, pg_m0, pg_n1, a0, b1) ;
            svmops_za64_f64_m (2, pg_m1, pg_n0, a1, b0) ; svmops_za64_f64_m (3, pg_m1, pg_n1, a1, b1) ;

            svfloat64_t a2 = svld1_f64 (pg_m0, ap + 16) ; svfloat64_t a3 = svld1_f64 (pg_m1, ap + 24) ;
            svfloat64_t b2 = svld1_f64 (pg_n0, bp + 16) ; svfloat64_t b3 = svld1_f64 (pg_n1, bp + 24) ;
            svmops_za64_f64_m (0, pg_m0, pg_n0, a2, b2) ; svmops_za64_f64_m (1, pg_m0, pg_n1, a2, b3) ;
            svmops_za64_f64_m (2, pg_m1, pg_n0, a3, b2) ; svmops_za64_f64_m (3, pg_m1, pg_n1, a3, b3) ;

            svfloat64_t a4 = svld1_f64 (pg_m0, ap + 32) ; svfloat64_t a5 = svld1_f64 (pg_m1, ap + 40) ;
            svfloat64_t b4 = svld1_f64 (pg_n0, bp + 32) ; svfloat64_t b5 = svld1_f64 (pg_n1, bp + 40) ;
            svmops_za64_f64_m (0, pg_m0, pg_n0, a4, b4) ; svmops_za64_f64_m (1, pg_m0, pg_n1, a4, b5) ;
            svmops_za64_f64_m (2, pg_m1, pg_n0, a5, b4) ; svmops_za64_f64_m (3, pg_m1, pg_n1, a5, b5) ;

            svfloat64_t a6 = svld1_f64 (pg_m0, ap + 48) ; svfloat64_t a7 = svld1_f64 (pg_m1, ap + 56) ;
            svfloat64_t b6 = svld1_f64 (pg_n0, bp + 48) ; svfloat64_t b7 = svld1_f64 (pg_n1, bp + 56) ;
            svmops_za64_f64_m (0, pg_m0, pg_n0, a6, b6) ; svmops_za64_f64_m (1, pg_m0, pg_n1, a6, b7) ;
            svmops_za64_f64_m (2, pg_m1, pg_n0, a7, b6) ; svmops_za64_f64_m (3, pg_m1, pg_n1, a7, b7) ;
            ap += 64 ; bp += 64 ;
        }
        for ( ; k < K ; k++)
        {
            svfloat64_t a0 = svld1_f64 (pg_m0, ap) ;      svfloat64_t a1 = svld1_f64 (pg_m1, ap + 8) ;
            svfloat64_t b0 = svld1_f64 (pg_n0, bp) ;      svfloat64_t b1 = svld1_f64 (pg_n1, bp + 8) ;
            svmops_za64_f64_m (0, pg_m0, pg_n0, a0, b0) ; svmops_za64_f64_m (1, pg_m0, pg_n1, a0, b1) ;
            svmops_za64_f64_m (2, pg_m1, pg_n0, a1, b0) ; svmops_za64_f64_m (3, pg_m1, pg_n1, a1, b1) ;
            ap += 16 ; bp += 16 ;
        }

        int has_m1 = (i + 8 < M) ;
        for (Int j = 0 ; j < n0 ; j++)
        {
            double *cj = C + (size_t) j * (size_t) ldc + i ;
            svfloat64_t c0 = svld1_f64 (pg_m0, cj) ;
            svfloat64_t z0 = svread_ver_za64_f64_m (svundef_f64 (), pg_m0, 0, (uint32_t) j) ;
            svst1_f64 (pg_m0, cj, svadd_f64_x (pg_m0, c0, z0)) ;
            if (has_m1)
            {
                svfloat64_t c1 = svld1_f64 (pg_m1, cj + 8) ;
                svfloat64_t z2 = svread_ver_za64_f64_m (svundef_f64 (), pg_m1, 2, (uint32_t) j) ;
                svst1_f64 (pg_m1, cj + 8, svadd_f64_x (pg_m1, c1, z2)) ;
            }
        }
        for (Int j = 8 ; j < nb ; j++)
        {
            double *cj = C + (size_t) j * (size_t) ldc + i ;
            svfloat64_t c0 = svld1_f64 (pg_m0, cj) ;
            svfloat64_t z1 = svread_ver_za64_f64_m (svundef_f64 (), pg_m0, 1, (uint32_t) (j - 8)) ;
            svst1_f64 (pg_m0, cj, svadd_f64_x (pg_m0, c0, z1)) ;
            if (has_m1)
            {
                svfloat64_t c1 = svld1_f64 (pg_m1, cj + 8) ;
                svfloat64_t z3 = svread_ver_za64_f64_m (svundef_f64 (), pg_m1, 3, (uint32_t) (j - 8)) ;
                svst1_f64 (pg_m1, cj + 8, svadd_f64_x (pg_m1, c1, z3)) ;
            }
        }
    }
}

/* 16x16 Packed-A SME2 FP64 micro-kernel with indexed destination columns:
 * C_base(:, col_idx[0..nb-1]) -= Apack(m_panels x K x 16) * B_pack(K x 16) */
__arm_locally_streaming __arm_new("za") __attribute__((noinline))
static void klu_sme2_dgemm_packA_indexed
(
    double * restrict C_base, Int ldc,
    const Int * restrict col_idx,
    const double * restrict Apack,
    const double * restrict B_pack,
    Int M, Int K, Int nb
)
{
    svbool_t pg_n0 = svwhilelt_b64 ((int64_t) 0, (int64_t) nb) ;
    svbool_t pg_n1 = svwhilelt_b64 ((int64_t) 8, (int64_t) nb) ;
    Int n0 = (nb < 8) ? nb : 8 ;
    Int mb = 0 ;

    for (Int i = 0 ; i < M ; i += 16, mb++)
    {
        svbool_t pg_m0 = svwhilelt_b64 ((int64_t) i, (int64_t) M) ;
        svbool_t pg_m1 = svwhilelt_b64 ((int64_t) (i + 8), (int64_t) M) ;
        svzero_za () ;

        const double *ap = Apack + (size_t) mb * (size_t) K * 16u ;
        const double *bp = B_pack ;
        Int k = 0 ;
        for ( ; k + 3 < K ; k += 4)
        {
            svfloat64_t a0 = svld1_f64 (pg_m0, ap) ;      svfloat64_t a1 = svld1_f64 (pg_m1, ap + 8) ;
            svfloat64_t b0 = svld1_f64 (pg_n0, bp) ;      svfloat64_t b1 = svld1_f64 (pg_n1, bp + 8) ;
            svmops_za64_f64_m (0, pg_m0, pg_n0, a0, b0) ; svmops_za64_f64_m (1, pg_m0, pg_n1, a0, b1) ;
            svmops_za64_f64_m (2, pg_m1, pg_n0, a1, b0) ; svmops_za64_f64_m (3, pg_m1, pg_n1, a1, b1) ;

            svfloat64_t a2 = svld1_f64 (pg_m0, ap + 16) ; svfloat64_t a3 = svld1_f64 (pg_m1, ap + 24) ;
            svfloat64_t b2 = svld1_f64 (pg_n0, bp + 16) ; svfloat64_t b3 = svld1_f64 (pg_n1, bp + 24) ;
            svmops_za64_f64_m (0, pg_m0, pg_n0, a2, b2) ; svmops_za64_f64_m (1, pg_m0, pg_n1, a2, b3) ;
            svmops_za64_f64_m (2, pg_m1, pg_n0, a3, b2) ; svmops_za64_f64_m (3, pg_m1, pg_n1, a3, b3) ;

            svfloat64_t a4 = svld1_f64 (pg_m0, ap + 32) ; svfloat64_t a5 = svld1_f64 (pg_m1, ap + 40) ;
            svfloat64_t b4 = svld1_f64 (pg_n0, bp + 32) ; svfloat64_t b5 = svld1_f64 (pg_n1, bp + 40) ;
            svmops_za64_f64_m (0, pg_m0, pg_n0, a4, b4) ; svmops_za64_f64_m (1, pg_m0, pg_n1, a4, b5) ;
            svmops_za64_f64_m (2, pg_m1, pg_n0, a5, b4) ; svmops_za64_f64_m (3, pg_m1, pg_n1, a5, b5) ;

            svfloat64_t a6 = svld1_f64 (pg_m0, ap + 48) ; svfloat64_t a7 = svld1_f64 (pg_m1, ap + 56) ;
            svfloat64_t b6 = svld1_f64 (pg_n0, bp + 48) ; svfloat64_t b7 = svld1_f64 (pg_n1, bp + 56) ;
            svmops_za64_f64_m (0, pg_m0, pg_n0, a6, b6) ; svmops_za64_f64_m (1, pg_m0, pg_n1, a6, b7) ;
            svmops_za64_f64_m (2, pg_m1, pg_n0, a7, b6) ; svmops_za64_f64_m (3, pg_m1, pg_n1, a7, b7) ;
            ap += 64 ; bp += 64 ;
        }
        for ( ; k < K ; k++)
        {
            svfloat64_t a0 = svld1_f64 (pg_m0, ap) ;      svfloat64_t a1 = svld1_f64 (pg_m1, ap + 8) ;
            svfloat64_t b0 = svld1_f64 (pg_n0, bp) ;      svfloat64_t b1 = svld1_f64 (pg_n1, bp + 8) ;
            svmops_za64_f64_m (0, pg_m0, pg_n0, a0, b0) ; svmops_za64_f64_m (1, pg_m0, pg_n1, a0, b1) ;
            svmops_za64_f64_m (2, pg_m1, pg_n0, a1, b0) ; svmops_za64_f64_m (3, pg_m1, pg_n1, a1, b1) ;
            ap += 16 ; bp += 16 ;
        }

        int has_m1 = (i + 8 < M) ;
        for (Int j = 0 ; j < n0 ; j++)
        {
            double *cj = C_base + (size_t) col_idx [j] * (size_t) ldc + i ;
            svfloat64_t c0 = svld1_f64 (pg_m0, cj) ;
            svfloat64_t z0 = svread_ver_za64_f64_m (svundef_f64 (), pg_m0, 0, (uint32_t) j) ;
            svst1_f64 (pg_m0, cj, svadd_f64_x (pg_m0, c0, z0)) ;
            if (has_m1)
            {
                svfloat64_t c1 = svld1_f64 (pg_m1, cj + 8) ;
                svfloat64_t z2 = svread_ver_za64_f64_m (svundef_f64 (), pg_m1, 2, (uint32_t) j) ;
                svst1_f64 (pg_m1, cj + 8, svadd_f64_x (pg_m1, c1, z2)) ;
            }
        }
        for (Int j = 8 ; j < nb ; j++)
        {
            double *cj = C_base + (size_t) col_idx [j] * (size_t) ldc + i ;
            svfloat64_t c0 = svld1_f64 (pg_m0, cj) ;
            svfloat64_t z1 = svread_ver_za64_f64_m (svundef_f64 (), pg_m0, 1, (uint32_t) (j - 8)) ;
            svst1_f64 (pg_m0, cj, svadd_f64_x (pg_m0, c0, z1)) ;
            if (has_m1)
            {
                svfloat64_t c1 = svld1_f64 (pg_m1, cj + 8) ;
                svfloat64_t z3 = svread_ver_za64_f64_m (svundef_f64 (), pg_m1, 3, (uint32_t) (j - 8)) ;
                svst1_f64 (pg_m1, cj + 8, svadd_f64_x (pg_m1, c1, z3)) ;
            }
        }
    }
}

/* NEON-vectorized unpivoted LU on a narrow panel D(:, kb0..kb0+kb-1) */
static inline void klu_sme2_panel_lu_neon
(
    double * restrict D, Int S, Int kb0, Int kb, Int k1, Int k_d,
    int halt_if_sing, volatile int *abort_sing_p, Int *min_sing_col_p, int *has_nan_p,
    Int *panel_abort_p
)
{
    for (Int j = 0 ; j < kb ; j++)
    {
        Int col = kb0 + j ;
        double * restrict dc = D + (size_t) col * (size_t) S ;
        double piv = dc [col] ;
        if (piv == 0.0)
        {
            Int gcol = k1 + k_d + col ;
            if (gcol < *min_sing_col_p) *min_sing_col_p = gcol ;
            __atomic_store_n (has_nan_p, 1, __ATOMIC_RELAXED) ;
            if (halt_if_sing)
            {
                __atomic_store_n (abort_sing_p, 1, __ATOMIC_RELAXED) ;
                *panel_abort_p = 1 ;
                return ;
            }
            continue ;
        }
        if (SCALAR_IS_NAN (piv))
        {
            __atomic_store_n (has_nan_p, 1, __ATOMIC_RELAXED) ;
        }
        double inv_piv = 1.0 / piv ;
        float64x2_t vinv = vdupq_n_f64 (inv_piv) ;
        Int i = col + 1 ;
        for ( ; i + 3 < S ; i += 4)
        {
            vst1q_f64 (dc + i,     vmulq_f64 (vld1q_f64 (dc + i),     vinv)) ;
            vst1q_f64 (dc + i + 2, vmulq_f64 (vld1q_f64 (dc + i + 2), vinv)) ;
        }
        for ( ; i < S ; i++) dc [i] *= inv_piv ;

        for (Int j2 = j + 1 ; j2 < kb ; j2++)
        {
            double * restrict dc2 = D + (size_t) (kb0 + j2) * (size_t) S ;
            double u = dc2 [col] ;
            if (u == 0.0) continue ;
            float64x2_t vu = vdupq_n_f64 (u) ;
            Int r = col + 1 ;
            for ( ; r + 7 < S ; r += 8)
            {
                vst1q_f64 (dc2 + r,     vfmsq_f64 (vld1q_f64 (dc2 + r),     vld1q_f64 (dc + r),     vu)) ;
                vst1q_f64 (dc2 + r + 2, vfmsq_f64 (vld1q_f64 (dc2 + r + 2), vld1q_f64 (dc + r + 2), vu)) ;
                vst1q_f64 (dc2 + r + 4, vfmsq_f64 (vld1q_f64 (dc2 + r + 4), vld1q_f64 (dc + r + 4), vu)) ;
                vst1q_f64 (dc2 + r + 6, vfmsq_f64 (vld1q_f64 (dc2 + r + 6), vld1q_f64 (dc + r + 6), vu)) ;
            }
            for ( ; r < S ; r++) dc2 [r] -= dc [r] * u ;
        }
    }
}

/* Detect and pre-allocate dense / semi-dense trailing block S x S for a giant separator */
static KLUDenseTailSME2 *klu_sme2_dense_tail_build
(
    Unit *LU, const Int *Lip, const Int *Llen, const Int *Uip, const Int *Ulen,
    Int nk, Int n_sep, const Int *sep_cols, int all_sorted, int max_threads
)
{
    if (!all_sorted || n_sep < KLU_SME2_MIN_TAIL || getenv ("NGSPICE_NO_APPLE_SME2_KLU") != NULL)
        return NULL ;

    /* 1. Find maximal trailing consecutive columns with >= 50% per-column L density
     *    and >= 75% cumulative lower-triangle density (capped at KLU_SME2_MAX_TAIL). */
    Int S = 0 ;
    long long cum_l_nnz = 0 ;
    Int best_S = 0 ;
    for (Int si = n_sep - 1 ; si >= 0 && S < KLU_SME2_MAX_TAIL ; si--)
    {
        Int k = sep_cols [si] ;
        Int expected_k = nk - 1 - S ;
        if (k != expected_k) break ;
        Int rem = nk - 1 - k ;
        Int ll = Llen [k] ;
        if (rem > 0 && ll * 2 < rem) break ;
        cum_l_nnz += ll ;
        S++ ;
        if (S >= KLU_SME2_MIN_TAIL)
        {
            long long tri = (long long) S * (long long) (S - 1) / 2LL ;
            if (tri > 0 && cum_l_nnz * 100LL >= tri * 75LL)
                best_S = S ;
        }
    }
    S = best_S ;
    if (S < KLU_SME2_MIN_TAIL) return NULL ;

    Int k_d = nk - S ;
    Int si_start = n_sep - S ;

    /* 2. Verify Ui is partitioned cleanly (all < k_d before all >= k_d) and U_22 >= 75% dense */
    Int *u_ext_len = (Int *) malloc ((size_t) S * sizeof (Int)) ;
    if (u_ext_len == NULL) return NULL ;

    long long cum_u_nnz = 0 ;
    for (Int c = 0 ; c < S ; c++)
    {
        Int k = k_d + c ;
        Int *Ui, ulen ;
        double *Ux ;
        GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
        (void) Ux ;
        Int split = ulen ;
        for (Int up = 0 ; up < ulen ; up++)
        {
            if (Ui [up] >= k_d) { split = up ; break ; }
        }
        for (Int up = split ; up < ulen ; up++)
        {
            if (Ui [up] < k_d || Ui [up] >= k)
            {
                free (u_ext_len) ;
                return NULL ;
            }
        }
        u_ext_len [c] = split ;
        cum_u_nnz += (ulen - split) ;
    }
    {
        long long tri = (long long) S * (long long) (S - 1) / 2LL ;
        if (tri > 0 && cum_u_nnz * 100LL < tri * 75LL)
        {
            free (u_ext_len) ;
            return NULL ;
        }
    }

    KLUDenseTailSME2 *dt = (KLUDenseTailSME2 *) calloc (1, sizeof (KLUDenseTailSME2)) ;
    if (dt == NULL) { free (u_ext_len) ; return NULL ; }
    dt->S = S ;
    dt->k_d = k_d ;
    dt->si_start = si_start ;
    dt->u_ext_len = u_ext_len ;

    /* 3. Compute exact L_11 / L_21 split for every column j < k_d, and find heavy GEMM columns */
    dt->j_c21_split  = (Int *) malloc ((size_t) (k_d > 0 ? k_d : 1) * sizeof (Int)) ;
    dt->heavy_j_slot = (Int *) malloc ((size_t) (k_d > 0 ? k_d : 1) * sizeof (Int)) ;
    Int *deg_u12     = (Int *) calloc ((size_t) (k_d > 0 ? k_d : 1), sizeof (Int)) ;
    if (!dt->j_c21_split || !dt->heavy_j_slot || !deg_u12)
    {
        free (deg_u12) ;
        klu_sme2_dense_tail_free (dt) ;
        return NULL ;
    }

    for (Int c = 0 ; c < S ; c++)
    {
        Int k = k_d + c ;
        Int *Ui, ulen ;
        double *Ux ;
        GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
        (void) Ux ; (void) ulen ;
        Int u_ext = u_ext_len [c] ;
        for (Int up = 0 ; up < u_ext ; up++)
            deg_u12 [Ui [up]]++ ;
    }

    /* Outer-product density gate: offload col j < k_d to SME2 GEMM iff its
     * L21(:,j) * U12(j,:) outer product is >= 5% dense (measured break-even vs NEON scatter) */
    long long s2 = (long long) S * (long long) S ;
    Int min_dim = (S / 6 > 64) ? (S / 6) : 64 ;
    Int K_heavy = 0 ;
    for (Int j = 0 ; j < k_d ; j++)
    {
        Int *Li_j, ll_j ;
        double *Lx_j ;
        GET_POINTER (LU, Lip, Llen, Li_j, Lx_j, j, ll_j) ;
        (void) Lx_j ;
        Int lo = 0, hi = ll_j ;
        while (lo < hi)
        {
            Int mid = lo + ((hi - lo) >> 1) ;
            if (Li_j [mid] < k_d) lo = mid + 1 ;
            else hi = mid ;
        }
        dt->j_c21_split [j] = lo ;
        Int c21 = ll_j - lo ;
        if (c21 >= min_dim && deg_u12 [j] >= min_dim &&
            (long long) c21 * (long long) deg_u12 [j] * 20LL >= s2)
            dt->heavy_j_slot [j] = K_heavy++ ;
        else
            dt->heavy_j_slot [j] = -1 ;
    }
    free (deg_u12) ;

    dt->K_heavy = K_heavy ;
    dt->heavy_j_list = (Int *) malloc ((size_t) (K_heavy > 0 ? K_heavy : 1) * sizeof (Int)) ;
    dt->dl_list      = (Int *) malloc ((size_t) (K_heavy > 0 ? K_heavy : 1) * sizeof (Int)) ;
    dt->du_h_dirty   = (uint8_t *) calloc ((size_t) (K_heavy > 0 ? K_heavy : 1), sizeof (uint8_t)) ;
    dt->du_h_list    = (Int *) malloc ((size_t) (K_heavy > 0 ? K_heavy : 1) * sizeof (Int)) ;
    dt->du_c_dirty   = (uint8_t *) calloc ((size_t) S, sizeof (uint8_t)) ;
    dt->du_c_list    = (Int *) malloc ((size_t) S * sizeof (Int)) ;
    if (!dt->heavy_j_list || !dt->dl_list || !dt->du_h_dirty || !dt->du_h_list ||
        !dt->du_c_dirty || !dt->du_c_list)
    {
        klu_sme2_dense_tail_free (dt) ;
        return NULL ;
    }
    for (Int j = 0 ; j < k_d ; j++)
    {
        Int sl = dt->heavy_j_slot [j] ;
        if (sl >= 0) dt->heavy_j_list [sl] = j ;
    }

    int mt = (max_threads > 0) ? max_threads : 1 ;
    size_t m_panels = (size_t) ((S + 15) / 16) ;
    dt->D          = (double *) klu_sme2_alloc64 ((size_t) S * (size_t) S * sizeof (double)) ;
    dt->D_prev     = (double *) klu_sme2_alloc64 ((size_t) S * (size_t) S * sizeof (double)) ;
    dt->Apack      = (double *) klu_sme2_alloc64 (m_panels * (size_t) KLU_SME2_KC * 16u * sizeof (double)) ;
    dt->U12_heavy  = (K_heavy > 0)
                     ? (double *) klu_sme2_alloc64 ((size_t) K_heavy * (size_t) S * sizeof (double))
                     : NULL ;
    dt->dU_heavy   = (K_heavy > 0)
                     ? (double *) klu_sme2_alloc64 ((size_t) K_heavy * (size_t) S * sizeof (double))
                     : NULL ;
    dt->B_pack_all = (double *) klu_sme2_alloc64 ((size_t) mt * (size_t) KLU_SME2_KC * 16u * sizeof (double)) ;

    if (!dt->D || !dt->D_prev || !dt->Apack ||
        (K_heavy > 0 && (!dt->U12_heavy || !dt->dU_heavy)) || !dt->B_pack_all)
    {
        klu_sme2_dense_tail_free (dt) ;
        return NULL ;
    }
    if (dt->dU_heavy != NULL)
        memset (dt->dU_heavy, 0, (size_t) K_heavy * (size_t) S * sizeof (double)) ;

    return dt ;
}

/* Execute exact/incremental dense trailing block refactor (2B-1..2B-4) INSIDE caller's #pragma omp parallel */
static void klu_sme2_dense_tail_exec_omp
(
    KLUDenseTailSME2 *dt, int tid, int eff_threads,
    Int k1, Int nk, Unit *LU,
    const Int *Lip, const Int *Llen, const Int *Uip, const Int *Ulen,
    const Int * restrict ref_blk_col, const Int * restrict ref_blk_p, const Int * restrict ref_blk_row,
    const Int * restrict Ai, const double * restrict Az_eff, const double * restrict invRs,
    int scale_pos, double * restrict Udiag, double * restrict ref_inv_udiag,
    int use_inc_d, double lx_rel,
    const double * restrict lx_prev_arr, const size_t * restrict loff_arr,
    const uint8_t * restrict a_dirty_b,
    unsigned char * restrict col_dirty, Int * restrict L_first_dirty_row_blk,
    double * restrict sep_Ux_prev, const size_t * restrict sep_ux_off,
    double * restrict sep_A_prev, const size_t * restrict sep_a_off,
    uint32_t * restrict sep_done, uint32_t cur_epoch,
    double * restrict Xr,
    int halt_if_sing, volatile int *abort_sing_p, Int *min_sing_col_p, int *has_nan_p
)
{
    const Int S        = dt->S ;
    const Int k_d      = dt->k_d ;
    const Int si_start = dt->si_start ;
    const Int K_heavy  = dt->K_heavy ;
    const Int * restrict u_ext_len    = dt->u_ext_len ;
    const Int * restrict j_c21_split  = dt->j_c21_split ;
    const Int * restrict heavy_j_slot = dt->heavy_j_slot ;
    const Int * restrict heavy_j_list = dt->heavy_j_list ;
    double * restrict D         = dt->D ;
    double * restrict D_prev    = dt->D_prev ;
    double * restrict Apack     = dt->Apack ;
    double * restrict U12_heavy = dt->U12_heavy ;
    double * restrict dU_heavy  = dt->dU_heavy ;
    double * restrict Bp        = dt->B_pack_all + (size_t) tid * (size_t) KLU_SME2_KC * 16u ;

    int lc = ngspice_apple_large_cores () ;
    int large_t = eff_threads ;
    if (lc > 0 && large_t > lc) large_t = lc ;
    if (large_t < 1) large_t = 1 ;

    double t_s0 = (tid == 0) ? omp_get_wtime () : 0.0 ;

    /* Decide full vs incremental Schur-complement D update */
    #pragma omp single
    {
        int can_inc = (use_inc_d && dt->d_prev_valid && dt->d_inc_streak < KLU_SME2_INC_MAX_STREAK &&
                       lx_prev_arr != NULL && loff_arr != NULL &&
                       sep_Ux_prev != NULL && sep_ux_off != NULL &&
                       sep_A_prev != NULL && sep_a_off != NULL &&
                       a_dirty_b != NULL && col_dirty != NULL) ? 1 : 0 ;
        Int k_dl = 0 ;
        if (can_inc && K_heavy > 0)
        {
            for (Int h = 0 ; h < K_heavy ; h++)
            {
                if ((col_dirty [heavy_j_list [h]] & 1u) != 0)
                    dt->dl_list [k_dl++] = h ;
            }
            if (k_dl * 10 > K_heavy * 7)
                can_inc = 0 ;
        }
        dt->cur_do_inc = can_inc ;
        dt->cur_K_dl = k_dl ;
        dt->cur_K_du = 0 ;
        dt->cur_N_du = 0 ;
    }
    /* Implicit barrier */

    int do_inc = dt->cur_do_inc ;
    int use_lx_eff_full = (use_inc_d && lx_prev_arr != NULL && loff_arr != NULL && col_dirty != NULL) ? 1 : 0 ;
    Int n_mb_S = (S + 15) / 16 ;

    double t_s1 = 0.0 ;
    if (!do_inc)
    {
        /* ------------------------------------------------------------------ */
        /* Step 2B-1 (Full): L_11 \ A_12 + sparse L_21 scatter into D_prev    */
        /* ------------------------------------------------------------------ */
        #pragma omp for schedule(dynamic, 8)
        for (Int c = 0 ; c < S ; c++)
        {
            Int k = k_d + c ;
            double * restrict dc = D_prev + (size_t) c * (size_t) S ;
            memset (dc, 0, (size_t) S * sizeof (double)) ;
            double * restrict u12_c = (K_heavy > 0) ? (U12_heavy + (size_t) c * (size_t) K_heavy) : NULL ;
            if (u12_c != NULL)
                memset (u12_c, 0, (size_t) K_heavy * sizeof (double)) ;

            Int t0 = ref_blk_col [k1 + k], t1 = ref_blk_col [k1 + k + 1] ;
            double * restrict ap_k = (sep_A_prev != NULL && sep_a_off != NULL)
                                     ? (sep_A_prev + sep_a_off [si_start + c]) : NULL ;
            if (scale_pos)
            {
                for (Int t = t0, ai = 0 ; t < t1 ; t++, ai++)
                {
                    Int idx = ref_blk_p [t] ;
                    Int row = ref_blk_row [t] ;
                    double val = Az_eff [idx] * invRs [Ai [idx]] ;
                    if (ap_k != NULL) ap_k [ai] = val ;
                    if (row < k_d) Xr [row] = val ;
                    else           dc [row - k_d] = val ;
                }
            }
            else
            {
                for (Int t = t0, ai = 0 ; t < t1 ; t++, ai++)
                {
                    Int row = ref_blk_row [t] ;
                    double val = Az_eff [ref_blk_p [t]] ;
                    if (ap_k != NULL) ap_k [ai] = val ;
                    if (row < k_d) Xr [row] = val ;
                    else           dc [row - k_d] = val ;
                }
            }

            Int *Ui, ulen ;
            double *Ux ;
            GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
            (void) ulen ;
            Int u_ext = u_ext_len [c] ;

            for (Int up = 0 ; up < u_ext ; up++)
            {
                Int j = Ui [up] ;
                double ujk = Xr [j] ;
                Xr [j] = 0.0 ;
                Ux [up] = ujk ;
                if (ujk == 0.0) continue ;

                Int *Li_j, ll_j ;
                double *Lx_j ;
                GET_POINTER (LU, Lip, Llen, Li_j, Lx_j, j, ll_j) ;
                const double *Lx_eff = (!use_lx_eff_full || (col_dirty [j] & 1u) != 0)
                                       ? Lx_j : (lx_prev_arr + loff_arr [k1 + j]) ;
                Int p_sp = j_c21_split [j] ;
                if (p_sp > 0)
                {
                    klu_scatter_sub_sorted (Xr, Li_j, Lx_eff, ujk, p_sp) ;
                }
                if (p_sp < ll_j)
                {
                    Int hslot = heavy_j_slot [j] ;
                    if (hslot >= 0)
                    {
                        u12_c [hslot] = ujk ;
                    }
                    else
                    {
                        klu_scatter_sub_sorted_off (dc, Li_j + p_sp, Lx_eff + p_sp, ujk, ll_j - p_sp, k_d) ;
                    }
                }
            }
        }
        /* Implicit barrier */
        t_s1 = (tid == 0) ? omp_get_wtime () : 0.0 ;

        /* ------------------------------------------------------------------ */
        /* Step 2B-2 (Full): Packed-A SME2 GEMM D_prev -= L21_heavy * U12     */
        /* ------------------------------------------------------------------ */
        for (Int k0 = 0 ; k0 < K_heavy ; k0 += KLU_SME2_KC)
        {
            Int kb = (k0 + KLU_SME2_KC <= K_heavy) ? KLU_SME2_KC : (K_heavy - k0) ;

            #pragma omp for schedule(static)
            for (Int mb = 0 ; mb < n_mb_S ; mb++)
                memset (Apack + (size_t) mb * (size_t) kb * 16u, 0, (size_t) kb * 16u * sizeof (double)) ;

            #pragma omp for schedule(static)
            for (Int kk = 0 ; kk < kb ; kk++)
            {
                Int j = heavy_j_list [k0 + kk] ;
                Int *Li_j, ll_j ;
                double *Lx_j ;
                GET_POINTER (LU, Lip, Llen, Li_j, Lx_j, j, ll_j) ;
                const double *Lx_eff = (!use_lx_eff_full || (col_dirty [j] & 1u) != 0)
                                       ? Lx_j : (lx_prev_arr + loff_arr [k1 + j]) ;
                size_t k_off = (size_t) kk * 16u ;
                size_t mb_stride = (size_t) kb * 16u ;
                for (Int p = j_c21_split [j] ; p < ll_j ; p++)
                {
                    Int r = Li_j [p] - k_d ;
                    Apack [(size_t) (r >> 4) * mb_stride + k_off + (r & 15)] = Lx_eff [p] ;
                }
            }

            #pragma omp single
            {
                dt->panel_cursor = 0 ;
            }

            /* Run SME2 GEMM on large cores (Super + P) to avoid E-core barrier wakeups */
            if (tid < large_t)
            {
                Int n_panels = (S + 15) / 16 ;
                for (;;)
                {
                    Int p = __atomic_fetch_add (&dt->panel_cursor, 1, __ATOMIC_RELAXED) ;
                    if (p >= n_panels) break ;
                    Int j0 = p * 16 ;
                    Int nb = (j0 + 16 <= S) ? 16 : (S - j0) ;
                    for (Int kk = 0 ; kk < kb ; kk++)
                    {
                        double *b_row = Bp + (size_t) kk * 16u ;
                        for (Int jj = 0 ; jj < nb ; jj++)
                            b_row [jj] = U12_heavy [(size_t) (j0 + jj) * (size_t) K_heavy + (k0 + kk)] ;
                        for (Int jj = nb ; jj < 16 ; jj++)
                            b_row [jj] = 0.0 ;
                    }
                    klu_sme2_dgemm_packA_contig (D_prev + (size_t) j0 * (size_t) S, S,
                                                 Apack, Bp, S, kb, nb) ;
                }
            }
            #pragma omp barrier
        }
        #pragma omp single
        {
            dt->d_prev_valid = 1 ;
            dt->d_inc_streak = 0 ;
        }
    }
    else
    {
        /* ------------------------------------------------------------------ */
        /* Step 2B-1 (Incremental): Delta L_11 + Delta A + Delta sparse L_21  */
        /* ------------------------------------------------------------------ */
        uint8_t * restrict du_h_dirty = dt->du_h_dirty ;
        uint8_t * restrict du_c_dirty = dt->du_c_dirty ;

        #pragma omp for schedule(dynamic, 8)
        for (Int c = 0 ; c < S ; c++)
        {
            Int k = k_d + c ;
            double * restrict dc = D_prev + (size_t) c * (size_t) S ;
            double * restrict u12_c = (K_heavy > 0) ? (U12_heavy + (size_t) c * (size_t) K_heavy) : NULL ;
            double * restrict du12_c = (K_heavy > 0) ? (dU_heavy + (size_t) c * (size_t) K_heavy) : NULL ;
            double * restrict Ux_prev_k = sep_Ux_prev + sep_ux_off [si_start + c] ;
            double ux_zero_tol = 1.0e-10 * fabs (Udiag [k1 + k]) ;
            uint8_t c_has_du = 0 ;

            if (a_dirty_b [k])
            {
                Int t0 = ref_blk_col [k1 + k], t1 = ref_blk_col [k1 + k + 1] ;
                double * restrict ap_k = sep_A_prev + sep_a_off [si_start + c] ;
                if (scale_pos)
                {
                    for (Int t = t0, ai = 0 ; t < t1 ; t++, ai++)
                    {
                        Int idx = ref_blk_p [t] ;
                        double nv = Az_eff [idx] * invRs [Ai [idx]] ;
                        double da = nv - ap_k [ai] ;
                        if (da != 0.0)
                        {
                            ap_k [ai] = nv ;
                            Int row = ref_blk_row [t] ;
                            if (row < k_d) Xr [row] += da ;
                            else           dc [row - k_d] += da ;
                        }
                    }
                }
                else
                {
                    for (Int t = t0, ai = 0 ; t < t1 ; t++, ai++)
                    {
                        double nv = Az_eff [ref_blk_p [t]] ;
                        double da = nv - ap_k [ai] ;
                        if (da != 0.0)
                        {
                            ap_k [ai] = nv ;
                            Int row = ref_blk_row [t] ;
                            if (row < k_d) Xr [row] += da ;
                            else           dc [row - k_d] += da ;
                        }
                    }
                }
            }

            Int *Ui, ulen ;
            double *Ux ;
            GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
            (void) ulen ;
            Int u_ext = u_ext_len [c] ;

            for (Int up = 0 ; up < u_ext ; up++)
            {
                Int j = Ui [up] ;
                double du = Xr [j] ;
                unsigned char dj = col_dirty [j] & 1u ;
                if ((dj == 0) & (du == 0.0)) continue ;
                Xr [j] = 0.0 ;
                double u_true = Ux [up] + du ;
                if (du != 0.0) Ux [up] = u_true ;
                double u_old = Ux_prev_k [up] ;

                if (dj == 0)
                {
                    double du_scat = u_true - u_old ;
                    if (fabs (du_scat) <= lx_rel * fabs (u_old) + ux_zero_tol)
                        continue ;
                    Ux_prev_k [up] = u_true ;
                    Int *Li_j, ll_j ;
                    double *Lx_dummy ;
                    GET_POINTER (LU, Lip, Llen, Li_j, Lx_dummy, j, ll_j) ;
                    (void) Lx_dummy ;
                    const double *Lx_prev_j = lx_prev_arr + loff_arr [k1 + j] ;
                    Int p_sp = j_c21_split [j] ;
                    if (p_sp > 0)
                    {
                        klu_scatter_sub_sorted (Xr, Li_j, Lx_prev_j, du_scat, p_sp) ;
                    }
                    if (p_sp < ll_j)
                    {
                        Int hslot = heavy_j_slot [j] ;
                        if (hslot >= 0)
                        {
                            u12_c [hslot] = u_true ;
                            du12_c [hslot] = du_scat ;
                            c_has_du = 1 ;
                            if (!du_h_dirty [hslot])
                                __atomic_store_n (&du_h_dirty [hslot], 1, __ATOMIC_RELAXED) ;
                        }
                        else
                        {
                            klu_scatter_sub_sorted_off (dc, Li_j + p_sp, Lx_prev_j + p_sp, du_scat, ll_j - p_sp, k_d) ;
                        }
                    }
                }
                else
                {
                    Ux_prev_k [up] = u_true ;
                    if (u_true != 0.0 || u_old != 0.0)
                    {
                        Int *Li_j, ll_j ;
                        double *Lx_j ;
                        GET_POINTER (LU, Lip, Llen, Li_j, Lx_j, j, ll_j) ;
                        const double *Lx_prev_j = lx_prev_arr + loff_arr [k1 + j] ;
                        Int p_sp = j_c21_split [j] ;
                        if (p_sp > 0)
                        {
                            klu_scatter_delta_sorted (Xr, Li_j, Lx_j, Lx_prev_j, u_true, u_old, p_sp) ;
                        }
                        if (p_sp < ll_j)
                        {
                            Int hslot = heavy_j_slot [j] ;
                            if (hslot >= 0)
                            {
                                u12_c [hslot] = u_true ;
                                double du_scat = u_true - u_old ;
                                if (du_scat != 0.0)
                                {
                                    du12_c [hslot] = du_scat ;
                                    c_has_du = 1 ;
                                    if (!du_h_dirty [hslot])
                                        __atomic_store_n (&du_h_dirty [hslot], 1, __ATOMIC_RELAXED) ;
                                }
                            }
                            else
                            {
                                klu_scatter_delta_sorted_off (dc, Li_j + p_sp, Lx_j + p_sp, Lx_prev_j + p_sp,
                                                              u_true, u_old, ll_j - p_sp, k_d) ;
                            }
                        }
                    }
                }
            }
            du_c_dirty [c] = c_has_du ;
        }
        /* Implicit barrier */
        t_s1 = (tid == 0) ? omp_get_wtime () : 0.0 ;

        /* ------------------------------------------------------------------ */
        /* Step 2B-2 (Incremental):                                           */
        /*   GEMM 1: D_prev -= dL_21(dl_list) * U12_heavy(dl_list, :)         */
        /*   GEMM 2: D_prev(:, du_c) -= L_21_prev(du_h) * dU_heavy(du_h,du_c) */
        /* ------------------------------------------------------------------ */
        Int K_dl = dt->cur_K_dl ;
        for (Int k0 = 0 ; k0 < K_dl ; k0 += KLU_SME2_KC)
        {
            Int kb = (k0 + KLU_SME2_KC <= K_dl) ? KLU_SME2_KC : (K_dl - k0) ;

            #pragma omp for schedule(static)
            for (Int mb = 0 ; mb < n_mb_S ; mb++)
                memset (Apack + (size_t) mb * (size_t) kb * 16u, 0, (size_t) kb * 16u * sizeof (double)) ;

            #pragma omp for schedule(static)
            for (Int kk = 0 ; kk < kb ; kk++)
            {
                Int h = dt->dl_list [k0 + kk] ;
                Int j = heavy_j_list [h] ;
                Int *Li_j, ll_j ;
                double *Lx_j ;
                GET_POINTER (LU, Lip, Llen, Li_j, Lx_j, j, ll_j) ;
                const double *Lx_prev_j = lx_prev_arr + loff_arr [k1 + j] ;
                size_t k_off = (size_t) kk * 16u ;
                size_t mb_stride = (size_t) kb * 16u ;
                for (Int p = j_c21_split [j] ; p < ll_j ; p++)
                {
                    Int r = Li_j [p] - k_d ;
                    Apack [(size_t) (r >> 4) * mb_stride + k_off + (r & 15)] = Lx_j [p] - Lx_prev_j [p] ;
                }
            }

            #pragma omp single
            {
                dt->panel_cursor = 0 ;
            }

            if (tid < large_t)
            {
                Int n_panels = (S + 15) / 16 ;
                for (;;)
                {
                    Int p = __atomic_fetch_add (&dt->panel_cursor, 1, __ATOMIC_RELAXED) ;
                    if (p >= n_panels) break ;
                    Int j0 = p * 16 ;
                    Int nb = (j0 + 16 <= S) ? 16 : (S - j0) ;
                    for (Int kk = 0 ; kk < kb ; kk++)
                    {
                        Int h = dt->dl_list [k0 + kk] ;
                        double *b_row = Bp + (size_t) kk * 16u ;
                        for (Int jj = 0 ; jj < nb ; jj++)
                            b_row [jj] = U12_heavy [(size_t) (j0 + jj) * (size_t) K_heavy + h] ;
                        for (Int jj = nb ; jj < 16 ; jj++)
                            b_row [jj] = 0.0 ;
                    }
                    klu_sme2_dgemm_packA_contig (D_prev + (size_t) j0 * (size_t) S, S,
                                                 Apack, Bp, S, kb, nb) ;
                }
            }
            #pragma omp barrier
        }

        #pragma omp single
        {
            Int k_du = 0, n_du = 0 ;
            for (Int h = 0 ; h < K_heavy ; h++)
            {
                if (du_h_dirty [h])
                {
                    du_h_dirty [h] = 0 ;
                    dt->du_h_list [k_du++] = h ;
                }
            }
            for (Int c = 0 ; c < S ; c++)
            {
                if (du_c_dirty [c])
                {
                    du_c_dirty [c] = 0 ;
                    dt->du_c_list [n_du++] = c ;
                }
            }
            dt->cur_K_du = k_du ;
            dt->cur_N_du = n_du ;
            dt->d_inc_streak++ ;
        }
        /* Implicit barrier */

        Int K_du = dt->cur_K_du ;
        Int N_du = dt->cur_N_du ;
        if (K_du > 0 && N_du > 0)
        {
            const Int * restrict du_h_list = dt->du_h_list ;
            const Int * restrict du_c_list = dt->du_c_list ;
            for (Int k0 = 0 ; k0 < K_du ; k0 += KLU_SME2_KC)
            {
                Int kb = (k0 + KLU_SME2_KC <= K_du) ? KLU_SME2_KC : (K_du - k0) ;

                #pragma omp for schedule(static)
                for (Int mb = 0 ; mb < n_mb_S ; mb++)
                    memset (Apack + (size_t) mb * (size_t) kb * 16u, 0, (size_t) kb * 16u * sizeof (double)) ;

                #pragma omp for schedule(static)
                for (Int kk = 0 ; kk < kb ; kk++)
                {
                    Int h = du_h_list [k0 + kk] ;
                    Int j = heavy_j_list [h] ;
                    Int *Li_j, ll_j ;
                    double *Lx_dummy ;
                    GET_POINTER (LU, Lip, Llen, Li_j, Lx_dummy, j, ll_j) ;
                    (void) Lx_dummy ;
                    const double *Lx_prev_j = lx_prev_arr + loff_arr [k1 + j] ;
                    size_t k_off = (size_t) kk * 16u ;
                    size_t mb_stride = (size_t) kb * 16u ;
                    for (Int p = j_c21_split [j] ; p < ll_j ; p++)
                    {
                        Int r = Li_j [p] - k_d ;
                        Apack [(size_t) (r >> 4) * mb_stride + k_off + (r & 15)] = Lx_prev_j [p] ;
                    }
                }

                #pragma omp single
                {
                    dt->panel_cursor = 0 ;
                }

                if (tid < large_t)
                {
                    Int n_panels = (N_du + 15) / 16 ;
                    for (;;)
                    {
                        Int p = __atomic_fetch_add (&dt->panel_cursor, 1, __ATOMIC_RELAXED) ;
                        if (p >= n_panels) break ;
                        Int j0 = p * 16 ;
                        Int nb = (j0 + 16 <= N_du) ? 16 : (N_du - j0) ;
                        for (Int kk = 0 ; kk < kb ; kk++)
                        {
                            Int h = du_h_list [k0 + kk] ;
                            double *b_row = Bp + (size_t) kk * 16u ;
                            for (Int jj = 0 ; jj < nb ; jj++)
                                b_row [jj] = dU_heavy [(size_t) du_c_list [j0 + jj] * (size_t) K_heavy + h] ;
                            for (Int jj = nb ; jj < 16 ; jj++)
                                b_row [jj] = 0.0 ;
                        }
                        klu_sme2_dgemm_packA_indexed (D_prev, S, du_c_list + j0,
                                                      Apack, Bp, S, kb, nb) ;
                    }
                }
                #pragma omp barrier
            }

            /* Restore zeroed dU_heavy invariant on touched columns */
            #pragma omp for schedule(static)
            for (Int i = 0 ; i < N_du ; i++)
            {
                Int c = du_c_list [i] ;
                memset (dU_heavy + (size_t) c * (size_t) K_heavy, 0, (size_t) K_heavy * sizeof (double)) ;
            }
        }
    }

    /* Copy D_prev -> D in parallel before in-place LU overwrites D */
    #pragma omp for schedule(static)
    for (Int c = 0 ; c < S ; c++)
        memcpy (D + (size_t) c * (size_t) S, D_prev + (size_t) c * (size_t) S, (size_t) S * sizeof (double)) ;

    /* ---------------------------------------------------------------------- */
    /* Step 2B-3: Exact non-pivoting blocked dense LU of D(S x S) via SME2    */
    /* ---------------------------------------------------------------------- */
    double t_s2 = (tid == 0) ? omp_get_wtime () : 0.0 ;
    #pragma omp single
    {
        dt->panel_abort = 0 ;
    }

    for (Int kb0 = 0 ; kb0 < S ; kb0 += KLU_SME2_LU_NB)
    {
        Int kb = (kb0 + KLU_SME2_LU_NB <= S) ? KLU_SME2_LU_NB : (S - kb0) ;

        #pragma omp single
        {
            klu_sme2_panel_lu_neon (D, S, kb0, kb, k1, k_d,
                                    halt_if_sing, abort_sing_p, min_sing_col_p, has_nan_p,
                                    &dt->panel_abort) ;
            dt->panel_cursor = 0 ;
        }
        /* Implicit barrier */

        if (dt->panel_abort) break ;

        Int rem = S - (kb0 + kb) ;
        if (rem <= 0) break ;

        /* 2. Large-core-only A_pack + DTRSM (avoids E-core straggler barrier!) */
        if (tid < large_t)
        {
            Int n_mb = (rem + 15) / 16 ;
            Int mb_chunk = (n_mb + large_t - 1) / large_t ;
            Int mb_lo = tid * mb_chunk ;
            Int mb_hi = mb_lo + mb_chunk ;
            if (mb_hi > n_mb) mb_hi = n_mb ;
            const double *A_pan = D + (size_t) kb0 * (size_t) S + (kb0 + kb) ;
            for (Int mb = mb_lo ; mb < mb_hi ; mb++)
            {
                Int i0 = mb * 16 ;
                Int m_rem = (i0 + 16 <= rem) ? 16 : (rem - i0) ;
                double *ap = Apack + (size_t) mb * (size_t) kb * 16u ;
                for (Int kk = 0 ; kk < kb ; kk++)
                {
                    memcpy (ap + (size_t) kk * 16u, A_pan + (size_t) kk * (size_t) S + i0,
                            (size_t) m_rem * sizeof (double)) ;
                    if (m_rem < 16)
                        memset (ap + (size_t) kk * 16u + m_rem, 0, (size_t) (16 - m_rem) * sizeof (double)) ;
                }
            }

            Int chunk = (rem + large_t - 1) / large_t ;
            Int c_lo = kb0 + kb + tid * chunk ;
            Int c_hi = c_lo + chunk ;
            if (c_hi > S) c_hi = S ;
            for (Int col = c_lo ; col < c_hi ; col++)
            {
                double * restrict dc = D + (size_t) col * (size_t) S ;
                for (Int j = 0 ; j < kb ; j++)
                {
                    double u = dc [kb0 + j] ;
                    if (u == 0.0) continue ;
                    const double * restrict lj = D + (size_t) (kb0 + j) * (size_t) S ;
                    for (Int i = j + 1 ; i < kb ; i++)
                        dc [kb0 + i] -= lj [kb0 + i] * u ;
                }
            }
        }
        #pragma omp barrier

        /* 3. Trailing Schur complement D22 -= L21 * U12 via packed-A SME2 FMOPA on large cores */
        if (tid < large_t)
        {
            Int n_panels = (rem + 15) / 16 ;
            const double *B_pan = D + (size_t) (kb0 + kb) * (size_t) S + kb0 ;
            double *C_pan       = D + (size_t) (kb0 + kb) * (size_t) S + (kb0 + kb) ;

            for (;;)
            {
                Int p = __atomic_fetch_add (&dt->panel_cursor, 1, __ATOMIC_RELAXED) ;
                if (p >= n_panels) break ;
                Int j0 = p * 16 ;
                Int nb = (j0 + 16 <= rem) ? 16 : (rem - j0) ;
                for (Int kk = 0 ; kk < kb ; kk++)
                {
                    double *b_row = Bp + (size_t) kk * 16u ;
                    for (Int jj = 0 ; jj < nb ; jj++)
                        b_row [jj] = B_pan [(size_t) (j0 + jj) * (size_t) S + kk] ;
                    for (Int jj = nb ; jj < 16 ; jj++)
                        b_row [jj] = 0.0 ;
                }
                klu_sme2_dgemm_packA_contig (C_pan + (size_t) j0 * (size_t) S, S,
                                             Apack, Bp, rem, kb, nb) ;
            }
        }
        #pragma omp barrier
    }

    /* ---------------------------------------------------------------------- */
    /* Step 2B-4: Copy factored D(S x S) back to LUbx, Udiag, & Wave-3B state */
    /* ---------------------------------------------------------------------- */
    double t_s3 = (tid == 0) ? omp_get_wtime () : 0.0 ;
    if (!dt->panel_abort)
    {
        #pragma omp for schedule(static)
        for (Int c = 0 ; c < S ; c++)
        {
            Int k = k_d + c ;
            const double * restrict dc = D + (size_t) c * (size_t) S ;
            Int *Ui, ulen, *Li, llen ;
            double *Ux, *Lx ;
            GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
            GET_POINTER (LU, Lip, Llen, Li, Lx, k, llen) ;

            Int u_ext = u_ext_len [c] ;
            Int u_int = ulen - u_ext ;
            if (u_int == c && c > 0)
            {
                memcpy (Ux + u_ext, dc, (size_t) c * sizeof (double)) ;
            }
            else
            {
                for (Int up = u_ext ; up < ulen ; up++)
                    Ux [up] = dc [Ui [up] - k_d] ;
            }

            double ukk = dc [c] ;
            Udiag [k1 + k] = ukk ;
            if (ref_inv_udiag != NULL)
                ref_inv_udiag [k1 + k] = (ukk != 0.0) ? (1.0 / ukk) : 0.0 ;

            if (llen == S - 1 - c && llen > 0)
            {
                memcpy (Lx, dc + (c + 1), (size_t) llen * sizeof (double)) ;
            }
            else
            {
                for (Int p = 0 ; p < llen ; p++)
                    Lx [p] = dc [Li [p] - k_d] ;
            }

            if (col_dirty != NULL)
                col_dirty [k] = 3u ;
            if (L_first_dirty_row_blk != NULL)
                L_first_dirty_row_blk [k] = k + 1 ;
            if (sep_Ux_prev != NULL && sep_ux_off != NULL && ulen > 0)
                memcpy (sep_Ux_prev + sep_ux_off [si_start + c], Ux, (size_t) ulen * sizeof (double)) ;
            __atomic_store_n (&sep_done [(size_t) (si_start + c) * 16u], cur_epoch, __ATOMIC_RELEASE) ;
        }
    }
    else
    {
        if (tid == 0) dt->d_prev_valid = 0 ;
        #pragma omp for schedule(static)
        for (Int c = 0 ; c < S ; c++)
            __atomic_store_n (&sep_done [(size_t) (si_start + c) * 16u], cur_epoch, __ATOMIC_RELEASE) ;
    }
    if (tid == 0)
    {
        double t_s4 = omp_get_wtime () ;
        dt->prof_t2b1 += (t_s1 - t_s0) ;
        dt->prof_t2b2 += (t_s2 - t_s1) ;
        dt->prof_t2b3 += (t_s3 - t_s2) ;
        dt->prof_t2b4 += (t_s4 - t_s3) ;
        dt->prof_calls++ ;
        if (do_inc)
        {
            dt->prof_inc_calls++ ;
            dt->prof_sum_kdl += (unsigned long long) dt->cur_K_dl ;
            dt->prof_sum_kdu += (unsigned long long) dt->cur_K_du ;
            dt->prof_sum_ndu += (unsigned long long) dt->cur_N_du ;
        }
    }
}

/* ========================================================================== */
/* === KLUDenseTailOps vtable adapter for Apple SME2 ======================== */
/* ========================================================================== */
#ifdef KLU_HAVE_DENSE_TAIL_HOST
static void *klu_sme2_ops_build (
    Unit *LU, const Int *Lip, const Int *Llen, const Int *Uip, const Int *Ulen,
    Int nk, Int n_sep, const Int *sep_cols, int li_sorted, int max_threads,
    KLUDenseTailHostMeta *meta_out)
{
    KLUDenseTailSME2 *dt = klu_sme2_dense_tail_build (
        LU, Lip, Llen, Uip, Ulen, nk, n_sep, sep_cols, li_sorted, max_threads) ;
    if (dt != NULL && meta_out != NULL)
    {
        meta_out->S = dt->S ;
        meta_out->k_d = dt->k_d ;
        meta_out->si_start = dt->si_start ;
        meta_out->K_heavy = dt->K_heavy ;
    }
    return (void *) dt ;
}

static void klu_sme2_ops_exec_omp (
    void *ctx, int tid, int eff_threads,
    Int k1, Int nk, Unit *LU,
    const Int *Lip, const Int *Llen, const Int *Uip, const Int *Ulen,
    const Int *ref_blk_col, const Int *ref_blk_p, const Int *ref_blk_row,
    const Int *Ai, const double *Az, const double *invRs, int scale_pos,
    double *Udiag, double *ref_inv_udiag,
    int use_inc_t2, double lx_rel,
    const double *Lx_prev, const size_t *L_prev_off,
    const uint8_t *a_dirty_blk, uint8_t *col_dirty, Int *L_first_dirty_row_blk,
    double *sep_Ux_prev, const size_t *sep_ux_off,
    double *sep_A_prev, const size_t *sep_a_off,
    uint32_t *sep_done, uint32_t cur_epoch, double *Xr,
    int halt_if_sing, volatile int *abort_sing, Int *min_sing_col, int *shared_bad,
    int *used_approx_out)
{
    if (used_approx_out != NULL) *used_approx_out = 0 ; /* SME2 FMOPA is exact IEEE-754 FP64 */
    klu_sme2_dense_tail_exec_omp (
        (KLUDenseTailSME2 *) ctx, tid, eff_threads, k1, nk, LU,
        Lip, Llen, Uip, Ulen, ref_blk_col, ref_blk_p, ref_blk_row,
        Ai, Az, invRs, scale_pos, Udiag, ref_inv_udiag,
        use_inc_t2, lx_rel, Lx_prev, L_prev_off,
        a_dirty_blk, col_dirty, L_first_dirty_row_blk,
        sep_Ux_prev, sep_ux_off, sep_A_prev, sep_a_off,
        sep_done, cur_epoch, Xr,
        halt_if_sing, (volatile int *) abort_sing, min_sing_col, shared_bad) ;
}

static void klu_sme2_ops_invalidate (void *ctx)
{
    if (ctx != NULL) ((KLUDenseTailSME2 *) ctx)->d_prev_valid = 0 ;
}

static int klu_sme2_ops_resize_threads (void *ctx, int req_threads)
{
    KLUDenseTailSME2 *dt = (KLUDenseTailSME2 *) ctx ;
    if (dt == NULL) return 0 ;
    double *nbp = (double *) klu_sme2_alloc64 ((size_t) req_threads * (size_t) KLU_SME2_KC * 16u * sizeof (double)) ;
    if (nbp != NULL)
    {
        free (dt->B_pack_all) ;
        dt->B_pack_all = nbp ;
        return 1 ;
    }
    klu_sme2_dense_tail_free (dt) ;
    return 0 ;
}

static void klu_sme2_ops_free (void *ctx)
{
    klu_sme2_dense_tail_free ((KLUDenseTailSME2 *) ctx) ;
}

static int klu_sme2_ops_allow_1t_entry (void)
{
    return (getenv ("NGSPICE_NO_APPLE_SME2_KLU") == NULL) ? 1 : 0 ;
}

static const KLUDenseTailOps g_klu_apple_sme2_ops =
{
    "apple_sme2",
    klu_sme2_ops_build,
    klu_sme2_ops_exec_omp,
    klu_sme2_ops_invalidate,
    klu_sme2_ops_resize_threads,
    klu_sme2_ops_free,
    klu_sme2_ops_allow_1t_entry
} ;
#endif /* KLU_HAVE_DENSE_TAIL_HOST */

#endif /* NGSPICE_OPT_KLU_DENSE_TAIL && ACCEL_HAS_SME2 */
#endif /* KLU_APPLE_SME2_H */
