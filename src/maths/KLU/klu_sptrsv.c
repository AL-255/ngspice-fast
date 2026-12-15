/* ========================================================================== */
/* === klu_sptrsv.c ========================================================= */
/* ========================================================================== */

#include "klu_sptrsv.h"

#if !defined(COMPLEX) && !defined(DLONG) && NGSPICE_OPT_GENERAL && defined(USE_OMP)

#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#if NGSPICE_OPT_APPLE && defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__linux__) || defined(__APPLE__)
#include <sched.h>
#endif

#if defined(__x86_64__)
#define KLU_SPTRSV_SPIN_PAUSE(cnt) do { \
    __builtin_ia32_pause () ; \
    if ((++(cnt) & 2047u) == 0u) sched_yield () ; \
} while (0)
#elif defined(__aarch64__)
#define KLU_SPTRSV_SPIN_PAUSE(cnt) do { \
    __asm__ __volatile__ ("isb" ::: "memory") ; \
    if ((++(cnt) & 2047u) == 0u) sched_yield () ; \
} while (0)
#else
#define KLU_SPTRSV_SPIN_PAUSE(cnt) do { (void) ++(cnt) ; } while (0)
#endif

#if defined(__aarch64__) && defined(__linux__) && defined(_OPENMP)
extern void ngspice_arm64_heal_thread_affinity (void) __attribute__((weak)) ;
#define KLU_SPTRSV_HEAL_AFFINITY() do { \
    if (ngspice_arm64_heal_thread_affinity) ngspice_arm64_heal_thread_affinity () ; \
} while (0)
#else
#define KLU_SPTRSV_HEAL_AFFINITY() ((void) 0)
#endif

#define KLU_SPTRSV_WIDE_ROWS 256
#define KLU_SPTRSV_WAVE_NNZ  4096

/* Global persistent table of solve schedules */
static KLUSolveSched **g_klu_solve_table = NULL ;
static int g_klu_solve_len = 0 ;
static int g_klu_solve_cap = 0 ;
static volatile int g_klu_solve_lock = 0 ;
__thread int g_klu_dd_sub_threads = 0 ;

static inline void klu_solve_spin_lock (void)
{
    while (__atomic_test_and_set (&g_klu_solve_lock, __ATOMIC_ACQUIRE))
    {
#if defined(__x86_64__)
        __builtin_ia32_pause () ;
#elif defined(__aarch64__)
        __asm__ __volatile__ ("isb" ::: "memory") ;
#endif
    }
}

static inline void klu_solve_spin_unlock (void)
{
    __atomic_clear (&g_klu_solve_lock, __ATOMIC_RELEASE) ;
}

KLUSolveSched *klu_solve_sched_get (klu_numeric *Numeric)
{
    if (Numeric == NULL || g_klu_solve_len == 0) return NULL ;
    klu_solve_spin_lock () ;
    for (int i = 0 ; i < g_klu_solve_len ; i++)
    {
        if (g_klu_solve_table [i] != NULL && g_klu_solve_table [i]->owner == Numeric)
        {
            KLUSolveSched *res = g_klu_solve_table [i] ;
            klu_solve_spin_unlock () ;
            return res ;
        }
    }
    klu_solve_spin_unlock () ;
    return NULL ;
}

static void klu_block_sptrsv_free (KLUBlockSpTRSV *blk)
{
    if (blk == NULL) return ;
    free (blk->L_rp) ;
    free (blk->L_cj) ;
    free (blk->L_sync_start) ;
    free (blk->L_val_off) ;
    free (blk->L_col_ptr) ;
    free (blk->L_csc2csr) ;
    free (blk->Lx_csr) ;
    free (blk->L_level_ptr) ;
    free (blk->L_level_rows) ;
    free (blk->L_level_nnz_prefix) ;

    free (blk->U_rp) ;
    free (blk->U_cj) ;
    free (blk->U_sync_start) ;
    free (blk->U_val_off) ;
    free (blk->U_col_ptr) ;
    free (blk->U_csc2csr) ;
    free (blk->Ux_csr) ;
    free (blk->U_level_ptr) ;
    free (blk->U_level_rows) ;
    free (blk->U_level_nnz_prefix) ;

    free (blk->row_done) ;
}

static void klu_solve_sched_destroy (KLUSolveSched *sched)
{
    if (sched == NULL) return ;
    if (getenv ("NGSPICE_KLU_PROF") != NULL)
    {
        fprintf (stderr, "[KLU_SOLVE_PROF] n=%d nth=%d b_levs=%d giants=%d",
                 (int) sched->n, sched->nthreads, (int) sched->n_block_levels, (int) sched->n_giant_blocks) ;
        for (Int i = 0 ; i < sched->n_giant_blocks ; i++)
        {
            KLUBlockSpTRSV *gb = &sched->giant_blocks [i] ;
            Int w_thr = gb->wide_rows > 0 ? gb->wide_rows : KLU_SPTRSV_WIDE_ROWS ;
            Int wL = 0, wU = 0 ;
            for (Int l = 0 ; l < gb->n_L_levels ; l++)
                if (gb->L_level_ptr [l + 1] - gb->L_level_ptr [l] >= w_thr) wL++ ;
            for (Int l = 0 ; l < gb->n_U_levels ; l++)
                if (gb->U_level_ptr [l + 1] - gb->U_level_ptr [l] >= w_thr) wU++ ;
            fprintf (stderr, " | g%d:nk=%d Llev=%d(wide=%d) Ulev=%d(wide=%d)",
                     (int) i, (int) gb->nk, (int) gb->n_L_levels, (int) wL, (int) gb->n_U_levels, (int) wU) ;
        }
        fprintf (stderr, "\n") ;
    }
    free (sched->Off_rp) ;
    free (sched->Off_cj) ;
    free (sched->Off_csc_pos) ;
    free (sched->Off_csc2csr) ;
    free (sched->Offx_csr) ;
    free (sched->block_level_ptr) ;
    free (sched->block_list) ;
    free (sched->level_work) ;
    free (sched->level_has_giant) ;

    if (sched->giant_blocks != NULL)
    {
        for (Int i = 0 ; i < sched->n_giant_blocks ; i++)
        {
            klu_block_sptrsv_free (&sched->giant_blocks [i]) ;
        }
        free (sched->giant_blocks) ;
    }
    free (sched->block_giant_idx) ;
    free (sched) ;
}

void klu_solve_sched_free (klu_numeric *Numeric)
{
    if (Numeric == NULL || g_klu_solve_len == 0) return ;
    KLUSolveSched *victim = NULL ;
    klu_solve_spin_lock () ;
    for (int i = 0 ; i < g_klu_solve_len ; i++)
    {
        if (g_klu_solve_table [i] != NULL && g_klu_solve_table [i]->owner == Numeric)
        {
            victim = g_klu_solve_table [i] ;
            g_klu_solve_table [i] = g_klu_solve_table [g_klu_solve_len - 1] ;
            g_klu_solve_len-- ;
            break ;
        }
    }
    klu_solve_spin_unlock () ;
    if (victim != NULL)
    {
        klu_solve_sched_destroy (victim) ;
    }
}

/* Inline Ciura Shellsort for (uint64_t key, uint32_t off) pairs */
static inline void klu_sort_key_off (uint64_t * restrict keys,
                                     uint32_t * restrict offs,
                                     Int n)
{
    static const Int gaps [8] = { 701, 301, 132, 57, 23, 10, 4, 1 } ;
    for (int gi = 0 ; gi < 8 ; gi++)
    {
        Int gap = gaps [gi] ;
        if (gap >= n) continue ;
        for (Int i = gap ; i < n ; i++)
        {
            uint64_t k = keys [i] ;
            uint32_t o = offs [i] ;
            Int j = i ;
            while (j >= gap && keys [j - gap] > k)
            {
                keys [j] = keys [j - gap] ;
                offs [j] = offs [j - gap] ;
                j -= gap ;
            }
            keys [j] = k ;
            offs [j] = o ;
        }
    }
}

/* Partition each narrow-level row into settled (< lev_lo) + level-sorted (>= lev_lo) */
static int klu_prepare_narrow_wavefront (
    Int nk, Int n_levels, Int wide_rows,
    const Int * restrict level_ptr,
    const Int * restrict level_rows,
    const Int * restrict row_level,
    const Int * restrict rp,
    Int * restrict cj,
    uint32_t * restrict val_off,
    double * restrict val_csr,
    const double * restrict LU_dbl,
    Int * restrict sync_start,
    Int * restrict nnz_prefix)
{
    Int max_deg = 0 ;
    nnz_prefix [0] = 0 ;
    for (Int idx = 0 ; idx < nk ; idx++)
    {
        Int r = level_rows [idx] ;
        Int deg = rp [r + 1] - rp [r] ;
        nnz_prefix [idx + 1] = nnz_prefix [idx] + deg ;
        if (deg > max_deg) max_deg = deg ;
    }

    if (max_deg == 0)
    {
        for (Int r = 0 ; r < nk ; r++) sync_start [r] = rp [r] ;
        return TRUE ;
    }

    Int *cj_lo       = (Int *) malloc ((size_t) max_deg * sizeof (Int)) ;
    uint32_t *off_lo = (uint32_t *) malloc ((size_t) max_deg * sizeof (uint32_t)) ;
    uint64_t *key_hi = (uint64_t *) malloc ((size_t) max_deg * sizeof (uint64_t)) ;
    uint32_t *off_hi = (uint32_t *) malloc ((size_t) max_deg * sizeof (uint32_t)) ;
    if (!cj_lo || !off_lo || !key_hi || !off_hi)
    {
        free (cj_lo) ; free (off_lo) ; free (key_hi) ; free (off_hi) ;
        return FALSE ;
    }

    for (Int lev = 0 ; lev < n_levels ; )
    {
        Int cnt = level_ptr [lev + 1] - level_ptr [lev] ;
        if (cnt >= wide_rows)
        {
            Int s = level_ptr [lev], e = level_ptr [lev + 1] ;
            for (Int idx = s ; idx < e ; idx++)
            {
                Int r = level_rows [idx] ;
                sync_start [r] = rp [r + 1] ;
            }
            lev++ ;
        }
        else
        {
            Int next_wide = lev + 1 ;
            while (next_wide < n_levels &&
                   (level_ptr [next_wide + 1] - level_ptr [next_wide]) < wide_rows)
            {
                next_wide++ ;
            }
            Int s = level_ptr [lev] ;
            Int e = level_ptr [next_wide] ;
            for (Int idx = s ; idx < e ; idx++)
            {
                Int r = level_rows [idx] ;
                Int p0 = rp [r], p1 = rp [r + 1] ;
                Int n_lo = 0, n_hi = 0 ;
                for (Int p = p0 ; p < p1 ; p++)
                {
                    Int c = cj [p] ;
                    Int cl = row_level [c] ;
                    if (cl < lev)
                    {
                        cj_lo [n_lo]  = c ;
                        off_lo [n_lo] = val_off [p] ;
                        n_lo++ ;
                    }
                    else
                    {
                        key_hi [n_hi] = (((uint64_t) (uint32_t) cl) << 32) | (uint32_t) c ;
                        off_hi [n_hi] = val_off [p] ;
                        n_hi++ ;
                    }
                }
                if (n_hi > 1)
                {
                    klu_sort_key_off (key_hi, off_hi, n_hi) ;
                }
                sync_start [r] = p0 + n_lo ;
                for (Int m = 0 ; m < n_lo ; m++)
                {
                    cj [p0 + m]      = cj_lo [m] ;
                    val_off [p0 + m] = off_lo [m] ;
                    if (LU_dbl != NULL) val_csr [p0 + m] = LU_dbl [off_lo [m]] ;
                }
                Int base_hi = p0 + n_lo ;
                for (Int m = 0 ; m < n_hi ; m++)
                {
                    cj [base_hi + m]      = (Int) (uint32_t) key_hi [m] ;
                    val_off [base_hi + m] = off_hi [m] ;
                    if (LU_dbl != NULL) val_csr [base_hi + m] = LU_dbl [off_hi [m]] ;
                }
            }
            lev = next_wide ;
        }
    }

    free (cj_lo) ;
    free (off_lo) ;
    free (key_hi) ;
    free (off_hi) ;
    return TRUE ;
}

/* Helper to build intra-block SpTRSV for a giant block */
static int klu_block_sptrsv_build (KLUBlockSpTRSV *blk, Int block, Int nk, Int k1,
                                   Int Lip_k1[], Int Llen_k1[],
                                   Int Uip_k1[], Int Ulen_k1[],
                                   Unit *LU)
{
    blk->block = block ;
    blk->nk = nk ;
    blk->k1 = k1 ;
    blk->wide_rows = (nk >= 500000) ? 2048 : KLU_SPTRSV_WIDE_ROWS ;

    const double *LU_dbl = (const double *) LU ;

    Int lnz = 0, unz = 0 ;
    for (Int k = 0 ; k < nk ; k++)
    {
        lnz += Llen_k1 [k] ;
        unz += Ulen_k1 [k] ;
    }
    blk->lnz = lnz ;
    blk->unz = unz ;

    blk->row_done = (uint32_t *) calloc ((size_t) nk, sizeof (uint32_t)) ;
    if (!blk->row_done) return FALSE ;

    /* ---------------------------------------------------------------------- */
    /* 1. Build CSR format of L */
    /* ---------------------------------------------------------------------- */
    blk->L_rp          = (Int *) malloc ((size_t) (nk + 1) * sizeof (Int)) ;
    blk->L_cj          = (Int *) malloc ((size_t) (lnz > 0 ? lnz : 1) * sizeof (Int)) ;
    blk->L_sync_start  = (Int *) malloc ((size_t) nk * sizeof (Int)) ;
    blk->L_val_off     = (uint32_t *) malloc ((size_t) (lnz > 0 ? lnz : 1) * sizeof (uint32_t)) ;
    blk->L_col_ptr     = (uint32_t *) malloc ((size_t) (nk + 1) * sizeof (uint32_t)) ;
    blk->L_csc2csr     = (uint32_t *) malloc ((size_t) (lnz > 0 ? lnz : 1) * sizeof (uint32_t)) ;
    blk->Lx_csr        = (double *) malloc ((size_t) (lnz > 0 ? lnz : 1) * sizeof (double)) ;
    blk->L_level_nnz_prefix = (Int *) malloc ((size_t) (nk + 1) * sizeof (Int)) ;

    Int *L_row_cnt = (Int *) calloc ((size_t) nk, sizeof (Int)) ;
    uint32_t *L_lu_off = (uint32_t *) malloc ((size_t) (lnz > 0 ? lnz : 1) * sizeof (uint32_t)) ;
    if (!blk->L_rp || !blk->L_cj || !blk->L_sync_start || !blk->L_val_off ||
        !blk->L_col_ptr || !blk->L_csc2csr || !blk->Lx_csr || !blk->L_level_nnz_prefix ||
        !L_row_cnt || !L_lu_off)
    {
        free (L_row_cnt) ;
        free (L_lu_off) ;
        return FALSE ;
    }

    Int *Li ;
    Entry *Lx ;
    Int len ;
    for (Int k = 0 ; k < nk ; k++)
    {
        GET_POINTER (LU, Lip_k1, Llen_k1, Li, Lx, k, len) ;
        for (Int p = 0 ; p < len ; p++)
        {
            L_row_cnt [Li [p]]++ ;
        }
    }

    blk->L_rp [0] = 0 ;
    for (Int r = 0 ; r < nk ; r++)
    {
        blk->L_rp [r + 1] = blk->L_rp [r] + L_row_cnt [r] ;
    }

    Int *curr_pos = (Int *) malloc ((size_t) nk * sizeof (Int)) ;
    if (!curr_pos)
    {
        free (L_row_cnt) ;
        free (L_lu_off) ;
        return FALSE ;
    }
    memcpy (curr_pos, blk->L_rp, (size_t) nk * sizeof (Int)) ;

    uint32_t l_ord = 0 ;
    for (Int k = 0 ; k < nk ; k++)
    {
        blk->L_col_ptr [k] = l_ord ;
        GET_POINTER (LU, Lip_k1, Llen_k1, Li, Lx, k, len) ;
        uint32_t base_off = (uint32_t) ((const double *) Lx - LU_dbl) ;
        for (Int p = 0 ; p < len ; p++)
        {
            Int r = Li [p] ;
            Int pos = curr_pos [r]++ ;
            blk->L_cj [pos] = k ;
            L_lu_off [l_ord] = base_off + (uint32_t) p ;
            blk->L_val_off [pos] = l_ord ;
            l_ord++ ;
        }
    }
    blk->L_col_ptr [nk] = l_ord ;
    free (L_row_cnt) ;

    /* Level sets for L */
    Int *row_level_L = (Int *) calloc ((size_t) nk, sizeof (Int)) ;
    Int max_lev_L = 0 ;
    for (Int r = 0 ; r < nk ; r++)
    {
        Int lev = 0 ;
        for (Int p = blk->L_rp [r] ; p < blk->L_rp [r + 1] ; p++)
        {
            Int c = blk->L_cj [p] ;
            if (row_level_L [c] + 1 > lev)
            {
                lev = row_level_L [c] + 1 ;
            }
        }
        row_level_L [r] = lev ;
        if (lev > max_lev_L) max_lev_L = lev ;
    }

    Int n_L_levels = max_lev_L + 1 ;
    blk->n_L_levels = n_L_levels ;
    Int *L_lev_cnt = (Int *) calloc ((size_t) n_L_levels, sizeof (Int)) ;
    for (Int r = 0 ; r < nk ; r++) L_lev_cnt [row_level_L [r]]++ ;

    blk->L_level_ptr = (Int *) malloc ((size_t) (n_L_levels + 1) * sizeof (Int)) ;
    blk->L_level_ptr [0] = 0 ;
    for (Int l = 0 ; l < n_L_levels ; l++)
    {
        blk->L_level_ptr [l + 1] = blk->L_level_ptr [l] + L_lev_cnt [l] ;
    }

    blk->L_level_rows = (Int *) malloc ((size_t) nk * sizeof (Int)) ;
    memcpy (curr_pos, blk->L_level_ptr, (size_t) n_L_levels * sizeof (Int)) ;
    for (Int r = 0 ; r < nk ; r++)
    {
        Int lev = row_level_L [r] ;
        blk->L_level_rows [curr_pos [lev]++] = r ;
    }

    if (!klu_prepare_narrow_wavefront (nk, n_L_levels, blk->wide_rows,
                                       blk->L_level_ptr, blk->L_level_rows,
                                       row_level_L, blk->L_rp, blk->L_cj, blk->L_val_off,
                                       blk->Lx_csr, NULL, blk->L_sync_start,
                                       blk->L_level_nnz_prefix))
    {
        free (row_level_L) ;
        free (L_lev_cnt) ;
        free (curr_pos) ;
        free (L_lu_off) ;
        return FALSE ;
    }
    for (Int pos = 0 ; pos < lnz ; pos++)
    {
        uint32_t ord = blk->L_val_off [pos] ;
        uint32_t lu_off = L_lu_off [ord] ;
        blk->L_csc2csr [ord] = (uint32_t) pos ;
        blk->L_val_off [pos] = lu_off ;
        blk->Lx_csr [pos]    = LU_dbl [lu_off] ;
    }
    free (L_lu_off) ;
    free (row_level_L) ;
    free (L_lev_cnt) ;

    /* ---------------------------------------------------------------------- */
    /* 2. Build CSR format of U */
    /* ---------------------------------------------------------------------- */
    blk->U_rp          = (Int *) malloc ((size_t) (nk + 1) * sizeof (Int)) ;
    blk->U_cj          = (Int *) malloc ((size_t) (unz > 0 ? unz : 1) * sizeof (Int)) ;
    blk->U_sync_start  = (Int *) malloc ((size_t) nk * sizeof (Int)) ;
    blk->U_val_off     = (uint32_t *) malloc ((size_t) (unz > 0 ? unz : 1) * sizeof (uint32_t)) ;
    blk->U_col_ptr     = (uint32_t *) malloc ((size_t) (nk + 1) * sizeof (uint32_t)) ;
    blk->U_csc2csr     = (uint32_t *) malloc ((size_t) (unz > 0 ? unz : 1) * sizeof (uint32_t)) ;
    blk->Ux_csr        = (double *) malloc ((size_t) (unz > 0 ? unz : 1) * sizeof (double)) ;
    blk->U_level_nnz_prefix = (Int *) malloc ((size_t) (nk + 1) * sizeof (Int)) ;

    Int *U_row_cnt = (Int *) calloc ((size_t) nk, sizeof (Int)) ;
    uint32_t *U_lu_off = (uint32_t *) malloc ((size_t) (unz > 0 ? unz : 1) * sizeof (uint32_t)) ;
    if (!blk->U_rp || !blk->U_cj || !blk->U_sync_start || !blk->U_val_off ||
        !blk->U_col_ptr || !blk->U_csc2csr || !blk->Ux_csr || !blk->U_level_nnz_prefix ||
        !U_row_cnt || !U_lu_off)
    {
        free (U_row_cnt) ;
        free (U_lu_off) ;
        free (curr_pos) ;
        return FALSE ;
    }

    Int *Ui ;
    Entry *Ux ;
    for (Int k = 0 ; k < nk ; k++)
    {
        GET_POINTER (LU, Uip_k1, Ulen_k1, Ui, Ux, k, len) ;
        for (Int p = 0 ; p < len ; p++)
        {
            U_row_cnt [Ui [p]]++ ;
        }
    }

    blk->U_rp [0] = 0 ;
    for (Int r = 0 ; r < nk ; r++)
    {
        blk->U_rp [r + 1] = blk->U_rp [r] + U_row_cnt [r] ;
    }

    memcpy (curr_pos, blk->U_rp, (size_t) nk * sizeof (Int)) ;
    uint32_t u_ord = 0 ;
    for (Int k = 0 ; k < nk ; k++)
    {
        blk->U_col_ptr [k] = u_ord ;
        GET_POINTER (LU, Uip_k1, Ulen_k1, Ui, Ux, k, len) ;
        uint32_t base_off = (uint32_t) ((const double *) Ux - LU_dbl) ;
        for (Int p = 0 ; p < len ; p++)
        {
            Int r = Ui [p] ;
            Int pos = curr_pos [r]++ ;
            blk->U_cj [pos] = k ;
            U_lu_off [u_ord] = base_off + (uint32_t) p ;
            blk->U_val_off [pos] = u_ord ;
            u_ord++ ;
        }
    }
    blk->U_col_ptr [nk] = u_ord ;
    free (U_row_cnt) ;
    free (curr_pos) ;

    /* Level sets for U (backward substitution) */
    Int *row_level_U = (Int *) calloc ((size_t) nk, sizeof (Int)) ;
    Int max_lev_U = 0 ;
    for (Int r = nk - 1 ; r >= 0 ; r--)
    {
        Int lev = 0 ;
        for (Int p = blk->U_rp [r] ; p < blk->U_rp [r + 1] ; p++)
        {
            Int c = blk->U_cj [p] ;
            if (row_level_U [c] + 1 > lev)
            {
                lev = row_level_U [c] + 1 ;
            }
        }
        row_level_U [r] = lev ;
        if (lev > max_lev_U) max_lev_U = lev ;
    }

    Int n_U_levels = max_lev_U + 1 ;
    blk->n_U_levels = n_U_levels ;
    Int *U_lev_cnt = (Int *) calloc ((size_t) n_U_levels, sizeof (Int)) ;
    for (Int r = 0 ; r < nk ; r++) U_lev_cnt [row_level_U [r]]++ ;

    blk->U_level_ptr = (Int *) malloc ((size_t) (n_U_levels + 1) * sizeof (Int)) ;
    blk->U_level_ptr [0] = 0 ;
    for (Int l = 0 ; l < n_U_levels ; l++)
    {
        blk->U_level_ptr [l + 1] = blk->U_level_ptr [l] + U_lev_cnt [l] ;
    }

    blk->U_level_rows = (Int *) malloc ((size_t) nk * sizeof (Int)) ;
    curr_pos = (Int *) malloc ((size_t) n_U_levels * sizeof (Int)) ;
    if (!curr_pos)
    {
        free (U_lu_off) ;
        free (row_level_U) ;
        free (U_lev_cnt) ;
        return FALSE ;
    }
    memcpy (curr_pos, blk->U_level_ptr, (size_t) n_U_levels * sizeof (Int)) ;
    /* Order backward-substitution rows from nk-1 down to 0 for natural cache order */
    for (Int r = nk - 1 ; r >= 0 ; r--)
    {
        Int lev = row_level_U [r] ;
        blk->U_level_rows [curr_pos [lev]++] = r ;
    }
    free (curr_pos) ;

    if (!klu_prepare_narrow_wavefront (nk, n_U_levels, blk->wide_rows,
                                       blk->U_level_ptr, blk->U_level_rows,
                                       row_level_U, blk->U_rp, blk->U_cj, blk->U_val_off,
                                       blk->Ux_csr, NULL, blk->U_sync_start,
                                       blk->U_level_nnz_prefix))
    {
        free (U_lu_off) ;
        free (row_level_U) ;
        free (U_lev_cnt) ;
        return FALSE ;
    }
    for (Int pos = 0 ; pos < unz ; pos++)
    {
        uint32_t ord = blk->U_val_off [pos] ;
        uint32_t lu_off = U_lu_off [ord] ;
        blk->U_csc2csr [ord] = (uint32_t) pos ;
        blk->U_val_off [pos] = lu_off ;
        blk->Ux_csr [pos]    = LU_dbl [lu_off] ;
    }
    free (U_lu_off) ;

    free (row_level_U) ;
    free (U_lev_cnt) ;

    return TRUE ;
}

void klu_solve_sched_build (klu_numeric *Numeric, KLU_symbolic *Symbolic, KLU_common *Common)
{
    if (Numeric == NULL || Symbolic == NULL || Common == NULL) return ;

    Int n = Numeric->n ;
    long long total_nz = (long long) Numeric->lnz + (long long) Numeric->unz +
                         (long long) Numeric->nzoff ;
    int max_threads = (g_klu_dd_sub_threads > 0) ? g_klu_dd_sub_threads : omp_get_max_threads () ;

    /* Gate: only for large systems with sufficient nonzeros and threads */
    if (n < 8192 || total_nz < 80000LL || max_threads <= 1)
    {
        return ;
    }

    /* CCD/cluster-aware thread clamping with SLS scaling + env override (NGSPICE_SPTRSV_THREADS) */
    int nthreads = max_threads ;
    {
        const char *env_st = getenv ("NGSPICE_SPTRSV_THREADS") ;
        if (env_st && env_st [0])
        {
            int v = atoi (env_st) ;
            if (v > 0 && v < nthreads) nthreads = v ;
        }
#if defined(__aarch64__) && defined(__linux__)
        else
        {
            /* Keep SpTRSV within Cluster 1's 5 Cortex-X925 cores (16 MiB shared L3 on N1X)
             * to avoid cross-cluster atomic row_done snoop thrashing & A725 stragglers.
             * Override with NGSPICE_SPTRSV_THREADS to A/B test 5 vs 8 vs 10. */
            if (nthreads > 5) nthreads = 5 ;
        }
#else
        else if (n < 160000 && total_nz < 8000000LL)
        {
            if (nthreads > 8) nthreads = 8 ;
        }
        else if (n < 500000 || total_nz < 15000000LL)
        {
            /* Keep medium/L3-bound SpTRSV within 1 Zen 5 CCD (8 cores, 32 MiB shared L3) */
            if (nthreads > 8) nthreads = 8 ;
        }
        else
        {
            /* Keep SpTRSV within 1 Zen 5 CCD (8 cores, 32 MiB shared L3) to avoid
             * cross-CCD barrier & atomic row_done snoop thrashing on SLS matrices. */
            if (nthreads > 8) nthreads = 8 ;
        }
#endif
    }

    klu_solve_sched_free (Numeric) ;

    KLUSolveSched *sched = (KLUSolveSched *) calloc (1, sizeof (KLUSolveSched)) ;
    if (sched == NULL) return ;

    sched->owner = Numeric ;
    sched->n = n ;
    sched->nblocks = Numeric->nblocks ;
    sched->nthreads = nthreads ;
    sched->epoch = 0 ;
    sched->nzoff = Numeric->nzoff ;

    /* ---------------------------------------------------------------------- */
    /* 1. Build CSR format of Off */
    /* ---------------------------------------------------------------------- */
    Int nzoff = Numeric->nzoff ;
    sched->Off_rp      = (Int *) malloc ((size_t) (n + 1) * sizeof (Int)) ;
    sched->Off_cj      = (Int *) malloc ((size_t) (nzoff > 0 ? nzoff : 1) * sizeof (Int)) ;
    sched->Off_csc_pos = (Int *) malloc ((size_t) (nzoff > 0 ? nzoff : 1) * sizeof (Int)) ;
    sched->Off_csc2csr = (Int *) malloc ((size_t) (nzoff > 0 ? nzoff : 1) * sizeof (Int)) ;
    sched->Offx_csr    = (double *) malloc ((size_t) (nzoff > 0 ? nzoff : 1) * sizeof (double)) ;

    Int *row_cnt = (Int *) calloc ((size_t) n, sizeof (Int)) ;
    if (!sched->Off_rp || !sched->Off_cj || !sched->Off_csc_pos ||
        !sched->Off_csc2csr || !sched->Offx_csr || !row_cnt)
    {
        free (row_cnt) ;
        klu_solve_sched_destroy (sched) ;
        return ;
    }

    Int *Offp = Numeric->Offp ;
    Int *Offi = Numeric->Offi ;
    double *Offx = (double *) Numeric->Offx ;

    for (Int c = 0 ; c < n ; c++)
    {
        for (Int p = Offp [c] ; p < Offp [c + 1] ; p++)
        {
            row_cnt [Offi [p]]++ ;
        }
    }

    sched->Off_rp [0] = 0 ;
    for (Int r = 0 ; r < n ; r++)
    {
        sched->Off_rp [r + 1] = sched->Off_rp [r] + row_cnt [r] ;
    }

    Int *curr_p = (Int *) malloc ((size_t) n * sizeof (Int)) ;
    if (!curr_p)
    {
        free (row_cnt) ;
        klu_solve_sched_destroy (sched) ;
        return ;
    }
    memcpy (curr_p, sched->Off_rp, (size_t) n * sizeof (Int)) ;

    Int nblocks = Numeric->nblocks ;
    Int *R = Symbolic->R ;

    /* Populate Off CSR in exact serial block back-substitution order
     * (block = nblocks-1 .. 0, k = R[block] .. R[block+1]-1) for 100% IEEE-754 bit-exactness! */
    for (Int b = nblocks - 1 ; b >= 0 ; b--)
    {
        for (Int c = R [b] ; c < R [b + 1] ; c++)
        {
            for (Int p = Offp [c] ; p < Offp [c + 1] ; p++)
            {
                Int r = Offi [p] ;
                Int pos = curr_p [r]++ ;
                sched->Off_cj [pos] = c ;
                sched->Off_csc_pos [pos] = p ;
                sched->Off_csc2csr [p] = pos ;
                sched->Offx_csr [pos] = Offx [p] ;
            }
        }
    }
    free (row_cnt) ;
    free (curr_p) ;

    /* ---------------------------------------------------------------------- */
    /* 2. Compute BTF Block DAG Level Sets */
    /* ---------------------------------------------------------------------- */
    Int *block_of_col = (Int *) malloc ((size_t) n * sizeof (Int)) ;
    Int *block_level  = (Int *) calloc ((size_t) nblocks, sizeof (Int)) ;
    if (!block_of_col || !block_level)
    {
        free (block_of_col) ;
        free (block_level) ;
        klu_solve_sched_destroy (sched) ;
        return ;
    }

    for (Int b = 0 ; b < nblocks ; b++)
    {
        for (Int c = R [b] ; c < R [b + 1] ; c++)
        {
            block_of_col [c] = b ;
        }
    }

    Int max_b_level = 0 ;
    for (Int b = nblocks - 1 ; b >= 0 ; b--)
    {
        Int lev = 0 ;
        for (Int r = R [b] ; r < R [b + 1] ; r++)
        {
            for (Int p = sched->Off_rp [r] ; p < sched->Off_rp [r + 1] ; p++)
            {
                Int b_dep = block_of_col [sched->Off_cj [p]] ;
                if (b_dep > b && block_level [b_dep] + 1 > lev)
                {
                    lev = block_level [b_dep] + 1 ;
                }
            }
        }
        block_level [b] = lev ;
        if (lev > max_b_level) max_b_level = lev ;
    }
    free (block_of_col) ;

    Int n_block_levels = max_b_level + 1 ;
    sched->n_block_levels = n_block_levels ;
    Int *b_level_cnt = (Int *) calloc ((size_t) n_block_levels, sizeof (Int)) ;
    for (Int b = 0 ; b < nblocks ; b++) b_level_cnt [block_level [b]]++ ;

    sched->block_level_ptr = (Int *) malloc ((size_t) (n_block_levels + 1) * sizeof (Int)) ;
    sched->block_level_ptr [0] = 0 ;
    for (Int l = 0 ; l < n_block_levels ; l++)
    {
        sched->block_level_ptr [l + 1] = sched->block_level_ptr [l] + b_level_cnt [l] ;
    }
    free (b_level_cnt) ;

    sched->block_list      = (Int *) malloc ((size_t) nblocks * sizeof (Int)) ;
    sched->level_work      = (Int *) calloc ((size_t) n_block_levels, sizeof (Int)) ;
    sched->level_has_giant = (unsigned char *) calloc ((size_t) n_block_levels, 1) ;
    curr_p = (Int *) malloc ((size_t) n_block_levels * sizeof (Int)) ;
    memcpy (curr_p, sched->block_level_ptr, (size_t) n_block_levels * sizeof (Int)) ;
    for (Int b = 0 ; b < nblocks ; b++)
    {
        Int lev = block_level [b] ;
        sched->block_list [curr_p [lev]++] = b ;
    }
    free (curr_p) ;

    /* ---------------------------------------------------------------------- */
    /* 3. Identify and Build Intra-Block SpTRSV for Giant Blocks */
    /* ---------------------------------------------------------------------- */
    sched->block_giant_idx = (Int *) malloc ((size_t) nblocks * sizeof (Int)) ;
    Int n_giant = 0 ;
    for (Int b = 0 ; b < nblocks ; b++)
    {
        sched->block_giant_idx [b] = -1 ;
        Int k1 = R [b], k2 = R [b + 1], nk = k2 - k1 ;
        Int w = nk + (sched->Off_rp [k2] - sched->Off_rp [k1]) ;
        Int lev = block_level [b] ;
        if (sched->level_work [lev] < 1000000000)
            sched->level_work [lev] += w ;

        if (nk >= 2048)
        {
            long long blk_nz = 0 ;
            for (Int k = 0 ; k < nk ; k++)
            {
                blk_nz += Numeric->Llen [k1 + k] + Numeric->Ulen [k1 + k] ;
            }
            if (blk_nz >= 80000LL)
            {
                n_giant++ ;
            }
        }
    }

    sched->n_giant_blocks = n_giant ;
    if (n_giant > 0)
    {
        sched->giant_blocks = (KLUBlockSpTRSV *) calloc ((size_t) n_giant, sizeof (KLUBlockSpTRSV)) ;
        Int g_idx = 0 ;
        for (Int b = 0 ; b < nblocks ; b++)
        {
            Int k1 = R [b], k2 = R [b + 1], nk = k2 - k1 ;
            if (nk >= 2048)
            {
                long long blk_nz = 0 ;
                for (Int k = 0 ; k < nk ; k++)
                {
                    blk_nz += Numeric->Llen [k1 + k] + Numeric->Ulen [k1 + k] ;
                }
                if (blk_nz >= 80000LL)
                {
                    if (!klu_block_sptrsv_build (&sched->giant_blocks [g_idx], b, nk, k1,
                                                 Numeric->Lip + k1, Numeric->Llen + k1,
                                                 Numeric->Uip + k1, Numeric->Ulen + k1,
                                                 (Unit *) Numeric->LUbx [b]))
                    {
                        free (block_level) ;
                        klu_solve_sched_destroy (sched) ;
                        return ;
                    }
                    sched->block_giant_idx [b] = g_idx ;
                    sched->level_has_giant [block_level [b]] = 1 ;
                    g_idx++ ;
                }
            }
        }
    }
    free (block_level) ;

    /* Register in table */
    klu_solve_spin_lock () ;
    if (g_klu_solve_len == g_klu_solve_cap)
    {
        int new_cap = (g_klu_solve_cap == 0) ? 16 : g_klu_solve_cap * 2 ;
        g_klu_solve_table = (KLUSolveSched **) realloc (g_klu_solve_table,
            (size_t) new_cap * sizeof (KLUSolveSched *)) ;
        g_klu_solve_cap = new_cap ;
    }
    g_klu_solve_table [g_klu_solve_len++] = sched ;
    klu_solve_spin_unlock () ;
}

/* Zero-fork gather called inside KLU_refactor's existing #pragma omp parallel team */
void klu_solve_sched_update_omp (KLUSolveSched *sched, klu_numeric *Numeric)
{
    if (sched == NULL || Numeric == NULL) return ;

    Int nzoff = sched->nzoff ;
    const Int * restrict Off_csc_pos = sched->Off_csc_pos ;
    const double * restrict Offx = (const double *) Numeric->Offx ;
    double * restrict Offx_csr = sched->Offx_csr ;

    if (nzoff > 0)
    {
#pragma omp for schedule(static) nowait
        for (Int p = 0 ; p < nzoff ; p++)
        {
            Offx_csr [p] = Offx [Off_csc_pos [p]] ;
        }
    }

    for (Int g = 0 ; g < sched->n_giant_blocks ; g++)
    {
        KLUBlockSpTRSV *blk = &sched->giant_blocks [g] ;
        const double * restrict LU_dbl = (const double *) Numeric->LUbx [blk->block] ;

        Int lnz = blk->lnz ;
        const uint32_t * restrict L_val_off = blk->L_val_off ;
        double * restrict Lx_csr = blk->Lx_csr ;
#pragma omp for schedule(static) nowait
        for (Int p = 0 ; p < lnz ; p++)
        {
            Lx_csr [p] = LU_dbl [L_val_off [p]] ;
        }

        Int unz = blk->unz ;
        const uint32_t * restrict U_val_off = blk->U_val_off ;
        double * restrict Ux_csr = blk->Ux_csr ;
#pragma omp for schedule(static) nowait
        for (Int p = 0 ; p < unz ; p++)
        {
            Ux_csr [p] = LU_dbl [U_val_off [p]] ;
        }
    }
}

/* Incremental CSR update for dirty columns only (Offx_csr already updated in Step 1) */
void klu_solve_sched_update_inc_omp (KLUSolveSched *sched, klu_numeric *Numeric,
                                     const unsigned char *col_dirty, Int total_dirty_cols)
{
    if (sched == NULL || Numeric == NULL) return ;
    if (total_dirty_cols <= 0 || sched->n_giant_blocks <= 0) return ;

    for (Int g = 0 ; g < sched->n_giant_blocks ; g++)
    {
        KLUBlockSpTRSV *blk = &sched->giant_blocks [g] ;
        Int nk = blk->nk ;
        Int k1 = blk->k1 ;
        if (col_dirty != NULL && blk->L_csc2csr != NULL && blk->U_csc2csr != NULL &&
            total_dirty_cols * 3 < sched->n)
        {
            const unsigned char * restrict bdirty = col_dirty + k1 ;
            Unit *LU = (Unit *) Numeric->LUbx [blk->block] ;
            const Int * restrict Lip_k1  = Numeric->Lip  + k1 ;
            const Int * restrict Llen_k1 = Numeric->Llen + k1 ;
            const Int * restrict Uip_k1  = Numeric->Uip  + k1 ;
            const Int * restrict Ulen_k1 = Numeric->Ulen + k1 ;
            const uint32_t * restrict L_col_ptr = blk->L_col_ptr ;
            const uint32_t * restrict L_csc2csr = blk->L_csc2csr ;
            const uint32_t * restrict U_col_ptr = blk->U_col_ptr ;
            const uint32_t * restrict U_csc2csr = blk->U_csc2csr ;
            double * restrict Lx_csr = blk->Lx_csr ;
            double * restrict Ux_csr = blk->Ux_csr ;

#pragma omp for schedule(dynamic, 256) nowait
            for (Int k = 0 ; k < nk ; k++)
            {
                unsigned char d = bdirty [k] ;
                if (!d) continue ;
                Int *Idx, len ;
                double *Val ;
                if (d & 5u)
                {
                    GET_POINTER (LU, Lip_k1, Llen_k1, Idx, Val, k, len) ;
                    (void) Idx ;
                    const uint32_t * restrict lmap = L_csc2csr + L_col_ptr [k] ;
                    for (Int p = 0 ; p < len ; p++)
                    {
                        Lx_csr [lmap [p]] = Val [p] ;
                    }
                }
                if (d & 2u)
                {
                    GET_POINTER (LU, Uip_k1, Ulen_k1, Idx, Val, k, len) ;
                    (void) Idx ;
                    const uint32_t * restrict umap = U_csc2csr + U_col_ptr [k] ;
                    for (Int p = 0 ; p < len ; p++)
                    {
                        Ux_csr [umap [p]] = Val [p] ;
                    }
                }
            }
        }
        else
        {
            const double * restrict LU_dbl = (const double *) Numeric->LUbx [blk->block] ;
            Int lnz = blk->lnz ;
            const uint32_t * restrict L_val_off = blk->L_val_off ;
            double * restrict Lx_csr = blk->Lx_csr ;
#pragma omp for schedule(static) nowait
            for (Int p = 0 ; p < lnz ; p++)
            {
                Lx_csr [p] = LU_dbl [L_val_off [p]] ;
            }
            Int unz = blk->unz ;
            const uint32_t * restrict U_val_off = blk->U_val_off ;
            double * restrict Ux_csr = blk->Ux_csr ;
#pragma omp for schedule(static) nowait
            for (Int p = 0 ; p < unz ; p++)
            {
                Ux_csr [p] = LU_dbl [U_val_off [p]] ;
            }
        }
    }
}

void klu_solve_sched_update (klu_numeric *Numeric)
{
    KLUSolveSched *sched = klu_solve_sched_get (Numeric) ;
    if (sched == NULL) return ;

#pragma omp parallel num_threads(sched->nthreads)
    {
        KLU_SPTRSV_HEAL_AFFINITY () ;
        klu_solve_sched_update_omp (sched, Numeric) ;
    }
}

static inline double klu_csr_dot8 (const double * restrict val,
                                   const Int * restrict cj,
                                   const double * restrict X,
                                   Int p_start, Int p_end)
{
#if NGSPICE_OPT_APPLE && defined(__aarch64__)
    /* Cortex-X925 silicon finding: packing gathered scalars into float64x2_t emits
     * `ins v.d[1]` (1.0 op/cyc bottleneck). Instead:
     *  - Short rows (deg < 12, majority of sparse SLS rows where nnz/n ~ 7): lean 4-acc
     *    scalar FP64 loop (0 NEON init, 0 ins, 0 extra branches).
     *  - Long rows (deg >= 12): 6x128-bit NEON on contiguous runs (cj[p+11]-cj[p]==11)
     *    and 12 independent scalar FP64 accumulators (s0..s11) on sparse gathers (3.05x faster). */
    Int p = p_start ;
    Int deg = p_end - p_start ;
    if (__builtin_expect (deg < 12, 1))
    {
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0 ;
        for ( ; p + 3 < p_end ; p += 4)
        {
            s0 += val [p + 0] * X [cj [p + 0]] ;
            s1 += val [p + 1] * X [cj [p + 1]] ;
            s2 += val [p + 2] * X [cj [p + 2]] ;
            s3 += val [p + 3] * X [cj [p + 3]] ;
        }
        double sum = (s0 + s1) + (s2 + s3) ;
        for ( ; p < p_end ; p++)
        {
            sum += val [p] * X [cj [p]] ;
        }
        return sum ;
    }
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, s5 = 0.0 ;
    double s6 = 0.0, s7 = 0.0, s8 = 0.0, s9 = 0.0, s10 = 0.0, s11 = 0.0 ;
    float64x2_t v0 = vdupq_n_f64 (0.0), v1 = vdupq_n_f64 (0.0), v2 = vdupq_n_f64 (0.0) ;
    float64x2_t v3 = vdupq_n_f64 (0.0), v4 = vdupq_n_f64 (0.0), v5 = vdupq_n_f64 (0.0) ;
    int used_vec = 0 ;
    for ( ; p + 11 < p_end ; p += 12)
    {
        Int c0 = cj [p] ;
        if (__builtin_expect (cj [p + 11] - c0 == 11, 0))
        {
            const double * restrict xp = X + c0 ;
            const double * restrict vp = val + p ;
            v0 = vfmaq_f64 (v0, vld1q_f64 (vp + 0),  vld1q_f64 (xp + 0)) ;
            v1 = vfmaq_f64 (v1, vld1q_f64 (vp + 2),  vld1q_f64 (xp + 2)) ;
            v2 = vfmaq_f64 (v2, vld1q_f64 (vp + 4),  vld1q_f64 (xp + 4)) ;
            v3 = vfmaq_f64 (v3, vld1q_f64 (vp + 6),  vld1q_f64 (xp + 6)) ;
            v4 = vfmaq_f64 (v4, vld1q_f64 (vp + 8),  vld1q_f64 (xp + 8)) ;
            v5 = vfmaq_f64 (v5, vld1q_f64 (vp + 10), vld1q_f64 (xp + 10)) ;
            used_vec = 1 ;
        }
        else
        {
            s0  += val [p + 0]  * X [c0] ;
            s1  += val [p + 1]  * X [cj [p + 1]] ;
            s2  += val [p + 2]  * X [cj [p + 2]] ;
            s3  += val [p + 3]  * X [cj [p + 3]] ;
            s4  += val [p + 4]  * X [cj [p + 4]] ;
            s5  += val [p + 5]  * X [cj [p + 5]] ;
            s6  += val [p + 6]  * X [cj [p + 6]] ;
            s7  += val [p + 7]  * X [cj [p + 7]] ;
            s8  += val [p + 8]  * X [cj [p + 8]] ;
            s9  += val [p + 9]  * X [cj [p + 9]] ;
            s10 += val [p + 10] * X [cj [p + 10]] ;
            s11 += val [p + 11] * X [cj [p + 11]] ;
        }
    }
    for ( ; p + 5 < p_end ; p += 6)
    {
        s0 += val [p + 0] * X [cj [p + 0]] ;
        s1 += val [p + 1] * X [cj [p + 1]] ;
        s2 += val [p + 2] * X [cj [p + 2]] ;
        s3 += val [p + 3] * X [cj [p + 3]] ;
        s4 += val [p + 4] * X [cj [p + 4]] ;
        s5 += val [p + 5] * X [cj [p + 5]] ;
    }
    double sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) + ((s8 + s9) + (s10 + s11)) ;
    if (used_vec)
    {
        sum += vaddvq_f64 (vaddq_f64 (vaddq_f64 (vaddq_f64 (v0, v1), vaddq_f64 (v2, v3)),
                                      vaddq_f64 (v4, v5))) ;
    }
    for ( ; p < p_end ; p++)
    {
        sum += val [p] * X [cj [p]] ;
    }
    return sum ;
#else
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0 ;
    Int p = p_start ;
    for ( ; p + 7 < p_end ; p += 8)
    {
        s0 += val [p]     * X [cj [p]]     ;
        s1 += val [p + 1] * X [cj [p + 1]] ;
        s2 += val [p + 2] * X [cj [p + 2]] ;
        s3 += val [p + 3] * X [cj [p + 3]] ;
        s0 += val [p + 4] * X [cj [p + 4]] ;
        s1 += val [p + 5] * X [cj [p + 5]] ;
        s2 += val [p + 6] * X [cj [p + 6]] ;
        s3 += val [p + 7] * X [cj [p + 7]] ;
    }
    for ( ; p + 3 < p_end ; p += 4)
    {
        s0 += val [p]     * X [cj [p]]     ;
        s1 += val [p + 1] * X [cj [p + 1]] ;
        s2 += val [p + 2] * X [cj [p + 2]] ;
        s3 += val [p + 3] * X [cj [p + 3]] ;
    }
    double sum = (s0 + s1) + (s2 + s3) ;
    for ( ; p < p_end ; p++)
    {
        sum += val [p] * X [cj [p]] ;
    }
    return sum ;
#endif
}

/* Intra-block parallel SpTRSV: wide #pragma omp for + narrow pipelined epoch wavefront */
static void klu_block_sptrsv_solve (KLUBlockSpTRSV *blk, double * restrict X_block,
                                    const double * restrict inv_udiag_block,
                                    const Entry * restrict Udiag_block,
                                    uint32_t ep_L, uint32_t ep_U,
                                    int tid, int nth)
{
    uint32_t * restrict row_done = blk->row_done ;
    Int wide_rows = blk->wide_rows > 0 ? blk->wide_rows : KLU_SPTRSV_WIDE_ROWS ;

    /* ---------------------------------------------------------------------- */
    /* Lower solve: L y = x */
    /* ---------------------------------------------------------------------- */
    Int n_L_levels = blk->n_L_levels ;
    const Int * restrict L_level_ptr  = blk->L_level_ptr ;
    const Int * restrict L_level_rows = blk->L_level_rows ;
    const Int * restrict L_nnz_pref   = blk->L_level_nnz_prefix ;
    const Int * restrict L_rp         = blk->L_rp ;
    const Int * restrict L_cj         = blk->L_cj ;
    const Int * restrict L_sync_start = blk->L_sync_start ;
    const double * restrict Lx_csr    = blk->Lx_csr ;

    for (Int lev = 0 ; lev < n_L_levels ; )
    {
        Int start = L_level_ptr [lev] ;
        Int end   = L_level_ptr [lev + 1] ;
        Int cnt   = end - start ;

        if (cnt >= wide_rows)
        {
#pragma omp for schedule(static)
            for (Int idx = start ; idx < end ; idx++)
            {
                Int r = L_level_rows [idx] ;
                X_block [r] -= klu_csr_dot8 (Lx_csr, L_cj, X_block, L_rp [r], L_rp [r + 1]) ;
            }
            lev++ ;
        }
        else
        {
            Int next_wide = lev + 1 ;
            while (next_wide < n_L_levels &&
                   (L_level_ptr [next_wide + 1] - L_level_ptr [next_wide]) < wide_rows)
            {
                next_wide++ ;
            }
            Int s = L_level_ptr [lev] ;
            Int e = L_level_ptr [next_wide] ;
            Int narrow_nnz = L_nnz_pref [e] - L_nnz_pref [s] ;

            if (narrow_nnz >= KLU_SPTRSV_WAVE_NNZ && (e - s) >= 8 && nth > 1)
            {
                int w_nth = (nth > 8) ? 8 : nth ;
                if (tid < w_nth)
                for (Int idx = s + tid ; idx < e ; idx += w_nth)
                {
                    Int r = L_level_rows [idx] ;
                    Int p_start = L_rp [r] ;
                    Int p_sync  = L_sync_start [r] ;
                    Int p_end   = L_rp [r + 1] ;
                    double sum = klu_csr_dot8 (Lx_csr, L_cj, X_block, p_start, p_sync) ;
                    for (Int p = p_sync ; p < p_end ; p++)
                    {
                        Int c = L_cj [p] ;
                        if (__builtin_expect (__atomic_load_n (&row_done [c], __ATOMIC_ACQUIRE) != ep_L, 0))
                        {
                            uint32_t sp_cnt = 0 ;
                            do
                            {
                                KLU_SPTRSV_SPIN_PAUSE (sp_cnt) ;
                            }
                            while (__atomic_load_n (&row_done [c], __ATOMIC_ACQUIRE) != ep_L) ;
                        }
                        sum += Lx_csr [p] * X_block [c] ;
                    }
                    X_block [r] -= sum ;
                    __atomic_store_n (&row_done [r], ep_L, __ATOMIC_RELEASE) ;
                }
#pragma omp barrier
            }
            else
            {
#pragma omp single
                {
                    for (Int idx = s ; idx < e ; idx++)
                    {
                        Int r = L_level_rows [idx] ;
                        X_block [r] -= klu_csr_dot8 (Lx_csr, L_cj, X_block, L_rp [r], L_rp [r + 1]) ;
                    }
                }
            }
            lev = next_wide ;
        }
    }

    /* ---------------------------------------------------------------------- */
    /* Upper solve: U x = y */
    /* ---------------------------------------------------------------------- */
    Int n_U_levels = blk->n_U_levels ;
    const Int * restrict U_level_ptr  = blk->U_level_ptr ;
    const Int * restrict U_level_rows = blk->U_level_rows ;
    const Int * restrict U_nnz_pref   = blk->U_level_nnz_prefix ;
    const Int * restrict U_rp         = blk->U_rp ;
    const Int * restrict U_cj         = blk->U_cj ;
    const Int * restrict U_sync_start = blk->U_sync_start ;
    const double * restrict Ux_csr    = blk->Ux_csr ;

    for (Int lev = 0 ; lev < n_U_levels ; )
    {
        Int start = U_level_ptr [lev] ;
        Int end   = U_level_ptr [lev + 1] ;
        Int cnt   = end - start ;

        if (cnt >= wide_rows)
        {
            if (inv_udiag_block != NULL)
            {
#pragma omp for schedule(static)
                for (Int idx = start ; idx < end ; idx++)
                {
                    Int r = U_level_rows [idx] ;
                    double sum = klu_csr_dot8 (Ux_csr, U_cj, X_block, U_rp [r], U_rp [r + 1]) ;
                    X_block [r] = (X_block [r] - sum) * inv_udiag_block [r] ;
                }
            }
            else
            {
#pragma omp for schedule(static)
                for (Int idx = start ; idx < end ; idx++)
                {
                    Int r = U_level_rows [idx] ;
                    double sum = klu_csr_dot8 (Ux_csr, U_cj, X_block, U_rp [r], U_rp [r + 1]) ;
                    X_block [r] = (X_block [r] - sum) / Udiag_block [r] ;
                }
            }
            lev++ ;
        }
        else
        {
            Int next_wide = lev + 1 ;
            while (next_wide < n_U_levels &&
                   (U_level_ptr [next_wide + 1] - U_level_ptr [next_wide]) < wide_rows)
            {
                next_wide++ ;
            }
            Int s = U_level_ptr [lev] ;
            Int e = U_level_ptr [next_wide] ;
            Int narrow_nnz = U_nnz_pref [e] - U_nnz_pref [s] ;

            if (narrow_nnz >= KLU_SPTRSV_WAVE_NNZ && (e - s) >= 8 && nth > 1)
            {
                int w_nth = (nth > 8) ? 8 : nth ;
                if (tid < w_nth)
                for (Int idx = s + tid ; idx < e ; idx += w_nth)
                {
                    Int r = U_level_rows [idx] ;
                    Int p_start = U_rp [r] ;
                    Int p_sync  = U_sync_start [r] ;
                    Int p_end   = U_rp [r + 1] ;
                    double sum = klu_csr_dot8 (Ux_csr, U_cj, X_block, p_start, p_sync) ;
                    for (Int p = p_sync ; p < p_end ; p++)
                    {
                        Int c = U_cj [p] ;
                        if (__builtin_expect (__atomic_load_n (&row_done [c], __ATOMIC_ACQUIRE) != ep_U, 0))
                        {
                            uint32_t sp_cnt = 0 ;
                            do
                            {
                                KLU_SPTRSV_SPIN_PAUSE (sp_cnt) ;
                            }
                            while (__atomic_load_n (&row_done [c], __ATOMIC_ACQUIRE) != ep_U) ;
                        }
                        sum += Ux_csr [p] * X_block [c] ;
                    }
                    double xr = (inv_udiag_block != NULL)
                                ? ((X_block [r] - sum) * inv_udiag_block [r])
                                : ((X_block [r] - sum) / Udiag_block [r]) ;
                    X_block [r] = xr ;
                    __atomic_store_n (&row_done [r], ep_U, __ATOMIC_RELEASE) ;
                }
#pragma omp barrier
            }
            else
            {
#pragma omp single
                {
                    for (Int idx = s ; idx < e ; idx++)
                    {
                        Int r = U_level_rows [idx] ;
                        double sum = klu_csr_dot8 (Ux_csr, U_cj, X_block, U_rp [r], U_rp [r + 1]) ;
                        if (inv_udiag_block != NULL)
                            X_block [r] = (X_block [r] - sum) * inv_udiag_block [r] ;
                        else
                            X_block [r] = (X_block [r] - sum) / Udiag_block [r] ;
                    }
                }
            }
            lev = next_wide ;
        }
    }
}

static inline void klu_solve_small_block (
    Int block, const Int * restrict R,
    const Int * restrict Off_rp, const Int * restrict Off_cj, const double * restrict Offx_csr,
    Int *Lip, Int *Llen, Int *Uip, Int *Ulen, Unit **LUbx,
    const double * restrict inv_udiag, const Entry * restrict Udiag,
    double * restrict X)
{
    Int k1 = R [block] ;
    Int k2 = R [block + 1] ;
    Int nk = k2 - k1 ;

    if (nk == 1)
    {
        double xk = X [k1] ;
        Int p_start = Off_rp [k1] ;
        Int p_end   = Off_rp [k1 + 1] ;
        for (Int p = p_start ; p < p_end ; p++)
        {
            double xc = X [Off_cj [p]] ;
            if (xc != 0.0) xk -= Offx_csr [p] * xc ;
        }
        if (xk != 0.0)
            X [k1] = (inv_udiag != NULL) ? (xk * inv_udiag [k1]) : (xk / Udiag [k1]) ;
    }
    else
    {
        int nz_any = 0 ;
        for (Int r = k1 ; r < k2 ; r++)
        {
            double xr = X [r] ;
            Int p_start = Off_rp [r] ;
            Int p_end   = Off_rp [r + 1] ;
            if (p_end > p_start)
            {
                for (Int p = p_start ; p < p_end ; p++)
                {
                    double xc = X [Off_cj [p]] ;
                    if (xc != 0.0) xr -= Offx_csr [p] * xc ;
                }
                X [r] = xr ;
            }
            if (xr != 0.0) nz_any = 1 ;
        }
        if (!nz_any)
            return ;
        KLU_lsolve (nk, Lip + k1, Llen + k1, LUbx [block], 1, X + k1) ;
        if (inv_udiag != NULL)
            KLU_usolve_inv (nk, Uip + k1, Ulen + k1, LUbx [block], inv_udiag + k1, X + k1) ;
        else
            KLU_usolve (nk, Uip + k1, Ulen + k1, LUbx [block], (Entry *) (Udiag + k1), 1, X + k1) ;
    }
}

/* Multi-tier, lock-free, deterministic parallel KLU_solve */
Int klu_solve_parallel_exec
(
    KLU_symbolic *Symbolic,
    KLU_numeric *Numeric,
    double *Bz,
    Int d,
    KLU_common *Common,
    KLUSolveSched *sched
)
{
    (void) d ;
    (void) Common ;

    Int n = Symbolic->n ;
    const Int * restrict Q = Symbolic->Q ;
    const Int * restrict R = Symbolic->R ;
    const Int * restrict Pnum = Numeric->Pnum ;
    const double * restrict Rs = Numeric->Rs ;
    double * restrict X = (double *) Numeric->Xwork ;

    Int *Lip  = Numeric->Lip ;
    Int *Llen = Numeric->Llen ;
    Int *Uip  = Numeric->Uip ;
    Int *Ulen = Numeric->Ulen ;
    Unit **LUbx = (Unit **) Numeric->LUbx ;
    const Entry * restrict Udiag = Numeric->Udiag ;

    const double * restrict inv_rs = (Numeric->ref_prev_valid && Numeric->ref_inv_rs_perm != NULL)
                                     ? Numeric->ref_inv_rs_perm : NULL ;
    const double * restrict inv_udiag = (Numeric->ref_inv_udiag_valid && Numeric->ref_inv_udiag != NULL)
                                        ? Numeric->ref_inv_udiag : NULL ;

    const Int * restrict Off_rp   = sched->Off_rp ;
    const Int * restrict Off_cj   = sched->Off_cj ;
    const double * restrict Offx_csr = sched->Offx_csr ;
    const Int * restrict block_level_ptr = sched->block_level_ptr ;
    const Int * restrict block_list      = sched->block_list ;
    const Int * restrict level_work      = sched->level_work ;
    const unsigned char * restrict level_has_giant = sched->level_has_giant ;
    const Int * restrict block_giant_idx = sched->block_giant_idx ;
    Int n_block_levels = sched->n_block_levels ;

    uint32_t ep_L = 0, ep_U = 0 ;
    if (sched->n_giant_blocks > 0)
    {
        if (sched->epoch >= 0xFFFFFFF0u)
        {
            for (Int g = 0 ; g < sched->n_giant_blocks ; g++)
            {
                memset (sched->giant_blocks [g].row_done, 0,
                        (size_t) sched->giant_blocks [g].nk * sizeof (uint32_t)) ;
            }
            sched->epoch = 0 ;
        }
        ep_L = ++sched->epoch ;
        ep_U = ++sched->epoch ;
    }

#pragma omp parallel num_threads(sched->nthreads)
    {
        KLU_SPTRSV_HEAL_AFFINITY () ;
        int tid = omp_get_thread_num () ;
        int nth = omp_get_num_threads () ;

        /* ------------------------------------------------------------------ */
        /* Phase 1: Parallel RHS Scale + Permute */
        /* ------------------------------------------------------------------ */
        if (inv_rs != NULL)
        {
#pragma omp for schedule(static)
            for (Int k = 0 ; k < n ; k++)
            {
                X [k] = Bz [Pnum [k]] * inv_rs [k] ;
            }
        }
        else if (Rs != NULL)
        {
#pragma omp for schedule(static)
            for (Int k = 0 ; k < n ; k++)
            {
                X [k] = Bz [Pnum [k]] / Rs [k] ;
            }
        }
        else
        {
#pragma omp for schedule(static)
            for (Int k = 0 ; k < n ; k++)
            {
                X [k] = Bz [Pnum [k]] ;
            }
        }

        /* ------------------------------------------------------------------ */
        /* Phase 2: BTF Block-DAG Level-Set Solve */
        /* ------------------------------------------------------------------ */
        for (Int b_lev = 0 ; b_lev < n_block_levels ; )
        {
            Int start = block_level_ptr [b_lev] ;
            Int end   = block_level_ptr [b_lev + 1] ;

            if (!level_has_giant [b_lev])
            {
                if ((end - start) >= 256 || level_work [b_lev] >= 2048)
                {
                    /* Wide independent BTF level: cache-line-aligned 64-block chunks */
#pragma omp for schedule(static, 64)
                    for (Int b_idx = start ; b_idx < end ; b_idx++)
                    {
                        klu_solve_small_block (block_list [b_idx], R,
                                               Off_rp, Off_cj, Offx_csr,
                                               Lip, Llen, Uip, Ulen, LUbx,
                                               inv_udiag, Udiag, X) ;
                    }
                    b_lev++ ;
                }
                else
                {
                    /* Coalesce consecutive narrow giant-free BTF levels into ONE barrier */
                    Int next_lev = b_lev + 1 ;
                    while (next_lev < n_block_levels &&
                           !level_has_giant [next_lev] &&
                           (block_level_ptr [next_lev + 1] - block_level_ptr [next_lev]) < 256 &&
                           level_work [next_lev] < 2048)
                    {
                        next_lev++ ;
                    }
#pragma omp single
                    {
                        for (Int l = b_lev ; l < next_lev ; l++)
                        {
                            Int s = block_level_ptr [l], e = block_level_ptr [l + 1] ;
                            for (Int b_idx = s ; b_idx < e ; b_idx++)
                            {
                                klu_solve_small_block (block_list [b_idx], R,
                                                       Off_rp, Off_cj, Offx_csr,
                                                       Lip, Llen, Uip, Ulen, LUbx,
                                                       inv_udiag, Udiag, X) ;
                            }
                        }
                    }
                    b_lev = next_lev ;
                }
            }
            else
            {
                /* Level contains one or more giant blocks */
                for (Int b_idx = start ; b_idx < end ; b_idx++)
                {
                    Int block = block_list [b_idx] ;
                    Int k1 = R [block] ;
                    Int k2 = R [block + 1] ;
                    Int nk = k2 - k1 ;
                    Int g_idx = block_giant_idx [block] ;

                    /* Step 2A: Subtract Off entries in parallel */
                    if (Off_rp [k2] > Off_rp [k1])
                    {
#pragma omp for schedule(static, 64)
                        for (Int r = k1 ; r < k2 ; r++)
                        {
                            Int p_start = Off_rp [r] ;
                            Int p_end   = Off_rp [r + 1] ;
                            if (p_end > p_start)
                            {
                                double xr = X [r] ;
                                for (Int p = p_start ; p < p_end ; p++)
                                {
                                    double xc = X [Off_cj [p]] ;
                                    if (xc != 0.0) xr -= Offx_csr [p] * xc ;
                                }
                                X [r] = xr ;
                            }
                        }
                    }

                    /* Step 2B: Solve diagonal block */
                    if (nk == 1)
                    {
#pragma omp single
                        {
                            if (inv_udiag != NULL)
                                X [k1] *= inv_udiag [k1] ;
                            else
                                X [k1] /= Udiag [k1] ;
                        }
                    }
                    else if (g_idx >= 0)
                    {
                        klu_block_sptrsv_solve (&sched->giant_blocks [g_idx],
                                                X + k1,
                                                inv_udiag != NULL ? inv_udiag + k1 : NULL,
                                                Udiag + k1,
                                                ep_L, ep_U, tid, nth) ;
                    }
                    else
                    {
#pragma omp single
                        {
                            KLU_lsolve (nk, Lip + k1, Llen + k1, LUbx [block], 1, X + k1) ;
                            if (inv_udiag != NULL)
                                KLU_usolve_inv (nk, Uip + k1, Ulen + k1, LUbx [block],
                                                inv_udiag + k1, X + k1) ;
                            else
                                KLU_usolve (nk, Uip + k1, Ulen + k1, LUbx [block],
                                            (Entry *) (Udiag + k1), 1, X + k1) ;
                        }
                    }
                }
                b_lev++ ;
            }
        }

        /* ------------------------------------------------------------------ */
        /* Phase 3: Parallel Output Unpermute */
        /* ------------------------------------------------------------------ */
#pragma omp for schedule(static)
        for (Int k = 0 ; k < n ; k++)
        {
            Bz [Q [k]] = X [k] ;
        }
    }

    return TRUE ;
}

#endif /* !COMPLEX && !DLONG && NGSPICE_OPT_GENERAL && USE_OMP */
