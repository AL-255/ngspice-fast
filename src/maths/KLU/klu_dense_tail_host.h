/* ========================================================================== */
/* === KLU Dense-Tail Host Orchestrator & Backend Vtable (KLUDenseTailOps) === */
/* ========================================================================== */
/* Provides ONE unified backend-agnostic dense-tail Schur-complement handle for
 * klu_refactor.c so Apple SME2, Apple Metal 4, and NVIDIA CUDA dense-tail
 * accelerators register cleanly via Layer 1 x Layer 3 boolean expressions
 * (NGSPICE_OPT_KLU_DENSE_TAIL && ACCEL_HAS_SME2,
 *  NGSPICE_OPT_KLU_GPU_OFFLOAD && ACCEL_HAS_METAL4,
 *  NGSPICE_OPT_KLU_GPU_OFFLOAD && ACCEL_HAS_CUDA)
 * with zero #ifdef backend collisions inside klu_refactor.c. */

#ifndef KLU_DENSE_TAIL_HOST_H
#define KLU_DENSE_TAIL_HOST_H

#include "ngspice/opt_config.h"
#include "ngspice/opt_omp.h"
#include <stdint.h>
#include <stddef.h>

#if !defined(COMPLEX) && !defined(DLONG) && defined(USE_OMP) && NGSPICE_OPT_KLU_DENSE_TAIL

#define KLU_HAVE_DENSE_TAIL_HOST 1

typedef struct KLUDenseTailHostMeta
{
    Int S ;                     /* dense/semi-dense trailing block dimension (nk - k_d) */
    Int k_d ;                   /* starting block-local col/row of dense tail */
    Int si_start ;              /* starting separator slot index in ss->sep_cols */
    Int K_heavy ;               /* # external cols j < k_d offloaded to dense GEMM */
} KLUDenseTailHostMeta ;

typedef struct KLUDenseTailOps
{
    const char *name ;          /* "apple_sme2", "apple_metal", "apple_sme2_metal", "cuda" */

    /* Build dense-tail context for one giant separator block (returns NULL if ineligible). */
    void *(*build) (
        Unit *LU, const Int *Lip, const Int *Llen, const Int *Uip, const Int *Ulen,
        Int nk, Int n_sep, const Int *sep_cols, int li_sorted, int max_threads,
        KLUDenseTailHostMeta *meta_out) ;

    /* Execute dense-tail Schur complement + trailing LU inside caller's OMP team.
     * Sets *used_approx_out = 1 if an approximate precision mode (e.g. FP32) ran
     * so Wave 3B 1-step FP64 iterative refinement engages automatically. */
    void (*exec_omp) (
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
        int *used_approx_out) ;

    /* Invalidate incremental D_prev cache (called on refactor failure / structural reset). */
    void (*invalidate) (void *ctx) ;

    /* Resize per-thread scratch when OMP team grows (returns 1 on success, 0 on OOM -> freed). */
    int  (*resize_threads) (void *ctx, int req_threads) ;

    /* Free backend context. */
    void (*free_ctx) (void *ctx) ;

    /* Return 1 if this backend permits 1T entry on large matrices (n >= 100k, nnz >= 5M). */
    int  (*allow_1t_entry) (void) ;
} KLUDenseTailOps ;

typedef struct KLUDenseTailHandle
{
    const KLUDenseTailOps *ops ;
    void                  *ctx ;
    KLUDenseTailHostMeta   meta ;
} KLUDenseTailHandle ;

static inline int
klu_dense_tail_active (const KLUDenseTailHandle *h)
{
    return (h != NULL && h->ops != NULL && h->ctx != NULL && h->meta.S > 0) ? 1 : 0 ;
}

static inline void
klu_dense_tail_invalidate (KLUDenseTailHandle *h)
{
    if (klu_dense_tail_active (h) && h->ops->invalidate != NULL)
        h->ops->invalidate (h->ctx) ;
}

static inline void
klu_dense_tail_resize (KLUDenseTailHandle *h, int req_threads)
{
    if (klu_dense_tail_active (h) && h->ops->resize_threads != NULL)
    {
        if (!h->ops->resize_threads (h->ctx, req_threads))
        {
            h->ctx = NULL ;
            h->ops = NULL ;
            h->meta.S = 0 ;
        }
    }
}

static inline void
klu_dense_tail_free (KLUDenseTailHandle *h)
{
    if (h != NULL && h->ops != NULL && h->ctx != NULL && h->ops->free_ctx != NULL)
        h->ops->free_ctx (h->ctx) ;
    if (h != NULL)
    {
        h->ops = NULL ;
        h->ctx = NULL ;
        h->meta.S = 0 ;
        h->meta.k_d = 0 ;
        h->meta.si_start = 0 ;
        h->meta.K_heavy = 0 ;
    }
}

/* Include compiled-in dense-tail backends gated strictly by Layer 1 x Layer 3 */
#if NGSPICE_OPT_KLU_GPU_OFFLOAD && ACCEL_HAS_CUDA
#include "klu_cuda_dense_tail.h"
#endif
#if NGSPICE_OPT_KLU_DENSE_TAIL && ACCEL_HAS_SME2
#include "klu_apple_sme2.h"
#endif

static inline const KLUDenseTailOps *
klu_dense_tail_select_ops (void)
{
#if defined(KLU_HAVE_CUDA_DENSE_TAIL)
    return &g_klu_cuda_ops ;
#elif defined(KLU_HAVE_APPLE_SME2)
    return &g_klu_apple_sme2_ops ;
#else
    return NULL ;
#endif
}

static inline int
klu_dense_tail_build_handle (
    KLUDenseTailHandle *h,
    Unit *LU, const Int *Lip, const Int *Llen, const Int *Uip, const Int *Ulen,
    Int nk, Int n_sep, const Int *sep_cols, int li_sorted, int max_threads)
{
    if (h == NULL) return 0 ;
    h->ops = NULL ;
    h->ctx = NULL ;
    h->meta.S = 0 ;
    h->meta.k_d = nk ;
    h->meta.si_start = n_sep ;
    h->meta.K_heavy = 0 ;

    const KLUDenseTailOps *ops = klu_dense_tail_select_ops () ;
    if (ops == NULL || ops->build == NULL)
        return 0 ;

    void *ctx = ops->build (LU, Lip, Llen, Uip, Ulen, nk, n_sep, sep_cols,
                            li_sorted, max_threads, &h->meta) ;
    if (ctx == NULL)
        return 0 ;

    h->ops = ops ;
    h->ctx = ctx ;
    return 1 ;
}

static inline int
klu_dense_tail_allow_1t_entry (void)
{
    const KLUDenseTailOps *ops = klu_dense_tail_select_ops () ;
    return (ops != NULL && ops->allow_1t_entry != NULL) ? ops->allow_1t_entry () : 0 ;
}

#endif /* !COMPLEX && !DLONG && USE_OMP && NGSPICE_OPT_KLU_DENSE_TAIL */
#endif /* KLU_DENSE_TAIL_HOST_H */
