/* ========================================================================== */
/* === klu_sptrsv.h ========================================================= */
/* ========================================================================== */

#ifndef _KLU_SPTRSV_H
#define _KLU_SPTRSV_H

#include "klu_internal.h"
#if !defined(COMPLEX) && !defined(DLONG) && defined(USE_OMP)
#include <omp.h>
#include <stdint.h>

/* Thread-local sub-domain thread budget override for Domain Decomposition:
 *   0 = default (normal top-level KLU behavior)
 *   1 = force serial KLU inside 1-thread DD domain (skip KLUSolveSched build)
 *  >1 = allow nested parallel KLU_refactor + 1-CCD SpTRSV with this thread budget
 * Defined in klusmp.c so klu_sptrsv (NGSPICE_OPT_KLU_PAR) and klu_dd
 * (NGSPICE_OPT_KLU_DD) compile and link independently. */
extern __thread int g_klu_dd_sub_threads ;
#endif

#if !defined(COMPLEX) && !defined(DLONG) && NGSPICE_OPT_KLU_PAR

typedef struct
{
    Int block ;
    Int nk ;
    Int k1 ;
    Int lnz ;
    Int unz ;
    Int wide_rows ;

    /* CSR format for L (entries within narrow rows partitioned + level-sorted) */
    Int *L_rp ;
    Int *L_cj ;
    Int *L_sync_start ;
    uint32_t *L_val_off ;
    uint32_t *L_col_ptr ;
    uint32_t *L_csc2csr ;
    double *Lx_csr ;

    /* CSR format for U (entries within narrow rows partitioned + level-sorted) */
    Int *U_rp ;
    Int *U_cj ;
    Int *U_sync_start ;
    uint32_t *U_val_off ;
    uint32_t *U_col_ptr ;
    uint32_t *U_csc2csr ;
    double *Ux_csr ;

    /* Row levels & cumulative NNZ for L */
    Int n_L_levels ;
    Int *L_level_ptr ;
    Int *L_level_rows ;
    Int *L_level_nnz_prefix ;

    /* Row levels & cumulative NNZ for U */
    Int n_U_levels ;
    Int *U_level_ptr ;
    Int *U_level_rows ;
    Int *U_level_nnz_prefix ;

    /* Monotonic epoch wavefront array [nk] */
    uint32_t *row_done ;
} KLUBlockSpTRSV ;

typedef struct
{
    klu_numeric *owner ;
    Int n ;
    Int nblocks ;
    int nthreads ;
    uint32_t epoch ;

    /* CSR format for Off */
    Int nzoff ;
    Int *Off_rp ;
    Int *Off_cj ;
    Int *Off_csc_pos ;
    Int *Off_csc2csr ;
    double *Offx_csr ;

    /* Block DAG Level Sets */
    Int n_block_levels ;
    Int *block_level_ptr ;
    Int *block_list ;
    Int *level_work ;
    unsigned char *level_has_giant ;

    /* Intra-block SpTRSV for giant blocks */
    Int n_giant_blocks ;
    KLUBlockSpTRSV *giant_blocks ;
    Int *block_giant_idx ;  /* [nblocks], index into giant_blocks or -1 */
} KLUSolveSched ;

void klu_solve_sched_build (klu_numeric *Numeric, KLU_symbolic *Symbolic, KLU_common *Common) ;
void klu_solve_sched_update (klu_numeric *Numeric) ;
void klu_solve_sched_update_omp (KLUSolveSched *sched, klu_numeric *Numeric) ;
void klu_solve_sched_update_inc_omp (KLUSolveSched *sched, klu_numeric *Numeric,
                                     const unsigned char *col_dirty, Int total_dirty_cols) ;
void klu_solve_sched_free (klu_numeric *Numeric) ;
KLUSolveSched *klu_solve_sched_get (klu_numeric *Numeric) ;
Int klu_solve_parallel_exec (KLU_symbolic *Symbolic, KLU_numeric *Numeric,
                             double *Bz, Int d, KLU_common *Common, KLUSolveSched *sched) ;

#endif /* !COMPLEX && !DLONG && NGSPICE_OPT_KLU_PAR */

#endif /* _KLU_SPTRSV_H */
