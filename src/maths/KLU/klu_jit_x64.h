/* ========================================================================== */
/* === klu_jit_x64.h ======================================================== */
/* ========================================================================== */
/* Runtime x86-64 Machine-Code "Matrix Compiler" (Wave 2) for KLU:
 *   - Post-first-refactor sparsity-specific x86-64 AVX2/FMA3 machine-code
 *     generator (mmap RW -> mprotect PROT_READ|PROT_EXEC, up to 32 MiB).
 *   - Flop-guarded Linear-First AMD Symbolic Re-Analysis: identifies passive
 *     G + ag0*C subnetworks from KLUmatrixAxResConst / KLUmatrixAxCapUnit and
 *     eliminates low-degree passive RC nodes first into a pure-linear DAG
 *     prefix (Layer 0).
 *   - Two-Layer Topological Code Split (layer0_fn + layer1_fn) + Transitive-
 *     Reduced Column DAG + 2-Level (64-col word + 1-col shrq/jnc) Dirty
 *     Bitmask Skipping + Direct C-side Off/Singleton updates: skips 100% of
 *     Layer 0 passive RC columns (0 cycles, 0 I-cache touches) on same-ag0
 *     Newton iterations & constant-dt steps, plus quiescent Layer 1 subtrees.
 *   - Hybrid CSC-L / Row-Major CSR-(U, Off) lu_val[] layout + L1d-resident
 *     col_scratch (%rdx disp8) + dual-accumulator row-dot `jit_sptrsv` +
 *     single-pass fused `SMPsolve`.
 */

#ifndef _KLU_JIT_X64_H
#define _KLU_JIT_X64_H

#include "ngspice/config.h"
#include "ngspice/opt_config.h"
#include "ngspice/klu.h"

#ifdef __cplusplus
extern "C" {
#endif

#if NGSPICE_OPT_KLU_JIT && NGSPICE_OPT_SIMD && (ARCH_HAS_AVX2 || ARCH_HAS_NEON) && \
    (ARCH_OS_LINUX || ARCH_OS_APPLE || (ARCH_OS_WIN32 && ARCH_HAS_NEON)) && !defined(COMPLEX) && !defined(DLONG)
#define KLU_JIT_X64_AVAILABLE 1

/* Observe transient passive R+C base vs nonlinear device stamps on KLUmatrix
 * and perform a one-time flop-guarded Linear-First AMD Symbolic + Numeric
 * re-order so passive G + ag0*C subnetworks eliminate first into Layer 0. */
void klu_jit_maybe_reorder_linear_first
(
    KLUmatrix *km,
    double gmin
) ;

/* Record current circuit exp_fast mode for mixed-precision FP32/FP64 selection. */
void klu_jit_set_exp_fast
(
    KLUmatrix *km,
    int exp_fast
) ;

/* Bind KLUmatrix <-> Numeric association for exact FP64 fallback & non-sticky exp_fast. */
void klu_jit_bind_km
(
    KLUmatrix *km
) ;

/* Release any KLUmatrix linear-first tracking entry when KLUmatrix is freed. */
void klu_jit_forget_km
(
    KLUmatrix *km
) ;

/* Attempt JIT-compiled refactorization.
 * Returns:
 *   1 : JIT refactor succeeded (lu_val updated; Numeric LUbx marked unsynced)
 *   0 : Fall back to standard KLU_refactor (not yet compiled, matrix too large,
 *       multi-thread parallel path preferred, or zero/NaN pivot encountered)
 */
int klu_jit_try_refactor
(
    const int *Ap,
    const int *Ai,
    const double *Az,
    klu_symbolic *Symbolic,
    klu_numeric *Numeric,
    klu_common *Common
) ;

/* Compile or update JIT state right after standard KLU_refactor establishes
 * Numeric->ref_prev_valid == 1. */
void klu_jit_post_std_refactor
(
    const int *Ap,
    const int *Ai,
    const double *Az,
    klu_symbolic *Symbolic,
    klu_numeric *Numeric,
    klu_common *Common
) ;

/* Attempt JIT-compiled single-RHS solve (Bz[0..n-1] in compressed KLU indexing).
 * Returns 1 if handled by JIT, 0 to fall back to standard KLU_solve. */
int klu_jit_try_solve
(
    klu_symbolic *Symbolic,
    klu_numeric *Numeric,
    int d,
    int nrhs,
    double *Bz,
    klu_common *Common
) ;

/* Delta-form Chord preconditioner solve (M_frozen * dx = r_f64) where residual
 * and commit Xold + dx are in exact IEEE-754 FP64. */
int klu_jit_try_chord_solve
(
    klu_symbolic *Symbolic,
    klu_numeric *Numeric,
    int n,
    double *Bz,
    klu_common *Common
) ;

/* Fused single-pass SMPsolve directly on SPICE 1-based RHS[0..nrhs_len-1],
 * eliminating intermediate gather/memset/scatter when NodeCollapsing map has gaps!
 * Returns 1 if handled by JIT, 0 to fall back to standard SMPsolve. */
int klu_jit_try_smp_solve
(
    klu_symbolic *Symbolic,
    klu_numeric *Numeric,
    klu_common *Common,
    const unsigned int *map_new_to_old,
    unsigned int n,
    unsigned int nrhs_len,
    double *RHS
) ;

/* Full KLUmatrix-aware direct SMPsolve (adds automatic 1-step FP64 iterative
 * refinement when Numeric uses equilibrated FP32 LU factors). */
int klu_jit_try_smp_solve_km
(
    KLUmatrix *km,
    double *RHS
) ;

/* Fused Delta-Residual Newton solve:
 *   r_f64 = RHS - A_f64 * Xold  (exact IEEE-754 FP64 KCL imbalance)
 *   dx    = (L * U)^{-1} r_f64  (FP32 or FP64 SpTRSV + sparse-RHS zero skip)
 *   RHS   = Xold + dx           (exact IEEE-754 FP64 update)
 * Returns 1 if handled, 0 to fall back to standard SMPsolve. */
int klu_jit_try_smp_solve_delta
(
    KLUmatrix *km,
    double *RHS,
    const double *Xold,
    int exp_fast
) ;

/* If JIT factored in lu_val without writing Numeric->LUbx/Udiag/Offx, materialize
 * them back into Numeric before rare routines (klu_tsolve, klu_extract, etc.). */
void klu_jit_sync_numeric
(
    klu_numeric *Numeric
) ;

/* Mark a Numeric object belonging to a multirate active-submatrix cache entry
 * so ephemeral submatrices use a higher compile break-even threshold. */
void klu_jit_mark_submatrix
(
    klu_numeric *Numeric
) ;

/* Free all JIT executable memory and buffers owned by Numeric. */
void klu_jit_free
(
    klu_numeric *Numeric
) ;

#endif /* x86_64 && linux && !COMPLEX && !DLONG && NGSPICE_OPT_GENERAL */

#ifdef __cplusplus
}
#endif

#endif /* _KLU_JIT_X64_H */
