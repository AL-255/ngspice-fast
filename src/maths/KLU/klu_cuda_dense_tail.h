/* ========================================================================== */
/* === NVIDIA CUDA Dense-Tail KLU Refactor Accelerator (Host Orchestrator) == */
/* ========================================================================== */
#ifndef KLU_CUDA_DENSE_TAIL_H
#define KLU_CUDA_DENSE_TAIL_H

#if NGSPICE_OPT_KLU_GPU_OFFLOAD && ACCEL_HAS_CUDA && !defined(COMPLEX) && !defined(DLONG) && defined(USE_OMP)

#define KLU_HAVE_CUDA_DENSE_TAIL 1

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>
#if NGSPICE_OPT_SIMD && ARCH_HAS_NEON
#include <arm_neon.h>
#endif

#define KLU_CUDA_MIN_TAIL        512
#define KLU_CUDA_MAX_TAIL        6144
#define KLU_CUDA_KC              512
#define KLU_CUDA_INC_MAX_STREAK  64

#ifdef __cplusplus
extern "C" {
#endif
void   *klu_cuda_ctx_create(int S, int K_heavy, int kc);
void    klu_cuda_ctx_destroy(void *vctx);
int     klu_cuda_is_um(void *vctx);
int     klu_cuda_is_f32_mode(void *vctx);
int     klu_cuda_last_lu_is_f32(void *vctx);
double *klu_cuda_get_D_prev_host(void *vctx);
double *klu_cuda_get_D_delta_stage(void *vctx);
double *klu_cuda_get_D_lu_f64_host(void *vctx);
float  *klu_cuda_get_D_lu_f32_host(void *vctx);
double *klu_cuda_get_h_A_buf(void *vctx, int b);
double *klu_cuda_get_h_B_buf(void *vctx, int b);
float  *klu_cuda_get_h_Af32_buf(void *vctx, int b);
float  *klu_cuda_get_h_Bf32_buf(void *vctx, int b);
int    *klu_cuda_get_h_col_buf(void *vctx, int b);
int     klu_cuda_used_ozaki(void *vctx);
void    klu_cuda_wait_panel(void *vctx, int buf);
void    klu_cuda_zero_D_prev(void *vctx);
void    klu_cuda_upload_D_prev_full(void *vctx);
void    klu_cuda_add_D_prev_cols(void *vctx, int n_cols, int buf);
void    klu_cuda_schur_gemm_contig_buf(void *vctx, int kb, int buf, int direct_f32);
void    klu_cuda_schur_gemm_indexed_buf(void *vctx, int kb, int n_cols, int buf, int direct_f32);
void    klu_cuda_sync(void *vctx);
int     klu_cuda_dense_lu_exec(void *vctx, int *c_start_io, int *min_sing_local_out, int *has_nan_out);
int     klu_cuda_is_lu_valid(void *vctx);
void    klu_cuda_invalidate_lu(void *vctx);
#ifdef __cplusplus
}
#endif

typedef struct
{
    Int S ;                     /* dense/semi-dense trailing separator suffix dimension */
    Int k_d ;                   /* first block-local col in suffix (sep_cols[si_start]) */
    Int si_start ;              /* starting index in ss->sep_cols (S = n_sep - si_start) */
    Int K_heavy ;               /* # external cols (col_to_tail[j] < 0) offloaded to GPU GEMM */
    int has_gaps ;              /* 0 iff tail is contiguous [nk-S .. nk-1], 1 iff non-contiguous suffix */

    Int *tail_cols ;            /* [S] block-local column index sep_cols[si_start + c] */
    Int *col_to_tail ;          /* [nk] 0..S-1 if in tail, else -1 */
    Int *u_ext_len ;            /* [S] fast-path split when !has_gaps */
    Int *u_ext_off ;            /* [S + 1] offsets into u_ext_pos (when has_gaps) */
    Int *u_ext_pos ;            /* positions up in U(:, tail_cols[c]) with col_to_tail[Ui[up]] < 0 */
    Int *u_in_off ;             /* [S + 1] offsets into u_in_pos (when has_gaps) */
    Int *u_in_pos ;             /* positions up in U(:, tail_cols[c]) with col_to_tail[Ui[up]] >= 0 */

    Int *j_c21_split ;          /* [nk] >=0: clean L11/L21 split index; -1: interleaved L11/L21 */
    Int *heavy_j_slot ;         /* [nk] 0..K_heavy-1 if heavy, else -1 */
    Int *heavy_j_list ;         /* [K_heavy] block-local col index j for each heavy slot */

    void *gpu_ctx ;             /* opaque KLUCudaDenseCtx* */
    double *D_delta ;           /* [S * S] host scratch for incremental sparse deltas */
    double *U12_heavy ;         /* [K_heavy * S] col-major U12_heavy[c * K_heavy + h] */
    double *dU_heavy ;          /* [K_heavy * S] col-major delta-U12 (maintained zeroed) */

    Int *dl_list ;              /* [K_heavy] active heavy slots with dirty L21 */
    uint8_t *du_h_dirty ;       /* [K_heavy] active heavy slots with nonzero dU (maintained 0) */
    Int *du_h_list ;            /* [K_heavy] compacted active heavy slots for L21_prev * dU */
    uint8_t *du_c_dirty ;       /* [S] active tail cols with nonzero dU (maintained 0) */
    Int *du_c_list ;            /* [S] compacted active tail cols for L21_prev * dU */
    uint8_t *dd_c_dirty ;       /* [S] active tail cols with nonzero sparse delta into D_prev */
    Int *dd_c_list ;            /* [S] compacted active tail cols for sparse delta upload */

    int d_prev_valid ;          /* 1 iff GPU d_D_prev & host U12_heavy are synchronized */
    int d_inc_streak ;          /* consecutive incremental D updates since last full refresh */
    int cur_do_inc ;
    Int cur_K_dl ;
    Int cur_K_du ;
    Int cur_N_du ;
    Int cur_N_dd ;
    int cur_lu_cstart ;
    int cur_gpu_err ;

    double prof_t2b1, prof_t2b2, prof_t2b3, prof_t2b4 ;
    unsigned long long prof_calls, prof_inc_calls, prof_lu_skips ;
    unsigned long long prof_sum_kdl, prof_sum_kdu, prof_sum_ndu, prof_sum_ndd, prof_sum_cstart ;
} KLUDenseTailCUDA ;

static void *klu_cuda_alloc64 (size_t bytes)
{
    void *p = NULL ;
    size_t sz = (bytes < 64u) ? 64u : ((bytes + 63u) & ~(size_t) 63u) ;
    if (posix_memalign (&p, 64u, sz) != 0) return NULL ;
    return p ;
}

static void klu_cuda_dense_tail_free (KLUDenseTailCUDA *dt)
{
    if (dt == NULL) return ;
    if (dt->prof_calls > 0 && getenv ("NGSPICE_KLU_PROF") != NULL)
    {
        double inv_inc = dt->prof_inc_calls ? (1.0 / (double) dt->prof_inc_calls) : 0.0 ;
        fprintf (stderr,
            "[KLU_CUDA_PROF] S=%d(gaps=%d) K_heavy=%d calls=%llu(inc=%llu,skips=%llu,avgC0=%.0f,avgKdl=%.0f,avgKdu=%.0f,avgNdu=%.0f,avgNdd=%.0f) | "
            "2B1(L11+sp)=%.3fs 2B2(GPU_GEMM)=%.3fs 2B3(GPU_LU)=%.3fs 2B4(copy)=%.3fs (sum=%.3fs)\n",
            (int) dt->S, dt->has_gaps, (int) dt->K_heavy, dt->prof_calls, dt->prof_inc_calls,
            dt->prof_lu_skips, dt->prof_sum_cstart * inv_inc,
            dt->prof_sum_kdl * inv_inc, dt->prof_sum_kdu * inv_inc,
            dt->prof_sum_ndu * inv_inc, dt->prof_sum_ndd * inv_inc,
            dt->prof_t2b1, dt->prof_t2b2, dt->prof_t2b3, dt->prof_t2b4,
            dt->prof_t2b1 + dt->prof_t2b2 + dt->prof_t2b3 + dt->prof_t2b4) ;
    }
    if (dt->gpu_ctx != NULL) klu_cuda_ctx_destroy (dt->gpu_ctx) ;
    free (dt->tail_cols) ;
    free (dt->col_to_tail) ;
    free (dt->u_ext_len) ;
    free (dt->u_ext_off) ;
    free (dt->u_ext_pos) ;
    free (dt->u_in_off) ;
    free (dt->u_in_pos) ;
    free (dt->j_c21_split) ;
    free (dt->heavy_j_slot) ;
    free (dt->heavy_j_list) ;
    free (dt->D_delta) ;
    free (dt->U12_heavy) ;
    free (dt->dU_heavy) ;
    free (dt->dl_list) ;
    free (dt->du_h_dirty) ;
    free (dt->du_h_list) ;
    free (dt->du_c_dirty) ;
    free (dt->du_c_list) ;
    free (dt->dd_c_dirty) ;
    free (dt->dd_c_list) ;
    free (dt) ;
}

/* 6x128b NEON / 12-way unrolled sorted scatter into D_col[0..S-1] for contiguous tail */
static inline void klu_cuda_scatter_sub_off
(
    double * restrict D_col, const Int * restrict Lir,
    const double * restrict Lxr, double ujk, Int llen, Int row_off
)
{
    Int p = 0 ;
#if NGSPICE_OPT_SIMD && ARCH_HAS_NEON
    const float64x2_t vu = vdupq_n_f64 (ujk) ;
    while (p + 11 < llen)
    {
        Int r0 = Lir [p] - row_off ;
        if (Lir [p + 11] - Lir [p] == 11)
        {
            double * restrict dst = D_col + r0 ;
            const double * restrict src = Lxr + p ;
            float64x2_t d0 = vld1q_f64 (dst),      l0 = vld1q_f64 (src) ;
            float64x2_t d1 = vld1q_f64 (dst + 2),  l1 = vld1q_f64 (src + 2) ;
            float64x2_t d2 = vld1q_f64 (dst + 4),  l2 = vld1q_f64 (src + 4) ;
            float64x2_t d3 = vld1q_f64 (dst + 6),  l3 = vld1q_f64 (src + 6) ;
            float64x2_t d4 = vld1q_f64 (dst + 8),  l4 = vld1q_f64 (src + 8) ;
            float64x2_t d5 = vld1q_f64 (dst + 10), l5 = vld1q_f64 (src + 10) ;
            vst1q_f64 (dst,      vfmsq_f64 (d0, l0, vu)) ;
            vst1q_f64 (dst + 2,  vfmsq_f64 (d1, l1, vu)) ;
            vst1q_f64 (dst + 4,  vfmsq_f64 (d2, l2, vu)) ;
            vst1q_f64 (dst + 6,  vfmsq_f64 (d3, l3, vu)) ;
            vst1q_f64 (dst + 8,  vfmsq_f64 (d4, l4, vu)) ;
            vst1q_f64 (dst + 10, vfmsq_f64 (d5, l5, vu)) ;
            p += 12 ;
            continue ;
        }
        Int r1  = Lir [p + 1]  - row_off, r2  = Lir [p + 2]  - row_off, r3  = Lir [p + 3]  - row_off ;
        Int r4  = Lir [p + 4]  - row_off, r5  = Lir [p + 5]  - row_off, r6  = Lir [p + 6]  - row_off ;
        Int r7  = Lir [p + 7]  - row_off, r8  = Lir [p + 8]  - row_off, r9  = Lir [p + 9]  - row_off ;
        Int r10 = Lir [p + 10] - row_off, r11 = Lir [p + 11] - row_off ;
        double x0  = D_col [r0]  - Lxr [p]      * ujk ;
        double x1  = D_col [r1]  - Lxr [p + 1]  * ujk ;
        double x2  = D_col [r2]  - Lxr [p + 2]  * ujk ;
        double x3  = D_col [r3]  - Lxr [p + 3]  * ujk ;
        double x4  = D_col [r4]  - Lxr [p + 4]  * ujk ;
        double x5  = D_col [r5]  - Lxr [p + 5]  * ujk ;
        double x6  = D_col [r6]  - Lxr [p + 6]  * ujk ;
        double x7  = D_col [r7]  - Lxr [p + 7]  * ujk ;
        double x8  = D_col [r8]  - Lxr [p + 8]  * ujk ;
        double x9  = D_col [r9]  - Lxr [p + 9]  * ujk ;
        double x10 = D_col [r10] - Lxr [p + 10] * ujk ;
        double x11 = D_col [r11] - Lxr [p + 11] * ujk ;
        D_col [r0] = x0 ; D_col [r1] = x1 ; D_col [r2]  = x2 ;  D_col [r3]  = x3 ;
        D_col [r4] = x4 ; D_col [r5] = x5 ; D_col [r6]  = x6 ;  D_col [r7]  = x7 ;
        D_col [r8] = x8 ; D_col [r9] = x9 ; D_col [r10] = x10 ; D_col [r11] = x11 ;
        p += 12 ;
    }
#endif
    while (p + 3 < llen)
    {
        D_col [Lir [p]     - row_off] -= Lxr [p]     * ujk ;
        D_col [Lir [p + 1] - row_off] -= Lxr [p + 1] * ujk ;
        D_col [Lir [p + 2] - row_off] -= Lxr [p + 2] * ujk ;
        D_col [Lir [p + 3] - row_off] -= Lxr [p + 3] * ujk ;
        p += 4 ;
    }
    for ( ; p < llen ; p++)
        D_col [Lir [p] - row_off] -= Lxr [p] * ujk ;
}

/* Remapped scatter into D_col[0..S-1] via col_to_tail[] (when has_gaps == 1) */
static inline void klu_cuda_scatter_sub_map
(
    double * restrict D_col, const Int * restrict Lir,
    const double * restrict Lxr, double ujk, Int llen, const Int * restrict c2t
)
{
    Int p = 0 ;
    while (p + 3 < llen)
    {
        D_col [c2t [Lir [p]]]     -= Lxr [p]     * ujk ;
        D_col [c2t [Lir [p + 1]]] -= Lxr [p + 1] * ujk ;
        D_col [c2t [Lir [p + 2]]] -= Lxr [p + 2] * ujk ;
        D_col [c2t [Lir [p + 3]]] -= Lxr [p + 3] * ujk ;
        p += 4 ;
    }
    for ( ; p < llen ; p++)
        D_col [c2t [Lir [p]]] -= Lxr [p] * ujk ;
}

static inline void klu_cuda_scatter_delta_off
(
    double * restrict D_col, const Int * restrict Lir,
    const double * restrict Lxr, const double * restrict Lxr_prev,
    double u_new, double u_old, Int llen, Int row_off
)
{
    Int p = 0 ;
#if NGSPICE_OPT_SIMD && ARCH_HAS_NEON
    const float64x2_t vun = vdupq_n_f64 (u_new) ;
    const float64x2_t vuo = vdupq_n_f64 (u_old) ;
    while (p + 7 < llen)
    {
        Int r0 = Lir [p] - row_off ;
        if (Lir [p + 7] - Lir [p] == 7)
        {
            double * restrict dst = D_col + r0 ;
            const double * restrict ln = Lxr + p ;
            const double * restrict lo = Lxr_prev + p ;
            float64x2_t d0 = vld1q_f64 (dst),     d1 = vld1q_f64 (dst + 2) ;
            float64x2_t d2 = vld1q_f64 (dst + 4), d3 = vld1q_f64 (dst + 6) ;
            d0 = vfmaq_f64 (vfmsq_f64 (d0, vld1q_f64 (ln),     vun), vld1q_f64 (lo),     vuo) ;
            d1 = vfmaq_f64 (vfmsq_f64 (d1, vld1q_f64 (ln + 2), vun), vld1q_f64 (lo + 2), vuo) ;
            d2 = vfmaq_f64 (vfmsq_f64 (d2, vld1q_f64 (ln + 4), vun), vld1q_f64 (lo + 4), vuo) ;
            d3 = vfmaq_f64 (vfmsq_f64 (d3, vld1q_f64 (ln + 6), vun), vld1q_f64 (lo + 6), vuo) ;
            vst1q_f64 (dst, d0) ; vst1q_f64 (dst + 2, d1) ;
            vst1q_f64 (dst + 4, d2) ; vst1q_f64 (dst + 6, d3) ;
            p += 8 ;
            continue ;
        }
        D_col [Lir [p]     - row_off] -= (Lxr [p]     * u_new - Lxr_prev [p]     * u_old) ;
        D_col [Lir [p + 1] - row_off] -= (Lxr [p + 1] * u_new - Lxr_prev [p + 1] * u_old) ;
        D_col [Lir [p + 2] - row_off] -= (Lxr [p + 2] * u_new - Lxr_prev [p + 2] * u_old) ;
        D_col [Lir [p + 3] - row_off] -= (Lxr [p + 3] * u_new - Lxr_prev [p + 3] * u_old) ;
        D_col [Lir [p + 4] - row_off] -= (Lxr [p + 4] * u_new - Lxr_prev [p + 4] * u_old) ;
        D_col [Lir [p + 5] - row_off] -= (Lxr [p + 5] * u_new - Lxr_prev [p + 5] * u_old) ;
        D_col [Lir [p + 6] - row_off] -= (Lxr [p + 6] * u_new - Lxr_prev [p + 6] * u_old) ;
        D_col [Lir [p + 7] - row_off] -= (Lxr [p + 7] * u_new - Lxr_prev [p + 7] * u_old) ;
        p += 8 ;
    }
#endif
    while (p + 3 < llen)
    {
        D_col [Lir [p]     - row_off] -= (Lxr [p]     * u_new - Lxr_prev [p]     * u_old) ;
        D_col [Lir [p + 1] - row_off] -= (Lxr [p + 1] * u_new - Lxr_prev [p + 1] * u_old) ;
        D_col [Lir [p + 2] - row_off] -= (Lxr [p + 2] * u_new - Lxr_prev [p + 2] * u_old) ;
        D_col [Lir [p + 3] - row_off] -= (Lxr [p + 3] * u_new - Lxr_prev [p + 3] * u_old) ;
        p += 4 ;
    }
    for ( ; p < llen ; p++)
        D_col [Lir [p] - row_off] -= (Lxr [p] * u_new - Lxr_prev [p] * u_old) ;
}

static inline void klu_cuda_scatter_delta_map
(
    double * restrict D_col, const Int * restrict Lir,
    const double * restrict Lxr, const double * restrict Lxr_prev,
    double u_new, double u_old, Int llen, const Int * restrict c2t
)
{
    for (Int p = 0 ; p < llen ; p++)
        D_col [c2t [Lir [p]]] -= (Lxr [p] * u_new - Lxr_prev [p] * u_old) ;
}

/* Detect and allocate CUDA GPU generalized trailing separator supernode S x S
 * (works across non-contiguous sep_gaps by remapping rows via col_to_tail[]). */
static KLUDenseTailCUDA *klu_cuda_dense_tail_build
(
    Unit *LU, const Int *Lip, const Int *Llen, const Int *Uip, const Int *Ulen,
    Int nk, Int n_sep, const Int *sep_cols, int all_sorted
)
{
    if (!all_sorted || getenv ("NGSPICE_NO_CUDA_KLU") != NULL)
        return NULL ;

    int prof = (getenv ("NGSPICE_KLU_PROF") != NULL) ? 1 : 0 ;

    Int min_tail = KLU_CUDA_MIN_TAIL ;
    const char *env_min = getenv ("NGSPICE_CUDA_MIN_TAIL") ;
    if (env_min != NULL)
    {
        int v = atoi (env_min) ;
        if (v >= 64 && v <= 4096) min_tail = (Int) v ;
    }
    if (n_sep < min_tail)
        return NULL ;

    /* Allow scanning across sep_gaps by default (disable via NGSPICE_CUDA_NO_GAPS=1) */
    int allow_gaps = (getenv ("NGSPICE_CUDA_NO_GAPS") == NULL) ? 1 : 0 ;
    long long col_pct = 10LL ;
    long long cum_pct = 20LL ;
    if (!allow_gaps) { col_pct = 35LL ; cum_pct = 50LL ; }
    const char *env_cd = getenv ("NGSPICE_CUDA_TAIL_DENS") ;
    if (env_cd != NULL)
    {
        int v = atoi (env_cd) ;
        if (v >= 1 && v <= 95) { cum_pct = (long long) v ; col_pct = (v > 10) ? (long long) (v - 10) : 1LL ; }
    }
    Int max_tail = KLU_CUDA_MAX_TAIL ;
    const char *env_mt = getenv ("NGSPICE_CUDA_MAX_TAIL") ;
    if (env_mt != NULL)
    {
        int v = atoi (env_mt) ;
        if (v >= 256 && v <= 16384) max_tail = (Int) v ;
    }

    /* 1. Scan backwards through sep_cols[] for maximal suffix S <= max_tail meeting density */
    Int S = 0 ;
    long long cum_l_nnz = 0 ;
    Int best_S = 0 ;
    const char *break_why = "end_of_sep" ;
    Int break_si = -1, break_k = -1, break_ll = -1, break_rem = -1 ;
    for (Int si = n_sep - 1 ; si >= 0 && S < max_tail ; si--)
    {
        Int k = sep_cols [si] ;
        if (!allow_gaps && k != nk - 1 - S)
        {
            break_why = "col_gap" ; break_si = si ; break_k = k ; break ;
        }
        Int rem = S ; /* # trailing separator rows after k in sep_cols[] */
        Int ll = Llen [k] ;
        if (rem >= 64 && (long long) ll * 100LL < (long long) rem * col_pct)
        {
            /* Allow brief local dips if allow_gaps; track best_S via cumulative density */
            if (!allow_gaps)
            {
                break_why = "col_dens" ; break_si = si ; break_k = k ; break_ll = ll ; break_rem = rem ;
                break ;
            }
        }
        cum_l_nnz += ll ;
        S++ ;
        if (S >= min_tail)
        {
            long long tri = (long long) S * (long long) (S - 1) / 2LL ;
            if (tri > 0 && cum_l_nnz * 100LL >= tri * cum_pct)
                best_S = S ;
        }
    }
    if (S >= max_tail && best_S == max_tail) break_why = "max_tail" ;

    if (prof)
    {
        long long tri_b = (best_S > 1) ? ((long long) best_S * (long long) (best_S - 1) / 2LL) : 1LL ;
        long long nnz_b = 0 ;
        for (Int si = n_sep - best_S ; si < n_sep ; si++) nnz_b += Llen [sep_cols [si]] ;
        fprintf (stderr,
            "[KLU_CUDA_DIAG] n_sep=%d nk=%d allow_gaps=%d min_tail=%d max_tail=%d cum_pct=%lld | scan_S=%d best_S=%d (L22_dens=%.1f%%) break=%s(si=%d k=%d ll=%d rem=%d)\n",
            (int) n_sep, (int) nk, allow_gaps, (int) min_tail, (int) max_tail, cum_pct,
            (int) S, (int) best_S, 100.0 * (double) nnz_b / (double) tri_b,
            break_why, (int) break_si, (int) break_k, (int) break_ll, (int) break_rem) ;
    }

    S = best_S ;
    if (S < min_tail) return NULL ;

    Int si_start = n_sep - S ;
    Int k_d = sep_cols [si_start] ;
    int has_gaps = (k_d == nk - S && sep_cols [n_sep - 1] == nk - 1) ? 0 : 1 ;
    if (!has_gaps)
    {
        for (Int c = 0 ; c < S ; c++)
        {
            if (sep_cols [si_start + c] != k_d + c) { has_gaps = 1 ; break ; }
        }
    }

    /* 2. Build col_to_tail[nk] and verify strict ancestor closure: every L(:, T[c]) row lies in T[c+1..S-1]! */
    Int *tail_cols   = (Int *) malloc ((size_t) S * sizeof (Int)) ;
    Int *col_to_tail = (Int *) malloc ((size_t) nk * sizeof (Int)) ;
    if (!tail_cols || !col_to_tail) { free (tail_cols) ; free (col_to_tail) ; return NULL ; }
    for (Int i = 0 ; i < nk ; i++) col_to_tail [i] = -1 ;
    for (Int c = 0 ; c < S ; c++)
    {
        Int k = sep_cols [si_start + c] ;
        tail_cols [c] = k ;
        col_to_tail [k] = c ;
    }

    /* Verify L22 closure: if any column k in T has a row NOT in T, shrink T to the largest closed suffix! */
    Int bad_c = -1 ;
    for (Int c = S - 1 ; c >= 0 ; c--)
    {
        Int k = tail_cols [c] ;
        Int *Li, llen ; double *Lx ;
        GET_POINTER (LU, Lip, Llen, Li, Lx, k, llen) ;
        (void) Lx ;
        int ok = 1 ;
        for (Int lp = 0 ; lp < llen ; lp++)
        {
            Int tr = col_to_tail [Li [lp]] ;
            if (tr <= c) { ok = 0 ; break ; }
        }
        if (!ok) { bad_c = c ; break ; }
    }
    if (bad_c >= 0)
    {
        if (prof)
            fprintf (stderr, "[KLU_CUDA_DIAG] L22 closure break at c=%d (k=%d) -> shrinking S from %d to %d\n",
                     (int) bad_c, (int) tail_cols [bad_c], (int) S, (int) (S - (bad_c + 1))) ;
        Int drop = bad_c + 1 ;
        S -= drop ;
        if (S < min_tail) { free (tail_cols) ; free (col_to_tail) ; return NULL ; }
        si_start = n_sep - S ;
        k_d = sep_cols [si_start] ;
        for (Int i = 0 ; i < nk ; i++) col_to_tail [i] = -1 ;
        has_gaps = 0 ;
        for (Int c = 0 ; c < S ; c++)
        {
            Int k = sep_cols [si_start + c] ;
            tail_cols [c] = k ;
            col_to_tail [k] = c ;
            if (k != nk - S + c) has_gaps = 1 ;
        }
    }

    /* 3. Partition U(:, T[c]) into external (col_to_tail[Ui[up]] < 0) and internal (>= 0) */
    Int *u_ext_len = (Int *) malloc ((size_t) S * sizeof (Int)) ;
    Int *u_ext_off = has_gaps ? (Int *) malloc ((size_t) (S + 1) * sizeof (Int)) : NULL ;
    Int *u_in_off  = has_gaps ? (Int *) malloc ((size_t) (S + 1) * sizeof (Int)) : NULL ;
    if (!u_ext_len || (has_gaps && (!u_ext_off || !u_in_off)))
    {
        free (tail_cols) ; free (col_to_tail) ; free (u_ext_len) ; free (u_ext_off) ; free (u_in_off) ;
        return NULL ;
    }

    long long cum_u_nnz = 0 ;
    size_t tot_u_ext = 0, tot_u_in = 0 ;
    for (Int c = 0 ; c < S ; c++)
    {
        Int k = tail_cols [c] ;
        Int *Ui, ulen ; double *Ux ;
        GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
        (void) Ux ;
        if (!has_gaps)
        {
            Int split = ulen ;
            for (Int up = 0 ; up < ulen ; up++)
            {
                if (Ui [up] >= k_d) { split = up ; break ; }
            }
            for (Int up = split ; up < ulen ; up++)
            {
                if (Ui [up] < k_d || Ui [up] >= k)
                {
                    free (tail_cols) ; free (col_to_tail) ; free (u_ext_len) ;
                    return NULL ;
                }
            }
            u_ext_len [c] = split ;
            cum_u_nnz += (ulen - split) ;
        }
        else
        {
            u_ext_off [c] = (Int) tot_u_ext ;
            u_in_off [c]  = (Int) tot_u_in ;
            Int ne = 0, ni = 0 ;
            for (Int up = 0 ; up < ulen ; up++)
            {
                Int tr = col_to_tail [Ui [up]] ;
                if (tr < 0) ne++ ;
                else if (tr < c) ni++ ;
                else
                {
                    free (tail_cols) ; free (col_to_tail) ; free (u_ext_len) ; free (u_ext_off) ; free (u_in_off) ;
                    return NULL ;
                }
            }
            u_ext_len [c] = ne ;
            tot_u_ext += (size_t) ne ;
            tot_u_in  += (size_t) ni ;
            cum_u_nnz += ni ;
        }
    }
    Int *u_ext_pos = NULL, *u_in_pos = NULL ;
    if (has_gaps)
    {
        u_ext_off [S] = (Int) tot_u_ext ;
        u_in_off [S]  = (Int) tot_u_in ;
        u_ext_pos = (Int *) malloc ((tot_u_ext > 0 ? tot_u_ext : 1u) * sizeof (Int)) ;
        u_in_pos  = (Int *) malloc ((tot_u_in  > 0 ? tot_u_in  : 1u) * sizeof (Int)) ;
        if (!u_ext_pos || !u_in_pos)
        {
            free (tail_cols) ; free (col_to_tail) ; free (u_ext_len) ;
            free (u_ext_off) ; free (u_in_off) ; free (u_ext_pos) ; free (u_in_pos) ;
            return NULL ;
        }
        size_t pe = 0, pi = 0 ;
        for (Int c = 0 ; c < S ; c++)
        {
            Int k = tail_cols [c] ;
            Int *Ui, ulen ; double *Ux ;
            GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
            (void) Ux ;
            for (Int up = 0 ; up < ulen ; up++)
            {
                if (col_to_tail [Ui [up]] < 0) u_ext_pos [pe++] = up ;
                else                           u_in_pos  [pi++] = up ;
            }
        }
    }

    {
        long long tri = (long long) S * (long long) (S - 1) / 2LL ;
        if (tri > 0 && cum_u_nnz * 100LL < tri * cum_pct)
        {
            if (prof)
                fprintf (stderr, "[KLU_CUDA_DIAG] rejected on U22 density: %.1f%% < %lld%%\n",
                         100.0 * (double) cum_u_nnz / (double) tri, cum_pct) ;
            free (tail_cols) ; free (col_to_tail) ; free (u_ext_len) ;
            free (u_ext_off) ; free (u_in_off) ; free (u_ext_pos) ; free (u_in_pos) ;
            return NULL ;
        }
    }

    KLUDenseTailCUDA *dt = (KLUDenseTailCUDA *) calloc (1, sizeof (KLUDenseTailCUDA)) ;
    if (dt == NULL)
    {
        free (tail_cols) ; free (col_to_tail) ; free (u_ext_len) ;
        free (u_ext_off) ; free (u_in_off) ; free (u_ext_pos) ; free (u_in_pos) ;
        return NULL ;
    }
    dt->S = S ;
    dt->k_d = k_d ;
    dt->si_start = si_start ;
    dt->has_gaps = has_gaps ;
    dt->tail_cols = tail_cols ;
    dt->col_to_tail = col_to_tail ;
    dt->u_ext_len = u_ext_len ;
    dt->u_ext_off = u_ext_off ;
    dt->u_ext_pos = u_ext_pos ;
    dt->u_in_off  = u_in_off ;
    dt->u_in_pos  = u_in_pos ;

    /* 4. Compute L_11 / L_21 split for every external col j (col_to_tail[j] < 0) & find heavy GEMM cols */
    dt->j_c21_split  = (Int *) malloc ((size_t) nk * sizeof (Int)) ;
    dt->heavy_j_slot = (Int *) malloc ((size_t) nk * sizeof (Int)) ;
    Int *deg_u12     = (Int *) calloc ((size_t) nk, sizeof (Int)) ;
    if (!dt->j_c21_split || !dt->heavy_j_slot || !deg_u12)
    {
        free (deg_u12) ;
        klu_cuda_dense_tail_free (dt) ;
        return NULL ;
    }

    for (Int c = 0 ; c < S ; c++)
    {
        Int k = tail_cols [c] ;
        Int *Ui, ulen ; double *Ux ;
        GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
        (void) Ux ; (void) ulen ;
        if (!has_gaps)
        {
            Int u_ext = u_ext_len [c] ;
            for (Int up = 0 ; up < u_ext ; up++)
                deg_u12 [Ui [up]]++ ;
        }
        else
        {
            Int p0 = u_ext_off [c], p1 = u_ext_off [c + 1] ;
            for (Int pp = p0 ; pp < p1 ; pp++)
                deg_u12 [Ui [u_ext_pos [pp]]]++ ;
        }
    }

    /* Outer-product density gate (relaxed default 1.5% / min_dim 64 for Blackwell UMA Tensor Cores!) */
    long long s2 = (long long) S * (long long) S ;
    long long kh_pct_x10 = 15LL ; /* 1.5% default */
    const char *env_khp = getenv ("NGSPICE_CUDA_KHEAVY_PCT") ;
    if (env_khp != NULL)
    {
        double pv = atof (env_khp) ;
        if (pv >= 0.1 && pv <= 50.0) kh_pct_x10 = (long long) (pv * 10.0 + 0.5) ;
    }
    Int min_dim = 64 ;
    const char *env_khm = getenv ("NGSPICE_CUDA_KHEAVY_MIN") ;
    if (env_khm != NULL)
    {
        int mv = atoi (env_khm) ;
        if (mv >= 8 && mv <= 2048) min_dim = (Int) mv ;
    }

    Int K_heavy = 0 ;
    Int n_interleaved = 0 ;
    long long fma_l11 = 0, fma_l21_heavy = 0, fma_l21_sparse = 0 ;
    Int n_l21_sparse_cols = 0 ;
    for (Int j = 0 ; j < nk ; j++)
    {
        dt->heavy_j_slot [j] = -1 ;
        dt->j_c21_split [j] = 0 ;
        if (col_to_tail [j] >= 0) continue ;
        Int du = deg_u12 [j] ;
        if (du == 0) continue ;

        Int *Li_j, ll_j ; double *Lx_j ;
        GET_POINTER (LU, Lip, Llen, Li_j, Lx_j, j, ll_j) ;
        (void) Lx_j ;

        Int n_l11 = 0, n_l21 = 0 ;
        if (!has_gaps)
        {
            Int lo = 0, hi = ll_j ;
            while (lo < hi)
            {
                Int mid = lo + ((hi - lo) >> 1) ;
                if (Li_j [mid] < k_d) lo = mid + 1 ;
                else hi = mid ;
            }
            dt->j_c21_split [j] = lo ;
            n_l11 = lo ;
            n_l21 = ll_j - lo ;
        }
        else
        {
            Int first_l21 = ll_j, last_l11 = -1 ;
            for (Int p = 0 ; p < ll_j ; p++)
            {
                if (col_to_tail [Li_j [p]] < 0)
                {
                    n_l11++ ;
                    last_l11 = p ;
                }
                else
                {
                    if (first_l21 == ll_j) first_l21 = p ;
                    n_l21++ ;
                }
            }
            if (last_l11 < first_l21)
                dt->j_c21_split [j] = n_l11 ;
            else
            {
                dt->j_c21_split [j] = -1 ; /* interleaved L11 & L21 rows */
                n_interleaved++ ;
            }
        }

        fma_l11 += (long long) n_l11 * (long long) du ;
        if (n_l21 >= min_dim && du >= min_dim &&
            (long long) n_l21 * (long long) du * 1000LL >= s2 * kh_pct_x10)
        {
            dt->heavy_j_slot [j] = K_heavy++ ;
            fma_l21_heavy += (long long) n_l21 * (long long) du ;
        }
        else if (n_l21 > 0)
        {
            n_l21_sparse_cols++ ;
            fma_l21_sparse += (long long) n_l21 * (long long) du ;
        }
    }
    if (prof)
    {
        long long pre_sep_work = 0 ;
        for (Int si = 0 ; si < si_start ; si++)
        {
            Int k = sep_cols [si] ;
            Int *Ui, ulen ; double *Ux ;
            GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
            (void) Ux ;
            for (Int up = 0 ; up < ulen ; up++)
                pre_sep_work += (long long) Llen [Ui [up]] ;
        }
        fprintf (stderr,
            "[KLU_CUDA_FMA] S=%d(gaps=%d,interl=%d) pre_sep(%d cols)=%.2fG | 2B1: L11=%.2fG L21_sp(%d cols)=%.2fG | 2B2: L21_heavy(%d cols)=%.2fG (dense=%.2fG) | 2B3: LU=%.2fG\n",
            (int) S, has_gaps, (int) n_interleaved,
            (int) si_start, (double) pre_sep_work * 1e-9,
            (double) fma_l11 * 1e-9, (int) n_l21_sparse_cols, (double) fma_l21_sparse * 1e-9,
            (int) K_heavy, (double) fma_l21_heavy * 1e-9,
            (double) K_heavy * (double) S * (double) S * 1e-9,
            (double) S * (double) S * (double) S / 3.0 * 1e-9) ;
    }
    free (deg_u12) ;

    dt->K_heavy = K_heavy ;
    dt->heavy_j_list = (Int *) malloc ((size_t) (K_heavy > 0 ? K_heavy : 1) * sizeof (Int)) ;
    dt->dl_list      = (Int *) malloc ((size_t) (K_heavy > 0 ? K_heavy : 1) * sizeof (Int)) ;
    dt->du_h_dirty   = (uint8_t *) calloc ((size_t) (K_heavy > 0 ? K_heavy : 1), sizeof (uint8_t)) ;
    dt->du_h_list    = (Int *) malloc ((size_t) (K_heavy > 0 ? K_heavy : 1) * sizeof (Int)) ;
    dt->du_c_dirty   = (uint8_t *) calloc ((size_t) S, sizeof (uint8_t)) ;
    dt->du_c_list    = (Int *) malloc ((size_t) S * sizeof (Int)) ;
    dt->dd_c_dirty   = (uint8_t *) calloc ((size_t) S, sizeof (uint8_t)) ;
    dt->dd_c_list    = (Int *) malloc ((size_t) S * sizeof (Int)) ;
    if (!dt->heavy_j_list || !dt->dl_list || !dt->du_h_dirty || !dt->du_h_list ||
        !dt->du_c_dirty || !dt->du_c_list || !dt->dd_c_dirty || !dt->dd_c_list)
    {
        klu_cuda_dense_tail_free (dt) ;
        return NULL ;
    }
    for (Int j = 0 ; j < nk ; j++)
    {
        Int sl = dt->heavy_j_slot [j] ;
        if (sl >= 0) dt->heavy_j_list [sl] = j ;
    }

    dt->D_delta   = (double *) klu_cuda_alloc64 ((size_t) S * (size_t) S * sizeof (double)) ;
    dt->U12_heavy = (K_heavy > 0)
                    ? (double *) klu_cuda_alloc64 ((size_t) K_heavy * (size_t) S * sizeof (double))
                    : NULL ;
    dt->dU_heavy  = (K_heavy > 0)
                    ? (double *) klu_cuda_alloc64 ((size_t) K_heavy * (size_t) S * sizeof (double))
                    : NULL ;
    if (!dt->D_delta || (K_heavy > 0 && (!dt->U12_heavy || !dt->dU_heavy)))
    {
        klu_cuda_dense_tail_free (dt) ;
        return NULL ;
    }
    memset (dt->D_delta, 0, (size_t) S * (size_t) S * sizeof (double)) ;
    if (dt->dU_heavy != NULL)
        memset (dt->dU_heavy, 0, (size_t) K_heavy * (size_t) S * sizeof (double)) ;

    dt->gpu_ctx = klu_cuda_ctx_create ((int) S, (int) K_heavy, KLU_CUDA_KC) ;
    if (dt->gpu_ctx == NULL)
    {
        klu_cuda_dense_tail_free (dt) ;
        return NULL ;
    }
    return dt ;
}

/* Helper: pack column j's L21 rows into A_f32 or A_f64 column `ac` */
static inline void klu_cuda_pack_L21_f32 (
    float * restrict ac, Int S, int has_gaps, Int k_d, const Int * restrict c2t,
    const Int * restrict Li_j, const double * restrict Lx_eff, Int ll_j, Int p_sp)
{
    memset (ac, 0, (size_t) S * sizeof (float)) ;
    if (!has_gaps)
    {
        for (Int p = p_sp ; p < ll_j ; p++)
            ac [Li_j [p] - k_d] = (float) Lx_eff [p] ;
    }
    else if (p_sp >= 0)
    {
        for (Int p = p_sp ; p < ll_j ; p++)
            ac [c2t [Li_j [p]]] = (float) Lx_eff [p] ;
    }
    else
    {
        for (Int p = 0 ; p < ll_j ; p++)
        {
            Int tr = c2t [Li_j [p]] ;
            if (tr >= 0) ac [tr] = (float) Lx_eff [p] ;
        }
    }
}

static inline void klu_cuda_pack_L21_f64 (
    double * restrict ac, Int S, int has_gaps, Int k_d, const Int * restrict c2t,
    const Int * restrict Li_j, const double * restrict Lx_eff, Int ll_j, Int p_sp)
{
    memset (ac, 0, (size_t) S * sizeof (double)) ;
    if (!has_gaps)
    {
        for (Int p = p_sp ; p < ll_j ; p++)
            ac [Li_j [p] - k_d] = Lx_eff [p] ;
    }
    else if (p_sp >= 0)
    {
        for (Int p = p_sp ; p < ll_j ; p++)
            ac [c2t [Li_j [p]]] = Lx_eff [p] ;
    }
    else
    {
        for (Int p = 0 ; p < ll_j ; p++)
        {
            Int tr = c2t [Li_j [p]] ;
            if (tr >= 0) ac [tr] = Lx_eff [p] ;
        }
    }
}

static inline void klu_cuda_pack_dL21_f32 (
    float * restrict ac, Int S, int has_gaps, Int k_d, const Int * restrict c2t,
    const Int * restrict Li_j, const double * restrict Lx_j, const double * restrict Lx_prev_j,
    Int ll_j, Int p_sp)
{
    memset (ac, 0, (size_t) S * sizeof (float)) ;
    if (!has_gaps)
    {
        for (Int p = p_sp ; p < ll_j ; p++)
            ac [Li_j [p] - k_d] = (float) (Lx_j [p] - Lx_prev_j [p]) ;
    }
    else if (p_sp >= 0)
    {
        for (Int p = p_sp ; p < ll_j ; p++)
            ac [c2t [Li_j [p]]] = (float) (Lx_j [p] - Lx_prev_j [p]) ;
    }
    else
    {
        for (Int p = 0 ; p < ll_j ; p++)
        {
            Int tr = c2t [Li_j [p]] ;
            if (tr >= 0) ac [tr] = (float) (Lx_j [p] - Lx_prev_j [p]) ;
        }
    }
}

static inline void klu_cuda_pack_dL21_f64 (
    double * restrict ac, Int S, int has_gaps, Int k_d, const Int * restrict c2t,
    const Int * restrict Li_j, const double * restrict Lx_j, const double * restrict Lx_prev_j,
    Int ll_j, Int p_sp)
{
    memset (ac, 0, (size_t) S * sizeof (double)) ;
    if (!has_gaps)
    {
        for (Int p = p_sp ; p < ll_j ; p++)
            ac [Li_j [p] - k_d] = Lx_j [p] - Lx_prev_j [p] ;
    }
    else if (p_sp >= 0)
    {
        for (Int p = p_sp ; p < ll_j ; p++)
            ac [c2t [Li_j [p]]] = Lx_j [p] - Lx_prev_j [p] ;
    }
    else
    {
        for (Int p = 0 ; p < ll_j ; p++)
        {
            Int tr = c2t [Li_j [p]] ;
            if (tr >= 0) ac [tr] = Lx_j [p] - Lx_prev_j [p] ;
        }
    }
}

/* Execute CUDA-accelerated dense trailing block refactor (2B-1..2B-4) INSIDE caller's #pragma omp parallel */
static void klu_cuda_dense_tail_exec_omp
(
    KLUDenseTailCUDA *dt, int tid,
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
    int halt_if_sing, volatile int *abort_sing_p, Int *min_sing_col_p, int *has_nan_p,
    int *used_ozaki_out
)
{
    const Int S        = dt->S ;
    const Int k_d      = dt->k_d ;
    const Int si_start = dt->si_start ;
    const Int K_heavy  = dt->K_heavy ;
    const int has_gaps = dt->has_gaps ;
    const Int * restrict tail_cols    = dt->tail_cols ;
    const Int * restrict c2t          = dt->col_to_tail ;
    const Int * restrict u_ext_len    = dt->u_ext_len ;
    const Int * restrict u_ext_off    = dt->u_ext_off ;
    const Int * restrict u_ext_pos    = dt->u_ext_pos ;
    const Int * restrict u_in_off     = dt->u_in_off ;
    const Int * restrict u_in_pos     = dt->u_in_pos ;
    const Int * restrict j_c21_split  = dt->j_c21_split ;
    const Int * restrict heavy_j_slot = dt->heavy_j_slot ;
    const Int * restrict heavy_j_list = dt->heavy_j_list ;
    const int use_um     = klu_cuda_is_um (dt->gpu_ctx) ;
    const int direct_f32 = (use_um && klu_cuda_is_f32_mode (dt->gpu_ctx)) ? 1 : 0 ;
    double * restrict D_prev_host = klu_cuda_get_D_prev_host (dt->gpu_ctx) ;
    double * restrict D_delta     = dt->D_delta ;
    double * restrict U12_heavy   = dt->U12_heavy ;
    double * restrict dU_heavy    = dt->dU_heavy ;

    double t_s0 = (tid == 0) ? omp_get_wtime () : 0.0 ;

    #pragma omp single
    {
        int can_inc = (use_inc_d && dt->d_prev_valid && dt->d_inc_streak < KLU_CUDA_INC_MAX_STREAK &&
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
        dt->cur_N_dd = 0 ;
        dt->cur_gpu_err = 0 ;
    }

    int do_inc = dt->cur_do_inc ;
    int use_lx_eff_full = (use_inc_d && lx_prev_arr != NULL && loff_arr != NULL && col_dirty != NULL) ? 1 : 0 ;

    double t_s1 = 0.0 ;
    if (!do_inc)
    {
        /* ------------------------------------------------------------------ */
        /* Step 2B-1 (Full): L_11 \ A_12 + sparse L_21 scatter into D_prev    */
        /* ------------------------------------------------------------------ */
        if (use_um)
        {
            #pragma omp single
            {
                klu_cuda_zero_D_prev (dt->gpu_ctx) ;
            }
        }
        #pragma omp for schedule(dynamic, 8)
        for (Int c = 0 ; c < S ; c++)
        {
            Int k = tail_cols [c] ;
            double * restrict dc = D_prev_host + (size_t) c * (size_t) S ;
            if (!use_um)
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
                    if (!has_gaps)
                    {
                        if (row < k_d) Xr [row] = val ;
                        else           dc [row - k_d] = val ;
                    }
                    else
                    {
                        Int tr = c2t [row] ;
                        if (tr < 0) Xr [row] = val ;
                        else        dc [tr] = val ;
                    }
                }
            }
            else
            {
                for (Int t = t0, ai = 0 ; t < t1 ; t++, ai++)
                {
                    Int row = ref_blk_row [t] ;
                    double val = Az_eff [ref_blk_p [t]] ;
                    if (ap_k != NULL) ap_k [ai] = val ;
                    if (!has_gaps)
                    {
                        if (row < k_d) Xr [row] = val ;
                        else           dc [row - k_d] = val ;
                    }
                    else
                    {
                        Int tr = c2t [row] ;
                        if (tr < 0) Xr [row] = val ;
                        else        dc [tr] = val ;
                    }
                }
            }

            Int *Ui, ulen ;
            double *Ux ;
            GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
            (void) ulen ;
            Int n_ue = u_ext_len [c] ;
            const Int * restrict uep = has_gaps ? (u_ext_pos + u_ext_off [c]) : NULL ;

            for (Int iu = 0 ; iu < n_ue ; iu++)
            {
                Int up = has_gaps ? uep [iu] : iu ;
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
                Int hslot = heavy_j_slot [j] ;
                if (p_sp >= 0)
                {
                    if (p_sp > 0)
                        klu_scatter_sub_sorted (Xr, Li_j, Lx_eff, ujk, p_sp) ;
                    if (p_sp < ll_j)
                    {
                        if (hslot >= 0)
                            u12_c [hslot] = ujk ;
                        else if (!has_gaps)
                            klu_cuda_scatter_sub_off (dc, Li_j + p_sp, Lx_eff + p_sp, ujk, ll_j - p_sp, k_d) ;
                        else
                            klu_cuda_scatter_sub_map (dc, Li_j + p_sp, Lx_eff + p_sp, ujk, ll_j - p_sp, c2t) ;
                    }
                }
                else
                {
                    if (hslot >= 0) u12_c [hslot] = ujk ;
                    for (Int p = 0 ; p < ll_j ; p++)
                    {
                        Int row = Li_j [p] ;
                        Int tr = c2t [row] ;
                        if (tr < 0) Xr [row] -= Lx_eff [p] * ujk ;
                        else if (hslot < 0) dc [tr] -= Lx_eff [p] * ujk ;
                    }
                }
            }
        }
        /* Implicit barrier */
        t_s1 = (tid == 0) ? omp_get_wtime () : 0.0 ;

        #pragma omp single
        {
            klu_cuda_upload_D_prev_full (dt->gpu_ctx) ;
        }

        /* ------------------------------------------------------------------ */
        /* Step 2B-2 (Full): Double-buffered async GPU GEMM d_D_prev -= L21*U */
        /* ------------------------------------------------------------------ */
        for (Int k0 = 0, step = 0 ; k0 < K_heavy ; k0 += KLU_CUDA_KC, step++)
        {
            Int kb = (k0 + KLU_CUDA_KC <= K_heavy) ? KLU_CUDA_KC : (K_heavy - k0) ;
            int buf = (int) (step & 1) ;

            if (step >= 2)
            {
                #pragma omp single
                {
                    klu_cuda_wait_panel (dt->gpu_ctx, buf) ;
                }
            }

            if (direct_f32)
            {
                float * restrict A_f32 = klu_cuda_get_h_Af32_buf (dt->gpu_ctx, buf) ;
                float * restrict B_f32 = klu_cuda_get_h_Bf32_buf (dt->gpu_ctx, buf) ;
                #pragma omp for schedule(static)
                for (Int kk = 0 ; kk < kb ; kk++)
                {
                    Int j = heavy_j_list [k0 + kk] ;
                    Int *Li_j, ll_j ; double *Lx_j ;
                    GET_POINTER (LU, Lip, Llen, Li_j, Lx_j, j, ll_j) ;
                    const double *Lx_eff = (!use_lx_eff_full || (col_dirty [j] & 1u) != 0)
                                           ? Lx_j : (lx_prev_arr + loff_arr [k1 + j]) ;
                    klu_cuda_pack_L21_f32 (A_f32 + (size_t) kk * (size_t) S, S, has_gaps, k_d, c2t,
                                           Li_j, Lx_eff, ll_j, j_c21_split [j]) ;
                }
                #pragma omp for schedule(static)
                for (Int c = 0 ; c < S ; c++)
                {
                    const double * restrict src = U12_heavy + (size_t) c * (size_t) K_heavy + k0 ;
                    float * restrict dst = B_f32 + (size_t) c * (size_t) kb ;
                    for (Int kk = 0 ; kk < kb ; kk++)
                        dst [kk] = (float) src [kk] ;
                }
            }
            else
            {
                double * restrict h_A_pin = klu_cuda_get_h_A_buf (dt->gpu_ctx, buf) ;
                double * restrict h_B_pin = klu_cuda_get_h_B_buf (dt->gpu_ctx, buf) ;
                #pragma omp for schedule(static)
                for (Int kk = 0 ; kk < kb ; kk++)
                {
                    Int j = heavy_j_list [k0 + kk] ;
                    Int *Li_j, ll_j ; double *Lx_j ;
                    GET_POINTER (LU, Lip, Llen, Li_j, Lx_j, j, ll_j) ;
                    const double *Lx_eff = (!use_lx_eff_full || (col_dirty [j] & 1u) != 0)
                                           ? Lx_j : (lx_prev_arr + loff_arr [k1 + j]) ;
                    klu_cuda_pack_L21_f64 (h_A_pin + (size_t) kk * (size_t) S, S, has_gaps, k_d, c2t,
                                           Li_j, Lx_eff, ll_j, j_c21_split [j]) ;
                }
                #pragma omp for schedule(static)
                for (Int c = 0 ; c < S ; c++)
                {
                    memcpy (h_B_pin + (size_t) c * (size_t) kb,
                            U12_heavy + (size_t) c * (size_t) K_heavy + k0,
                            (size_t) kb * sizeof (double)) ;
                }
            }
            #pragma omp single
            {
                klu_cuda_schur_gemm_contig_buf (dt->gpu_ctx, (int) kb, buf, direct_f32) ;
            }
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
        uint8_t * restrict dd_c_dirty = dt->dd_c_dirty ;

        #pragma omp for schedule(dynamic, 8)
        for (Int c = 0 ; c < S ; c++)
        {
            Int k = tail_cols [c] ;
            double * restrict dc = D_delta + (size_t) c * (size_t) S ;
            double * restrict u12_c = (K_heavy > 0) ? (U12_heavy + (size_t) c * (size_t) K_heavy) : NULL ;
            double * restrict du12_c = (K_heavy > 0) ? (dU_heavy + (size_t) c * (size_t) K_heavy) : NULL ;
            double * restrict Ux_prev_k = sep_Ux_prev + sep_ux_off [si_start + c] ;
            double ux_zero_tol = 1.0e-10 * fabs (Udiag [k1 + k]) ;
            uint8_t c_has_du = 0 ;
            uint8_t c_has_dd = 0 ;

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
                            if (!has_gaps)
                            {
                                if (row < k_d) Xr [row] += da ;
                                else           { dc [row - k_d] += da ; c_has_dd = 1 ; }
                            }
                            else
                            {
                                Int tr = c2t [row] ;
                                if (tr < 0) Xr [row] += da ;
                                else        { dc [tr] += da ; c_has_dd = 1 ; }
                            }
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
                            if (!has_gaps)
                            {
                                if (row < k_d) Xr [row] += da ;
                                else           { dc [row - k_d] += da ; c_has_dd = 1 ; }
                            }
                            else
                            {
                                Int tr = c2t [row] ;
                                if (tr < 0) Xr [row] += da ;
                                else        { dc [tr] += da ; c_has_dd = 1 ; }
                            }
                        }
                    }
                }
            }

            Int *Ui, ulen ;
            double *Ux ;
            GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
            (void) ulen ;
            Int n_ue = u_ext_len [c] ;
            const Int * restrict uep = has_gaps ? (u_ext_pos + u_ext_off [c]) : NULL ;

            for (Int iu = 0 ; iu < n_ue ; iu++)
            {
                Int up = has_gaps ? uep [iu] : iu ;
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
                    Int *Li_j, ll_j ; double *Lx_dummy ;
                    GET_POINTER (LU, Lip, Llen, Li_j, Lx_dummy, j, ll_j) ;
                    (void) Lx_dummy ;
                    const double *Lx_prev_j = lx_prev_arr + loff_arr [k1 + j] ;
                    Int p_sp = j_c21_split [j] ;
                    Int hslot = heavy_j_slot [j] ;
                    if (p_sp >= 0)
                    {
                        if (p_sp > 0)
                            klu_scatter_sub_sorted (Xr, Li_j, Lx_prev_j, du_scat, p_sp) ;
                        if (p_sp < ll_j)
                        {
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
                                if (!has_gaps)
                                    klu_cuda_scatter_sub_off (dc, Li_j + p_sp, Lx_prev_j + p_sp, du_scat, ll_j - p_sp, k_d) ;
                                else
                                    klu_cuda_scatter_sub_map (dc, Li_j + p_sp, Lx_prev_j + p_sp, du_scat, ll_j - p_sp, c2t) ;
                                c_has_dd = 1 ;
                            }
                        }
                    }
                    else
                    {
                        if (hslot >= 0)
                        {
                            u12_c [hslot] = u_true ;
                            du12_c [hslot] = du_scat ;
                            c_has_du = 1 ;
                            if (!du_h_dirty [hslot])
                                __atomic_store_n (&du_h_dirty [hslot], 1, __ATOMIC_RELAXED) ;
                        }
                        for (Int p = 0 ; p < ll_j ; p++)
                        {
                            Int row = Li_j [p] ;
                            Int tr = c2t [row] ;
                            if (tr < 0) Xr [row] -= Lx_prev_j [p] * du_scat ;
                            else if (hslot < 0) { dc [tr] -= Lx_prev_j [p] * du_scat ; c_has_dd = 1 ; }
                        }
                    }
                }
                else
                {
                    Ux_prev_k [up] = u_true ;
                    if (u_true != 0.0 || u_old != 0.0)
                    {
                        Int *Li_j, ll_j ; double *Lx_j ;
                        GET_POINTER (LU, Lip, Llen, Li_j, Lx_j, j, ll_j) ;
                        const double *Lx_prev_j = lx_prev_arr + loff_arr [k1 + j] ;
                        Int p_sp = j_c21_split [j] ;
                        Int hslot = heavy_j_slot [j] ;
                        if (p_sp >= 0)
                        {
                            if (p_sp > 0)
                                klu_scatter_delta_sorted (Xr, Li_j, Lx_j, Lx_prev_j, u_true, u_old, p_sp) ;
                            if (p_sp < ll_j)
                            {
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
                                    if (!has_gaps)
                                        klu_cuda_scatter_delta_off (dc, Li_j + p_sp, Lx_j + p_sp, Lx_prev_j + p_sp,
                                                                    u_true, u_old, ll_j - p_sp, k_d) ;
                                    else
                                        klu_cuda_scatter_delta_map (dc, Li_j + p_sp, Lx_j + p_sp, Lx_prev_j + p_sp,
                                                                    u_true, u_old, ll_j - p_sp, c2t) ;
                                    c_has_dd = 1 ;
                                }
                            }
                        }
                        else
                        {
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
                            for (Int p = 0 ; p < ll_j ; p++)
                            {
                                Int row = Li_j [p] ;
                                Int tr = c2t [row] ;
                                double dval = Lx_j [p] * u_true - Lx_prev_j [p] * u_old ;
                                if (tr < 0) Xr [row] -= dval ;
                                else if (hslot < 0) { dc [tr] -= dval ; c_has_dd = 1 ; }
                            }
                        }
                    }
                }
            }
            du_c_dirty [c] = c_has_du ;
            dd_c_dirty [c] = c_has_dd ;
        }
        /* Implicit barrier */
        t_s1 = (tid == 0) ? omp_get_wtime () : 0.0 ;

        #pragma omp single
        {
            Int k_du = 0, n_du = 0, n_dd = 0 ;
            for (Int h = 0 ; h < K_heavy ; h++)
            {
                if (du_h_dirty [h]) { du_h_dirty [h] = 0 ; dt->du_h_list [k_du++] = h ; }
            }
            for (Int c = 0 ; c < S ; c++)
            {
                if (du_c_dirty [c]) { du_c_dirty [c] = 0 ; dt->du_c_list [n_du++] = c ; }
                if (dd_c_dirty [c]) { dd_c_dirty [c] = 0 ; dt->dd_c_list [n_dd++] = c ; }
            }
            dt->cur_K_du = k_du ;
            dt->cur_N_du = n_du ;
            dt->cur_N_dd = n_dd ;
            dt->d_inc_streak++ ;
        }

        /* 2B-2a: Apply compact sparse delta columns to GPU-resident d_D_prev */
        Int N_dd = dt->cur_N_dd ;
        int dd_used_col0 = 0 ;
        if (N_dd > 0)
        {
            double * restrict D_stage = klu_cuda_get_D_delta_stage (dt->gpu_ctx) ;
            int * restrict h_col0 = klu_cuda_get_h_col_buf (dt->gpu_ctx, 0) ;
            #pragma omp for schedule(static)
            for (Int i = 0 ; i < N_dd ; i++)
            {
                Int c = dt->dd_c_list [i] ;
                h_col0 [i] = (int) c ;
                memcpy (D_stage + (size_t) i * (size_t) S,
                        D_delta + (size_t) c * (size_t) S,
                        (size_t) S * sizeof (double)) ;
                memset (D_delta + (size_t) c * (size_t) S, 0, (size_t) S * sizeof (double)) ;
            }
            #pragma omp single
            {
                klu_cuda_add_D_prev_cols (dt->gpu_ctx, (int) N_dd, 0) ;
            }
            dd_used_col0 = 1 ;
        }

        /* 2B-2b: GPU GEMM 1: d_D_prev -= dL_21(dl_list) * U12_heavy(dl_list, :) */
        Int K_dl = dt->cur_K_dl ;
        int dl_step = 0 ;
        for (Int k0 = 0 ; k0 < K_dl ; k0 += KLU_CUDA_KC, dl_step++)
        {
            Int kb = (k0 + KLU_CUDA_KC <= K_dl) ? KLU_CUDA_KC : (K_dl - k0) ;
            int buf = dl_step & 1 ;
            if (dl_step >= 2)
            {
                #pragma omp single
                {
                    klu_cuda_wait_panel (dt->gpu_ctx, buf) ;
                }
            }
            if (direct_f32)
            {
                float * restrict A_f32 = klu_cuda_get_h_Af32_buf (dt->gpu_ctx, buf) ;
                float * restrict B_f32 = klu_cuda_get_h_Bf32_buf (dt->gpu_ctx, buf) ;
                #pragma omp for schedule(static)
                for (Int kk = 0 ; kk < kb ; kk++)
                {
                    Int h = dt->dl_list [k0 + kk] ;
                    Int j = heavy_j_list [h] ;
                    Int *Li_j, ll_j ; double *Lx_j ;
                    GET_POINTER (LU, Lip, Llen, Li_j, Lx_j, j, ll_j) ;
                    const double *Lx_prev_j = lx_prev_arr + loff_arr [k1 + j] ;
                    klu_cuda_pack_dL21_f32 (A_f32 + (size_t) kk * (size_t) S, S, has_gaps, k_d, c2t,
                                            Li_j, Lx_j, Lx_prev_j, ll_j, j_c21_split [j]) ;
                }
                #pragma omp for schedule(static)
                for (Int c = 0 ; c < S ; c++)
                {
                    const double *u12_c = U12_heavy + (size_t) c * (size_t) K_heavy ;
                    float *bc = B_f32 + (size_t) c * (size_t) kb ;
                    for (Int kk = 0 ; kk < kb ; kk++)
                        bc [kk] = (float) u12_c [dt->dl_list [k0 + kk]] ;
                }
            }
            else
            {
                double * restrict h_A_pin = klu_cuda_get_h_A_buf (dt->gpu_ctx, buf) ;
                double * restrict h_B_pin = klu_cuda_get_h_B_buf (dt->gpu_ctx, buf) ;
                #pragma omp for schedule(static)
                for (Int kk = 0 ; kk < kb ; kk++)
                {
                    Int h = dt->dl_list [k0 + kk] ;
                    Int j = heavy_j_list [h] ;
                    Int *Li_j, ll_j ; double *Lx_j ;
                    GET_POINTER (LU, Lip, Llen, Li_j, Lx_j, j, ll_j) ;
                    const double *Lx_prev_j = lx_prev_arr + loff_arr [k1 + j] ;
                    klu_cuda_pack_dL21_f64 (h_A_pin + (size_t) kk * (size_t) S, S, has_gaps, k_d, c2t,
                                            Li_j, Lx_j, Lx_prev_j, ll_j, j_c21_split [j]) ;
                }
                #pragma omp for schedule(static)
                for (Int c = 0 ; c < S ; c++)
                {
                    const double *u12_c = U12_heavy + (size_t) c * (size_t) K_heavy ;
                    double *bc = h_B_pin + (size_t) c * (size_t) kb ;
                    for (Int kk = 0 ; kk < kb ; kk++)
                        bc [kk] = u12_c [dt->dl_list [k0 + kk]] ;
                }
            }
            #pragma omp single
            {
                klu_cuda_schur_gemm_contig_buf (dt->gpu_ctx, (int) kb, buf, direct_f32) ;
            }
        }

        /* 2B-2c: GPU GEMM 2: d_D_prev(:, du_c) -= L_21_prev(du_h) * dU_heavy(du_h, du_c) */
        Int K_du = dt->cur_K_du ;
        Int N_du = dt->cur_N_du ;
        if (K_du > 0 && N_du > 0)
        {
            const Int * restrict du_h_list = dt->du_h_list ;
            const Int * restrict du_c_list = dt->du_c_list ;
            int du_step = dl_step ;
            for (Int k0 = 0 ; k0 < K_du ; k0 += KLU_CUDA_KC, du_step++)
            {
                Int kb = (k0 + KLU_CUDA_KC <= K_du) ? KLU_CUDA_KC : (K_du - k0) ;
                int buf = du_step & 1 ;
                if (du_step >= 2 || (buf == 0 && dd_used_col0))
                {
                    #pragma omp single
                    {
                        klu_cuda_wait_panel (dt->gpu_ctx, buf) ;
                    }
                    if (buf == 0) dd_used_col0 = 0 ;
                }
                int * restrict h_col = klu_cuda_get_h_col_buf (dt->gpu_ctx, buf) ;
                if (direct_f32)
                {
                    float * restrict A_f32 = klu_cuda_get_h_Af32_buf (dt->gpu_ctx, buf) ;
                    float * restrict B_f32 = klu_cuda_get_h_Bf32_buf (dt->gpu_ctx, buf) ;
                    #pragma omp for schedule(static)
                    for (Int kk = 0 ; kk < kb ; kk++)
                    {
                        Int h = du_h_list [k0 + kk] ;
                        Int j = heavy_j_list [h] ;
                        Int *Li_j, ll_j ; double *Lx_dummy ;
                        GET_POINTER (LU, Lip, Llen, Li_j, Lx_dummy, j, ll_j) ;
                        (void) Lx_dummy ;
                        const double *Lx_prev_j = lx_prev_arr + loff_arr [k1 + j] ;
                        klu_cuda_pack_L21_f32 (A_f32 + (size_t) kk * (size_t) S, S, has_gaps, k_d, c2t,
                                               Li_j, Lx_prev_j, ll_j, j_c21_split [j]) ;
                    }
                    #pragma omp for schedule(static)
                    for (Int i = 0 ; i < N_du ; i++)
                    {
                        Int c = du_c_list [i] ;
                        h_col [i] = (int) c ;
                        const double *du12_c = dU_heavy + (size_t) c * (size_t) K_heavy ;
                        float *bc = B_f32 + (size_t) i * (size_t) kb ;
                        for (Int kk = 0 ; kk < kb ; kk++)
                            bc [kk] = (float) du12_c [du_h_list [k0 + kk]] ;
                    }
                }
                else
                {
                    double * restrict h_A_pin = klu_cuda_get_h_A_buf (dt->gpu_ctx, buf) ;
                    double * restrict h_B_pin = klu_cuda_get_h_B_buf (dt->gpu_ctx, buf) ;
                    #pragma omp for schedule(static)
                    for (Int kk = 0 ; kk < kb ; kk++)
                    {
                        Int h = du_h_list [k0 + kk] ;
                        Int j = heavy_j_list [h] ;
                        Int *Li_j, ll_j ; double *Lx_dummy ;
                        GET_POINTER (LU, Lip, Llen, Li_j, Lx_dummy, j, ll_j) ;
                        (void) Lx_dummy ;
                        const double *Lx_prev_j = lx_prev_arr + loff_arr [k1 + j] ;
                        klu_cuda_pack_L21_f64 (h_A_pin + (size_t) kk * (size_t) S, S, has_gaps, k_d, c2t,
                                               Li_j, Lx_prev_j, ll_j, j_c21_split [j]) ;
                    }
                    #pragma omp for schedule(static)
                    for (Int i = 0 ; i < N_du ; i++)
                    {
                        Int c = du_c_list [i] ;
                        h_col [i] = (int) c ;
                        const double *du12_c = dU_heavy + (size_t) c * (size_t) K_heavy ;
                        double *bc = h_B_pin + (size_t) i * (size_t) kb ;
                        for (Int kk = 0 ; kk < kb ; kk++)
                            bc [kk] = du12_c [du_h_list [k0 + kk]] ;
                    }
                }
                #pragma omp single
                {
                    klu_cuda_schur_gemm_indexed_buf (dt->gpu_ctx, (int) kb, (int) N_du, buf, direct_f32) ;
                }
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

    /* ---------------------------------------------------------------------- */
    /* Step 2B-3: GPU Blocked Unpivoted Dense LU of D (S x S)                 */
    /* ---------------------------------------------------------------------- */
    double t_s2 = (tid == 0) ? omp_get_wtime () : 0.0 ;
    #pragma omp single
    {
        int c_start = 0 ;
        if (do_inc && dt->cur_K_dl == 0 && klu_cuda_is_lu_valid (dt->gpu_ctx))
        {
            c_start = (int) S ;
            if (dt->cur_N_dd > 0 && (int) dt->dd_c_list [0] < c_start)
                c_start = (int) dt->dd_c_list [0] ;
            if (dt->cur_K_du > 0 && dt->cur_N_du > 0 && (int) dt->du_c_list [0] < c_start)
                c_start = (int) dt->du_c_list [0] ;
        }
        int min_sing_loc = (int) S ;
        int gpu_nan = 0 ;
        dt->cur_gpu_err = klu_cuda_dense_lu_exec (dt->gpu_ctx, &c_start, &min_sing_loc, &gpu_nan) ;
        dt->cur_lu_cstart = c_start ;
        if (min_sing_loc < (int) S)
        {
            Int gcol = k1 + tail_cols [min_sing_loc] ;
            if (gcol < *min_sing_col_p) *min_sing_col_p = gcol ;
            __atomic_store_n (has_nan_p, 1, __ATOMIC_RELAXED) ;
            if (halt_if_sing)
                __atomic_store_n (abort_sing_p, 1, __ATOMIC_RELAXED) ;
        }
        if (gpu_nan || dt->cur_gpu_err != 0)
            __atomic_store_n (has_nan_p, 1, __ATOMIC_RELAXED) ;
        if (used_ozaki_out != NULL && klu_cuda_used_ozaki (dt->gpu_ctx))
            *used_ozaki_out = 1 ;
    }
    /* Implicit barrier */

    /* ---------------------------------------------------------------------- */
    /* Step 2B-4: Copy factored D (direct FP32 on UM, else FP64) -> KLU LU    */
    /* ---------------------------------------------------------------------- */
    double t_s3 = (tid == 0) ? omp_get_wtime () : 0.0 ;
    if (!halt_if_sing || !__atomic_load_n (abort_sing_p, __ATOMIC_RELAXED))
    {
        Int c_start = (Int) dt->cur_lu_cstart ;
        int lu_f32 = (use_um && klu_cuda_last_lu_is_f32 (dt->gpu_ctx)) ? 1 : 0 ;
        const float  * restrict D_f32 = lu_f32 ? klu_cuda_get_D_lu_f32_host (dt->gpu_ctx) : NULL ;
        const double * restrict D_f64 = lu_f32 ? NULL : klu_cuda_get_D_lu_f64_host (dt->gpu_ctx) ;

        if (c_start > 0 && sep_done != NULL)
        {
            #pragma omp for schedule(static) nowait
            for (Int c = 0 ; c < c_start ; c++)
                __atomic_store_n (&sep_done [(size_t) (si_start + c) * 16u], cur_epoch, __ATOMIC_RELEASE) ;
        }

        #pragma omp for schedule(static)
        for (Int c = c_start ; c < S ; c++)
        {
            Int k = tail_cols [c] ;
            Int *Ui, ulen, *Li, llen ;
            double *Ux, *Lx ;
            GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
            GET_POINTER (LU, Lip, Llen, Li, Lx, k, llen) ;

            double piv ;
            if (lu_f32)
            {
                const float * restrict dc = D_f32 + (size_t) c * (size_t) S ;
                if (!has_gaps)
                {
                    Int u_ext = u_ext_len [c] ;
                    for (Int up = u_ext ; up < ulen ; up++)
                        Ux [up] = (double) dc [Ui [up] - k_d] ;
                    for (Int lp = 0 ; lp < llen ; lp++)
                        Lx [lp] = (double) dc [Li [lp] - k_d] ;
                }
                else
                {
                    Int q0 = u_in_off [c], q1 = u_in_off [c + 1] ;
                    for (Int qq = q0 ; qq < q1 ; qq++)
                    {
                        Int up = u_in_pos [qq] ;
                        Ux [up] = (double) dc [c2t [Ui [up]]] ;
                    }
                    for (Int lp = 0 ; lp < llen ; lp++)
                        Lx [lp] = (double) dc [c2t [Li [lp]]] ;
                }
                piv = (double) dc [c] ;
            }
            else
            {
                const double * restrict dc = D_f64 + (size_t) c * (size_t) S ;
                if (!has_gaps)
                {
                    Int u_ext = u_ext_len [c] ;
                    for (Int up = u_ext ; up < ulen ; up++)
                        Ux [up] = dc [Ui [up] - k_d] ;
                    for (Int lp = 0 ; lp < llen ; lp++)
                        Lx [lp] = dc [Li [lp] - k_d] ;
                }
                else
                {
                    Int q0 = u_in_off [c], q1 = u_in_off [c + 1] ;
                    for (Int qq = q0 ; qq < q1 ; qq++)
                    {
                        Int up = u_in_pos [qq] ;
                        Ux [up] = dc [c2t [Ui [up]]] ;
                    }
                    for (Int lp = 0 ; lp < llen ; lp++)
                        Lx [lp] = dc [c2t [Li [lp]]] ;
                }
                piv = dc [c] ;
            }

            Udiag [k1 + k] = piv ;
            if (ref_inv_udiag != NULL)
                ref_inv_udiag [k1 + k] = (piv != 0.0) ? (1.0 / piv) : 0.0 ;

            if (col_dirty != NULL) col_dirty [k] = 1u ;
            if (L_first_dirty_row_blk != NULL) L_first_dirty_row_blk [k] = nk ;
            if (sep_Ux_prev != NULL && sep_ux_off != NULL && ulen > 0)
            {
                double *up_dst = sep_Ux_prev + sep_ux_off [si_start + c] ;
                if (!do_inc)
                    memcpy (up_dst, Ux, (size_t) ulen * sizeof (double)) ;
                else if (!has_gaps)
                {
                    Int u_ext = u_ext_len [c] ;
                    if (ulen > u_ext)
                        memcpy (up_dst + u_ext, Ux + u_ext, (size_t) (ulen - u_ext) * sizeof (double)) ;
                }
                else
                {
                    Int q0 = u_in_off [c], q1 = u_in_off [c + 1] ;
                    for (Int qq = q0 ; qq < q1 ; qq++)
                    {
                        Int up = u_in_pos [qq] ;
                        up_dst [up] = Ux [up] ;
                    }
                }
            }
            if (sep_done != NULL)
                __atomic_store_n (&sep_done [(size_t) (si_start + c) * 16u], cur_epoch, __ATOMIC_RELEASE) ;
        }
    }
    else
    {
        #pragma omp for schedule(static)
        for (Int c = 0 ; c < S ; c++)
        {
            if (sep_done != NULL)
                __atomic_store_n (&sep_done [(size_t) (si_start + c) * 16u], cur_epoch, __ATOMIC_RELEASE) ;
        }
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
            if (dt->cur_lu_cstart >= (int) S) dt->prof_lu_skips++ ;
            dt->prof_sum_cstart += (unsigned long long) dt->cur_lu_cstart ;
            dt->prof_sum_kdl += (unsigned long long) dt->cur_K_dl ;
            dt->prof_sum_kdu += (unsigned long long) dt->cur_K_du ;
            dt->prof_sum_ndu += (unsigned long long) dt->cur_N_du ;
            dt->prof_sum_ndd += (unsigned long long) dt->cur_N_dd ;
        }
    }
}

/* ========================================================================== */
/* === KLUDenseTailOps vtable adapter for NVIDIA CUDA ======================= */
/* ========================================================================== */
#ifdef KLU_HAVE_DENSE_TAIL_HOST
static void *klu_cuda_ops_build (
    Unit *LU, const Int *Lip, const Int *Llen, const Int *Uip, const Int *Ulen,
    Int nk, Int n_sep, const Int *sep_cols, int li_sorted, int max_threads,
    KLUDenseTailHostMeta *meta_out)
{
    (void) max_threads ;
    KLUDenseTailCUDA *dt = klu_cuda_dense_tail_build (
        LU, Lip, Llen, Uip, Ulen, nk, n_sep, sep_cols, li_sorted) ;
    if (dt != NULL && meta_out != NULL)
    {
        meta_out->S = dt->S ;
        meta_out->k_d = dt->k_d ;
        meta_out->si_start = dt->si_start ;
        meta_out->K_heavy = dt->K_heavy ;
    }
    return (void *) dt ;
}

static void klu_cuda_ops_exec_omp (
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
    (void) eff_threads ;
    klu_cuda_dense_tail_exec_omp (
        (KLUDenseTailCUDA *) ctx, tid, k1, nk, LU,
        Lip, Llen, Uip, Ulen, ref_blk_col, ref_blk_p, ref_blk_row,
        Ai, Az, invRs, scale_pos, Udiag, ref_inv_udiag,
        use_inc_t2, lx_rel, Lx_prev, L_prev_off,
        a_dirty_blk, col_dirty, L_first_dirty_row_blk,
        sep_Ux_prev, sep_ux_off, sep_A_prev, sep_a_off,
        sep_done, cur_epoch, Xr,
        halt_if_sing, abort_sing, min_sing_col, shared_bad,
        used_approx_out) ;
}

static void klu_cuda_ops_invalidate (void *ctx)
{
    KLUDenseTailCUDA *dt = (KLUDenseTailCUDA *) ctx ;
    if (dt != NULL)
    {
        dt->d_prev_valid = 0 ;
        if (dt->gpu_ctx != NULL) klu_cuda_invalidate_lu (dt->gpu_ctx) ;
    }
}

static int klu_cuda_ops_resize_threads (void *ctx, int req_threads)
{
    (void) ctx ;
    (void) req_threads ;
    return 1 ;
}

static void klu_cuda_ops_free (void *ctx)
{
    klu_cuda_dense_tail_free ((KLUDenseTailCUDA *) ctx) ;
}

static int klu_cuda_ops_allow_1t_entry (void)
{
    return (getenv ("NGSPICE_NO_CUDA_KLU") == NULL) ? 1 : 0 ;
}

static const KLUDenseTailOps g_klu_cuda_ops =
{
    "nvidia_cuda",
    klu_cuda_ops_build,
    klu_cuda_ops_exec_omp,
    klu_cuda_ops_invalidate,
    klu_cuda_ops_resize_threads,
    klu_cuda_ops_free,
    klu_cuda_ops_allow_1t_entry
} ;
#endif /* KLU_HAVE_DENSE_TAIL_HOST */

#endif /* NGSPICE_OPT_KLU_GPU_OFFLOAD && ACCEL_HAS_CUDA && !COMPLEX && !DLONG && USE_OMP */
#endif /* KLU_CUDA_DENSE_TAIL_H */
