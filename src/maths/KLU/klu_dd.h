/*
 * klu_dd.h -- Coarse-Grained N-Way Schur-Complement Domain Decomposition Engine
 * for opt/domain-decomposite.
 *
 * Designed for high-latency hierarchical interconnects:
 *   - Multi-CCD (AMD Zen 5 32 MiB L3 / CCD)
 *   - Multi-Socket NUMA (xGMI / UPI)
 *   - Multi-Machine RDMA (USB4 / InfiniBand / RoCE)
 *
 * Mathematical formulation (Exact Bordered Block-Diagonal MNA Rearrangement):
 *   P A P^T = [ A_00   0    ...   0      B_0  ]
 *             [  0    A_11  ...   0      B_1  ]
 *             [ ...   ...   ...  ...     ...  ]
 *             [  0     0    ... A_{D-1} B_{D-1}]
 *             [ C_0   C_1   ... C_{D-1}  A_SS ]
 *
 *   1. Factor/Refactor:
 *      - All D domains factor A_dd = L_d U_d and assemble local Schur
 *        contributions S_d = C_d A_dd^{-1} B_d 100% independently using
 *        AVX-512 8-wide batched multi-RHS sparse triangular solves +
 *        AVX-512 sparse-dense FMA products (with dirty-domain skip).
 *      - ONE coarse-grained sync: S = A_SS - sum_d S_d (m x m), factored via
 *        AVX-512 4x8 register-blocked dense LU with partial pivoting.
 *
 *   2. Solve (Ax = b):
 *      - Local independent solve: y_d = A_dd^{-1} b_d, g_d = C_d y_d.
 *      - Coarse Sync #1 (O(m) reduce): b_S' = b_S - sum_d g_d; solve S x_S = b_S'.
 *      - Coarse Sync #2 (O(m) bcast) + local independent back-sub:
 *          x_d = y_d - W_d x_S (AVX-512 GEMV if W_d cached)
 *          or x_d = A_dd^{-1} (b_d - B_d x_S).
 */
#ifndef NGSPICE_KLU_DD_H
#define NGSPICE_KLU_DD_H

#if NGSPICE_OPT_KLU_DD
#include "ngspice/opt_omp.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#include <omp.h>
#if NGSPICE_OPT_SIMD && ARCH_HAS_AVX512
#include <immintrin.h>
#define KLU_DD_AVX512 1
#elif NGSPICE_OPT_SIMD && ARCH_HAS_NEON
#include <arm_neon.h>
#define KLU_DD_NEON 1
static inline int dd_neon_all_zero8(float64x2_t v0, float64x2_t v1, float64x2_t v2, float64x2_t v3)
{
    uint64x2_t z = vandq_u64(
        vandq_u64(vceqzq_f64(v0), vceqzq_f64(v1)),
        vandq_u64(vceqzq_f64(v2), vceqzq_f64(v3)));
    return vminvq_u32(vreinterpretq_u32_u64(z)) != 0u;
}
#endif

#define KLU_DD_MAX_DOMAINS 256

extern __thread int g_klu_dd_sub_threads;

typedef struct KLUDDContext_s KLUDDContext;
typedef struct KLUDDRasContext_s KLUDDRasContext;
static void dd_ras_free(KLUDDRasContext *rc);
static int dd_ras_factor(KLUDDRasContext *rc, int is_refactor);
static int dd_ras_solve(KLUDDRasContext *rc, double * restrict rhs);

enum {
    KLU_DD_METHOD_FLAT          = 0,
    KLU_DD_METHOD_TREE_KLU      = 1,
    KLU_DD_METHOD_COLORED_SCHUR = 2,
    KLU_DD_METHOD_RAS           = 3,
    KLU_DD_METHOD_HUB_CCC       = 4
};

typedef struct {
    int n_d;                  /* interior equations in this domain */
    int nz_A;                 /* nonzeros in A_dd */
    int *orig_nodes;          /* [n_d] original 0-based equation index */

    /* Local interior CSC A_dd */
    int *Ap;                  /* [n_d + 1] */
    int *Ai;                  /* [nz_A] */
    double *Ax;               /* [nz_A] */
    double *Ax_prev;          /* [nz_A] snapshot for dirty-domain skip */
    int *map_A;               /* [nz_A] index into global KLUmatrixAx */

    /* Active separator columns touching this domain: B_d (n_d x m_d) CSC */
    int m_d;
    int m_d_pad;              /* rounded up to multiple of 8 */
    int nz_B;
    int *b_sep_cols;          /* [m_d] separator index 0..m-1 */
    int *Bp;                  /* [m_d + 1] */
    int *Bi;                  /* [nz_B] local row 0..n_d-1 */
    double *Bx;               /* [nz_B] */
    double *Bx_prev;          /* [nz_B] */
    int *map_B;               /* [nz_B] index into global KLUmatrixAx */

    /* Active separator rows touching this domain: C_d (r_d x n_d) CSR */
    int r_d;
    int nz_C;
    int *c_sep_rows;          /* [r_d] separator index 0..m-1 */
    int *Crp;                 /* [r_d + 1] */
    int *Ccj;                 /* [nz_C] local col 0..n_d-1 */
    double *Cx;               /* [nz_C] */
    double *Cx_prev;          /* [nz_C] */
    int *map_C;               /* [nz_C] index into global KLUmatrixAx */

    /* Local KLU symbolic & numeric factors for A_dd */
    klu_common   common;
    klu_symbolic *Sym;
    klu_numeric  *Num;

    /* Local Schur contribution S_d [r_d x m_d_pad] (64B aligned) */
    double *Sd;
    int     sd_valid;

    /* Optional cached W_d = A_dd^{-1} B_d [n_d x m_d_pad] for 1-solve back-sub */
    double *Wd_cache;
    int     wd_cached;

    /* Scratch buffers (domain-private, 64B aligned) */
    double *W_batch;          /* [n_d * 8] for AVX-512 8-wide multi-RHS solve */
    double *X_batch;          /* [n_d * 8] pre-allocated permuted scratch (zero malloc!) */
    double *y_loc;            /* [n_d] */
    double *b_loc;            /* [n_d] */
    double *g_loc;            /* [r_d] */
    double *Y_color;          /* [n_batches * r_d * 8] for colored_schur */
    int    *sd_to_S_ax;       /* [r_d * m_d] direct scatter map into sparse S_Ax (or -1) */
    KLUDDContext *child_dd;   /* optional nested Subtree LU (2-level hierarchical DD) */

    /* Latency-aware subdomain solve skipping state (domain-private, 64B aligned) */
    int     *diag_pos;        /* [n_d] index of diagonal (j,j) in Ax, or -1 */
    double  *diag_abs;        /* [n_d] |A_{jj}| for physics-scaled RHS tolerance */
    double  *b_p1_prev;       /* [n_d] cached Phase-1 RHS b_d from last solved full system */
    double  *y_p1_prev;       /* [n_d] cached Phase-1 y_d = A_dd^{-1} b_d */
    double  *g_p1_prev;       /* [r_d] cached Phase-1 g_d = C_d y_d */
    double  *xs_p3_prev;      /* [m_d] cached adjacent separator x_S from last Phase-3 solve */
    double  *x_p3_prev;       /* [n_d] cached Phase-3 solution x_d */
    unsigned long long fac_gen;    /* incremented whenever local A_dd is factored/refactored */
    unsigned long long p1_fac_gen; /* fac_gen corresponding to b_p1_prev/y_p1_prev/g_p1_prev */
    unsigned long long p3_fac_gen; /* fac_gen corresponding to xs_p3_prev/x_p3_prev */
    int      mat_lat_clean;   /* 1 iff Ax/Bx/Cx unchanged within strict tol since fac_gen */
    int      p1_valid;        /* 1 iff Phase-1 cache is valid */
    int      p3_valid;        /* 1 iff Phase-3 cache is valid */
    int      p1_skip_mode;    /* transient per-solve: 0=solved, 1=zero-skip, 2=reuse-skip */
} KLUDDSubdomain;

struct KLUDDContext_s {
    KLUmatrix *km;
    int n;                    /* total MNA equations */
    int nz;                   /* total MNA nonzeros */
    int D;                    /* number of coarse domains */
    int m;                    /* global separator size |S| */
    int m_pad;                /* m rounded up to multiple of 8 */
    int active;
    int diag;
    int method_id;            /* KLU_DD_METHOD_* */
    int sub_threads;          /* per-domain KLU thread budget (1=serial, >1=tree_klu parallel) */
    int use_dense_S;          /* 1 = AVX-512 dense LU on S, 0 = sparse/MF-GMRES */
    int use_sparse_S;         /* 1 = exact/thresholded sparse Schur M_S, 0 = Hutchinson/colored */
    int use_colored_S;        /* 1 = Distance-2 Graph-Colored Probed Sparse Schur M_S */
    int is_exact_S;           /* 1 = M_S == exact S (0 GMRES iterations!) */
    int n_hutch_batches;      /* number of 8-wide AVX-512 probe/color batches */
    int n_colors;             /* number of distance-2 graph colors (colored_schur) */
    int *sep_color;           /* [m] color index 0..n_colors-1 */
    unsigned char *M_color_exact; /* [M_nz] 1 iff entry (r,c) is unaliased in its color */
    double *S_color_Y;        /* [n_batches * m * 8] reduced color responses */
    KLUDDRasContext *ras;     /* non-NULL when method_id == KLU_DD_METHOD_RAS */
    int tree_level;           /* 0 = root, 1 = child subtree */
    int is_child;             /* 1 if this context owns a subdomain matrix (not km->Ax) */
    const double *ext_Ax;     /* pointer to parent Ax array (km->KLUmatrixAx or child->Ax) */

    int *sep_nodes;           /* [m] original 0-based equation index */
    int *dom_of;              /* [n] domain id 0..D-1, or -1 for separator */
    int *loc_of;              /* [n] local index in domain or separator */

    /* Global separator block A_SS (m x m) COO -> dense scatter */
    int nz_SS;
    int *SS_r;                /* [nz_SS] 0..m-1 */
    int *SS_c;                /* [nz_SS] 0..m-1 */
    int *map_SS;              /* [nz_SS] index into global KLUmatrixAx */

    /* Dense Global Schur complement S [m x m_pad] (64B aligned, used when m <= 256) */
    double *S_mat;            /* [m * m_pad] */
    double *S_rscale;         /* [m] row equilibration scale factors for dense LU */
    int    *S_piv;            /* [m] */
    double *S_rhs;            /* [m_pad] */

    /* Matrix-Free Preconditioned GMRES(32) on Global Schur S (used when m > 256):
     *   M_S = A_SS - diag(S_hutch_diag) stored as ultra-sparse CSC + KLU.
     *   ZERO explicit S fill-in, ZERO O(m^3) LU, supports m = 100,000+ on SLS! */
    int     M_nz;
    int    *M_Ap;             /* [m + 1] */
    int    *M_Ai;             /* [M_nz] */
    double *M_Ax;             /* [M_nz] */
    int    *SS_to_M_ax;       /* [nz_SS] scatter map from A_SS into M_Ax */
    int    *M_diag_pos;       /* [m] index of diagonal (k,k) in M_Ax */
    double *S_hutch_diag;     /* [m] AVX-512 Hutchinson probed Schur diagonal */
    double *S_probe_z;        /* [m * 8] fixed Rademacher +/-1 probe vectors */
    double *gm_V;             /* [(GMRES_M+1) * m_pad] Arnoldi basis */
    double *gm_Z;             /* [GMRES_M * m_pad] preconditioned basis */
    double *gm_w;             /* [m_pad] */
    double *gm_x;             /* [m_pad] */
    klu_common   S_common;
    klu_symbolic *S_Sym;
    klu_numeric  *S_Num;
    long long n_gmres_iters;
    long long n_gmres_fallbacks;

    KLUDDSubdomain *subs;     /* [D] */

    /* Telemetry */
    double t_part_s;
    double t_fac_local_s;
    double t_fac_schur_s;
    double t_fac_sep_s;
    double t_slv_local_s;
    double t_slv_sep_s;
    long long n_factors;
    long long n_refactors;
    long long n_solves;
    long long n_dom_skipped;
    long long n_dom_total;
    double sim_latency_us;    /* optional interconnect latency injection */

    /* Latency-aware subdomain solve skipping config & telemetry */
    int       lat_skip_enabled;
    double    lat_rhs_tol;
    double    lat_sep_tol;
    double   *b_backup;            /* [n] RHS backup for exact fallback on stagnation */
    long long n_dom_solve_skipped; /* skipped local subdomain solves */
    long long n_dom_solve_total;   /* total local subdomain solve opportunities */
    long long n_lat_fallbacks;     /* exact fallback count */
};

/* Global registry mapping KLUmatrix* -> KLUDDContext* (avoids modifying klu.h!) */
static volatile int g_dd_lock = 0;
static KLUDDContext **g_dd_table = NULL;
static int g_dd_len = 0;
static int g_dd_cap = 0;

/* Pending latency solve-skip config (applied before or after klu_dd_build_and_factor) */
static int    g_dd_lat_cfg_set = 0;
static int    g_dd_lat_cfg_en  = 0;
static double g_dd_lat_rhs_tol = 1.0e-12;
static double g_dd_lat_sep_tol = 1.0e-9;

static inline void
dd_spin_lock(void)
{
    while (__atomic_test_and_set(&g_dd_lock, __ATOMIC_ACQUIRE)) {
        ngspice_cpu_relax(0u, 0u);
    }
}

static inline void
dd_spin_unlock(void)
{
    __atomic_clear(&g_dd_lock, __ATOMIC_RELEASE);
}

static inline double
dd_now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1.0e-9 * (double)ts.tv_nsec;
}

static inline void *
dd_alloc64(size_t bytes)
{
    void *p = NULL;
    size_t sz = (bytes < 64) ? 64 : ((bytes + 63ULL) & ~63ULL);
    if (posix_memalign(&p, 64, sz) != 0)
        return NULL;
    return p;
}

static KLUDDContext *
klu_dd_find(KLUmatrix *km)
{
    if (!km || g_dd_len == 0)
        return NULL;
    dd_spin_lock();
    KLUDDContext *res = NULL;
    for (int i = 0; i < g_dd_len; i++) {
        if (g_dd_table[i] && g_dd_table[i]->km == km) {
            res = g_dd_table[i];
            break;
        }
    }
    dd_spin_unlock();
    return res;
}

static void
klu_dd_register(KLUDDContext *ctx)
{
    dd_spin_lock();
    for (int i = 0; i < g_dd_len; i++) {
        if (g_dd_table[i] && g_dd_table[i]->km == ctx->km) {
            g_dd_table[i] = ctx;
            dd_spin_unlock();
            return;
        }
    }
    if (g_dd_len == g_dd_cap) {
        int ncap = (g_dd_cap == 0) ? 16 : g_dd_cap * 2;
        KLUDDContext **nt = (KLUDDContext **)realloc(g_dd_table, (size_t)ncap * sizeof(KLUDDContext *));
        if (nt) {
            g_dd_table = nt;
            g_dd_cap = ncap;
        }
    }
    if (g_dd_len < g_dd_cap)
        g_dd_table[g_dd_len++] = ctx;
    dd_spin_unlock();
}

static void
klu_dd_free_ctx(KLUDDContext *ctx)
{
    if (!ctx) return;
    if (ctx->ras) {
        dd_ras_free(ctx->ras);
        free(ctx);
        return;
    }
    if (ctx->diag && !ctx->is_child && (ctx->n_factors > 0 || ctx->n_solves > 0)) {
        long long bytes_per_slv = (long long)ctx->D * (long long)ctx->m * 2LL * (long long)sizeof(double);
        const char *mode_str = (ctx->method_id == KLU_DD_METHOD_TREE_KLU)
                                 ? (ctx->use_colored_S ? "tree-klu+col" : "tree-klu")
                             : (ctx->method_id == KLU_DD_METHOD_HUB_CCC)
                                 ? (ctx->use_colored_S ? "hub-ccc+col" : (ctx->use_dense_S ? "hub-ccc-dense" : (ctx->use_sparse_S ? "hub-ccc-sp" : "hub-ccc-mf")))
                             : ctx->use_colored_S ? "colored-schur"
                             : ctx->use_dense_S ? "dense"
                             : (ctx->is_exact_S ? "sparse-exact"
                             : (ctx->use_sparse_S ? "sparse-drop" : "mf-gmres"));
        fprintf(stderr,
                "[KLU_DD] SUMMARY n=%d D=%d m=%d (%.2f%%) mode=%s part=%.3fs | fac=%lld refac=%lld "
                "(loc=%.3fs schur=%.3fs sep=%.3fs dom_skip=%lld/%lld) | slv=%lld "
                "(loc=%.3fs sep=%.3fs gmres_avg=%.1f fb=%lld dom_slv_skip=%lld/%lld lat_fb=%lld comm=%.1f KB/slv)\n",
                ctx->n, ctx->D, ctx->m, 100.0 * (double)ctx->m / (double)(ctx->n > 0 ? ctx->n : 1),
                mode_str,
                ctx->t_part_s, ctx->n_factors, ctx->n_refactors,
                ctx->t_fac_local_s, ctx->t_fac_schur_s, ctx->t_fac_sep_s,
                ctx->n_dom_skipped, ctx->n_dom_total,
                ctx->n_solves, ctx->t_slv_local_s, ctx->t_slv_sep_s,
                ctx->n_solves > 0 ? (double)ctx->n_gmres_iters / (double)ctx->n_solves : 0.0,
                ctx->n_gmres_fallbacks,
                ctx->n_dom_solve_skipped, ctx->n_dom_solve_total, ctx->n_lat_fallbacks,
                (double)bytes_per_slv / 1024.0);
    }
    if (ctx->subs) {
        for (int d = 0; d < ctx->D; d++) {
            KLUDDSubdomain *s = &ctx->subs[d];
            if (s->child_dd) klu_dd_free_ctx(s->child_dd);
            if (s->Num) klu_free_numeric(&s->Num, &s->common);
            if (s->Sym) klu_free_symbolic(&s->Sym, &s->common);
            free(s->orig_nodes);
            free(s->Ap); free(s->Ai); free(s->Ax); free(s->Ax_prev); free(s->map_A);
            free(s->b_sep_cols); free(s->Bp); free(s->Bi); free(s->Bx); free(s->Bx_prev); free(s->map_B);
            free(s->c_sep_rows); free(s->Crp); free(s->Ccj); free(s->Cx); free(s->Cx_prev); free(s->map_C);
            free(s->Sd); free(s->Wd_cache);
            free(s->W_batch); free(s->X_batch); free(s->y_loc); free(s->b_loc); free(s->g_loc);
            free(s->Y_color);
            free(s->sd_to_S_ax);
            free(s->diag_pos); free(s->diag_abs);
            free(s->b_p1_prev); free(s->y_p1_prev); free(s->g_p1_prev);
            free(s->xs_p3_prev); free(s->x_p3_prev);
        }
        free(ctx->subs);
    }
    if (ctx->S_Num) klu_free_numeric(&ctx->S_Num, &ctx->S_common);
    if (ctx->S_Sym) klu_free_symbolic(&ctx->S_Sym, &ctx->S_common);
    free(ctx->M_Ap); free(ctx->M_Ai); free(ctx->M_Ax);
    free(ctx->SS_to_M_ax); free(ctx->M_diag_pos);
    free(ctx->S_hutch_diag); free(ctx->S_probe_z);
    free(ctx->sep_color); free(ctx->M_color_exact); free(ctx->S_color_Y);
    free(ctx->gm_V); free(ctx->gm_Z); free(ctx->gm_w); free(ctx->gm_x);
    free(ctx->b_backup);
    free(ctx->sep_nodes);
    free(ctx->dom_of);
    free(ctx->loc_of);
    free(ctx->SS_r); free(ctx->SS_c); free(ctx->map_SS);
    free(ctx->S_mat); free(ctx->S_rscale); free(ctx->S_piv); free(ctx->S_rhs);
    free(ctx);
}

static void
klu_dd_destroy(KLUmatrix *km)
{
    if (!km || g_dd_len == 0)
        return;
    KLUDDContext *ctx = NULL;
    dd_spin_lock();
    for (int i = 0; i < g_dd_len; i++) {
        if (g_dd_table[i] && g_dd_table[i]->km == km) {
            ctx = g_dd_table[i];
            g_dd_table[i] = g_dd_table[--g_dd_len];
            break;
        }
    }
    dd_spin_unlock();
    if (ctx)
        klu_dd_free_ctx(ctx);
}

/* ========================================================================== */
/* Stage 1: Fast MNA Matrix Rearrangement (Hub Extraction + Recursive FM)     */
/* ========================================================================== */

static int
dd_partition_mna_bbd(int n, const int *Ap, const int *Ai, int D_req,
                     int *dom_of_out, int *m_out, int diag)
{
    /* 1. Build symmetrized adjacency graph G = |A| + |A^T| without self-loops
     *    and detect structural zero-diagonal MNA branch equations (Vsrc/Ind/VCVS). */
    int *deg = (int *)calloc((size_t)n, sizeof(int));
    unsigned char *has_diag = (unsigned char *)calloc((size_t)n, 1);
    if (!deg || !has_diag) { free(deg); free(has_diag); return 0; }
    for (int j = 0; j < n; j++) {
        for (int p = Ap[j]; p < Ap[j + 1]; p++) {
            int i = Ai[p];
            if (i == j) {
                has_diag[j] = 1;
            } else if (i >= 0 && i < n) {
                deg[j]++;
                deg[i]++;
            }
        }
    }
    int *gp = (int *)malloc((size_t)(n + 1) * sizeof(int));
    int *cur = (int *)malloc((size_t)n * sizeof(int));
    if (!gp || !cur) { free(deg); free(gp); free(cur); return 0; }
    gp[0] = 0;
    for (int i = 0; i < n; i++) {
        gp[i + 1] = gp[i] + deg[i];
        cur[i] = gp[i];
    }
    int gnz = gp[n];
    int *gj = (int *)malloc((size_t)(gnz > 0 ? gnz : 1) * sizeof(int));
    if (!gj) { free(deg); free(gp); free(cur); return 0; }
    for (int j = 0; j < n; j++) {
        for (int p = Ap[j]; p < Ap[j + 1]; p++) {
            int i = Ai[p];
            if (i != j && i >= 0 && i < n) {
                gj[cur[j]++] = i;
                gj[cur[i]++] = j;
            }
        }
    }
    free(cur);

    /* Deduplicate adjacency lists in-place & recompute true unique degrees */
    int *seen = (int *)malloc((size_t)n * sizeof(int));
    if (!seen) { free(deg); free(gp); free(gj); return 0; }
    memset(seen, -1, (size_t)n * sizeof(int));
    int *gp2 = (int *)malloc((size_t)(n + 1) * sizeof(int));
    int wpos = 0;
    gp2[0] = 0;
    for (int i = 0; i < n; i++) {
        for (int p = gp[i]; p < gp[i + 1]; p++) {
            int nb = gj[p];
            if (seen[nb] != i) {
                seen[nb] = i;
                gj[wpos++] = nb;
            }
        }
        gp2[i + 1] = wpos;
        deg[i] = gp2[i + 1] - gp2[i];
    }
    free(gp);
    gp = gp2;

    /* 2. Extract Global Hubs (VDD, VSS, clock roots, global bias rails) -> Separator (-1) */
    int hub_deg = n / 150;
    if (hub_deg < 64) hub_deg = 64;
    {
        const char *eh = getenv("NGSPICE_DD_HUB_DEG");
        if (eh && eh[0]) {
            int v = atoi(eh);
            if (v >= 8) hub_deg = v;
        }
    }
    int n_hubs = 0, n_branch = 0;
    for (int i = 0; i < n; i++) {
        if (deg[i] >= hub_deg) {
            dom_of_out[i] = -1;
            n_hubs++;
        } else {
            dom_of_out[i] = 0;
        }
    }

    /* 3. Recursive Bisection into D_req domains (George-Liu BFS + FM refinement) */
    int *queue = (int *)malloc((size_t)n * sizeof(int));
    int *vis   = (int *)malloc((size_t)n * sizeof(int));
    int *members = (int *)malloc((size_t)n * sizeof(int));
    if (!queue || !vis || !members) {
        free(deg); free(gp); free(gj); free(seen);
        free(queue); free(vis); free(members);
        return 0;
    }
    memset(vis, 0, (size_t)n * sizeof(int));
    int vis_tag = 1;

    int cur_D = 1;
    while (cur_D < D_req) {
        for (int d = 0; d < cur_D; d++) {
            int nm = 0;
            for (int i = 0; i < n; i++) {
                if (dom_of_out[i] == d)
                    members[nm++] = i;
            }
            if (nm < 16)
                continue;

            int target_left = nm / 2;
            int new_d = d + cur_D;

            /* Pseudo-peripheral seed via 2-pass BFS starting from lowest-degree node */
            int seed = members[0];
            int min_dg = deg[seed];
            for (int k = 1; k < nm; k++) {
                int v = members[k];
                if (deg[v] < min_dg) { min_dg = deg[v]; seed = v; }
            }
            for (int pass = 0; pass < 2; pass++) {
                vis_tag++;
                int qh = 0, qt = 0;
                queue[qt++] = seed;
                vis[seed] = vis_tag;
                while (qh < qt) {
                    int u = queue[qh++];
                    for (int p = gp[u]; p < gp[u + 1]; p++) {
                        int v = gj[p];
                        if (dom_of_out[v] == d && vis[v] != vis_tag) {
                            vis[v] = vis_tag;
                            queue[qt++] = v;
                        }
                    }
                }
                if (qt > 0) seed = queue[qt - 1];
            }

            /* Balanced BFS fill: first target_left nodes stay in d, rest -> new_d */
            vis_tag++;
            int qh = 0, qt = 0, assigned_left = 0;
            int mem_cursor = 0;
            while (assigned_left < target_left) {
                if (qh == qt) {
                    int next_s = -1;
                    if (vis[seed] != vis_tag && dom_of_out[seed] == d) {
                        next_s = seed;
                    } else {
                        while (mem_cursor < nm) {
                            int cand = members[mem_cursor++];
                            if (vis[cand] != vis_tag) { next_s = cand; break; }
                        }
                    }
                    if (next_s < 0) break;
                    vis[next_s] = vis_tag;
                    queue[qt++] = next_s;
                }
                int u = queue[qh++];
                assigned_left++;
                for (int p = gp[u]; p < gp[u + 1]; p++) {
                    int v = gj[p];
                    if (dom_of_out[v] == d && vis[v] != vis_tag) {
                        vis[v] = vis_tag;
                        queue[qt++] = v;
                    }
                }
            }

            int cnt_l = 0, cnt_r = 0;
            for (int k = 0; k < nm; k++) {
                int v = members[k];
                /* First target_left popped nodes in queue[0..assigned_left-1] stay in d */
                dom_of_out[v] = new_d;
                cnt_r++;
            }
            for (int k = 0; k < assigned_left; k++) {
                dom_of_out[queue[k]] = d;
                cnt_l++;
                cnt_r--;
            }

            /* 2-pass Fiduccia-Mattheyses boundary-gain refinement to shrink cut */
            int min_side = (int)(0.42 * (double)nm);
            for (int fm = 0; fm < 2; fm++) {
                int moved = 0;
                for (int k = 0; k < nm; k++) {
                    int u = members[k];
                    int my_d = dom_of_out[u];
                    int oth_d = (my_d == d) ? new_d : d;
                    int e_in = 0, e_out = 0;
                    for (int p = gp[u]; p < gp[u + 1]; p++) {
                        int v = gj[p];
                        if (dom_of_out[v] == my_d) e_in++;
                        else if (dom_of_out[v] == oth_d) e_out++;
                    }
                    if (e_out > e_in) {
                        if (my_d == d && cnt_l > min_side) {
                            dom_of_out[u] = new_d; cnt_l--; cnt_r++; moved++;
                        } else if (my_d == new_d && cnt_r > min_side) {
                            dom_of_out[u] = d; cnt_r--; cnt_l++; moved++;
                        }
                    }
                }
                if (moved == 0) break;
            }
        }
        cur_D *= 2;
    }

    /* 4. Minimum-Vertex-Cover Interface Promotion: guarantee ZERO cross-domain edges */
    int *xdeg = (int *)calloc((size_t)n, sizeof(int));
    if (!xdeg) {
        free(deg); free(gp); free(gj); free(seen);
        free(queue); free(vis); free(members);
        return 0;
    }
    for (int u = 0; u < n; u++) {
        int du = dom_of_out[u];
        if (du < 0) continue;
        for (int p = gp[u]; p < gp[u + 1]; p++) {
            int v = gj[p];
            int dv = dom_of_out[v];
            if (dv >= 0 && dv != du)
                xdeg[u]++;
        }
    }
    /* Greedy vertex-cover pass: for each cut edge (u, v), promote higher-xdeg endpoint */
    for (int u = 0; u < n; u++) {
        int du = dom_of_out[u];
        if (du < 0 || xdeg[u] == 0) continue;
        for (int p = gp[u]; p < gp[u + 1]; p++) {
            int v = gj[p];
            int dv = dom_of_out[v];
            if (dv >= 0 && dv != du) {
                int victim = (xdeg[u] >= xdeg[v]) ? u : v;
                dom_of_out[victim] = -1;
                if (victim == u) break;
            }
        }
    }

    /* 4b. Minimal MNA Structural Nonsingularity Rule (Post-Bisection):
     *     Keep any zero-diagonal branch equation (Vsrc/Ind/VCVS) INSIDE its
     *     domain if ALL its coupled terminal nodes are in the SAME domain!
     *     Only promote branch equations that touch the separator or straddle a cut. */
    for (int i = 0; i < n; i++) {
        if (has_diag[i]) continue;
        int di = dom_of_out[i];
        int all_same = (di >= 0 && gp[i + 1] > gp[i]);
        if (all_same) {
            for (int p = gp[i]; p < gp[i + 1]; p++) {
                if (dom_of_out[gj[p]] != di) { all_same = 0; break; }
            }
        }
        if (!all_same) {
            if (dom_of_out[i] >= 0) { dom_of_out[i] = -1; n_branch++; }
            for (int p = gp[i]; p < gp[i + 1]; p++) {
                int nb = gj[p];
                if (dom_of_out[nb] >= 0) { dom_of_out[nb] = -1; n_branch++; }
            }
        }
    }
    free(has_diag);

    int m = 0;
    for (int i = 0; i < n; i++) {
        if (dom_of_out[i] < 0) m++;
    }
    *m_out = m;

    if (diag)
        fprintf(stderr, "[KLU_DD] partition n=%d D=%d hubs=%d branch_sep=%d total_sep=%d (%.2f%%)\n",
                n, D_req, n_hubs, n_branch, m, 100.0 * (double)m / (double)n);

    free(xdeg);
    free(deg); free(gp); free(gj); free(seen);
    free(queue); free(vis); free(members);
    return 1;
}

/* ========================================================================== */
/* Stage 2: AVX-512 Batched 8-Wide Local KLU Triangular Solve                 */
/* ========================================================================== */

static void
dd_klu_solve_batch_avx512(const klu_symbolic *Sym, const klu_numeric *Num,
                          int n_d, int nrhs, double * restrict W, double * restrict X)
{
    /* W and X are [n_d * 8] row-major, 64B aligned (zero malloc/free!) */
    const int nblocks = Sym->nblocks;
    const int * restrict R    = Sym->R;
    const int * restrict Pnum = Num->Pnum;
    const int * restrict Q    = Sym->Q;
    const double * restrict Rs = Num->Rs;
    const int * restrict Offp = Num->Offp;
    const int * restrict Offi = Num->Offi;
    const double * restrict Offx = (const double *)Num->Offx;
    const int * restrict Lip  = Num->Lip;
    const int * restrict Llen = Num->Llen;
    const int * restrict Uip  = Num->Uip;
    const int * restrict Ulen = Num->Ulen;
    void * const *LUbx        = Num->LUbx;
    const double * restrict Udiag = (const double *)Num->Udiag;

    /* 1. Permute & Row-Scale: X[k] = W[Pnum[k]] / Rs[k] */
#if defined(KLU_DD_AVX512)
    if (Rs != NULL) {
        for (int k = 0; k < n_d; k++) {
            __m512d v = _mm512_load_pd(W + (size_t)Pnum[k] * 8ULL);
            __m512d s = _mm512_set1_pd(1.0 / Rs[k]);
            _mm512_store_pd(X + (size_t)k * 8ULL, _mm512_mul_pd(v, s));
        }
    } else {
        for (int k = 0; k < n_d; k++) {
            __m512d v = _mm512_load_pd(W + (size_t)Pnum[k] * 8ULL);
            _mm512_store_pd(X + (size_t)k * 8ULL, v);
        }
    }
    const __m512d v_zero = _mm512_setzero_pd();
#elif defined(KLU_DD_NEON)
    if (Rs != NULL) {
        for (int k = 0; k < n_d; k++) {
            const double *src = W + (size_t)Pnum[k] * 8ULL;
            double *dst = X + (size_t)k * 8ULL;
            float64x2_t s = vdupq_n_f64(1.0 / Rs[k]);
            vst1q_f64(dst + 0, vmulq_f64(vld1q_f64(src + 0), s));
            vst1q_f64(dst + 2, vmulq_f64(vld1q_f64(src + 2), s));
            vst1q_f64(dst + 4, vmulq_f64(vld1q_f64(src + 4), s));
            vst1q_f64(dst + 6, vmulq_f64(vld1q_f64(src + 6), s));
        }
    } else {
        for (int k = 0; k < n_d; k++) {
            const double *src = W + (size_t)Pnum[k] * 8ULL;
            double *dst = X + (size_t)k * 8ULL;
            vst1q_f64(dst + 0, vld1q_f64(src + 0));
            vst1q_f64(dst + 2, vld1q_f64(src + 2));
            vst1q_f64(dst + 4, vld1q_f64(src + 4));
            vst1q_f64(dst + 6, vld1q_f64(src + 6));
        }
    }
#else
    if (Rs != NULL) {
        for (int k = 0; k < n_d; k++) {
            double inv_r = 1.0 / Rs[k];
            const double *src = W + (size_t)Pnum[k] * 8ULL;
            double *dst = X + (size_t)k * 8ULL;
            for (int c = 0; c < nrhs; c++) dst[c] = src[c] * inv_r;
        }
    } else {
        for (int k = 0; k < n_d; k++)
            memcpy(X + (size_t)k * 8ULL, W + (size_t)Pnum[k] * 8ULL, (size_t)nrhs * sizeof(double));
    }
#endif

    /* 2. BTF Block-Back-Substitution */
    for (int block = nblocks - 1; block >= 0; block--) {
        int k1 = R[block];
        int k2 = R[block + 1];
        int nk = k2 - k1;

        if (nk == 1) {
            double inv_u = 1.0 / Udiag[k1];
#if defined(KLU_DD_AVX512)
            __m512d vx = _mm512_mul_pd(_mm512_load_pd(X + (size_t)k1 * 8ULL), _mm512_set1_pd(inv_u));
            _mm512_store_pd(X + (size_t)k1 * 8ULL, vx);
#elif defined(KLU_DD_NEON)
            double *xk = X + (size_t)k1 * 8ULL;
            float64x2_t vu = vdupq_n_f64(inv_u);
            vst1q_f64(xk + 0, vmulq_f64(vld1q_f64(xk + 0), vu));
            vst1q_f64(xk + 2, vmulq_f64(vld1q_f64(xk + 2), vu));
            vst1q_f64(xk + 4, vmulq_f64(vld1q_f64(xk + 4), vu));
            vst1q_f64(xk + 6, vmulq_f64(vld1q_f64(xk + 6), vu));
#else
            for (int c = 0; c < nrhs; c++) X[(size_t)k1 * 8ULL + c] *= inv_u;
#endif
        } else {
            double *Xb = X + (size_t)k1 * 8ULL;
            const double *LU = (const double *)LUbx[block];

            /* Lower triangular solve L_b * y = x (column-oriented with AVX-512 zero-skip) */
            for (int j = 0; j < nk; j++) {
#if defined(KLU_DD_AVX512)
                __m512d vxj = _mm512_load_pd(Xb + (size_t)j * 8ULL);
                if (_mm512_cmp_pd_mask(vxj, v_zero, _CMP_NEQ_OQ) == 0)
                    continue;
                int len = Llen[k1 + j];
                const double *p = LU + Lip[k1 + j];
                const int *li = (const int *)p;
                const double *lx = p + (((len) + 1) >> 1);
                for (int t = 0; t < len; t++) {
                    double *dst = Xb + (size_t)li[t] * 8ULL;
                    __m512d vd = _mm512_load_pd(dst);
                    _mm512_store_pd(dst, _mm512_fnmadd_pd(_mm512_set1_pd(lx[t]), vxj, vd));
                }
#elif defined(KLU_DD_NEON)
                const double *xj = Xb + (size_t)j * 8ULL;
                float64x2_t vx0 = vld1q_f64(xj + 0);
                float64x2_t vx1 = vld1q_f64(xj + 2);
                float64x2_t vx2 = vld1q_f64(xj + 4);
                float64x2_t vx3 = vld1q_f64(xj + 6);
                if (dd_neon_all_zero8(vx0, vx1, vx2, vx3))
                    continue;
                int len = Llen[k1 + j];
                const double *p = LU + Lip[k1 + j];
                const int *li = (const int *)p;
                const double *lx = p + (((len) + 1) >> 1);
                for (int t = 0; t < len; t++) {
                    double *dst = Xb + (size_t)li[t] * 8ULL;
                    float64x2_t vl = vdupq_n_f64(lx[t]);
                    vst1q_f64(dst + 0, vfmsq_f64(vld1q_f64(dst + 0), vl, vx0));
                    vst1q_f64(dst + 2, vfmsq_f64(vld1q_f64(dst + 2), vl, vx1));
                    vst1q_f64(dst + 4, vfmsq_f64(vld1q_f64(dst + 4), vl, vx2));
                    vst1q_f64(dst + 6, vfmsq_f64(vld1q_f64(dst + 6), vl, vx3));
                }
#else
                int any = 0;
                for (int c = 0; c < nrhs; c++) if (Xb[(size_t)j * 8ULL + c] != 0.0) { any = 1; break; }
                if (!any) continue;
                int len = Llen[k1 + j];
                const double *p = LU + Lip[k1 + j];
                const int *li = (const int *)p;
                const double *lx = p + (((len) + 1) >> 1);
                for (int t = 0; t < len; t++) {
                    double lv = lx[t];
                    double *dst = Xb + (size_t)li[t] * 8ULL;
                    for (int c = 0; c < nrhs; c++) dst[c] -= lv * Xb[(size_t)j * 8ULL + c];
                }
#endif
            }

            /* Upper triangular solve U_b * x = y (backward column-oriented with AVX-512 zero-skip) */
            for (int j = nk - 1; j >= 0; j--) {
#if defined(KLU_DD_AVX512)
                __m512d vxj = _mm512_load_pd(Xb + (size_t)j * 8ULL);
                if (_mm512_cmp_pd_mask(vxj, v_zero, _CMP_NEQ_OQ) == 0)
                    continue;
                vxj = _mm512_mul_pd(vxj, _mm512_set1_pd(1.0 / Udiag[k1 + j]));
                _mm512_store_pd(Xb + (size_t)j * 8ULL, vxj);
                int len = Ulen[k1 + j];
                const double *p = LU + Uip[k1 + j];
                const int *ui = (const int *)p;
                const double *ux = p + (((len) + 1) >> 1);
                for (int t = 0; t < len; t++) {
                    double *dst = Xb + (size_t)ui[t] * 8ULL;
                    __m512d vd = _mm512_load_pd(dst);
                    _mm512_store_pd(dst, _mm512_fnmadd_pd(_mm512_set1_pd(ux[t]), vxj, vd));
                }
#elif defined(KLU_DD_NEON)
                double *xj = Xb + (size_t)j * 8ULL;
                float64x2_t vx0 = vld1q_f64(xj + 0);
                float64x2_t vx1 = vld1q_f64(xj + 2);
                float64x2_t vx2 = vld1q_f64(xj + 4);
                float64x2_t vx3 = vld1q_f64(xj + 6);
                if (dd_neon_all_zero8(vx0, vx1, vx2, vx3))
                    continue;
                float64x2_t vinv = vdupq_n_f64(1.0 / Udiag[k1 + j]);
                vx0 = vmulq_f64(vx0, vinv); vst1q_f64(xj + 0, vx0);
                vx1 = vmulq_f64(vx1, vinv); vst1q_f64(xj + 2, vx1);
                vx2 = vmulq_f64(vx2, vinv); vst1q_f64(xj + 4, vx2);
                vx3 = vmulq_f64(vx3, vinv); vst1q_f64(xj + 6, vx3);
                int len = Ulen[k1 + j];
                const double *p = LU + Uip[k1 + j];
                const int *ui = (const int *)p;
                const double *ux = p + (((len) + 1) >> 1);
                for (int t = 0; t < len; t++) {
                    double *dst = Xb + (size_t)ui[t] * 8ULL;
                    float64x2_t vu = vdupq_n_f64(ux[t]);
                    vst1q_f64(dst + 0, vfmsq_f64(vld1q_f64(dst + 0), vu, vx0));
                    vst1q_f64(dst + 2, vfmsq_f64(vld1q_f64(dst + 2), vu, vx1));
                    vst1q_f64(dst + 4, vfmsq_f64(vld1q_f64(dst + 4), vu, vx2));
                    vst1q_f64(dst + 6, vfmsq_f64(vld1q_f64(dst + 6), vu, vx3));
                }
#else
                int any = 0;
                for (int c = 0; c < nrhs; c++) if (Xb[(size_t)j * 8ULL + c] != 0.0) { any = 1; break; }
                if (!any) continue;
                double inv_u = 1.0 / Udiag[k1 + j];
                for (int c = 0; c < nrhs; c++) Xb[(size_t)j * 8ULL + c] *= inv_u;
                int len = Ulen[k1 + j];
                const double *p = LU + Uip[k1 + j];
                const int *ui = (const int *)p;
                const double *ux = p + (((len) + 1) >> 1);
                for (int t = 0; t < len; t++) {
                    double uv = ux[t];
                    double *dst = Xb + (size_t)ui[t] * 8ULL;
                    for (int c = 0; c < nrhs; c++) dst[c] -= uv * Xb[(size_t)j * 8ULL + c];
                }
#endif
            }
        }

        /* Off-diagonal update: X[Offi[p]] -= Offx[p] * X[k] for k in [k1, k2) */
        if (block > 0 && Offp != NULL) {
            for (int k = k1; k < k2; k++) {
#if defined(KLU_DD_AVX512)
                __m512d vxk = _mm512_load_pd(X + (size_t)k * 8ULL);
                if (_mm512_cmp_pd_mask(vxk, v_zero, _CMP_NEQ_OQ) == 0)
                    continue;
                int pend = Offp[k + 1];
                for (int p = Offp[k]; p < pend; p++) {
                    double *dst = X + (size_t)Offi[p] * 8ULL;
                    __m512d vd = _mm512_load_pd(dst);
                    _mm512_store_pd(dst, _mm512_fnmadd_pd(_mm512_set1_pd(Offx[p]), vxk, vd));
                }
#elif defined(KLU_DD_NEON)
                const double *xk = X + (size_t)k * 8ULL;
                float64x2_t vx0 = vld1q_f64(xk + 0);
                float64x2_t vx1 = vld1q_f64(xk + 2);
                float64x2_t vx2 = vld1q_f64(xk + 4);
                float64x2_t vx3 = vld1q_f64(xk + 6);
                if (dd_neon_all_zero8(vx0, vx1, vx2, vx3))
                    continue;
                int pend = Offp[k + 1];
                for (int p = Offp[k]; p < pend; p++) {
                    double *dst = X + (size_t)Offi[p] * 8ULL;
                    float64x2_t vo = vdupq_n_f64(Offx[p]);
                    vst1q_f64(dst + 0, vfmsq_f64(vld1q_f64(dst + 0), vo, vx0));
                    vst1q_f64(dst + 2, vfmsq_f64(vld1q_f64(dst + 2), vo, vx1));
                    vst1q_f64(dst + 4, vfmsq_f64(vld1q_f64(dst + 4), vo, vx2));
                    vst1q_f64(dst + 6, vfmsq_f64(vld1q_f64(dst + 6), vo, vx3));
                }
#else
                int any = 0;
                for (int c = 0; c < nrhs; c++) if (X[(size_t)k * 8ULL + c] != 0.0) { any = 1; break; }
                if (!any) continue;
                int pend = Offp[k + 1];
                for (int p = Offp[k]; p < pend; p++) {
                    double ov = Offx[p];
                    double *dst = X + (size_t)Offi[p] * 8ULL;
                    for (int c = 0; c < nrhs; c++) dst[c] -= ov * X[(size_t)k * 8ULL + c];
                }
#endif
            }
        }
    }

    /* 3. Unpermute columns: W[Q[k]] = X[k] */
#if defined(KLU_DD_AVX512)
    for (int k = 0; k < n_d; k++) {
        _mm512_store_pd(W + (size_t)Q[k] * 8ULL, _mm512_load_pd(X + (size_t)k * 8ULL));
    }
#elif defined(KLU_DD_NEON)
    for (int k = 0; k < n_d; k++) {
        const double *src = X + (size_t)k * 8ULL;
        double *dst = W + (size_t)Q[k] * 8ULL;
        vst1q_f64(dst + 0, vld1q_f64(src + 0));
        vst1q_f64(dst + 2, vld1q_f64(src + 2));
        vst1q_f64(dst + 4, vld1q_f64(src + 4));
        vst1q_f64(dst + 6, vld1q_f64(src + 6));
    }
#else
    for (int k = 0; k < n_d; k++)
        memcpy(W + (size_t)Q[k] * 8ULL, X + (size_t)k * 8ULL, (size_t)nrhs * sizeof(double));
#endif
}

/* ========================================================================== */
/* Stage 2B: AVX-512 Blocked Dense LU (Partial Pivoting) + Triangular Solve   */
/* ========================================================================== */

static int
dd_dense_lu_avx512(int m, int m_pad, double * restrict A, double * restrict rscale, int * restrict piv)
{
    /* Row-max equilibration (essential for MNA matrices mixing 1e-12 and 1e+0!) */
    for (int i = 0; i < m; i++) {
        double * restrict ri = A + (size_t)i * (size_t)m_pad;
        double rmax = 0.0;
        for (int j = 0; j < m; j++) {
            double v = fabs(ri[j]);
            if (v > rmax) rmax = v;
        }
        if (rmax == 0.0 || !isfinite(rmax))
            return 0;
        double rs = 1.0 / rmax;
        rscale[i] = rs;
        int j = 0;
#if defined(KLU_DD_AVX512)
        __m512d vrs = _mm512_set1_pd(rs);
        for (; j + 8 <= m_pad; j += 8)
            _mm512_store_pd(ri + j, _mm512_mul_pd(_mm512_load_pd(ri + j), vrs));
#elif defined(KLU_DD_NEON)
        float64x2_t vrs = vdupq_n_f64(rs);
        for (; j + 8 <= m_pad; j += 8) {
            vst1q_f64(ri + j + 0, vmulq_f64(vld1q_f64(ri + j + 0), vrs));
            vst1q_f64(ri + j + 2, vmulq_f64(vld1q_f64(ri + j + 2), vrs));
            vst1q_f64(ri + j + 4, vmulq_f64(vld1q_f64(ri + j + 4), vrs));
            vst1q_f64(ri + j + 6, vmulq_f64(vld1q_f64(ri + j + 6), vrs));
        }
#endif
        for (; j < m; j++) ri[j] *= rs;
    }

    for (int k = 0; k < m; k++) {
        /* Partial pivoting */
        int p_row = k;
        double max_v = fabs(A[(size_t)k * (size_t)m_pad + k]);
        for (int i = k + 1; i < m; i++) {
            double v = fabs(A[(size_t)i * (size_t)m_pad + k]);
            if (v > max_v) { max_v = v; p_row = i; }
        }
        if (max_v == 0.0 || !isfinite(max_v))
            return 0;
        piv[k] = p_row;
        if (p_row != k) {
            double *rk = A + (size_t)k * (size_t)m_pad;
            double *rp = A + (size_t)p_row * (size_t)m_pad;
            int j = 0;
#if defined(KLU_DD_AVX512)
            for (; j + 8 <= m_pad; j += 8) {
                __m512d vk = _mm512_load_pd(rk + j);
                __m512d vp = _mm512_load_pd(rp + j);
                _mm512_store_pd(rk + j, vp);
                _mm512_store_pd(rp + j, vk);
            }
#elif defined(KLU_DD_NEON)
            for (; j + 12 <= m_pad; j += 12) {
                float64x2_t k0 = vld1q_f64(rk + j + 0),  p0 = vld1q_f64(rp + j + 0);
                float64x2_t k1 = vld1q_f64(rk + j + 2),  p1 = vld1q_f64(rp + j + 2);
                float64x2_t k2 = vld1q_f64(rk + j + 4),  p2 = vld1q_f64(rp + j + 4);
                float64x2_t k3 = vld1q_f64(rk + j + 6),  p3 = vld1q_f64(rp + j + 6);
                float64x2_t k4 = vld1q_f64(rk + j + 8),  p4 = vld1q_f64(rp + j + 8);
                float64x2_t k5 = vld1q_f64(rk + j + 10), p5 = vld1q_f64(rp + j + 10);
                vst1q_f64(rk + j + 0,  p0); vst1q_f64(rp + j + 0,  k0);
                vst1q_f64(rk + j + 2,  p1); vst1q_f64(rp + j + 2,  k1);
                vst1q_f64(rk + j + 4,  p2); vst1q_f64(rp + j + 4,  k2);
                vst1q_f64(rk + j + 6,  p3); vst1q_f64(rp + j + 6,  k3);
                vst1q_f64(rk + j + 8,  p4); vst1q_f64(rp + j + 8,  k4);
                vst1q_f64(rk + j + 10, p5); vst1q_f64(rp + j + 10, k5);
            }
            for (; j + 4 <= m_pad; j += 4) {
                float64x2_t k0 = vld1q_f64(rk + j + 0), p0 = vld1q_f64(rp + j + 0);
                float64x2_t k1 = vld1q_f64(rk + j + 2), p1 = vld1q_f64(rp + j + 2);
                vst1q_f64(rk + j + 0, p0); vst1q_f64(rp + j + 0, k0);
                vst1q_f64(rk + j + 2, p1); vst1q_f64(rp + j + 2, k1);
            }
#endif
            for (; j < m; j++) { double t = rk[j]; rk[j] = rp[j]; rp[j] = t; }
        }

        double inv_piv = 1.0 / A[(size_t)k * (size_t)m_pad + k];
        const double * restrict uk = A + (size_t)k * (size_t)m_pad;
        int rem_rows = m - (k + 1);
        int j_start = k + 1;

        /* Scale multipliers L[i, k] */
        for (int i = k + 1; i < m; i++)
            A[(size_t)i * (size_t)m_pad + k] *= inv_piv;

        /* Trailing matrix rank-1 update: AVX-512 4-row unrolled kernel */
        #pragma omp parallel for schedule(static) if(rem_rows >= 128 && (m - j_start) >= 128)
        for (int i = k + 1; i < m; i++) {
            double lik = A[(size_t)i * (size_t)m_pad + k];
            if (lik == 0.0) continue;
            double * restrict ri = A + (size_t)i * (size_t)m_pad;
            int j = j_start;
#if defined(KLU_DD_AVX512)
            __m512d vlik = _mm512_set1_pd(lik);
            for (; j + 16 <= m; j += 16) {
                __m512d a0 = _mm512_loadu_pd(ri + j);
                __m512d a1 = _mm512_loadu_pd(ri + j + 8);
                __m512d u0 = _mm512_loadu_pd(uk + j);
                __m512d u1 = _mm512_loadu_pd(uk + j + 8);
                _mm512_storeu_pd(ri + j,     _mm512_fnmadd_pd(vlik, u0, a0));
                _mm512_storeu_pd(ri + j + 8, _mm512_fnmadd_pd(vlik, u1, a1));
            }
            for (; j + 8 <= m; j += 8) {
                __m512d a0 = _mm512_loadu_pd(ri + j);
                __m512d u0 = _mm512_loadu_pd(uk + j);
                _mm512_storeu_pd(ri + j, _mm512_fnmadd_pd(vlik, u0, a0));
            }
#elif defined(KLU_DD_NEON)
            float64x2_t vlik = vdupq_n_f64(lik);
            for (; j + 12 <= m; j += 12) {
                float64x2_t a0 = vfmsq_f64(vld1q_f64(ri + j + 0),  vlik, vld1q_f64(uk + j + 0));
                float64x2_t a1 = vfmsq_f64(vld1q_f64(ri + j + 2),  vlik, vld1q_f64(uk + j + 2));
                float64x2_t a2 = vfmsq_f64(vld1q_f64(ri + j + 4),  vlik, vld1q_f64(uk + j + 4));
                float64x2_t a3 = vfmsq_f64(vld1q_f64(ri + j + 6),  vlik, vld1q_f64(uk + j + 6));
                float64x2_t a4 = vfmsq_f64(vld1q_f64(ri + j + 8),  vlik, vld1q_f64(uk + j + 8));
                float64x2_t a5 = vfmsq_f64(vld1q_f64(ri + j + 10), vlik, vld1q_f64(uk + j + 10));
                vst1q_f64(ri + j + 0,  a0);
                vst1q_f64(ri + j + 2,  a1);
                vst1q_f64(ri + j + 4,  a2);
                vst1q_f64(ri + j + 6,  a3);
                vst1q_f64(ri + j + 8,  a4);
                vst1q_f64(ri + j + 10, a5);
            }
            for (; j + 2 <= m; j += 2) {
                vst1q_f64(ri + j, vfmsq_f64(vld1q_f64(ri + j), vlik, vld1q_f64(uk + j)));
            }
#endif
            for (; j < m; j++)
                ri[j] -= lik * uk[j];
        }
    }
    return 1;
}

static void
dd_dense_solve_avx512(int m, int m_pad, const double * restrict A,
                      const double * restrict rscale, const int * restrict piv, double * restrict x)
{
    /* Apply row equilibration scaling */
    for (int i = 0; i < m; i++) x[i] *= rscale[i];
    /* Apply row permutations P * b */
    for (int k = 0; k < m; k++) {
        int p = piv[k];
        if (p != k) { double t = x[k]; x[k] = x[p]; x[p] = t; }
    }
    /* Forward substitution L y = P b (unit diagonal) */
    for (int i = 1; i < m; i++) {
        const double * restrict ri = A + (size_t)i * (size_t)m_pad;
        double sum = 0.0;
        int j = 0;
#if defined(KLU_DD_AVX512)
        __m512d vacc = _mm512_setzero_pd();
        for (; j + 8 <= i; j += 8)
            vacc = _mm512_fmadd_pd(_mm512_load_pd(ri + j), _mm512_load_pd(x + j), vacc);
        sum = _mm512_reduce_add_pd(vacc);
#elif defined(KLU_DD_NEON)
        float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
        float64x2_t s2 = vdupq_n_f64(0.0), s3 = vdupq_n_f64(0.0);
        float64x2_t s4 = vdupq_n_f64(0.0), s5 = vdupq_n_f64(0.0);
        for (; j + 12 <= i; j += 12) {
            s0 = vfmaq_f64(s0, vld1q_f64(ri + j + 0),  vld1q_f64(x + j + 0));
            s1 = vfmaq_f64(s1, vld1q_f64(ri + j + 2),  vld1q_f64(x + j + 2));
            s2 = vfmaq_f64(s2, vld1q_f64(ri + j + 4),  vld1q_f64(x + j + 4));
            s3 = vfmaq_f64(s3, vld1q_f64(ri + j + 6),  vld1q_f64(x + j + 6));
            s4 = vfmaq_f64(s4, vld1q_f64(ri + j + 8),  vld1q_f64(x + j + 8));
            s5 = vfmaq_f64(s5, vld1q_f64(ri + j + 10), vld1q_f64(x + j + 10));
        }
        for (; j + 4 <= i; j += 4) {
            s0 = vfmaq_f64(s0, vld1q_f64(ri + j + 0), vld1q_f64(x + j + 0));
            s1 = vfmaq_f64(s1, vld1q_f64(ri + j + 2), vld1q_f64(x + j + 2));
        }
        sum = vaddvq_f64(vaddq_f64(vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3)), vaddq_f64(s4, s5)));
#endif
        for (; j < i; j++) sum += ri[j] * x[j];
        x[i] -= sum;
    }
    /* Backward substitution U x = y */
    for (int i = m - 1; i >= 0; i--) {
        const double * restrict ri = A + (size_t)i * (size_t)m_pad;
        double sum = 0.0;
        int j = i + 1;
#if defined(KLU_DD_AVX512)
        __m512d vacc = _mm512_setzero_pd();
        for (; j + 8 <= m; j += 8)
            vacc = _mm512_fmadd_pd(_mm512_loadu_pd(ri + j), _mm512_loadu_pd(x + j), vacc);
        sum = _mm512_reduce_add_pd(vacc);
#elif defined(KLU_DD_NEON)
        float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
        float64x2_t s2 = vdupq_n_f64(0.0), s3 = vdupq_n_f64(0.0);
        float64x2_t s4 = vdupq_n_f64(0.0), s5 = vdupq_n_f64(0.0);
        for (; j + 12 <= m; j += 12) {
            s0 = vfmaq_f64(s0, vld1q_f64(ri + j + 0),  vld1q_f64(x + j + 0));
            s1 = vfmaq_f64(s1, vld1q_f64(ri + j + 2),  vld1q_f64(x + j + 2));
            s2 = vfmaq_f64(s2, vld1q_f64(ri + j + 4),  vld1q_f64(x + j + 4));
            s3 = vfmaq_f64(s3, vld1q_f64(ri + j + 6),  vld1q_f64(x + j + 6));
            s4 = vfmaq_f64(s4, vld1q_f64(ri + j + 8),  vld1q_f64(x + j + 8));
            s5 = vfmaq_f64(s5, vld1q_f64(ri + j + 10), vld1q_f64(x + j + 10));
        }
        for (; j + 4 <= m; j += 4) {
            s0 = vfmaq_f64(s0, vld1q_f64(ri + j + 0), vld1q_f64(x + j + 0));
            s1 = vfmaq_f64(s1, vld1q_f64(ri + j + 2), vld1q_f64(x + j + 2));
        }
        sum = vaddvq_f64(vaddq_f64(vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3)), vaddq_f64(s4, s5)));
#endif
        for (; j < m; j++) sum += ri[j] * x[j];
        x[i] = (x[i] - sum) / ri[i];
    }
}

#define KLU_DD_GMRES_M 64

static int
dd_build_mf_precond(KLUDDContext *ctx)
{
    const int m = ctx->m;
    const int m_pad = ctx->m_pad;

    /* Build ultra-sparse CSC (M_Ap, M_Ai) = A_SS union diagonal(0..m-1) */
    int *col_deg = (int *)calloc((size_t)m, sizeof(int));
    for (int p = 0; p < ctx->nz_SS; p++)
        col_deg[ctx->SS_c[p]]++;
    for (int c = 0; c < m; c++)
        col_deg[c]++; /* ensure room for diagonal (c, c) */

    int *Ap_tmp = (int *)malloc((size_t)(m + 1) * sizeof(int));
    int *cur = (int *)malloc((size_t)m * sizeof(int));
    Ap_tmp[0] = 0;
    for (int c = 0; c < m; c++) { Ap_tmp[c + 1] = Ap_tmp[c] + col_deg[c]; cur[c] = Ap_tmp[c]; }
    int raw_nz = Ap_tmp[m];
    int *Ai_tmp = (int *)malloc((size_t)(raw_nz > 0 ? raw_nz : 1) * sizeof(int));

    for (int p = 0; p < ctx->nz_SS; p++)
        Ai_tmp[cur[ctx->SS_c[p]]++] = ctx->SS_r[p];
    for (int c = 0; c < m; c++)
        Ai_tmp[cur[c]++] = c;
    free(cur);
    free(col_deg);

    ctx->M_Ap = (int *)malloc((size_t)(m + 1) * sizeof(int));
    int *seen = (int *)malloc((size_t)m * sizeof(int));
    int *pos_of = (int *)malloc((size_t)m * sizeof(int));
    memset(seen, -1, (size_t)m * sizeof(int));
    int wpos = 0;
    ctx->M_Ap[0] = 0;
    for (int c = 0; c < m; c++) {
        for (int p = Ap_tmp[c]; p < Ap_tmp[c + 1]; p++) {
            int r = Ai_tmp[p];
            if (seen[r] != c) {
                seen[r] = c;
                Ai_tmp[wpos++] = r;
            }
        }
        ctx->M_Ap[c + 1] = wpos;
    }
    ctx->M_nz = wpos;
    ctx->M_Ai = (int *)realloc(Ai_tmp, (size_t)(wpos > 0 ? wpos : 1) * sizeof(int));
    ctx->M_Ax = (double *)calloc((size_t)(wpos > 0 ? wpos : 1), sizeof(double));
    free(Ap_tmp);

    /* Direct O(1) scatter maps SS_to_M_ax and M_diag_pos */
    ctx->SS_to_M_ax = (int *)malloc((size_t)(ctx->nz_SS > 0 ? ctx->nz_SS : 1) * sizeof(int));
    ctx->M_diag_pos = (int *)malloc((size_t)m * sizeof(int));

    int *ss_col_p = (int *)calloc((size_t)(m + 1), sizeof(int));
    for (int p = 0; p < ctx->nz_SS; p++) ss_col_p[ctx->SS_c[p] + 1]++;
    for (int c = 0; c < m; c++) ss_col_p[c + 1] += ss_col_p[c];
    int *ss_by_c = (int *)malloc((size_t)(ctx->nz_SS > 0 ? ctx->nz_SS : 1) * sizeof(int));
    int *ss_cur = (int *)malloc((size_t)m * sizeof(int));
    memcpy(ss_cur, ss_col_p, (size_t)m * sizeof(int));
    for (int p = 0; p < ctx->nz_SS; p++) ss_by_c[ss_cur[ctx->SS_c[p]]++] = p;
    free(ss_cur);

    for (int c = 0; c < m; c++) {
        for (int p = ctx->M_Ap[c]; p < ctx->M_Ap[c + 1]; p++)
            pos_of[ctx->M_Ai[p]] = p;
        ctx->M_diag_pos[c] = pos_of[c];
        for (int k = ss_col_p[c]; k < ss_col_p[c + 1]; k++) {
            int sp = ss_by_c[k];
            ctx->SS_to_M_ax[sp] = pos_of[ctx->SS_r[sp]];
        }
    }
    free(ss_col_p); free(ss_by_c); free(seen); free(pos_of);

    /* Multi-batch 8-wide Rademacher (+/-1) probe matrix for AVX-512 Hutchinson diagonal */
    int n_batches = 4; /* 32 probe vectors = 4x AVX-512 batches (4x lower variance) */
    {
        const char *ep = getenv("NGSPICE_DD_PROBES");
        if (ep && ep[0]) {
            int v = atoi(ep);
            if (v >= 8 && v <= 128) n_batches = (v + 7) / 8;
        }
    }
    ctx->n_hutch_batches = n_batches;
    ctx->S_hutch_diag = (double *)dd_alloc64((size_t)m_pad * sizeof(double));
    ctx->S_probe_z    = (double *)dd_alloc64((size_t)n_batches * (size_t)m * 8ULL * sizeof(double));
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    for (int b = 0; b < n_batches; b++) {
        double *zb = ctx->S_probe_z + (size_t)b * (size_t)m * 8ULL;
        for (int i = 0; i < m; i++) {
            for (int lane = 0; lane < 8; lane++) {
                rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                uint64_t v = rng * 0x2545F4914F6CDD1DULL;
                zb[(size_t)i * 8ULL + lane] = (v & 1ULL) ? 1.0 : -1.0;
            }
        }
    }

    /* Pre-allocate FGMRES(64) workspace */
    ctx->gm_V = (double *)dd_alloc64((size_t)(KLU_DD_GMRES_M + 1) * (size_t)m_pad * sizeof(double));
    ctx->gm_Z = (double *)dd_alloc64((size_t)KLU_DD_GMRES_M * (size_t)m_pad * sizeof(double));
    ctx->gm_w = (double *)dd_alloc64((size_t)m_pad * sizeof(double));
    ctx->gm_x = (double *)dd_alloc64((size_t)m_pad * sizeof(double));

    klu_defaults(&ctx->S_common);
    ctx->S_common.ordering = 0;
    ctx->S_common.tol = 0.1;
    ctx->S_Sym = klu_analyze(m, ctx->M_Ap, ctx->M_Ai, &ctx->S_common);
    if (!ctx->S_Sym || ctx->S_common.status != KLU_OK)
        return 0;

    if (ctx->diag)
        fprintf(stderr, "[KLU_DD] matrix-free GMRES precond M_S: m=%d M_nz=%d (%.3f%% density, %d probes)\n",
                m, ctx->M_nz, 100.0 * (double)ctx->M_nz / ((double)m * (double)m), n_batches * 8);
    return 1;
}

/* Build Exact or Thresholded Sparse Schur CSC M_S from A_SS + domain S_d matrices */
static int
dd_build_sparse_schur_precond(KLUDDContext *ctx, double drop_tol)
{
    const int D = ctx->D;
    const int m = ctx->m;
    const int m_pad = ctx->m_pad;

    /* Count nonzeros per column of M_S from A_SS + thresholded S_d + diagonal */
    int *col_deg = (int *)calloc((size_t)m, sizeof(int));
    for (int p = 0; p < ctx->nz_SS; p++) col_deg[ctx->SS_c[p]]++;
    for (int c = 0; c < m; c++) col_deg[c]++;

    /* Per-domain column max for relative drop tolerance */
    for (int d = 0; d < D; d++) {
        KLUDDSubdomain *s = &ctx->subs[d];
        if (!s->Sd || s->m_d == 0 || s->r_d == 0) continue;
        for (int ci = 0; ci < s->m_d; ci++) {
            double cmax = 0.0;
            if (drop_tol > 0.0) {
                for (int ri = 0; ri < s->r_d; ri++) {
                    double v = fabs(s->Sd[(size_t)ri * (size_t)s->m_d_pad + ci]);
                    if (v > cmax) cmax = v;
                }
            }
            double thresh = drop_tol * cmax;
            int gc = s->b_sep_cols[ci];
            for (int ri = 0; ri < s->r_d; ri++) {
                double v = fabs(s->Sd[(size_t)ri * (size_t)s->m_d_pad + ci]);
                if (drop_tol <= 0.0 || (v > thresh && v > 0.0))
                    col_deg[gc]++;
            }
        }
    }

    int *Ap_tmp = (int *)malloc((size_t)(m + 1) * sizeof(int));
    int *cur = (int *)malloc((size_t)m * sizeof(int));
    Ap_tmp[0] = 0;
    for (int c = 0; c < m; c++) { Ap_tmp[c + 1] = Ap_tmp[c] + col_deg[c]; cur[c] = Ap_tmp[c]; }
    int raw_nz = Ap_tmp[m];
    int *Ai_tmp = (int *)malloc((size_t)(raw_nz > 0 ? raw_nz : 1) * sizeof(int));
    free(col_deg);

    for (int p = 0; p < ctx->nz_SS; p++) Ai_tmp[cur[ctx->SS_c[p]]++] = ctx->SS_r[p];
    for (int c = 0; c < m; c++) Ai_tmp[cur[c]++] = c;
    for (int d = 0; d < D; d++) {
        KLUDDSubdomain *s = &ctx->subs[d];
        if (!s->Sd || s->m_d == 0 || s->r_d == 0) continue;
        for (int ci = 0; ci < s->m_d; ci++) {
            double cmax = 0.0;
            if (drop_tol > 0.0) {
                for (int ri = 0; ri < s->r_d; ri++) {
                    double v = fabs(s->Sd[(size_t)ri * (size_t)s->m_d_pad + ci]);
                    if (v > cmax) cmax = v;
                }
            }
            double thresh = drop_tol * cmax;
            int gc = s->b_sep_cols[ci];
            for (int ri = 0; ri < s->r_d; ri++) {
                double v = fabs(s->Sd[(size_t)ri * (size_t)s->m_d_pad + ci]);
                if (drop_tol <= 0.0 || (v > thresh && v > 0.0))
                    Ai_tmp[cur[gc]++] = s->c_sep_rows[ri];
            }
        }
    }
    free(cur);

    /* Deduplicate per column */
    ctx->M_Ap = (int *)malloc((size_t)(m + 1) * sizeof(int));
    int *seen = (int *)malloc((size_t)m * sizeof(int));
    int *pos_of = (int *)malloc((size_t)m * sizeof(int));
    memset(seen, -1, (size_t)m * sizeof(int));
    int wpos = 0;
    ctx->M_Ap[0] = 0;
    for (int c = 0; c < m; c++) {
        for (int p = Ap_tmp[c]; p < Ap_tmp[c + 1]; p++) {
            int r = Ai_tmp[p];
            if (seen[r] != c) {
                seen[r] = c;
                Ai_tmp[wpos++] = r;
            }
        }
        ctx->M_Ap[c + 1] = wpos;
    }
    ctx->M_nz = wpos;
    ctx->M_Ai = (int *)realloc(Ai_tmp, (size_t)(wpos > 0 ? wpos : 1) * sizeof(int));
    ctx->M_Ax = (double *)calloc((size_t)(wpos > 0 ? wpos : 1), sizeof(double));
    free(Ap_tmp);

    /* Build O(1) scatter maps: SS_to_M_ax and per-domain sd_to_S_ax */
    ctx->SS_to_M_ax = (int *)malloc((size_t)(ctx->nz_SS > 0 ? ctx->nz_SS : 1) * sizeof(int));
    ctx->M_diag_pos = (int *)malloc((size_t)m * sizeof(int));
    for (int d = 0; d < D; d++) {
        KLUDDSubdomain *s = &ctx->subs[d];
        if (s->Sd && s->r_d > 0 && s->m_d > 0) {
            s->sd_to_S_ax = (int *)malloc((size_t)s->r_d * (size_t)s->m_d * sizeof(int));
            memset(s->sd_to_S_ax, -1, (size_t)s->r_d * (size_t)s->m_d * sizeof(int));
        }
    }

    int *ss_col_p = (int *)calloc((size_t)(m + 1), sizeof(int));
    for (int p = 0; p < ctx->nz_SS; p++) ss_col_p[ctx->SS_c[p] + 1]++;
    for (int c = 0; c < m; c++) ss_col_p[c + 1] += ss_col_p[c];
    int *ss_by_c = (int *)malloc((size_t)(ctx->nz_SS > 0 ? ctx->nz_SS : 1) * sizeof(int));
    int *ss_cur = (int *)malloc((size_t)m * sizeof(int));
    memcpy(ss_cur, ss_col_p, (size_t)m * sizeof(int));
    for (int p = 0; p < ctx->nz_SS; p++) ss_by_c[ss_cur[ctx->SS_c[p]]++] = p;
    free(ss_cur);

    /* Build column -> domain local col index lookup for O(1) sd_to_S_ax fill */
    memset(seen, -1, (size_t)m * sizeof(int));
    for (int c = 0; c < m; c++) {
        for (int p = ctx->M_Ap[c]; p < ctx->M_Ap[c + 1]; p++) {
            int r = ctx->M_Ai[p];
            seen[r] = c;
            pos_of[r] = p;
        }
        ctx->M_diag_pos[c] = pos_of[c];
        for (int k = ss_col_p[c]; k < ss_col_p[c + 1]; k++) {
            int sp = ss_by_c[k];
            ctx->SS_to_M_ax[sp] = pos_of[ctx->SS_r[sp]];
        }
    }
    free(ss_col_p); free(ss_by_c);

    for (int d = 0; d < D; d++) {
        KLUDDSubdomain *s = &ctx->subs[d];
        if (!s->sd_to_S_ax) continue;
        for (int ci = 0; ci < s->m_d; ci++) {
            int gc = s->b_sep_cols[ci];
            for (int p = ctx->M_Ap[gc]; p < ctx->M_Ap[gc + 1]; p++) {
                int r = ctx->M_Ai[p];
                seen[r] = gc;
                pos_of[r] = p;
            }
            for (int ri = 0; ri < s->r_d; ri++) {
                int gr = s->c_sep_rows[ri];
                if (seen[gr] == gc)
                    s->sd_to_S_ax[(size_t)ri * (size_t)s->m_d + ci] = pos_of[gr];
            }
        }
    }
    free(seen); free(pos_of);

    if (!ctx->is_exact_S) {
        ctx->gm_V = (double *)dd_alloc64((size_t)(KLU_DD_GMRES_M + 1) * (size_t)m_pad * sizeof(double));
        ctx->gm_Z = (double *)dd_alloc64((size_t)KLU_DD_GMRES_M * (size_t)m_pad * sizeof(double));
        ctx->gm_w = (double *)dd_alloc64((size_t)m_pad * sizeof(double));
        ctx->gm_x = (double *)dd_alloc64((size_t)m_pad * sizeof(double));
    }

    klu_defaults(&ctx->S_common);
    ctx->S_common.ordering = 0;
    ctx->S_common.tol = 0.01;
    ctx->S_Sym = klu_analyze(m, ctx->M_Ap, ctx->M_Ai, &ctx->S_common);
    if (!ctx->S_Sym || ctx->S_common.status != KLU_OK)
        return 0;

    if (ctx->diag)
        fprintf(stderr, "[KLU_DD] sparse Schur M_S (%s, drop=%.1e): m=%d M_nz=%d (%.2f%% density)\n",
                ctx->is_exact_S ? "EXACT" : "precond", drop_tol,
                m, ctx->M_nz, 100.0 * (double)ctx->M_nz / ((double)m * (double)m));
    return 1;
}

static inline double
dd_vec_dot(int m, const double * restrict a, const double * restrict b)
{
    if (m >= 16384) {
        double sum = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:sum)
        for (int i = 0; i < m; i++)
            sum += a[i] * b[i];
        return sum;
    }
    double sum = 0.0;
    int i = 0;
#if defined(KLU_DD_AVX512)
    __m512d acc = _mm512_setzero_pd();
    for (; i + 8 <= m; i += 8)
        acc = _mm512_fmadd_pd(_mm512_load_pd(a + i), _mm512_load_pd(b + i), acc);
    sum = _mm512_reduce_add_pd(acc);
#elif defined(KLU_DD_NEON)
    float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
    float64x2_t s2 = vdupq_n_f64(0.0), s3 = vdupq_n_f64(0.0);
    float64x2_t s4 = vdupq_n_f64(0.0), s5 = vdupq_n_f64(0.0);
    for (; i + 12 <= m; i += 12) {
        s0 = vfmaq_f64(s0, vld1q_f64(a + i + 0),  vld1q_f64(b + i + 0));
        s1 = vfmaq_f64(s1, vld1q_f64(a + i + 2),  vld1q_f64(b + i + 2));
        s2 = vfmaq_f64(s2, vld1q_f64(a + i + 4),  vld1q_f64(b + i + 4));
        s3 = vfmaq_f64(s3, vld1q_f64(a + i + 6),  vld1q_f64(b + i + 6));
        s4 = vfmaq_f64(s4, vld1q_f64(a + i + 8),  vld1q_f64(b + i + 8));
        s5 = vfmaq_f64(s5, vld1q_f64(a + i + 10), vld1q_f64(b + i + 10));
    }
    for (; i + 4 <= m; i += 4) {
        s0 = vfmaq_f64(s0, vld1q_f64(a + i + 0), vld1q_f64(b + i + 0));
        s1 = vfmaq_f64(s1, vld1q_f64(a + i + 2), vld1q_f64(b + i + 2));
    }
    sum = vaddvq_f64(vaddq_f64(vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3)), vaddq_f64(s4, s5)));
#endif
    for (; i < m; i++) sum += a[i] * b[i];
    return sum;
}

static inline void
dd_vec_axpy(int m, double alpha, const double * restrict x, double * restrict y)
{
    if (m >= 16384) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < m; i++)
            y[i] += alpha * x[i];
        return;
    }
    int i = 0;
#if defined(KLU_DD_AVX512)
    __m512d va = _mm512_set1_pd(alpha);
    for (; i + 8 <= m; i += 8) {
        __m512d vy = _mm512_load_pd(y + i);
        __m512d vx = _mm512_load_pd(x + i);
        _mm512_store_pd(y + i, _mm512_fmadd_pd(va, vx, vy));
    }
#elif defined(KLU_DD_NEON)
    float64x2_t va = vdupq_n_f64(alpha);
    for (; i + 12 <= m; i += 12) {
        float64x2_t r0 = vfmaq_f64(vld1q_f64(y + i + 0),  va, vld1q_f64(x + i + 0));
        float64x2_t r1 = vfmaq_f64(vld1q_f64(y + i + 2),  va, vld1q_f64(x + i + 2));
        float64x2_t r2 = vfmaq_f64(vld1q_f64(y + i + 4),  va, vld1q_f64(x + i + 4));
        float64x2_t r3 = vfmaq_f64(vld1q_f64(y + i + 6),  va, vld1q_f64(x + i + 6));
        float64x2_t r4 = vfmaq_f64(vld1q_f64(y + i + 8),  va, vld1q_f64(x + i + 8));
        float64x2_t r5 = vfmaq_f64(vld1q_f64(y + i + 10), va, vld1q_f64(x + i + 10));
        vst1q_f64(y + i + 0,  r0);
        vst1q_f64(y + i + 2,  r1);
        vst1q_f64(y + i + 4,  r2);
        vst1q_f64(y + i + 6,  r3);
        vst1q_f64(y + i + 8,  r4);
        vst1q_f64(y + i + 10, r5);
    }
    for (; i + 4 <= m; i += 4) {
        vst1q_f64(y + i + 0, vfmaq_f64(vld1q_f64(y + i + 0), va, vld1q_f64(x + i + 0)));
        vst1q_f64(y + i + 2, vfmaq_f64(vld1q_f64(y + i + 2), va, vld1q_f64(x + i + 2)));
    }
#endif
    for (; i < m; i++) y[i] += alpha * x[i];
}

#include "klu_dd_methods.h"

/* Forward declarations for 2-Level Hierarchical Distributed Subtree LU */
static int dd_factor_or_refactor(KLUDDContext *ctx, int is_refactor);
static int dd_solve_ctx(KLUDDContext *ctx, double * restrict x);
static KLUDDContext *klu_dd_build_from_csc(KLUmatrix *km, int n, int nz,
                                           const int *Ap, const int *Ai,
                                           const double *ext_Ax, int D_req,
                                           int D_sub_req, int method_id,
                                           int sub_threads, int force_colored,
                                           int tree_level, int diag);

static inline int
dd_sub_solve1(KLUDDSubdomain *s, double * restrict vec)
{
    if (s->child_dd != NULL)
        return dd_solve_ctx(s->child_dd, vec);
    return klu_solve(s->Sym, s->Num, s->n_d, 1, vec, &s->common);
}

static void
dd_sub_solve_batch(KLUDDSubdomain *s, int w, double * restrict W_batch)
{
    if (s->child_dd == NULL) {
        dd_klu_solve_batch_avx512(s->Sym, s->Num, s->n_d, w, W_batch, s->X_batch);
        return;
    }
    /* Nested Subtree LU: solve each RHS via the child DD context (parallel across D_sub leaves!) */
    for (int lane = 0; lane < w; lane++) {
        for (int i = 0; i < s->n_d; i++)
            s->y_loc[i] = W_batch[(size_t)i * 8ULL + lane];
        dd_solve_ctx(s->child_dd, s->y_loc);
        for (int i = 0; i < s->n_d; i++)
            W_batch[(size_t)i * 8ULL + lane] = s->y_loc[i];
    }
}

static void
dd_resolve_lat_config(int *en_out, double *rhs_tol_out, double *sep_tol_out)
{
    int en = 1;
    double rtol = 1.0e-12;
    double stol = 1.0e-9;

    dd_spin_lock();
    int cfg_set = g_dd_lat_cfg_set;
    if (cfg_set) {
        en   = g_dd_lat_cfg_en;
        rtol = g_dd_lat_rhs_tol;
        stol = g_dd_lat_sep_tol;
    }
    dd_spin_unlock();

    if (!cfg_set) {
        const char *no_e = getenv("NGSPICE_NO_DD_LAT_SOLVE");
        if (no_e && no_e[0] && atoi(no_e) > 0) {
            en = 0;
        } else {
            const char *ev = getenv("NGSPICE_DD_LAT_SOLVE");
            if (ev && ev[0])
                en = (atoi(ev) > 0) ? 1 : 0;
        }
        const char *er = getenv("NGSPICE_DD_LAT_RHS_TOL");
        if (er && er[0]) {
            double v = atof(er);
            if (v > 0.0) rtol = v;
        }
        const char *es = getenv("NGSPICE_DD_LAT_SEP_TOL");
        if (es && es[0]) {
            double v = atof(es);
            if (v > 0.0) stol = v;
        }
    }
    if (en_out) *en_out = en;
    if (rhs_tol_out) *rhs_tol_out = rtol;
    if (sep_tol_out) *sep_tol_out = stol;
}

static inline void
dd_sub_update_diag_abs(KLUDDSubdomain *s)
{
    if (!s->diag_pos || !s->diag_abs)
        return;
    for (int j = 0; j < s->n_d; j++) {
        int dp = s->diag_pos[j];
        s->diag_abs[j] = (dp >= 0) ? fabs(s->Ax[dp]) : 0.0;
    }
}

static inline int
dd_sub_rhs_is_zero(const KLUDDSubdomain *s, const double * restrict b, double rhs_tol)
{
    const double * restrict da = s->diag_abs;
    const double zero_d_tol = rhs_tol * 1.0e-12;
    for (int i = 0; i < s->n_d; i++) {
        double d = da ? da[i] : 0.0;
        double thr = (d > 0.0) ? (rhs_tol * d) : zero_d_tol;
        if (fabs(b[i]) > thr)
            return 0;
    }
    return 1;
}

static inline int
dd_sub_rhs_matches_prev(const KLUDDSubdomain *s, const double * restrict b, double rhs_tol)
{
    if (!s->mat_lat_clean || !s->p1_valid || s->p1_fac_gen != s->fac_gen || !s->b_p1_prev)
        return 0;
    const double * restrict bp = s->b_p1_prev;
    const double * restrict da = s->diag_abs;
    const double zero_d_tol = rhs_tol * 1.0e-12;
    for (int i = 0; i < s->n_d; i++) {
        double d = da ? da[i] : 0.0;
        double thr = (d > 0.0) ? (rhs_tol * d) : zero_d_tol;
        if (fabs(b[i] - bp[i]) > thr)
            return 0;
    }
    return 1;
}

/* Matrix-free Schur action: w = S * z = A_SS * z - sum_d C_d (A_dd^{-1} (B_d * z)) */
static void
dd_schur_matvec(KLUDDContext *ctx, const double * restrict z, double * restrict w,
                int allow_lat_skip)
{
    const int D = ctx->D;
    const int m = ctx->m;
    const double * restrict gAx = ctx->ext_Ax;
    const int do_skip = (allow_lat_skip && ctx->lat_skip_enabled) ? 1 : 0;
    const double lat_rhs_tol = ctx->lat_rhs_tol;
    const double lat_sep_tol = ctx->lat_sep_tol;

    memset(w, 0, (size_t)m * sizeof(double));
    for (int p = 0; p < ctx->nz_SS; p++)
        w[ctx->SS_r[p]] += gAx[ctx->map_SS[p]] * z[ctx->SS_c[p]];

    long long loc_tot = 0, loc_skip = 0;
    #pragma omp parallel for schedule(static) num_threads(D) reduction(+:loc_tot, loc_skip)
    for (int d = 0; d < D; d++) {
        KLUDDSubdomain *s = &ctx->subs[d];
        if (s->n_d == 0 || s->m_d == 0 || s->r_d == 0) continue;
        loc_tot++;
        double max_zc = 0.0;
        if (do_skip) {
            for (int ci = 0; ci < s->m_d; ci++) {
                double az = fabs(z[s->b_sep_cols[ci]]);
                if (az > max_zc) max_zc = az;
            }
            if (max_zc == 0.0) {
                memset(s->g_loc, 0, (size_t)s->r_d * sizeof(double));
                loc_skip++;
                continue;
            }
        }
        int prev_st = g_klu_dd_sub_threads;
        g_klu_dd_sub_threads = ctx->sub_threads;
        memset(s->b_loc, 0, (size_t)s->n_d * sizeof(double));
        for (int ci = 0; ci < s->m_d; ci++) {
            double zc = z[s->b_sep_cols[ci]];
            if (zc == 0.0) continue;
            for (int p = s->Bp[ci]; p < s->Bp[ci + 1]; p++)
                s->b_loc[s->Bi[p]] += s->Bx[p] * zc;
        }
        if (do_skip && max_zc <= lat_sep_tol && dd_sub_rhs_is_zero(s, s->b_loc, lat_rhs_tol)) {
            memset(s->g_loc, 0, (size_t)s->r_d * sizeof(double));
            loc_skip++;
            g_klu_dd_sub_threads = prev_st;
            continue;
        }
        dd_sub_solve1(s, s->b_loc);
        for (int ri = 0; ri < s->r_d; ri++) {
            double sum = 0.0;
            for (int p = s->Crp[ri]; p < s->Crp[ri + 1]; p++)
                sum += s->Cx[p] * s->b_loc[s->Ccj[p]];
            s->g_loc[ri] = sum;
        }
        g_klu_dd_sub_threads = prev_st;
    }
    ctx->n_dom_solve_total   += loc_tot;
    ctx->n_dom_solve_skipped += loc_skip;

    for (int d = 0; d < D; d++) {
        KLUDDSubdomain *s = &ctx->subs[d];
        for (int ri = 0; ri < s->r_d; ri++)
            w[s->c_sep_rows[ri]] -= s->g_loc[ri];
    }
}

/* Left-Preconditioned GMRES(64) on M_S^{-1} S * x = M_S^{-1} rhs (in-place on rhs).
 * Left preconditioning scales EVERY row (1.0 V branch eqns AND 1e-12 A KCL eqns)
 * into uniform Voltage units so Newton-Raphson DC OP converges quadratically! */
static int
dd_solve_schur_fgmres(KLUDDContext *ctx, double * restrict rhs, int allow_lat_skip)
{
    const int m = ctx->m;
    const int m_pad = ctx->m_pad;
    const int M = KLU_DD_GMRES_M;
    double *V = ctx->gm_V;
    double *w = ctx->gm_w;
    double *x = ctx->gm_x;

    memset(x, 0, (size_t)m * sizeof(double));
    double H[(KLU_DD_GMRES_M + 1) * KLU_DD_GMRES_M];
    double cs[KLU_DD_GMRES_M], sn[KLU_DD_GMRES_M], g[KLU_DD_GMRES_M + 1];

    double bnorm = 0.0;
    double tol = 0.0;
    int max_restarts = 4;
    for (int rest = 0; rest < max_restarts; rest++) {
        int mv_skip = (allow_lat_skip && rest == 0) ? 1 : 0;
        if (rest == 0) {
            memcpy(V, rhs, (size_t)m * sizeof(double));
            klu_solve(ctx->S_Sym, ctx->S_Num, m, 1, V, &ctx->S_common);
            bnorm = sqrt(dd_vec_dot(m, V, V));
            if (bnorm == 0.0 || !isfinite(bnorm))
                return (bnorm == 0.0) ? 1 : 0;
            double gtol = 1.0e-12;
            const char *eg = getenv("NGSPICE_DD_GMRES_TOL");
            if (eg && eg[0]) gtol = atof(eg);
            tol = gtol * bnorm;
        } else {
            /* Always exact matvec on restart residuals! */
            dd_schur_matvec(ctx, x, w, 0);
            for (int i = 0; i < m; i++) V[i] = rhs[i] - w[i];
            klu_solve(ctx->S_Sym, ctx->S_Num, m, 1, V, &ctx->S_common);
        }
        double beta = sqrt(dd_vec_dot(m, V, V));
        if (!isfinite(beta)) { ctx->n_gmres_fallbacks++; return 0; }
        if (beta <= tol) {
            memcpy(rhs, x, (size_t)m * sizeof(double));
            return 1;
        }
        double inv_b = 1.0 / beta;
        for (int i = 0; i < m; i++) V[i] *= inv_b;
        memset(g, 0, sizeof(g));
        g[0] = beta;

        int k_done = 0;
        for (int j = 0; j < M; j++) {
            const double *vj = V + (size_t)j * (size_t)m_pad;
            dd_schur_matvec(ctx, vj, w, mv_skip);
            klu_solve(ctx->S_Sym, ctx->S_Num, m, 1, w, &ctx->S_common);
            ctx->n_gmres_iters++;

            /* Modified Gram-Schmidt */
            for (int i = 0; i <= j; i++) {
                const double *vi = V + (size_t)i * (size_t)m_pad;
                double hij = dd_vec_dot(m, w, vi);
                H[i * M + j] = hij;
                dd_vec_axpy(m, -hij, vi, w);
            }
            double h_next = sqrt(dd_vec_dot(m, w, w));
            H[(j + 1) * M + j] = h_next;
            if (h_next > 1.0e-30) {
                double inv_h = 1.0 / h_next;
                double *vj1 = V + (size_t)(j + 1) * (size_t)m_pad;
                for (int i = 0; i < m; i++) vj1[i] = w[i] * inv_h;
            }

            /* Apply previous Givens rotations */
            for (int i = 0; i < j; i++) {
                double t = cs[i] * H[i * M + j] + sn[i] * H[(i + 1) * M + j];
                H[(i + 1) * M + j] = -sn[i] * H[i * M + j] + cs[i] * H[(i + 1) * M + j];
                H[i * M + j] = t;
            }
            double a = H[j * M + j], b = H[(j + 1) * M + j];
            double r = hypot(a, b);
            if (r == 0.0) { cs[j] = 1.0; sn[j] = 0.0; }
            else          { cs[j] = a / r; sn[j] = b / r; }
            H[j * M + j] = r;
            H[(j + 1) * M + j] = 0.0;
            g[j + 1] = -sn[j] * g[j];
            g[j]     =  cs[j] * g[j];

            k_done = j + 1;
            if (fabs(g[j + 1]) <= tol)
                break;
        }

        /* Back-solve upper triangular H[0..k_done-1, 0..k_done-1] * y = g */
        double y[KLU_DD_GMRES_M];
        for (int i = k_done - 1; i >= 0; i--) {
            double sum = g[i];
            for (int j = i + 1; j < k_done; j++)
                sum -= H[i * M + j] * y[j];
            y[i] = (H[i * M + i] != 0.0) ? (sum / H[i * M + i]) : 0.0;
        }
        for (int j = 0; j < k_done; j++)
            dd_vec_axpy(m, y[j], V + (size_t)j * (size_t)m_pad, x);

        if (fabs(g[k_done]) <= tol) {
            memcpy(rhs, x, (size_t)m * sizeof(double));
            return 1;
        }
    }
    /* Strict Newton-safety check in preconditioned Voltage norm (ALWAYS exact matvec!):
     * accept if ||M_S^{-1}(rhs - S x)||_2 <= 1e-8 * ||M_S^{-1} rhs||_2 and finite;
     * otherwise leave rhs UNTOUCHED and return 0 for exact retry / KLU fallback! */
    dd_schur_matvec(ctx, x, w, 0);
    for (int i = 0; i < m; i++) w[i] = rhs[i] - w[i];
    klu_solve(ctx->S_Sym, ctx->S_Num, m, 1, w, &ctx->S_common);
    double r2 = 0.0;
    int ok_fin = 1;
    for (int i = 0; i < m; i++) {
        if (!isfinite(x[i]) || !isfinite(w[i])) { ok_fin = 0; break; }
        r2 += w[i] * w[i];
    }
    if (ok_fin && sqrt(r2) <= 1.0e-8 * bnorm) {
        memcpy(rhs, x, (size_t)m * sizeof(double));
        return 1;
    }
    ctx->n_gmres_fallbacks++;
    return 0;
}

/* ========================================================================== */
/* Stage 2C: Domain Factor/Refactor + AVX-512 Schur Assembly                  */
/* ========================================================================== */

static int
dd_factor_or_refactor(KLUDDContext *ctx, int is_refactor)
{
    if (ctx->ras != NULL)
        return dd_ras_factor(ctx->ras, is_refactor);

    const double * restrict gAx = ctx->ext_Ax;
    const int D = ctx->D;
    const int m = ctx->m;
    const int m_pad = ctx->m_pad;

    double rel_tol = 0.0;
    if (is_refactor) {
        if (ctx->n >= 16384)
            rel_tol = (ctx->method_id == KLU_DD_METHOD_HUB_CCC) ? 1.0e-9 : 1.0e-4;
        const char *er = getenv("NGSPICE_DD_RELTOL");
        if (er && er[0]) rel_tol = atof(er);
    }

    int all_ok = 1;
    double t0 = dd_now_sec();
    long long skipped_this = 0;

    /* Parallel across all D coarse domains: ZERO cross-domain communication! */
    #pragma omp parallel for schedule(dynamic, 1) num_threads(D) reduction(+:skipped_this)
    for (int d = 0; d < D; d++) {
        KLUDDSubdomain *s = &ctx->subs[d];
        if (s->n_d == 0) continue;
        int prev_st = g_klu_dd_sub_threads;
        g_klu_dd_sub_threads = ctx->sub_threads;

        /* 1. Gather local MNA values from global Ax and check dirty flag */
        int dirty = (!is_refactor || (!s->Num && !s->child_dd) || !s->sd_valid || rel_tol <= 0.0);
        if (!dirty) {
            int mat_exact = 1;
            const double lat_mat_tol = 1.0e-10;
            for (int p = 0; p < s->nz_A; p++) {
                double nv = gAx[s->map_A[p]];
                double ov = s->Ax_prev[p];
                s->Ax[p] = nv;
                double diff = fabs(nv - ov);
                double sc = fabs(ov) + 1.0e-15;
                if (diff > rel_tol * sc) { dirty = 1; }
                if (diff > lat_mat_tol * sc) { mat_exact = 0; }
            }
            for (int p = 0; p < s->nz_B; p++) {
                double nv = gAx[s->map_B[p]];
                double ov = s->Bx_prev[p];
                double diff = fabs(nv - ov);
                double sc = fabs(ov) + 1.0e-15;
                if (diff > rel_tol * sc) dirty = 1;
                if (diff > lat_mat_tol * sc) mat_exact = 0;
                s->Bx[p] = nv;
            }
            for (int p = 0; p < s->nz_C; p++) {
                double nv = gAx[s->map_C[p]];
                double ov = s->Cx_prev[p];
                double diff = fabs(nv - ov);
                double sc = fabs(ov) + 1.0e-15;
                if (diff > rel_tol * sc) dirty = 1;
                if (diff > lat_mat_tol * sc) mat_exact = 0;
                s->Cx[p] = nv;
            }
            if (!dirty) {
                s->mat_lat_clean = mat_exact;
                skipped_this++;
                g_klu_dd_sub_threads = prev_st;
                continue;
            }
        } else {
            for (int p = 0; p < s->nz_A; p++) s->Ax[p] = gAx[s->map_A[p]];
            for (int p = 0; p < s->nz_B; p++) s->Bx[p] = gAx[s->map_B[p]];
            for (int p = 0; p < s->nz_C; p++) s->Cx[p] = gAx[s->map_C[p]];
        }

        /* 2. Local KLU Factor / Refactor (or Nested Subtree LU!) on A_dd */
        if (s->child_dd != NULL) {
            if (!dd_factor_or_refactor(s->child_dd, is_refactor)) {
                if (ctx->diag) fprintf(stderr, "[KLU_DD] domain %d child subtree factor failed\n", d);
                __atomic_store_n(&all_ok, 0, __ATOMIC_RELAXED);
                g_klu_dd_sub_threads = prev_st;
                continue;
            }
        } else {
            int loc_ok = 0;
            if (is_refactor && s->Num != NULL) {
                loc_ok = klu_refactor(s->Ap, s->Ai, s->Ax, s->Sym, s->Num, &s->common);
                if (loc_ok && s->common.status == KLU_OK) {
                    if (!klu_rgrowth(s->Ap, s->Ai, s->Ax, s->Sym, s->Num, &s->common) ||
                        s->common.rgrowth < 1.0e-10)
                        loc_ok = 0;
                } else {
                    loc_ok = 0;
                }
            }
            if (!loc_ok) {
                if (s->Num) klu_free_numeric(&s->Num, &s->common);
                s->Num = klu_factor(s->Ap, s->Ai, s->Ax, s->Sym, &s->common);
                if (!s->Num || s->common.status != KLU_OK) {
                    if (ctx->diag) fprintf(stderr, "[KLU_DD] domain %d klu_factor failed (status=%d n_d=%d)\n", d, s->common.status, s->n_d);
                    __atomic_store_n(&all_ok, 0, __ATOMIC_RELAXED);
                    g_klu_dd_sub_threads = prev_st;
                    continue;
                }
            }
        }

        /* Snapshot for next dirty-domain check & update latency solve-skip metadata */
        memcpy(s->Ax_prev, s->Ax, (size_t)s->nz_A * sizeof(double));
        if (s->nz_B > 0) memcpy(s->Bx_prev, s->Bx, (size_t)s->nz_B * sizeof(double));
        if (s->nz_C > 0) memcpy(s->Cx_prev, s->Cx, (size_t)s->nz_C * sizeof(double));
        dd_sub_update_diag_abs(s);
        s->fac_gen++;
        s->mat_lat_clean = 1;
        s->p1_valid = 0;
        s->p3_valid = 0;

        /* 3. Local Schur: Exact AVX-512 (dense/sparse-schur) OR multi-batch Hutchinson diag probe */
        if (ctx->use_dense_S || ctx->use_sparse_S) {
            if (s->m_d > 0 && s->r_d > 0) {
                memset(s->Sd, 0, (size_t)s->r_d * (size_t)s->m_d_pad * sizeof(double));
                for (int c0 = 0; c0 < s->m_d; c0 += 8) {
                    int w = (c0 + 8 <= s->m_d) ? 8 : (s->m_d - c0);
                    memset(s->W_batch, 0, (size_t)s->n_d * 8ULL * sizeof(double));
                    for (int lane = 0; lane < w; lane++) {
                        int col = c0 + lane;
                        for (int p = s->Bp[col]; p < s->Bp[col + 1]; p++)
                            s->W_batch[(size_t)s->Bi[p] * 8ULL + lane] = s->Bx[p];
                    }
                    dd_sub_solve_batch(s, w, s->W_batch);

                    if (s->Wd_cache != NULL) {
                        for (int r = 0; r < s->n_d; r++)
                            memcpy(s->Wd_cache + (size_t)r * (size_t)s->m_d_pad + c0,
                                   s->W_batch + (size_t)r * 8ULL, (size_t)w * sizeof(double));
                    }

                    for (int ri = 0; ri < s->r_d; ri++) {
                        int p0 = s->Crp[ri], p1 = s->Crp[ri + 1];
#if defined(KLU_DD_AVX512)
                        __m512d acc = _mm512_setzero_pd();
                        for (int p = p0; p < p1; p++) {
                            __m512d vw = _mm512_load_pd(s->W_batch + (size_t)s->Ccj[p] * 8ULL);
                            acc = _mm512_fmadd_pd(_mm512_set1_pd(s->Cx[p]), vw, acc);
                        }
                        _mm512_store_pd(s->Sd + (size_t)ri * (size_t)s->m_d_pad + c0, acc);
#elif defined(KLU_DD_NEON)
                        float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
                        float64x2_t a2 = vdupq_n_f64(0.0), a3 = vdupq_n_f64(0.0);
                        for (int p = p0; p < p1; p++) {
                            float64x2_t vc = vdupq_n_f64(s->Cx[p]);
                            const double *wr = s->W_batch + (size_t)s->Ccj[p] * 8ULL;
                            a0 = vfmaq_f64(a0, vc, vld1q_f64(wr + 0));
                            a1 = vfmaq_f64(a1, vc, vld1q_f64(wr + 2));
                            a2 = vfmaq_f64(a2, vc, vld1q_f64(wr + 4));
                            a3 = vfmaq_f64(a3, vc, vld1q_f64(wr + 6));
                        }
                        double *sd = s->Sd + (size_t)ri * (size_t)s->m_d_pad + c0;
                        vst1q_f64(sd + 0, a0); vst1q_f64(sd + 2, a1);
                        vst1q_f64(sd + 4, a2); vst1q_f64(sd + 6, a3);
#else
                        double acc[8] = {0};
                        for (int p = p0; p < p1; p++) {
                            double cv = s->Cx[p];
                            const double *wr = s->W_batch + (size_t)s->Ccj[p] * 8ULL;
                            for (int lane = 0; lane < w; lane++) acc[lane] += cv * wr[lane];
                        }
                        for (int lane = 0; lane < w; lane++)
                            s->Sd[(size_t)ri * (size_t)s->m_d_pad + c0 + lane] = acc[lane];
#endif
                    }
                }
                s->wd_cached = (s->Wd_cache != NULL) ? 1 : 0;
            }
        } else if (ctx->use_colored_S && s->m_d > 0 && s->r_d > 0) {
            /* Distance-2 Graph-Colored Probed Sparse Schur (8 colors per AVX-512 batch!) */
            const int nb = ctx->n_hutch_batches > 0 ? ctx->n_hutch_batches : 1;
            for (int bat = 0; bat < nb; bat++) {
                const double *zb = ctx->S_probe_z + (size_t)bat * (size_t)m * 8ULL;
                double *yd_bat = s->Y_color + (size_t)bat * (size_t)s->r_d * 8ULL;
                memset(s->W_batch, 0, (size_t)s->n_d * 8ULL * sizeof(double));
                for (int ci = 0; ci < s->m_d; ci++) {
                    const double *zp = zb + (size_t)s->b_sep_cols[ci] * 8ULL;
                    for (int p = s->Bp[ci]; p < s->Bp[ci + 1]; p++) {
                        double bv = s->Bx[p];
                        double *dst = s->W_batch + (size_t)s->Bi[p] * 8ULL;
#if defined(KLU_DD_AVX512)
                        _mm512_store_pd(dst, _mm512_fmadd_pd(_mm512_set1_pd(bv), _mm512_load_pd(zp), _mm512_load_pd(dst)));
#elif defined(KLU_DD_NEON)
                        float64x2_t vb = vdupq_n_f64(bv);
                        vst1q_f64(dst + 0, vfmaq_f64(vld1q_f64(dst + 0), vb, vld1q_f64(zp + 0)));
                        vst1q_f64(dst + 2, vfmaq_f64(vld1q_f64(dst + 2), vb, vld1q_f64(zp + 2)));
                        vst1q_f64(dst + 4, vfmaq_f64(vld1q_f64(dst + 4), vb, vld1q_f64(zp + 4)));
                        vst1q_f64(dst + 6, vfmaq_f64(vld1q_f64(dst + 6), vb, vld1q_f64(zp + 6)));
#else
                        for (int l = 0; l < 8; l++) dst[l] += bv * zp[l];
#endif
                    }
                }
                dd_sub_solve_batch(s, 8, s->W_batch);
                for (int ri = 0; ri < s->r_d; ri++) {
#if defined(KLU_DD_AVX512)
                    __m512d acc = _mm512_setzero_pd();
                    for (int p = s->Crp[ri]; p < s->Crp[ri + 1]; p++)
                        acc = _mm512_fmadd_pd(_mm512_set1_pd(s->Cx[p]), _mm512_load_pd(s->W_batch + (size_t)s->Ccj[p] * 8ULL), acc);
                    _mm512_store_pd(yd_bat + (size_t)ri * 8ULL, acc);
#elif defined(KLU_DD_NEON)
                    float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
                    float64x2_t a2 = vdupq_n_f64(0.0), a3 = vdupq_n_f64(0.0);
                    for (int p = s->Crp[ri]; p < s->Crp[ri + 1]; p++) {
                        float64x2_t vc = vdupq_n_f64(s->Cx[p]);
                        const double *wr = s->W_batch + (size_t)s->Ccj[p] * 8ULL;
                        a0 = vfmaq_f64(a0, vc, vld1q_f64(wr + 0));
                        a1 = vfmaq_f64(a1, vc, vld1q_f64(wr + 2));
                        a2 = vfmaq_f64(a2, vc, vld1q_f64(wr + 4));
                        a3 = vfmaq_f64(a3, vc, vld1q_f64(wr + 6));
                    }
                    double *yd = yd_bat + (size_t)ri * 8ULL;
                    vst1q_f64(yd + 0, a0); vst1q_f64(yd + 2, a1);
                    vst1q_f64(yd + 4, a2); vst1q_f64(yd + 6, a3);
#else
                    double acc[8] = {0};
                    for (int p = s->Crp[ri]; p < s->Crp[ri + 1]; p++) {
                        double cv = s->Cx[p];
                        const double *wr = s->W_batch + (size_t)s->Ccj[p] * 8ULL;
                        for (int l = 0; l < 8; l++) acc[l] += cv * wr[l];
                    }
                    memcpy(yd_bat + (size_t)ri * 8ULL, acc, 8 * sizeof(double));
#endif
                }
            }
            s->wd_cached = 0;
        } else if (s->m_d > 0 && s->r_d > 0) {
            /* Multi-batch 8-wide AVX-512 Hutchinson diagonal probe (default 32 vectors)! */
            const int nb = ctx->n_hutch_batches > 0 ? ctx->n_hutch_batches : 1;
            const double inv_k = 1.0 / (double)(nb * 8);
            memset(s->g_loc, 0, (size_t)s->r_d * sizeof(double));
            for (int bat = 0; bat < nb; bat++) {
                const double *zb = ctx->S_probe_z + (size_t)bat * (size_t)m * 8ULL;
                memset(s->W_batch, 0, (size_t)s->n_d * 8ULL * sizeof(double));
                for (int ci = 0; ci < s->m_d; ci++) {
                    const double *zp = zb + (size_t)s->b_sep_cols[ci] * 8ULL;
                    for (int p = s->Bp[ci]; p < s->Bp[ci + 1]; p++) {
                        double bv = s->Bx[p];
                        double *dst = s->W_batch + (size_t)s->Bi[p] * 8ULL;
#if defined(KLU_DD_AVX512)
                        _mm512_store_pd(dst, _mm512_fmadd_pd(_mm512_set1_pd(bv), _mm512_load_pd(zp), _mm512_load_pd(dst)));
#elif defined(KLU_DD_NEON)
                        float64x2_t vb = vdupq_n_f64(bv);
                        vst1q_f64(dst + 0, vfmaq_f64(vld1q_f64(dst + 0), vb, vld1q_f64(zp + 0)));
                        vst1q_f64(dst + 2, vfmaq_f64(vld1q_f64(dst + 2), vb, vld1q_f64(zp + 2)));
                        vst1q_f64(dst + 4, vfmaq_f64(vld1q_f64(dst + 4), vb, vld1q_f64(zp + 4)));
                        vst1q_f64(dst + 6, vfmaq_f64(vld1q_f64(dst + 6), vb, vld1q_f64(zp + 6)));
#else
                        for (int l = 0; l < 8; l++) dst[l] += bv * zp[l];
#endif
                    }
                }
                dd_sub_solve_batch(s, 8, s->W_batch);
                for (int ri = 0; ri < s->r_d; ri++) {
                    const double *zp = zb + (size_t)s->c_sep_rows[ri] * 8ULL;
#if defined(KLU_DD_AVX512)
                    __m512d acc = _mm512_setzero_pd();
                    for (int p = s->Crp[ri]; p < s->Crp[ri + 1]; p++)
                        acc = _mm512_fmadd_pd(_mm512_set1_pd(s->Cx[p]), _mm512_load_pd(s->W_batch + (size_t)s->Ccj[p] * 8ULL), acc);
                    s->g_loc[ri] += inv_k * _mm512_reduce_add_pd(_mm512_mul_pd(acc, _mm512_load_pd(zp)));
#elif defined(KLU_DD_NEON)
                    float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
                    float64x2_t a2 = vdupq_n_f64(0.0), a3 = vdupq_n_f64(0.0);
                    for (int p = s->Crp[ri]; p < s->Crp[ri + 1]; p++) {
                        float64x2_t vc = vdupq_n_f64(s->Cx[p]);
                        const double *wr = s->W_batch + (size_t)s->Ccj[p] * 8ULL;
                        a0 = vfmaq_f64(a0, vc, vld1q_f64(wr + 0));
                        a1 = vfmaq_f64(a1, vc, vld1q_f64(wr + 2));
                        a2 = vfmaq_f64(a2, vc, vld1q_f64(wr + 4));
                        a3 = vfmaq_f64(a3, vc, vld1q_f64(wr + 6));
                    }
                    float64x2_t d0 = vmulq_f64(a0, vld1q_f64(zp + 0));
                    d0 = vfmaq_f64(d0, a1, vld1q_f64(zp + 2));
                    float64x2_t d1 = vmulq_f64(a2, vld1q_f64(zp + 4));
                    d1 = vfmaq_f64(d1, a3, vld1q_f64(zp + 6));
                    s->g_loc[ri] += inv_k * vaddvq_f64(vaddq_f64(d0, d1));
#else
                    double acc[8] = {0};
                    for (int p = s->Crp[ri]; p < s->Crp[ri + 1]; p++) {
                        double cv = s->Cx[p];
                        const double *wr = s->W_batch + (size_t)s->Ccj[p] * 8ULL;
                        for (int l = 0; l < 8; l++) acc[l] += cv * wr[l];
                    }
                    double dsum = 0.0;
                    for (int l = 0; l < 8; l++) dsum += acc[l] * zp[l];
                    s->g_loc[ri] += inv_k * dsum;
#endif
                }
            }
            s->wd_cached = 0;
        }
        s->sd_valid = 1;
        g_klu_dd_sub_threads = prev_st;
    }

    double t1 = dd_now_sec();
    ctx->t_fac_local_s += (t1 - t0);
    ctx->n_dom_skipped += skipped_this;
    ctx->n_dom_total   += D;

    if (!all_ok)
        return 0;

    /* COARSE SYNC (1 gather): Assemble Global Schur S = A_SS - sum_d S_d */
    if (ctx->use_dense_S) {
        memset(ctx->S_mat, 0, (size_t)m * (size_t)m_pad * sizeof(double));
        for (int p = 0; p < ctx->nz_SS; p++)
            ctx->S_mat[(size_t)ctx->SS_r[p] * (size_t)m_pad + ctx->SS_c[p]] += gAx[ctx->map_SS[p]];

        for (int d = 0; d < D; d++) {
            KLUDDSubdomain *s = &ctx->subs[d];
            if (s->m_d == 0 || s->r_d == 0) continue;
            for (int ri = 0; ri < s->r_d; ri++) {
                int gr = s->c_sep_rows[ri];
                double * restrict dst = ctx->S_mat + (size_t)gr * (size_t)m_pad;
                const double * restrict src = s->Sd + (size_t)ri * (size_t)s->m_d_pad;
                for (int ci = 0; ci < s->m_d; ci++)
                    dst[s->b_sep_cols[ci]] -= src[ci];
            }
        }
        double t2 = dd_now_sec();
        ctx->t_fac_schur_s += (t2 - t1);

        /* Factor Global Schur Complement S via Row-Equilibrated AVX-512 Dense LU */
        if (!dd_dense_lu_avx512(m, m_pad, ctx->S_mat, ctx->S_rscale, ctx->S_piv)) {
            if (ctx->diag) fprintf(stderr, "[KLU_DD] global Schur S (%dx%d) dense LU singular\n", m, m);
            return 0;
        }
        double t3 = dd_now_sec();
        ctx->t_fac_sep_s += (t3 - t2);
    } else if (ctx->use_sparse_S) {
        /* COARSE SYNC: Assemble Exact/Thresholded Sparse Schur M_S = A_SS - sum_d drop(S_d) */
        if (ctx->S_Sym == NULL) {
            double drop_tol = ctx->is_exact_S ? 0.0 : 1.0e-2;
            const char *ed = getenv("NGSPICE_DD_DROP");
            if (ed && ed[0]) {
                drop_tol = atof(ed);
                if (drop_tol <= 0.0) { drop_tol = 0.0; ctx->is_exact_S = 1; }
                else                 { ctx->is_exact_S = 0; }
            }
            if (!dd_build_sparse_schur_precond(ctx, drop_tol))
                return 0;
        }
        double * restrict mAx = ctx->M_Ax;
        memset(mAx, 0, (size_t)ctx->M_nz * sizeof(double));
        for (int p = 0; p < ctx->nz_SS; p++)
            mAx[ctx->SS_to_M_ax[p]] += gAx[ctx->map_SS[p]];
        for (int d = 0; d < D; d++) {
            KLUDDSubdomain *s = &ctx->subs[d];
            if (!s->Sd || !s->sd_to_S_ax) continue;
            for (int ri = 0; ri < s->r_d; ri++) {
                const double * restrict src = s->Sd + (size_t)ri * (size_t)s->m_d_pad;
                const int * restrict map = s->sd_to_S_ax + (size_t)ri * (size_t)s->m_d;
                for (int ci = 0; ci < s->m_d; ci++) {
                    int pos = map[ci];
                    if (pos >= 0) mAx[pos] -= src[ci];
                }
            }
        }
        double t2 = dd_now_sec();
        ctx->t_fac_schur_s += (t2 - t1);

        int s_ok = 0;
        if (is_refactor && ctx->S_Num != NULL) {
            s_ok = klu_refactor(ctx->M_Ap, ctx->M_Ai, mAx, ctx->S_Sym, ctx->S_Num, &ctx->S_common);
            if (!s_ok || ctx->S_common.status != KLU_OK)
                s_ok = 0;
        }
        if (!s_ok) {
            if (ctx->S_Num) klu_free_numeric(&ctx->S_Num, &ctx->S_common);
            ctx->S_Num = klu_factor(ctx->M_Ap, ctx->M_Ai, mAx, ctx->S_Sym, &ctx->S_common);
            if (!ctx->S_Num || ctx->S_common.status != KLU_OK) {
                if (ctx->diag) fprintf(stderr, "[KLU_DD] sparse Schur M_S (%dx%d) klu_factor failed (status=%d)\n", m, m, ctx->S_common.status);
                return 0;
            }
        }
        double t3 = dd_now_sec();
        ctx->t_fac_sep_s += (t3 - t2);
    } else if (ctx->use_colored_S) {
        /* COARSE SYNC: Reduce color responses Y = sum_d Y_d, update exact unaliased M_S entries! */
        const int nb = ctx->n_hutch_batches > 0 ? ctx->n_hutch_batches : 1;
        double * restrict mAx = ctx->M_Ax;
        memset(mAx, 0, (size_t)ctx->M_nz * sizeof(double));
        for (int p = 0; p < ctx->nz_SS; p++)
            mAx[ctx->SS_to_M_ax[p]] += gAx[ctx->map_SS[p]];

        memset(ctx->S_color_Y, 0, (size_t)nb * (size_t)m * 8ULL * sizeof(double));
        for (int d = 0; d < D; d++) {
            KLUDDSubdomain *s = &ctx->subs[d];
            if (!s->Y_color || s->r_d == 0) continue;
            for (int bat = 0; bat < nb; bat++) {
                const double *src_b = s->Y_color + (size_t)bat * (size_t)s->r_d * 8ULL;
                double *dst_b = ctx->S_color_Y + (size_t)bat * (size_t)m * 8ULL;
                for (int ri = 0; ri < s->r_d; ri++) {
                    int gr = s->c_sep_rows[ri];
                    double *dp = dst_b + (size_t)gr * 8ULL;
                    const double *sp = src_b + (size_t)ri * 8ULL;
#if defined(KLU_DD_AVX512)
                    _mm512_store_pd(dp, _mm512_add_pd(_mm512_load_pd(dp), _mm512_load_pd(sp)));
#elif defined(KLU_DD_NEON)
                    vst1q_f64(dp + 0, vaddq_f64(vld1q_f64(dp + 0), vld1q_f64(sp + 0)));
                    vst1q_f64(dp + 2, vaddq_f64(vld1q_f64(dp + 2), vld1q_f64(sp + 2)));
                    vst1q_f64(dp + 4, vaddq_f64(vld1q_f64(dp + 4), vld1q_f64(sp + 4)));
                    vst1q_f64(dp + 6, vaddq_f64(vld1q_f64(dp + 6), vld1q_f64(sp + 6)));
#else
                    for (int l = 0; l < 8; l++) dp[l] += sp[l];
#endif
                }
            }
        }
        for (int c = 0; c < m; c++) {
            int col_c = ctx->sep_color[c];
            int bat = col_c >> 3;
            int lane = col_c & 7;
            const double *yb = ctx->S_color_Y + (size_t)bat * (size_t)m * 8ULL;
            for (int p = ctx->M_Ap[c]; p < ctx->M_Ap[c + 1]; p++) {
                if (ctx->M_color_exact[p]) {
                    int r = ctx->M_Ai[p];
                    double sv = yb[(size_t)r * 8ULL + lane];
                    if (isfinite(sv))
                        mAx[p] -= sv;
                }
            }
            if (mAx[ctx->M_diag_pos[c]] == 0.0 && (ctx->M_Ap[c + 1] - ctx->M_Ap[c] <= 1))
                mAx[ctx->M_diag_pos[c]] = 1.0e-12;
        }
        double t2 = dd_now_sec();
        ctx->t_fac_schur_s += (t2 - t1);

        int s_ok = 0;
        if (is_refactor && ctx->S_Num != NULL) {
            s_ok = klu_refactor(ctx->M_Ap, ctx->M_Ai, mAx, ctx->S_Sym, ctx->S_Num, &ctx->S_common);
            if (!s_ok || ctx->S_common.status != KLU_OK) s_ok = 0;
        }
        if (!s_ok) {
            if (ctx->S_Num) klu_free_numeric(&ctx->S_Num, &ctx->S_common);
            ctx->S_Num = klu_factor(ctx->M_Ap, ctx->M_Ai, mAx, ctx->S_Sym, &ctx->S_common);
            if (!ctx->S_Num || ctx->S_common.status != KLU_OK) {
                if (ctx->diag) fprintf(stderr, "[KLU_DD] colored Schur M_S (%dx%d) klu_factor failed (status=%d)\n", m, m, ctx->S_common.status);
                return 0;
            }
        }
        double t3 = dd_now_sec();
        ctx->t_fac_sep_s += (t3 - t2);
    } else {
        /* COARSE SYNC (1 tiny O(m) diagonal vector sum): M_S = A_SS - diag(S_hutch_diag) */
        double * restrict mAx = ctx->M_Ax;
        memset(mAx, 0, (size_t)ctx->M_nz * sizeof(double));
        for (int p = 0; p < ctx->nz_SS; p++)
            mAx[ctx->SS_to_M_ax[p]] += gAx[ctx->map_SS[p]];
        memset(ctx->S_hutch_diag, 0, (size_t)m * sizeof(double));
        for (int d = 0; d < D; d++) {
            KLUDDSubdomain *s = &ctx->subs[d];
            for (int ri = 0; ri < s->r_d; ri++)
                ctx->S_hutch_diag[s->c_sep_rows[ri]] += s->g_loc[ri];
        }
        for (int k = 0; k < m; k++) {
            double sd = ctx->S_hutch_diag[k];
            if (isfinite(sd))
                mAx[ctx->M_diag_pos[k]] -= sd;
            /* Ensure non-zero diagonal on pure-nodal rows if A_SS had 0 */
            if (mAx[ctx->M_diag_pos[k]] == 0.0) {
                /* Leave 0 only if off-diagonals exist (voltage-source branch row) */
                if (ctx->M_Ap[k + 1] - ctx->M_Ap[k] <= 1)
                    mAx[ctx->M_diag_pos[k]] = 1.0e-12;
            }
        }
        double t2 = dd_now_sec();
        ctx->t_fac_schur_s += (t2 - t1);

        int s_ok = 0;
        if (is_refactor && ctx->S_Num != NULL) {
            s_ok = klu_refactor(ctx->M_Ap, ctx->M_Ai, mAx, ctx->S_Sym, ctx->S_Num, &ctx->S_common);
            if (!s_ok || ctx->S_common.status != KLU_OK)
                s_ok = 0;
        }
        if (!s_ok) {
            if (ctx->S_Num) klu_free_numeric(&ctx->S_Num, &ctx->S_common);
            ctx->S_Num = klu_factor(ctx->M_Ap, ctx->M_Ai, mAx, ctx->S_Sym, &ctx->S_common);
            if (!ctx->S_Num || ctx->S_common.status != KLU_OK) {
                if (ctx->diag) fprintf(stderr, "[KLU_DD] precond M_S (%dx%d) klu_factor failed (status=%d)\n", m, m, ctx->S_common.status);
                return 0;
            }
        }
        double t3 = dd_now_sec();
        ctx->t_fac_sep_s += (t3 - t2);
    }
    if (is_refactor) ctx->n_refactors++;
    else             ctx->n_factors++;
    return 1;
}

/* ========================================================================== */
/* Stage 3: Exact Coarse-Grained Solve (Ax = b) -- ONLY 2 COARSE SYNCS!       */
/* ========================================================================== */

static int
dd_solve_ctx_fused_gmres(KLUDDContext *ctx, double * restrict x, int allow_lat_skip)
{
    const int D = ctx->D;
    const int m = ctx->m;
    const int m_pad = ctx->m_pad;
    const int M = KLU_DD_GMRES_M;
    const double * restrict gAx = ctx->ext_Ax;
    double *V = ctx->gm_V;
    double *w = ctx->gm_w;
    double *gx = ctx->gm_x;
    const int do_lat = (allow_lat_skip && ctx->lat_skip_enabled) ? 1 : 0;
    const double lat_rhs_tol = ctx->lat_rhs_tol;
    const double lat_sep_tol = ctx->lat_sep_tol;

    double gtol = 1.0e-12;
    {
        const char *eg = getenv("NGSPICE_DD_GMRES_TOL");
        if (eg && eg[0]) gtol = atof(eg);
    }

    double t0 = dd_now_sec();
    double t1 = t0, t2 = t0;
    double H[(KLU_DD_GMRES_M + 1) * KLU_DD_GMRES_M];
    double cs[KLU_DD_GMRES_M], sn[KLU_DD_GMRES_M], g[KLU_DD_GMRES_M + 1];
    double bnorm = 0.0, tol = 0.0;
    int gmres_ok = 0;
    int stop_all = 0;
    int need_matvec = 0;
    const double *mv_z = NULL;
    int k_done = 0;
    int rest = 0;
    int j_iter = 0;
    int phase_state = 0; /* 0=init, 1=arnoldi, 2=restart_res, 3=final_check, 4=done */
    long long slv_tot = 0, slv_skip = 0;

    #pragma omp parallel num_threads(D) reduction(+:slv_tot, slv_skip)
    {
        int d = omp_get_thread_num();
        int nth = omp_get_num_threads();
        int prev_st = g_klu_dd_sub_threads;
        g_klu_dd_sub_threads = 1;

        /* Phase 1: Independent Local Forward Solve (with latent-subdomain skip) */
        for (int dd = d; dd < D; dd += nth) {
            KLUDDSubdomain *s = &ctx->subs[dd];
            if (s->n_d == 0) continue;
            slv_tot++;
            s->p1_skip_mode = 0;
            for (int i = 0; i < s->n_d; i++) {
                double v = x[s->orig_nodes[i]];
                s->y_loc[i] = v;
                s->b_loc[i] = v;
            }
            if (do_lat && dd_sub_rhs_is_zero(s, s->b_loc, lat_rhs_tol)) {
                memset(s->y_loc, 0, (size_t)s->n_d * sizeof(double));
                if (s->r_d > 0) memset(s->g_loc, 0, (size_t)s->r_d * sizeof(double));
                s->p1_skip_mode = 1;
                slv_skip++;
                continue;
            }
            if (do_lat && dd_sub_rhs_matches_prev(s, s->b_loc, lat_rhs_tol)) {
                memcpy(s->y_loc, s->y_p1_prev, (size_t)s->n_d * sizeof(double));
                if (s->r_d > 0) memcpy(s->g_loc, s->g_p1_prev, (size_t)s->r_d * sizeof(double));
                s->p1_skip_mode = 2;
                slv_skip++;
                continue;
            }
            klu_solve(s->Sym, s->Num, s->n_d, 1, s->y_loc, &s->common);
            for (int ri = 0; ri < s->r_d; ri++) {
                double sum = 0.0;
                int p0 = s->Crp[ri], p1 = s->Crp[ri + 1];
                for (int p = p0; p < p1; p++)
                    sum += s->Cx[p] * s->y_loc[s->Ccj[p]];
                s->g_loc[ri] = sum;
            }
            if (s->b_p1_prev && s->y_p1_prev) {
                memcpy(s->b_p1_prev, s->b_loc, (size_t)s->n_d * sizeof(double));
                memcpy(s->y_p1_prev, s->y_loc, (size_t)s->n_d * sizeof(double));
                if (s->r_d > 0 && s->g_p1_prev)
                    memcpy(s->g_p1_prev, s->g_loc, (size_t)s->r_d * sizeof(double));
                s->p1_fac_gen = s->fac_gen;
                s->p1_valid = 1;
            }
        }
        #pragma omp barrier

        /* Phase 2 Init: Assemble reduced RHS b_S' and initial preconditioned residual V[0] */
        #pragma omp single
        {
            t1 = dd_now_sec();
            for (int i = 0; i < m; i++) ctx->S_rhs[i] = x[ctx->sep_nodes[i]];
            for (int dd = 0; dd < D; dd++) {
                KLUDDSubdomain *s = &ctx->subs[dd];
                for (int ri = 0; ri < s->r_d; ri++)
                    ctx->S_rhs[s->c_sep_rows[ri]] -= s->g_loc[ri];
            }
            memset(gx, 0, (size_t)m * sizeof(double));
            memcpy(V, ctx->S_rhs, (size_t)m * sizeof(double));
            klu_solve(ctx->S_Sym, ctx->S_Num, m, 1, V, &ctx->S_common);
            bnorm = sqrt(dd_vec_dot(m, V, V));
            if (bnorm == 0.0) {
                gmres_ok = 1; stop_all = 1;
            } else if (!isfinite(bnorm)) {
                gmres_ok = 0; stop_all = 1;
            } else {
                tol = gtol * bnorm;
                double inv_b = 1.0 / bnorm;
                for (int i = 0; i < m; i++) V[i] *= inv_b;
                memset(g, 0, sizeof(g));
                g[0] = bnorm;
                rest = 0;
                j_iter = 0;
                k_done = 0;
                phase_state = 1;
                mv_z = V;
                need_matvec = 1;
            }
        }

        /* Persistent-Team GMRES Loop: ZERO OpenMP team fork/joins! */
        while (!stop_all) {
            if (need_matvec) {
                const double *z = mv_z;
                /* Use latent-subdomain skipping on Arnoldi cycle 0; ALWAYS exact on restarts & final gate! */
                const int mv_skip = (do_lat && phase_state == 1 && rest == 0) ? 1 : 0;
                for (int dd = d; dd < D; dd += nth) {
                    KLUDDSubdomain *s = &ctx->subs[dd];
                    if (s->n_d == 0 || s->m_d == 0 || s->r_d == 0) continue;
                    slv_tot++;
                    double max_zc = 0.0;
                    if (mv_skip) {
                        for (int ci = 0; ci < s->m_d; ci++) {
                            double az = fabs(z[s->b_sep_cols[ci]]);
                            if (az > max_zc) max_zc = az;
                        }
                        if (max_zc == 0.0) {
                            memset(s->g_loc, 0, (size_t)s->r_d * sizeof(double));
                            slv_skip++;
                            continue;
                        }
                    }
                    memset(s->b_loc, 0, (size_t)s->n_d * sizeof(double));
                    for (int ci = 0; ci < s->m_d; ci++) {
                        double zc = z[s->b_sep_cols[ci]];
                        if (zc == 0.0) continue;
                        for (int p = s->Bp[ci]; p < s->Bp[ci + 1]; p++)
                            s->b_loc[s->Bi[p]] += s->Bx[p] * zc;
                    }
                    if (mv_skip && max_zc <= lat_sep_tol &&
                        dd_sub_rhs_is_zero(s, s->b_loc, lat_rhs_tol))
                    {
                        memset(s->g_loc, 0, (size_t)s->r_d * sizeof(double));
                        slv_skip++;
                        continue;
                    }
                    klu_solve(s->Sym, s->Num, s->n_d, 1, s->b_loc, &s->common);
                    for (int ri = 0; ri < s->r_d; ri++) {
                        double sum = 0.0;
                        for (int p = s->Crp[ri]; p < s->Crp[ri + 1]; p++)
                            sum += s->Cx[p] * s->b_loc[s->Ccj[p]];
                        s->g_loc[ri] = sum;
                    }
                }
            }
            #pragma omp barrier

            #pragma omp single
            {
                /* Finish matvec w = A_SS * z - sum_d g_loc */
                const double *z = mv_z;
                memset(w, 0, (size_t)m * sizeof(double));
                for (int p = 0; p < ctx->nz_SS; p++)
                    w[ctx->SS_r[p]] += gAx[ctx->map_SS[p]] * z[ctx->SS_c[p]];
                for (int dd = 0; dd < D; dd++) {
                    KLUDDSubdomain *s = &ctx->subs[dd];
                    for (int ri = 0; ri < s->r_d; ri++)
                        w[s->c_sep_rows[ri]] -= s->g_loc[ri];
                }

                if (phase_state == 1) {
                    /* Arnoldi step j = j_iter */
                    int j = j_iter;
                    klu_solve(ctx->S_Sym, ctx->S_Num, m, 1, w, &ctx->S_common);
                    ctx->n_gmres_iters++;

                    for (int i = 0; i <= j; i++) {
                        const double *vi = V + (size_t)i * (size_t)m_pad;
                        double hij = dd_vec_dot(m, w, vi);
                        H[i * M + j] = hij;
                        dd_vec_axpy(m, -hij, vi, w);
                    }
                    double h_next = sqrt(dd_vec_dot(m, w, w));
                    H[(j + 1) * M + j] = h_next;
                    if (h_next > 1.0e-30) {
                        double inv_h = 1.0 / h_next;
                        double *vj1 = V + (size_t)(j + 1) * (size_t)m_pad;
                        for (int i = 0; i < m; i++) vj1[i] = w[i] * inv_h;
                    }
                    for (int i = 0; i < j; i++) {
                        double t = cs[i] * H[i * M + j] + sn[i] * H[(i + 1) * M + j];
                        H[(i + 1) * M + j] = -sn[i] * H[i * M + j] + cs[i] * H[(i + 1) * M + j];
                        H[i * M + j] = t;
                    }
                    double a = H[j * M + j], b = H[(j + 1) * M + j];
                    double r = hypot(a, b);
                    if (r == 0.0) { cs[j] = 1.0; sn[j] = 0.0; }
                    else          { cs[j] = a / r; sn[j] = b / r; }
                    H[j * M + j] = r;
                    H[(j + 1) * M + j] = 0.0;
                    g[j + 1] = -sn[j] * g[j];
                    g[j]     =  cs[j] * g[j];
                    k_done = j + 1;

                    if (fabs(g[k_done]) <= tol || k_done == M) {
                        /* Back-solve H y = g and update gx */
                        double y[KLU_DD_GMRES_M];
                        for (int i = k_done - 1; i >= 0; i--) {
                            double sum = g[i];
                            for (int jj = i + 1; jj < k_done; jj++)
                                sum -= H[i * M + jj] * y[jj];
                            y[i] = (H[i * M + i] != 0.0) ? (sum / H[i * M + i]) : 0.0;
                        }
                        for (int jj = 0; jj < k_done; jj++)
                            dd_vec_axpy(m, y[jj], V + (size_t)jj * (size_t)m_pad, gx);

                        if (fabs(g[k_done]) <= tol) {
                            if (do_lat && rest == 0) {
                                /* Verify converged solution against EXACT Schur matvec before accepting! */
                                phase_state = 3;
                                mv_z = gx;
                                need_matvec = 1;
                            } else {
                                memcpy(ctx->S_rhs, gx, (size_t)m * sizeof(double));
                                for (int i = 0; i < m; i++) x[ctx->sep_nodes[i]] = ctx->S_rhs[i];
                                gmres_ok = 1; stop_all = 1; need_matvec = 0;
                            }
                        } else if (rest + 1 < 4) {
                            rest++;
                            phase_state = 2; /* compute true residual S*gx for restart */
                            mv_z = gx;
                            need_matvec = 1;
                        } else {
                            phase_state = 3; /* final verification gate */
                            mv_z = gx;
                            need_matvec = 1;
                        }
                    } else {
                        j_iter++;
                        mv_z = V + (size_t)j_iter * (size_t)m_pad;
                        need_matvec = 1;
                    }
                } else if (phase_state == 2) {
                    /* Restart residual V[0] = M_S^{-1}(S_rhs - S*gx) */
                    for (int i = 0; i < m; i++) V[i] = ctx->S_rhs[i] - w[i];
                    klu_solve(ctx->S_Sym, ctx->S_Num, m, 1, V, &ctx->S_common);
                    double beta = sqrt(dd_vec_dot(m, V, V));
                    if (!isfinite(beta)) {
                        ctx->n_gmres_fallbacks++; gmres_ok = 0; stop_all = 1; need_matvec = 0;
                    } else if (beta <= tol) {
                        memcpy(ctx->S_rhs, gx, (size_t)m * sizeof(double));
                        for (int i = 0; i < m; i++) x[ctx->sep_nodes[i]] = ctx->S_rhs[i];
                        gmres_ok = 1; stop_all = 1; need_matvec = 0;
                    } else {
                        double inv_b = 1.0 / beta;
                        for (int i = 0; i < m; i++) V[i] *= inv_b;
                        memset(g, 0, sizeof(g));
                        g[0] = beta;
                        j_iter = 0;
                        k_done = 0;
                        phase_state = 1;
                        mv_z = V;
                        need_matvec = 1;
                    }
                } else {
                    /* phase_state == 3: Final strict 1e-8 verification gate (exact Schur matvec) */
                    for (int i = 0; i < m; i++) w[i] = ctx->S_rhs[i] - w[i];
                    klu_solve(ctx->S_Sym, ctx->S_Num, m, 1, w, &ctx->S_common);
                    double r2 = 0.0;
                    int ok_fin = 1;
                    for (int i = 0; i < m; i++) {
                        if (!isfinite(gx[i]) || !isfinite(w[i])) { ok_fin = 0; break; }
                        r2 += w[i] * w[i];
                    }
                    if (ok_fin && sqrt(r2) <= 1.0e-8 * bnorm) {
                        memcpy(ctx->S_rhs, gx, (size_t)m * sizeof(double));
                        for (int i = 0; i < m; i++) x[ctx->sep_nodes[i]] = ctx->S_rhs[i];
                        gmres_ok = 1;
                    } else {
                        ctx->n_gmres_fallbacks++;
                        gmres_ok = 0;
                    }
                    stop_all = 1;
                    need_matvec = 0;
                }
                if (stop_all) t2 = dd_now_sec();
            }
        }

        /* Phase 3: Independent Local Back-Substitution (same persistent team + latent skip!) */
        if (gmres_ok) {
            for (int dd = d; dd < D; dd += nth) {
                KLUDDSubdomain *s = &ctx->subs[dd];
                if (s->n_d == 0) continue;
                slv_tot++;

                double max_xs = 0.0;
                for (int ci = 0; ci < s->m_d; ci++) {
                    double ax = fabs(ctx->S_rhs[s->b_sep_cols[ci]]);
                    if (ax > max_xs) max_xs = ax;
                }

                /* Fast-path A: Phase-1 was zero-skipped AND adjacent separator is zero/negligible */
                if (do_lat && s->p1_skip_mode == 1) {
                    if (max_xs == 0.0) {
                        for (int i = 0; i < s->n_d; i++)
                            x[s->orig_nodes[i]] = 0.0;
                        slv_skip++;
                        continue;
                    }
                    if (max_xs <= lat_sep_tol) {
                        for (int i = 0; i < s->n_d; i++)
                            s->b_loc[i] = x[s->orig_nodes[i]];
                        for (int ci = 0; ci < s->m_d; ci++) {
                            double xs = ctx->S_rhs[s->b_sep_cols[ci]];
                            if (xs == 0.0) continue;
                            for (int p = s->Bp[ci]; p < s->Bp[ci + 1]; p++)
                                s->b_loc[s->Bi[p]] -= s->Bx[p] * xs;
                        }
                        if (dd_sub_rhs_is_zero(s, s->b_loc, lat_rhs_tol)) {
                            for (int i = 0; i < s->n_d; i++)
                                x[s->orig_nodes[i]] = 0.0;
                            slv_skip++;
                            continue;
                        }
                        klu_solve(s->Sym, s->Num, s->n_d, 1, s->b_loc, &s->common);
                        for (int i = 0; i < s->n_d; i++)
                            x[s->orig_nodes[i]] = s->b_loc[i];
                        continue;
                    }
                }

                /* Fast-path B: Clean subdomain whose Phase-1 RHS matched prev AND adjacent separator stayed within lat_sep_tol */
                if (do_lat && s->p1_skip_mode == 2 && s->mat_lat_clean &&
                    s->p3_valid && s->p3_fac_gen == s->fac_gen && s->x_p3_prev)
                {
                    double max_dxs = 0.0;
                    for (int ci = 0; ci < s->m_d; ci++) {
                        double dxs = fabs(ctx->S_rhs[s->b_sep_cols[ci]] - s->xs_p3_prev[ci]);
                        if (dxs > max_dxs) max_dxs = dxs;
                    }
                    if (max_dxs <= lat_sep_tol) {
                        int can_reuse = 1;
                        if (max_dxs > 0.0) {
                            /* Exact local residual: r_d = (b_d - b_d_prev) - B_d * (x_S - xs_prev) */
                            for (int i = 0; i < s->n_d; i++)
                                s->b_loc[i] = x[s->orig_nodes[i]] - s->b_p1_prev[i];
                            for (int ci = 0; ci < s->m_d; ci++) {
                                double dxs = ctx->S_rhs[s->b_sep_cols[ci]] - s->xs_p3_prev[ci];
                                if (dxs == 0.0) continue;
                                for (int p = s->Bp[ci]; p < s->Bp[ci + 1]; p++)
                                    s->b_loc[s->Bi[p]] -= s->Bx[p] * dxs;
                            }
                            can_reuse = dd_sub_rhs_is_zero(s, s->b_loc, lat_rhs_tol);
                        }
                        if (can_reuse) {
                            for (int i = 0; i < s->n_d; i++)
                                x[s->orig_nodes[i]] = s->x_p3_prev[i];
                            slv_skip++;
                            continue;
                        }
                    }
                }

                /* Fast-path C: Adjacent separator is identically zero => x_d == y_loc from Phase 1! */
                if (do_lat && max_xs == 0.0) {
                    for (int i = 0; i < s->n_d; i++)
                        x[s->orig_nodes[i]] = s->y_loc[i];
                    if (s->p1_skip_mode != 1 && s->x_p3_prev) {
                        if (s->m_d > 0 && s->xs_p3_prev)
                            memset(s->xs_p3_prev, 0, (size_t)s->m_d * sizeof(double));
                        memcpy(s->x_p3_prev, s->y_loc, (size_t)s->n_d * sizeof(double));
                        s->p3_fac_gen = s->fac_gen;
                        s->p3_valid = 1;
                    }
                    slv_skip++;
                    continue;
                }

                for (int i = 0; i < s->n_d; i++)
                    s->b_loc[i] = x[s->orig_nodes[i]];
                for (int ci = 0; ci < s->m_d; ci++) {
                    double xs = ctx->S_rhs[s->b_sep_cols[ci]];
                    if (xs == 0.0) continue;
                    for (int p = s->Bp[ci]; p < s->Bp[ci + 1]; p++)
                        s->b_loc[s->Bi[p]] -= s->Bx[p] * xs;
                }
                klu_solve(s->Sym, s->Num, s->n_d, 1, s->b_loc, &s->common);
                for (int i = 0; i < s->n_d; i++)
                    x[s->orig_nodes[i]] = s->b_loc[i];
                if (s->p1_skip_mode != 1 && s->x_p3_prev) {
                    for (int ci = 0; ci < s->m_d; ci++)
                        s->xs_p3_prev[ci] = ctx->S_rhs[s->b_sep_cols[ci]];
                    memcpy(s->x_p3_prev, s->b_loc, (size_t)s->n_d * sizeof(double));
                    s->p3_fac_gen = s->fac_gen;
                    s->p3_valid = 1;
                }
            }
        }
        g_klu_dd_sub_threads = prev_st;
    }

    ctx->n_dom_solve_total   += slv_tot;
    ctx->n_dom_solve_skipped += slv_skip;

    if (!gmres_ok)
        return 0;
    double t3 = dd_now_sec();
    ctx->t_slv_local_s += (t1 - t0) + (t3 - t2);
    ctx->t_slv_sep_s   += (t2 - t1);
    ctx->n_solves++;
    return 1;
}

static int
dd_solve_ctx_impl(KLUDDContext *ctx, double * restrict x, int allow_lat_skip)
{
    const int D = ctx->D;
    const int m = ctx->m;
    const int do_lat = (allow_lat_skip && ctx->lat_skip_enabled) ? 1 : 0;
    const double lat_rhs_tol = ctx->lat_rhs_tol;
    const double lat_sep_tol = ctx->lat_sep_tol;
    double t0 = dd_now_sec();
    long long slv_tot = 0, slv_skip = 0;

    /* Phase 1: 100% Independent Local Forward Solves: y_d = A_dd^{-1} b_d, g_d = C_d y_d */
    #pragma omp parallel for schedule(static) num_threads(D) reduction(+:slv_tot, slv_skip)
    for (int d = 0; d < D; d++) {
        KLUDDSubdomain *s = &ctx->subs[d];
        if (s->n_d == 0) continue;
        slv_tot++;
        s->p1_skip_mode = 0;
        for (int i = 0; i < s->n_d; i++) {
            double v = x[s->orig_nodes[i]];
            s->y_loc[i] = v;
            s->b_loc[i] = v;
        }
        if (do_lat && dd_sub_rhs_is_zero(s, s->b_loc, lat_rhs_tol)) {
            memset(s->y_loc, 0, (size_t)s->n_d * sizeof(double));
            if (s->r_d > 0) memset(s->g_loc, 0, (size_t)s->r_d * sizeof(double));
            s->p1_skip_mode = 1;
            slv_skip++;
            continue;
        }
        if (do_lat && dd_sub_rhs_matches_prev(s, s->b_loc, lat_rhs_tol)) {
            memcpy(s->y_loc, s->y_p1_prev, (size_t)s->n_d * sizeof(double));
            if (s->r_d > 0) memcpy(s->g_loc, s->g_p1_prev, (size_t)s->r_d * sizeof(double));
            s->p1_skip_mode = 2;
            slv_skip++;
            continue;
        }
        int prev_st = g_klu_dd_sub_threads;
        g_klu_dd_sub_threads = ctx->sub_threads;
        dd_sub_solve1(s, s->y_loc);
        for (int ri = 0; ri < s->r_d; ri++) {
            double sum = 0.0;
            int p0 = s->Crp[ri], p1 = s->Crp[ri + 1];
            for (int p = p0; p < p1; p++)
                sum += s->Cx[p] * s->y_loc[s->Ccj[p]];
            s->g_loc[ri] = sum;
        }
        if (s->b_p1_prev && s->y_p1_prev) {
            memcpy(s->b_p1_prev, s->b_loc, (size_t)s->n_d * sizeof(double));
            memcpy(s->y_p1_prev, s->y_loc, (size_t)s->n_d * sizeof(double));
            if (s->r_d > 0 && s->g_p1_prev)
                memcpy(s->g_p1_prev, s->g_loc, (size_t)s->r_d * sizeof(double));
            s->p1_fac_gen = s->fac_gen;
            s->p1_valid = 1;
        }
        g_klu_dd_sub_threads = prev_st;
    }
    double t1 = dd_now_sec();

    /* COARSE SYNC #1 (O(m) Reduce): b_S' = b_S - sum_d g_d, then solve S x_S = b_S' */
    for (int i = 0; i < m; i++)
        ctx->S_rhs[i] = x[ctx->sep_nodes[i]];
    for (int d = 0; d < D; d++) {
        KLUDDSubdomain *s = &ctx->subs[d];
        for (int ri = 0; ri < s->r_d; ri++)
            ctx->S_rhs[s->c_sep_rows[ri]] -= s->g_loc[ri];
    }
    if (ctx->use_dense_S)
        dd_dense_solve_avx512(m, ctx->m_pad, ctx->S_mat, ctx->S_rscale, ctx->S_piv, ctx->S_rhs);
    else if (ctx->is_exact_S)
        klu_solve(ctx->S_Sym, ctx->S_Num, m, 1, ctx->S_rhs, &ctx->S_common);
    else if (!dd_solve_schur_fgmres(ctx, ctx->S_rhs, do_lat)) {
        ctx->n_dom_solve_total   += slv_tot;
        ctx->n_dom_solve_skipped += slv_skip;
        return 0;
    }
    for (int i = 0; i < m; i++)
        x[ctx->sep_nodes[i]] = ctx->S_rhs[i];

    double t2 = dd_now_sec();

    /* COARSE SYNC #2 (O(m) Broadcast) + 100% Independent Local Back-Substitution */
    #pragma omp parallel for schedule(static) num_threads(D) reduction(+:slv_tot, slv_skip)
    for (int d = 0; d < D; d++) {
        KLUDDSubdomain *s = &ctx->subs[d];
        if (s->n_d == 0) continue;
        slv_tot++;
        int prev_st = g_klu_dd_sub_threads;
        g_klu_dd_sub_threads = ctx->sub_threads;

        double max_xs = 0.0;
        for (int ci = 0; ci < s->m_d; ci++) {
            double ax = fabs(ctx->S_rhs[s->b_sep_cols[ci]]);
            if (ax > max_xs) max_xs = ax;
        }

        if (do_lat && s->p1_skip_mode == 1 && max_xs == 0.0) {
            for (int i = 0; i < s->n_d; i++)
                x[s->orig_nodes[i]] = 0.0;
            slv_skip++;
            g_klu_dd_sub_threads = prev_st;
            continue;
        }
        if (do_lat && s->p1_skip_mode == 2 && s->mat_lat_clean &&
            s->p3_valid && s->p3_fac_gen == s->fac_gen && s->x_p3_prev)
        {
            double max_dxs = 0.0;
            for (int ci = 0; ci < s->m_d; ci++) {
                double dxs = fabs(ctx->S_rhs[s->b_sep_cols[ci]] - s->xs_p3_prev[ci]);
                if (dxs > max_dxs) max_dxs = dxs;
            }
            if (max_dxs <= lat_sep_tol) {
                int can_reuse = 1;
                if (max_dxs > 0.0) {
                    for (int i = 0; i < s->n_d; i++)
                        s->b_loc[i] = x[s->orig_nodes[i]] - s->b_p1_prev[i];
                    for (int ci = 0; ci < s->m_d; ci++) {
                        double dxs = ctx->S_rhs[s->b_sep_cols[ci]] - s->xs_p3_prev[ci];
                        if (dxs == 0.0) continue;
                        for (int p = s->Bp[ci]; p < s->Bp[ci + 1]; p++)
                            s->b_loc[s->Bi[p]] -= s->Bx[p] * dxs;
                    }
                    can_reuse = dd_sub_rhs_is_zero(s, s->b_loc, lat_rhs_tol);
                }
                if (can_reuse) {
                    for (int i = 0; i < s->n_d; i++)
                        x[s->orig_nodes[i]] = s->x_p3_prev[i];
                    slv_skip++;
                    g_klu_dd_sub_threads = prev_st;
                    continue;
                }
            }
        }
        if (do_lat && max_xs == 0.0) {
            for (int i = 0; i < s->n_d; i++)
                x[s->orig_nodes[i]] = s->y_loc[i];
            if (s->p1_skip_mode != 1 && s->x_p3_prev) {
                if (s->m_d > 0 && s->xs_p3_prev)
                    memset(s->xs_p3_prev, 0, (size_t)s->m_d * sizeof(double));
                memcpy(s->x_p3_prev, s->y_loc, (size_t)s->n_d * sizeof(double));
                s->p3_fac_gen = s->fac_gen;
                s->p3_valid = 1;
            }
            slv_skip++;
            g_klu_dd_sub_threads = prev_st;
            continue;
        }

        if (s->wd_cached && s->Wd_cache != NULL) {
            /* Fast 1-solve path: x_d = y_d - W_d * x_S via AVX-512 GEMV! */
            double x_s_loc[256];
            for (int ci = 0; ci < s->m_d; ci++)
                x_s_loc[ci] = ctx->S_rhs[s->b_sep_cols[ci]];
            for (int ci = s->m_d; ci < s->m_d_pad; ci++)
                x_s_loc[ci] = 0.0;
            for (int i = 0; i < s->n_d; i++) {
                const double * restrict wr = s->Wd_cache + (size_t)i * (size_t)s->m_d_pad;
                double dot = 0.0;
                int ci = 0;
#if defined(KLU_DD_AVX512)
                __m512d vacc = _mm512_setzero_pd();
                for (; ci + 8 <= s->m_d_pad; ci += 8)
                    vacc = _mm512_fmadd_pd(_mm512_load_pd(wr + ci), _mm512_loadu_pd(x_s_loc + ci), vacc);
                dot = _mm512_reduce_add_pd(vacc);
#elif defined(KLU_DD_NEON)
                float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
                float64x2_t s2 = vdupq_n_f64(0.0), s3 = vdupq_n_f64(0.0);
                for (; ci + 8 <= s->m_d_pad; ci += 8) {
                    s0 = vfmaq_f64(s0, vld1q_f64(wr + ci + 0), vld1q_f64(x_s_loc + ci + 0));
                    s1 = vfmaq_f64(s1, vld1q_f64(wr + ci + 2), vld1q_f64(x_s_loc + ci + 2));
                    s2 = vfmaq_f64(s2, vld1q_f64(wr + ci + 4), vld1q_f64(x_s_loc + ci + 4));
                    s3 = vfmaq_f64(s3, vld1q_f64(wr + ci + 6), vld1q_f64(x_s_loc + ci + 6));
                }
                dot = vaddvq_f64(vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3)));
#else
                for (; ci < s->m_d; ci++) dot += wr[ci] * x_s_loc[ci];
#endif
                double xv = s->y_loc[i] - dot;
                x[s->orig_nodes[i]] = xv;
                s->b_loc[i] = xv;
            }
            if (s->p1_skip_mode != 1 && s->x_p3_prev) {
                for (int ci = 0; ci < s->m_d; ci++)
                    s->xs_p3_prev[ci] = ctx->S_rhs[s->b_sep_cols[ci]];
                memcpy(s->x_p3_prev, s->b_loc, (size_t)s->n_d * sizeof(double));
                s->p3_fac_gen = s->fac_gen;
                s->p3_valid = 1;
            }
        } else {
            /* General path: reload b_d from x (untouched by Phase 2!) and solve A_dd x_d = b_d - B_d x_S */
            for (int i = 0; i < s->n_d; i++)
                s->b_loc[i] = x[s->orig_nodes[i]];
            for (int ci = 0; ci < s->m_d; ci++) {
                double xs = ctx->S_rhs[s->b_sep_cols[ci]];
                if (xs == 0.0) continue;
                for (int p = s->Bp[ci]; p < s->Bp[ci + 1]; p++)
                    s->b_loc[s->Bi[p]] -= s->Bx[p] * xs;
            }
            if (do_lat && s->p1_skip_mode == 1 && max_xs <= lat_sep_tol &&
                dd_sub_rhs_is_zero(s, s->b_loc, lat_rhs_tol))
            {
                for (int i = 0; i < s->n_d; i++)
                    x[s->orig_nodes[i]] = 0.0;
                slv_skip++;
                g_klu_dd_sub_threads = prev_st;
                continue;
            }
            dd_sub_solve1(s, s->b_loc);
            for (int i = 0; i < s->n_d; i++)
                x[s->orig_nodes[i]] = s->b_loc[i];
            if (s->p1_skip_mode != 1 && s->x_p3_prev) {
                for (int ci = 0; ci < s->m_d; ci++)
                    s->xs_p3_prev[ci] = ctx->S_rhs[s->b_sep_cols[ci]];
                memcpy(s->x_p3_prev, s->b_loc, (size_t)s->n_d * sizeof(double));
                s->p3_fac_gen = s->fac_gen;
                s->p3_valid = 1;
            }
        }
        g_klu_dd_sub_threads = prev_st;
    }

    ctx->n_dom_solve_total   += slv_tot;
    ctx->n_dom_solve_skipped += slv_skip;

    double t3 = dd_now_sec();
    ctx->t_slv_local_s += (t1 - t0) + (t3 - t2);
    ctx->t_slv_sep_s   += (t2 - t1);
    ctx->n_solves++;
    return 1;
}

static int
dd_solve_ctx(KLUDDContext *ctx, double * restrict x)
{
    if (ctx->ras != NULL)
        return dd_ras_solve(ctx->ras, x);

    int use_fused = (!ctx->use_dense_S && !ctx->is_exact_S &&
                     ctx->sub_threads == 1 && ctx->tree_level == 0 &&
                     ctx->subs[0].child_dd == NULL) ? 1 : 0;

    if (ctx->lat_skip_enabled && ctx->b_backup != NULL) {
        memcpy(ctx->b_backup, x, (size_t)ctx->n * sizeof(double));
        int ok = use_fused ? dd_solve_ctx_fused_gmres(ctx, x, 1)
                           : dd_solve_ctx_impl(ctx, x, 1);
        if (ok) {
            int fin = 1;
            for (int i = 0; i < ctx->n; i++) {
                if (!isfinite(x[i])) { fin = 0; break; }
            }
            if (fin)
                return 1;
        }
        /* Exact fallback: restore original RHS and re-solve with zero latent skipping */
        memcpy(x, ctx->b_backup, (size_t)ctx->n * sizeof(double));
        ctx->n_lat_fallbacks++;
        return use_fused ? dd_solve_ctx_fused_gmres(ctx, x, 0)
                         : dd_solve_ctx_impl(ctx, x, 0);
    }
    return use_fused ? dd_solve_ctx_fused_gmres(ctx, x, 0)
                     : dd_solve_ctx_impl(ctx, x, 0);
}

static int
klu_dd_solve(KLUmatrix *km, int n, double * restrict x)
{
    KLUDDContext *ctx = klu_dd_find(km);
    if (!ctx || !ctx->active || ctx->n != n)
        return 0;
    return dd_solve_ctx(ctx, x);
}

/* ========================================================================== */
/* Public Entry Points Called From klusmp.c                                   */
/* ========================================================================== */

static int
klu_dd_eligible(KLUmatrix *km)
{
    if (!km || km->KLUmatrixIsComplex)
        return 0;
    if (getenv("NGSPICE_NO_DD") != NULL)
        return 0;
    const char *ed = getenv("NGSPICE_DD");
    int force_on = (ed != NULL && atoi(ed) > 0);
    int n = (int)km->KLUmatrixN;
    int max_t = omp_get_max_threads();
    if (!force_on)
        return 0; /* Opt-in via NGSPICE_DD=1 while benchmarking, then promote to auto! */
    if (n < 256 || max_t < 2)
        return 0;
    return 1;
}

static KLUDDContext *
klu_dd_build_from_csc(KLUmatrix *km, int n, int nz,
                      const int *Ap, const int *Ai, const double *ext_Ax,
                      int D, int D_sub_req, int method_id,
                      int sub_threads, int force_colored,
                      int tree_level, int diag)
{
    if (D < 2 || n < 64) return NULL;

    double tp0 = dd_now_sec();
    int *dom_of = (int *)malloc((size_t)n * sizeof(int));
    if (!dom_of) return NULL;
    int m = 0;
    int part_ok = (method_id == KLU_DD_METHOD_HUB_CCC && tree_level == 0)
        ? dd_partition_hub_ccc(n, Ap, Ai, D, dom_of, &m, diag)
        : dd_partition_mna_bbd(n, Ap, Ai, D, dom_of, &m, diag && tree_level == 0);
    if (!part_ok) {
        free(dom_of);
        return NULL;
    }

    int max_sep = 131072;
    {
        const char *em = getenv("NGSPICE_DD_MAX_SEP");
        if (em && em[0]) max_sep = atoi(em);
    }
    if (m <= 0 || m > max_sep || m > n / 2) {
        if (diag && tree_level == 0)
            fprintf(stderr, "[KLU_DD] skip: separator m=%d out of range (max_sep=%d, n=%d)\n", m, max_sep, n);
        free(dom_of);
        return NULL;
    }

    KLUDDContext *ctx = (KLUDDContext *)calloc(1, sizeof(KLUDDContext));
    if (!ctx) { free(dom_of); return NULL; }
    ctx->km = km;
    ctx->ext_Ax = ext_Ax;
    ctx->tree_level = tree_level;
    ctx->is_child = (tree_level > 0) ? 1 : 0;
    ctx->n = n;
    ctx->nz = nz;
    ctx->D = D;
    ctx->m = m;
    ctx->m_pad = (m + 7) & ~7;
    ctx->diag = diag;
    ctx->method_id = method_id;
    ctx->sub_threads = (sub_threads > 0) ? sub_threads : 1;
    ctx->use_dense_S = (m <= 256) ? 1 : 0;
    ctx->use_colored_S = (!ctx->use_dense_S && (method_id == KLU_DD_METHOD_COLORED_SCHUR || force_colored)) ? 1 : 0;
    ctx->dom_of = dom_of;
    ctx->loc_of = (int *)malloc((size_t)n * sizeof(int));
    ctx->sep_nodes = (int *)malloc((size_t)m * sizeof(int));
    ctx->subs = (KLUDDSubdomain *)calloc((size_t)D, sizeof(KLUDDSubdomain));
    if (!ctx->loc_of || !ctx->sep_nodes || !ctx->subs) {
        klu_dd_free_ctx(ctx);
        return NULL;
    }

    /* Assign local indices inside each domain and global separator */
    int sep_cnt = 0;
    for (int i = 0; i < n; i++) {
        int d = dom_of[i];
        if (d < 0) {
            ctx->loc_of[i] = sep_cnt;
            ctx->sep_nodes[sep_cnt++] = i;
        } else {
            ctx->loc_of[i] = ctx->subs[d].n_d++;
        }
    }
    for (int d = 0; d < D; d++) {
        KLUDDSubdomain *s = &ctx->subs[d];
        if (s->n_d > 0)
            s->orig_nodes = (int *)malloc((size_t)s->n_d * sizeof(int));
        klu_defaults(&s->common);
        s->common.ordering = 0; /* AMD */
    }
    for (int i = 0; i < n; i++) {
        int d = dom_of[i];
        if (d >= 0)
            ctx->subs[d].orig_nodes[ctx->loc_of[i]] = i;
    }

    /* Pass 1: Count nonzeros in A_dd, B_d, C_d, A_SS and active sep rows/cols per domain */
    int *b_col_mark = (int *)malloc((size_t)D * (size_t)m * sizeof(int));
    int *c_row_mark = (int *)malloc((size_t)D * (size_t)m * sizeof(int));
    if (!b_col_mark || !c_row_mark) {
        free(b_col_mark); free(c_row_mark);
        klu_dd_free_ctx(ctx);
        return NULL;
    }
    memset(b_col_mark, -1, (size_t)D * (size_t)m * sizeof(int));
    memset(c_row_mark, -1, (size_t)D * (size_t)m * sizeof(int));

    int nz_SS = 0;
    for (int j = 0; j < n; j++) {
        int dj = dom_of[j];
        int lj = ctx->loc_of[j];
        for (int p = Ap[j]; p < Ap[j + 1]; p++) {
            int i = Ai[p];
            int di = dom_of[i];
            int li = ctx->loc_of[i];
            if (di >= 0 && dj == di) {
                ctx->subs[di].nz_A++;
            } else if (di >= 0 && dj < 0) {
                /* B_d: interior row i in di, separator col j (lj) */
                KLUDDSubdomain *s = &ctx->subs[di];
                s->nz_B++;
                if (b_col_mark[(size_t)di * (size_t)m + lj] < 0)
                    b_col_mark[(size_t)di * (size_t)m + lj] = s->m_d++;
            } else if (di < 0 && dj >= 0) {
                /* C_d: separator row i (li), interior col j in dj */
                KLUDDSubdomain *s = &ctx->subs[dj];
                s->nz_C++;
                if (c_row_mark[(size_t)dj * (size_t)m + li] < 0)
                    c_row_mark[(size_t)dj * (size_t)m + li] = s->r_d++;
            } else if (di < 0 && dj < 0) {
                nz_SS++;
            } else {
                /* Should never happen after vertex-cover promotion! */
                free(b_col_mark); free(c_row_mark);
                klu_dd_free_ctx(ctx);
                return NULL;
            }
        }
    }

    ctx->nz_SS = nz_SS;
    ctx->SS_r   = (int *)malloc((size_t)(nz_SS > 0 ? nz_SS : 1) * sizeof(int));
    ctx->SS_c   = (int *)malloc((size_t)(nz_SS > 0 ? nz_SS : 1) * sizeof(int));
    ctx->map_SS = (int *)malloc((size_t)(nz_SS > 0 ? nz_SS : 1) * sizeof(int));

    int max_md = 0;
    for (int d = 0; d < D; d++) {
        if (ctx->subs[d].m_d > max_md) max_md = ctx->subs[d].m_d;
    }
    if (!ctx->use_dense_S && !ctx->use_colored_S) {
        int sparse_cap = 640;
        const char *es = getenv("NGSPICE_DD_SPARSE_CAP");
        if (es && es[0]) sparse_cap = atoi(es);
        if (max_md <= sparse_cap) {
            ctx->use_sparse_S = 1;
            ctx->is_exact_S = 0; /* Always use sparse-drop above dense cap (m>256) to avoid dense KLU blowup */
        }
    }

    if (ctx->use_dense_S) {
        ctx->S_mat    = (double *)dd_alloc64((size_t)m * (size_t)ctx->m_pad * sizeof(double));
        ctx->S_rscale = (double *)dd_alloc64((size_t)m * sizeof(double));
        ctx->S_piv    = (int *)malloc((size_t)m * sizeof(int));
    }
    ctx->S_rhs  = (double *)dd_alloc64((size_t)ctx->m_pad * sizeof(double));
    ctx->b_backup = (double *)dd_alloc64((size_t)(n > 0 ? n : 1) * sizeof(double));
    dd_resolve_lat_config(&ctx->lat_skip_enabled, &ctx->lat_rhs_tol, &ctx->lat_sep_tol);

    for (int d = 0; d < D; d++) {
        KLUDDSubdomain *s = &ctx->subs[d];
        s->m_d_pad = (s->m_d + 7) & ~7;
        s->Ap      = (int *)calloc((size_t)(s->n_d + 1), sizeof(int));
        s->Ai      = (int *)malloc((size_t)(s->nz_A > 0 ? s->nz_A : 1) * sizeof(int));
        s->map_A   = (int *)malloc((size_t)(s->nz_A > 0 ? s->nz_A : 1) * sizeof(int));

        s->b_sep_cols = (int *)malloc((size_t)(s->m_d > 0 ? s->m_d : 1) * sizeof(int));
        s->Bp      = (int *)calloc((size_t)(s->m_d + 1), sizeof(int));
        s->Bi      = (int *)malloc((size_t)(s->nz_B > 0 ? s->nz_B : 1) * sizeof(int));
        s->map_B   = (int *)malloc((size_t)(s->nz_B > 0 ? s->nz_B : 1) * sizeof(int));

        s->c_sep_rows = (int *)malloc((size_t)(s->r_d > 0 ? s->r_d : 1) * sizeof(int));
        s->Crp     = (int *)calloc((size_t)(s->r_d + 1), sizeof(int));
        s->Ccj     = (int *)malloc((size_t)(s->nz_C > 0 ? s->nz_C : 1) * sizeof(int));
        s->map_C   = (int *)malloc((size_t)(s->nz_C > 0 ? s->nz_C : 1) * sizeof(int));

        for (int sm = 0; sm < m; sm++) {
            int bc = b_col_mark[(size_t)d * (size_t)m + sm];
            if (bc >= 0) s->b_sep_cols[bc] = sm;
            int cr = c_row_mark[(size_t)d * (size_t)m + sm];
            if (cr >= 0) s->c_sep_rows[cr] = sm;
        }
    }

    /* Pass 2: Build column/row counts for A_dd, B_d, C_d */
    for (int j = 0; j < n; j++) {
        int dj = dom_of[j], lj = ctx->loc_of[j];
        for (int p = Ap[j]; p < Ap[j + 1]; p++) {
            int i = Ai[p], di = dom_of[i], li = ctx->loc_of[i];
            if (di >= 0 && dj == di) {
                ctx->subs[di].Ap[lj + 1]++;
            } else if (di >= 0 && dj < 0) {
                int bc = b_col_mark[(size_t)di * (size_t)m + lj];
                ctx->subs[di].Bp[bc + 1]++;
            } else if (di < 0 && dj >= 0) {
                int cr = c_row_mark[(size_t)dj * (size_t)m + li];
                ctx->subs[dj].Crp[cr + 1]++;
            }
        }
    }
    for (int d = 0; d < D; d++) {
        KLUDDSubdomain *s = &ctx->subs[d];
        for (int k = 0; k < s->n_d; k++) s->Ap[k + 1]  += s->Ap[k];
        for (int k = 0; k < s->m_d; k++) s->Bp[k + 1]  += s->Bp[k];
        for (int k = 0; k < s->r_d; k++) s->Crp[k + 1] += s->Crp[k];
    }

    /* Pass 3: Populate Ai/map_A, Bi/map_B, Ccj/map_C, SS_r/SS_c/map_SS */
    int **a_cur = (int **)malloc((size_t)D * sizeof(int *));
    int **b_cur = (int **)malloc((size_t)D * sizeof(int *));
    int **c_cur = (int **)malloc((size_t)D * sizeof(int *));
    for (int d = 0; d < D; d++) {
        KLUDDSubdomain *s = &ctx->subs[d];
        a_cur[d] = (int *)malloc((size_t)(s->n_d > 0 ? s->n_d : 1) * sizeof(int));
        b_cur[d] = (int *)malloc((size_t)(s->m_d > 0 ? s->m_d : 1) * sizeof(int));
        c_cur[d] = (int *)malloc((size_t)(s->r_d > 0 ? s->r_d : 1) * sizeof(int));
        memcpy(a_cur[d], s->Ap,  (size_t)s->n_d * sizeof(int));
        memcpy(b_cur[d], s->Bp,  (size_t)s->m_d * sizeof(int));
        memcpy(c_cur[d], s->Crp, (size_t)s->r_d * sizeof(int));
    }
    int ss_pos = 0;
    for (int j = 0; j < n; j++) {
        int dj = dom_of[j], lj = ctx->loc_of[j];
        for (int p = Ap[j]; p < Ap[j + 1]; p++) {
            int i = Ai[p], di = dom_of[i], li = ctx->loc_of[i];
            if (di >= 0 && dj == di) {
                int pos = a_cur[di][lj]++;
                ctx->subs[di].Ai[pos] = li;
                ctx->subs[di].map_A[pos] = p;
            } else if (di >= 0 && dj < 0) {
                int bc = b_col_mark[(size_t)di * (size_t)m + lj];
                int pos = b_cur[di][bc]++;
                ctx->subs[di].Bi[pos] = li;
                ctx->subs[di].map_B[pos] = p;
            } else if (di < 0 && dj >= 0) {
                int cr = c_row_mark[(size_t)dj * (size_t)m + li];
                int pos = c_cur[dj][cr]++;
                ctx->subs[dj].Ccj[pos] = lj;
                ctx->subs[dj].map_C[pos] = p;
            } else {
                ctx->SS_r[ss_pos] = li;
                ctx->SS_c[ss_pos] = lj;
                ctx->map_SS[ss_pos] = p;
                ss_pos++;
            }
        }
    }
    for (int d = 0; d < D; d++) { free(a_cur[d]); free(b_cur[d]); free(c_cur[d]); }
    free(a_cur); free(b_cur); free(c_cur);
    free(b_col_mark); free(c_row_mark);

    /* NUMA First-Touch Domain Allocation + Parallel Symbolic Analysis across all D domains! */
    int sym_ok = 1;
    #pragma omp parallel for schedule(static) num_threads(D)
    for (int d = 0; d < D; d++) {
        KLUDDSubdomain *s = &ctx->subs[d];
        s->Ax      = (double *)dd_alloc64((size_t)(s->nz_A > 0 ? s->nz_A : 1) * sizeof(double));
        s->Ax_prev = (double *)dd_alloc64((size_t)(s->nz_A > 0 ? s->nz_A : 1) * sizeof(double));
        s->Bx      = (double *)dd_alloc64((size_t)(s->nz_B > 0 ? s->nz_B : 1) * sizeof(double));
        s->Bx_prev = (double *)dd_alloc64((size_t)(s->nz_B > 0 ? s->nz_B : 1) * sizeof(double));
        s->Cx      = (double *)dd_alloc64((size_t)(s->nz_C > 0 ? s->nz_C : 1) * sizeof(double));
        s->Cx_prev = (double *)dd_alloc64((size_t)(s->nz_C > 0 ? s->nz_C : 1) * sizeof(double));
        if (s->nz_A > 0) { memset(s->Ax, 0, (size_t)s->nz_A * sizeof(double)); memset(s->Ax_prev, 0, (size_t)s->nz_A * sizeof(double)); }
        if (s->nz_B > 0) { memset(s->Bx, 0, (size_t)s->nz_B * sizeof(double)); memset(s->Bx_prev, 0, (size_t)s->nz_B * sizeof(double)); }
        if (s->nz_C > 0) { memset(s->Cx, 0, (size_t)s->nz_C * sizeof(double)); memset(s->Cx_prev, 0, (size_t)s->nz_C * sizeof(double)); }

        if ((ctx->use_dense_S || ctx->use_sparse_S) && s->r_d > 0 && s->m_d_pad > 0) {
            s->Sd = (double *)dd_alloc64((size_t)s->r_d * (size_t)s->m_d_pad * sizeof(double));
            memset(s->Sd, 0, (size_t)s->r_d * (size_t)s->m_d_pad * sizeof(double));
        }
        if (s->n_d > 0) {
            s->W_batch = (double *)dd_alloc64((size_t)s->n_d * 8ULL * sizeof(double));
            s->X_batch = (double *)dd_alloc64((size_t)s->n_d * 8ULL * sizeof(double));
            s->y_loc   = (double *)dd_alloc64((size_t)s->n_d * sizeof(double));
            s->b_loc   = (double *)dd_alloc64((size_t)s->n_d * sizeof(double));
            s->diag_pos  = (int *)malloc((size_t)s->n_d * sizeof(int));
            s->diag_abs  = (double *)dd_alloc64((size_t)s->n_d * sizeof(double));
            s->b_p1_prev = (double *)dd_alloc64((size_t)s->n_d * sizeof(double));
            s->y_p1_prev = (double *)dd_alloc64((size_t)s->n_d * sizeof(double));
            s->x_p3_prev = (double *)dd_alloc64((size_t)s->n_d * sizeof(double));
            memset(s->W_batch, 0, (size_t)s->n_d * 8ULL * sizeof(double));
            memset(s->X_batch, 0, (size_t)s->n_d * 8ULL * sizeof(double));
            memset(s->y_loc,   0, (size_t)s->n_d * sizeof(double));
            memset(s->b_loc,   0, (size_t)s->n_d * sizeof(double));
            if (s->diag_abs)  memset(s->diag_abs,  0, (size_t)s->n_d * sizeof(double));
            if (s->b_p1_prev) memset(s->b_p1_prev, 0, (size_t)s->n_d * sizeof(double));
            if (s->y_p1_prev) memset(s->y_p1_prev, 0, (size_t)s->n_d * sizeof(double));
            if (s->x_p3_prev) memset(s->x_p3_prev, 0, (size_t)s->n_d * sizeof(double));
            if (s->diag_pos) {
                for (int j = 0; j < s->n_d; j++) {
                    int dp = -1;
                    for (int p = s->Ap[j]; p < s->Ap[j + 1]; p++) {
                        if (s->Ai[p] == j) { dp = p; break; }
                    }
                    s->diag_pos[j] = dp;
                }
            }
            if (ctx->use_dense_S && s->m_d > 0 && s->m_d <= 256 && (size_t)s->n_d * (size_t)s->m_d_pad <= 8ULL * 1024ULL * 1024ULL) {
                s->Wd_cache = (double *)dd_alloc64((size_t)s->n_d * (size_t)s->m_d_pad * sizeof(double));
                memset(s->Wd_cache, 0, (size_t)s->n_d * (size_t)s->m_d_pad * sizeof(double));
            }
        }
        if (s->m_d > 0) {
            s->xs_p3_prev = (double *)dd_alloc64((size_t)s->m_d * sizeof(double));
            if (s->xs_p3_prev) memset(s->xs_p3_prev, 0, (size_t)s->m_d * sizeof(double));
        }
        if (s->r_d > 0) {
            s->g_loc = (double *)dd_alloc64((size_t)s->r_d * sizeof(double));
            s->g_p1_prev = (double *)dd_alloc64((size_t)s->r_d * sizeof(double));
            memset(s->g_loc, 0, (size_t)s->r_d * sizeof(double));
            if (s->g_p1_prev) memset(s->g_p1_prev, 0, (size_t)s->r_d * sizeof(double));
        }

        if (s->n_d == 0) continue;
        int prev_st = g_klu_dd_sub_threads;
        g_klu_dd_sub_threads = ctx->sub_threads;
        if (tree_level == 0 && D_sub_req >= 2 && s->n_d >= 512) {
            s->child_dd = klu_dd_build_from_csc(NULL, s->n_d, s->nz_A, s->Ap, s->Ai,
                                                s->Ax, D_sub_req, 0, KLU_DD_METHOD_FLAT, 1, 0, tree_level + 1, diag);
        }
        if (s->child_dd == NULL) {
            s->Sym = klu_analyze(s->n_d, s->Ap, s->Ai, &s->common);
            if (!s->Sym || s->common.status != KLU_OK)
                __atomic_store_n(&sym_ok, 0, __ATOMIC_RELAXED);
        }
        g_klu_dd_sub_threads = prev_st;
    }
    ctx->t_part_s = dd_now_sec() - tp0;

    if (!sym_ok) {
        klu_dd_free_ctx(ctx);
        return NULL;
    }

    if (ctx->use_colored_S) {
        int prev_st = g_klu_dd_sub_threads;
        g_klu_dd_sub_threads = 1;
        int ok_col = dd_build_colored_schur_precond(ctx);
        g_klu_dd_sub_threads = prev_st;
        if (!ok_col) {
            klu_dd_free_ctx(ctx);
            return NULL;
        }
    } else if (!ctx->use_dense_S && !ctx->use_sparse_S) {
        int prev_st = g_klu_dd_sub_threads;
        g_klu_dd_sub_threads = 1;
        int ok_mf = dd_build_mf_precond(ctx);
        g_klu_dd_sub_threads = prev_st;
        if (!ok_mf) {
            klu_dd_free_ctx(ctx);
            return NULL;
        }
    }

    if (diag && tree_level == 0) {
        int min_nd = n, max_nd = 0, max_md_p = 0, n_children = 0;
        for (int d = 0; d < D; d++) {
            if (ctx->subs[d].n_d < min_nd) min_nd = ctx->subs[d].n_d;
            if (ctx->subs[d].n_d > max_nd) max_nd = ctx->subs[d].n_d;
            if (ctx->subs[d].m_d > max_md_p) max_md_p = ctx->subs[d].m_d;
            if (ctx->subs[d].child_dd != NULL) n_children++;
        }
        fprintf(stderr, "[KLU_DD] built D=%d (tree_children=%d x D_sub=%d) n=%d m=%d n_d=[%d..%d] max_m_d=%d part+sym=%.3fs\n",
                D, n_children, D_sub_req, n, m, min_nd, max_nd, max_md_p, ctx->t_part_s);
    }

    return ctx;
}

static int
klu_dd_build_and_factor(KLUmatrix *km)
{
    if (!klu_dd_eligible(km))
        return 0;

    /* Destroy any previous DD context for this matrix */
    klu_dd_destroy(km);

    const int n = (int)km->KLUmatrixN;
    const int nz = (int)km->KLUmatrixNZ;
    const int *Ap = km->KLUmatrixAp;
    const int *Ai = km->KLUmatrixAi;
    const int diag = (getenv("NGSPICE_DD_DIAG") != NULL ||
                      (getenv("NGSPICE_LAT_STATS") != NULL && atoi(getenv("NGSPICE_LAT_STATS")) > 0));

    /* Parse NGSPICE_DD_METHOD: flat | tree_klu | colored_schur | ras | hub_ccc */
    int method_id = KLU_DD_METHOD_FLAT;
    int force_colored = 0;
    {
        const char *em = getenv("NGSPICE_DD_METHOD");
        if (em && em[0]) {
            if (strcmp(em, "tree_klu") == 0)           method_id = KLU_DD_METHOD_TREE_KLU;
            else if (strcmp(em, "colored_schur") == 0) method_id = KLU_DD_METHOD_COLORED_SCHUR;
            else if (strcmp(em, "ras") == 0)           method_id = KLU_DD_METHOD_RAS;
            else if (strcmp(em, "hub_ccc") == 0)       method_id = KLU_DD_METHOD_HUB_CCC;
        }
        const char *ec = getenv("NGSPICE_DD_COLORED");
        if (ec && atoi(ec) > 0) force_colored = 1;
    }

    int max_t = omp_get_max_threads();
    int D = 4;
    if (max_t >= 16 && n >= 20000) D = 8;
    if (max_t >= 32 && n >= 100000) D = 16;
    if (D > max_t) {
        D = 1;
        while (D * 2 <= max_t && D * 2 <= KLU_DD_MAX_DOMAINS) D *= 2;
    }
    {
        const char *ed = getenv("NGSPICE_DD_DOMAINS");
        if (ed && ed[0]) {
            int v = atoi(ed);
            if (v >= 2 && v <= KLU_DD_MAX_DOMAINS) {
                if (method_id == KLU_DD_METHOD_HUB_CCC) {
                    /* Hub-CCC LPT bin-packing supports ANY arbitrary domain count D (e.g. 48, 96, 128, 160, 190)! */
                    D = v;
                } else {
                    D = 2;
                    while (D * 2 <= v) D *= 2;
                }
            }
        }
    }
    if (D < 2) return 0;

    /* Method 3: 2-Level Overlapping Restricted Additive Schwarz (RAS + Coarse Space) */
    if (method_id == KLU_DD_METHOD_RAS) {
        KLUDDRasContext *rc = dd_ras_build(km, D, diag);
        if (!rc) return 0;
        {
            double dummy_sep = 1.0e-9;
            dd_resolve_lat_config(&rc->lat_skip_enabled, &rc->lat_rhs_tol, &dummy_sep);
        }
        KLUDDContext *ctx = (KLUDDContext *)calloc(1, sizeof(KLUDDContext));
        if (!ctx) { dd_ras_free(rc); return 0; }
        ctx->km = km; ctx->n = n; ctx->nz = nz; ctx->D = D; ctx->diag = diag;
        ctx->method_id = KLU_DD_METHOD_RAS;
        ctx->ras = rc;
        if (!dd_ras_factor(rc, 0)) {
            if (diag) fprintf(stderr, "[KLU_DD] ras-2L initial factor failed, falling back to KLU\n");
            klu_dd_free_ctx(ctx);
            return 0;
        }
        ctx->active = 1;
        klu_dd_register(ctx);
        return 1;
    }

    /* Method 1: 2-Level Coarse BBD + Direct Local Parallel KLU (zero nested GMRES!) */
    int D_root = D, D_sub = 0, sub_threads = 1;
    if (method_id == KLU_DD_METHOD_TREE_KLU) {
        sub_threads = max_t / D_root;
        if (sub_threads < 1) sub_threads = 1;
        if (sub_threads > 1)
            omp_set_max_active_levels(2);
    } else {
        /* Legacy 2-Level Nested DD Tree (NGSPICE_DD_TREE=1) */
        const char *et = getenv("NGSPICE_DD_TREE");
        if (et && atoi(et) > 0 && D >= 4) {
            int D_coarse = 2;
            const char *ec = getenv("NGSPICE_DD_COARSE");
            if (ec && ec[0]) {
                int v = atoi(ec);
                if (v >= 2 && v < D) {
                    D_coarse = 2;
                    while (D_coarse * 2 <= v) D_coarse *= 2;
                }
            }
            if (D / D_coarse >= 2) {
                D_root = D_coarse;
                D_sub = D / D_coarse;
                omp_set_max_active_levels(2);
            }
        }
    }

    KLUDDContext *ctx = klu_dd_build_from_csc(km, n, nz, Ap, Ai, km->KLUmatrixAx,
                                              D_root, D_sub, method_id,
                                              sub_threads, force_colored, 0, diag);
    if (!ctx)
        return 0;

    /* Initial parallel factor + Schur assembly + Global Separator LU */
    if (!dd_factor_or_refactor(ctx, 0)) {
        if (diag) fprintf(stderr, "[KLU_DD] initial factor failed, falling back to standard KLU\n");
        klu_dd_free_ctx(ctx);
        return 0;
    }

    ctx->active = 1;
    klu_dd_register(ctx);
    return 1;
}

static int
klu_dd_refactor(KLUmatrix *km)
{
    KLUDDContext *ctx = klu_dd_find(km);
    if (!ctx || !ctx->active)
        return 0;
    if (!dd_factor_or_refactor(ctx, 1)) {
        /* Deactivate cleanly on unexpected singular separator */
        ctx->active = 0;
        return 0;
    }
    return 1;
}

static inline int
klu_dd_is_active(KLUmatrix *km)
{
    KLUDDContext *ctx = klu_dd_find(km);
    return (ctx != NULL && ctx->active) ? 1 : 0;
}

static inline void
dd_apply_lat_config_recursive(KLUDDContext *ctx, int enable, double rhs_tol, double sep_tol)
{
    if (!ctx) return;
    if (ctx->ras) {
        ctx->ras->lat_skip_enabled = enable ? 1 : 0;
        if (rhs_tol > 0.0) ctx->ras->lat_rhs_tol = rhs_tol;
        return;
    }
    ctx->lat_skip_enabled = enable ? 1 : 0;
    if (rhs_tol > 0.0) ctx->lat_rhs_tol = rhs_tol;
    if (sep_tol > 0.0) ctx->lat_sep_tol = sep_tol;
    if (ctx->subs) {
        for (int d = 0; d < ctx->D; d++) {
            if (ctx->subs[d].child_dd)
                dd_apply_lat_config_recursive(ctx->subs[d].child_dd, enable, rhs_tol, sep_tol);
        }
    }
}

static inline void
klu_dd_set_latency_config(KLUmatrix *km, int enable, double rhs_tol, double sep_tol)
{
    dd_spin_lock();
    g_dd_lat_cfg_set = 1;
    g_dd_lat_cfg_en  = enable ? 1 : 0;
    if (rhs_tol > 0.0) g_dd_lat_rhs_tol = rhs_tol;
    if (sep_tol > 0.0) g_dd_lat_sep_tol = sep_tol;
    dd_spin_unlock();

    if (km) {
        KLUDDContext *ctx = klu_dd_find(km);
        if (ctx)
            dd_apply_lat_config_recursive(ctx, enable, rhs_tol, sep_tol);
    }
}

static inline int
klu_dd_get_latency_stats(KLUmatrix *km,
                         unsigned long long *total_out,
                         unsigned long long *skipped_out,
                         unsigned long long *fallback_out)
{
    KLUDDContext *ctx = klu_dd_find(km);
    if (!ctx)
        return 0;
    if (ctx->ras) {
        if (total_out)    *total_out    = (unsigned long long)ctx->ras->n_dom_solve_total;
        if (skipped_out)  *skipped_out  = (unsigned long long)ctx->ras->n_dom_solve_skipped;
        if (fallback_out) *fallback_out = (unsigned long long)ctx->ras->n_lat_fallbacks;
        return 1;
    }
    if (total_out)    *total_out    = (unsigned long long)ctx->n_dom_solve_total;
    if (skipped_out)  *skipped_out  = (unsigned long long)ctx->n_dom_solve_skipped;
    if (fallback_out) *fallback_out = (unsigned long long)ctx->n_lat_fallbacks;
    return 1;
}

#else /* !NGSPICE_OPT_KLU_DD */

static inline int  klu_dd_is_active(KLUmatrix *km) { (void)km; return 0; }
static inline int  klu_dd_build_and_factor(KLUmatrix *km) { (void)km; return 0; }
static inline int  klu_dd_refactor(KLUmatrix *km) { (void)km; return 0; }
static inline int  klu_dd_solve(KLUmatrix *km, int n, double *rhs) { (void)km; (void)n; (void)rhs; return 0; }
static inline void klu_dd_destroy(KLUmatrix *km) { (void)km; }
static inline void klu_dd_set_latency_config(KLUmatrix *km, int enable, double rhs_tol, double sep_tol)
{
    (void)km; (void)enable; (void)rhs_tol; (void)sep_tol;
}
static inline int  klu_dd_get_latency_stats(KLUmatrix *km, unsigned long long *total_out,
                                            unsigned long long *skipped_out,
                                            unsigned long long *fallback_out)
{
    (void)km;
    if (total_out) *total_out = 0;
    if (skipped_out) *skipped_out = 0;
    if (fallback_out) *fallback_out = 0;
    return 0;
}

#endif /* NGSPICE_OPT_KLU_DD */
#endif /* NGSPICE_KLU_DD_H */
