/* ========================================================================== */
/* === klu_jit_x64.c ======================================================== */
/* ========================================================================== */
/* Runtime x86-64 Machine-Code & Mixed-Precision AVX-512 Matrix Compiler:
 *
 *   1. Flop-Guarded Linear-First AMD Symbolic Re-Analysis (n = 400..100,000):
 *      - Uses KLUmatrixAxResConst / KLUmatrixAxCapUnit + KLUmatrixResCapAg0
 *        (handling transient Gmin/rshunt on diagonal) to identify pure passive
 *        G + ag0*C subnetworks vs nonlinear device stamps and re-order BTF
 *        blocks once so passive RC trees eliminate first into Layer 0.
 *   2. Mixed-Precision Equilibrated FP32 LU + FP64 KCL Delta-Residual Engine:
 *      - Power-of-two column equilibration Cs[k] = 2^{-e_k} fused into
 *        az_scale[p] = invRs[row] * Cs[col] (0 extra runtime factor flops,
 *        keeping all L/U pivots O(1) well inside FP32 dynamic range).
 *      - Exact FP64 KCL residual r_f64 = b_f64 - A_f64 * x_old + RHS exponent
 *        guard + FP32 SpTRSV + optional 1-step FP64 iterative refinement ->
 *        converges to full IEEE-754 FP64 (1e-15) fixed point A_f64 * x* = b_f64.
 *   3. Two-Tier Execution Fit to Zen 5 Cache Hierarchy:
 *      - L2-Resident (< 900 KB) Dual-Precision (FP32 8-wide ymm / FP64 4-wide
 *        ymm) Unrolled x86-64 Machine-Code Tier with 128-unit DAG skipping.
 *      - L1i-Resident (>= 900 KB, up to 100k+ eqns) Contiguous-CSC AVX-512
 *        (16-wide zmm FP32 / 8-wide zmm FP64) Per-Column Incremental Engine
 *        with Theorem-4B r_dirty/r_cut pruning, relative L value-cutoff,
 *        sparse separator delta-update, and zero-skipping CSC SpTRSV.
 */

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "klu_jit_x64.h"

#if defined(KLU_JIT_X64_AVAILABLE)
#include "klu_internal.h"
#include "ngspice/opt_omp.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <limits.h>
#if !defined(_WIN32)
#include <sys/mman.h>
#endif
#if defined(__APPLE__) && defined(__aarch64__)
#include <pthread.h>
#include <libkern/OSCacheControl.h>
#endif
#if defined(__x86_64__)
#include <immintrin.h>
#define KLU_JIT_AVX512_FMA __attribute__((target("avx512f,avx512vl,avx512dq,fma")))
#define KLU_JIT_AVX512     __attribute__((target("avx512f,avx512vl,avx512dq")))
#define KLU_JIT_AVX2_FMA   __attribute__((target("avx2,fma")))
#define KLU_JIT_AVX2       __attribute__((target("avx2")))
#elif defined(__aarch64__)
#include <arm_neon.h>
#define KLU_JIT_AVX512_FMA
#define KLU_JIT_AVX512
#define KLU_JIT_AVX2_FMA
#define KLU_JIT_AVX2
#endif
#ifdef USE_OMP
#include <omp.h>
#endif

extern __thread const unsigned char *klu_amd_nl_mask ;
extern __thread int klu_amd_nl_bias ;

#define KLU_JIT_MAX_CODE_BYTES   ((size_t)32u << 20)
#define KLU_JIT_MAX_UNITS        512
#define KLU_JIT_MASK_WORDS       8
#define KLU_JIT_HEADER_DOUBLES   8    /* 64-byte header before lu_val[0] */
#define KLU_JIT_HEADER_FLOATS    16   /* 64-byte header before lu_val_f32[0] */

#if defined(__x86_64__)
/* x86-64 GP register encodings (< 8, none rsp=4 or rbp=5!) */
#define GP_RAX 0
#define GP_RCX 1
#define GP_RDX 2
#define GP_RSI 6
#define GP_RDI 7
#endif

typedef uint64_t (*klu_jit_unit_fn_t)
(
    void *lu_val,
    const void *az_scaled,
    void *col_scratch_mid
) ;
typedef void (*klu_jit_sptrsv_fn_t)(const void *lu_val, void *X) ;

typedef struct
{
    uint64_t w [KLU_JIT_MASK_WORDS] ;
} KluMask512 ;

/* -------------------------------------------------------------------------- */
/* Growable bytecode buffer + jump patch helpers                              */
/* -------------------------------------------------------------------------- */

typedef struct
{
    uint8_t *data ;
    size_t   len ;
    size_t   cap ;
    int      oom ;
} JitBuf ;

static void jb_init (JitBuf *b, size_t init_cap)
{
    b->cap  = (init_cap >= 4096) ? init_cap : 4096 ;
    b->data = (uint8_t *) malloc (b->cap) ;
    b->len  = 0 ;
    b->oom  = (b->data == NULL) ;
}

static void jb_free (JitBuf *b)
{
    free (b->data) ;
    b->data = NULL ;
    b->len = b->cap = 0 ;
}

static inline int jb_ensure (JitBuf *b, size_t extra)
{
    if (__builtin_expect (b->oom, 0)) return 0 ;
    if (__builtin_expect (b->len + extra <= b->cap, 1)) return 1 ;
    size_t ncap = b->cap * 2 ;
    while (ncap < b->len + extra) ncap *= 2 ;
    if (ncap > KLU_JIT_MAX_CODE_BYTES + (1u << 20))
    {
        if (b->len + extra > KLU_JIT_MAX_CODE_BYTES)
        {
            b->oom = 1 ;
            return 0 ;
        }
        ncap = KLU_JIT_MAX_CODE_BYTES ;
    }
    uint8_t *nd = (uint8_t *) realloc (b->data, ncap) ;
    if (!nd)
    {
        b->oom = 1 ;
        return 0 ;
    }
    b->data = nd ;
    b->cap  = ncap ;
    return 1 ;
}

#if defined(__x86_64__)
static inline void jb_put (JitBuf *b, uint8_t v)
{
    if (!jb_ensure (b, 1)) return ;
    b->data [b->len++] = v ;
}

static inline void jb_put_i32 (JitBuf *b, int32_t v)
{
    if (!jb_ensure (b, 4)) return ;
    memcpy (b->data + b->len, &v, 4) ;
    b->len += 4 ;
}

static inline void jb_align16 (JitBuf *b)
{
    while ((b->len & 15u) != 0 && !b->oom)
        jb_put (b, 0x90) ;
}

static inline void jb_align64 (JitBuf *b)
{
    while ((b->len & 63u) != 0 && !b->oom)
        jb_put (b, 0x90) ;
}

/* -------------------------------------------------------------------------- */
/* Exact x86-64 VEX (AVX2 / FMA3, FP64 + FP32) & GP Instruction Emitters      */
/* -------------------------------------------------------------------------- */

static inline void emit_vex_reg
(
    JitBuf *b, int map, int W, int L, int pp,
    int reg, int vvvv, int rm, uint8_t opcode
)
{
    if (!jb_ensure (b, 5)) return ;
    int R = (reg >> 3) & 1 ;
    int B = (rm  >> 3) & 1 ;
    uint8_t *p = b->data + b->len ;
    if (map == 1 && W == 0 && B == 0)
    {
        p [0] = 0xC5 ;
        p [1] = (uint8_t) (((R ^ 1) << 7) | ((~vvvv & 0xF) << 3) | ((L & 1) << 2) | (pp & 3)) ;
        p [2] = opcode ;
        p [3] = (uint8_t) (0xC0 | ((reg & 7) << 3) | (rm & 7)) ;
        b->len += 4 ;
    }
    else
    {
        p [0] = 0xC4 ;
        p [1] = (uint8_t) (((R ^ 1) << 7) | (1 << 6) | ((B ^ 1) << 5) | (map & 0x1F)) ;
        p [2] = (uint8_t) (((W & 1) << 7) | ((~vvvv & 0xF) << 3) | ((L & 1) << 2) | (pp & 3)) ;
        p [3] = opcode ;
        p [4] = (uint8_t) (0xC0 | ((reg & 7) << 3) | (rm & 7)) ;
        b->len += 5 ;
    }
}

static inline void emit_vex_mem
(
    JitBuf *b, int map, int W, int L, int pp,
    int reg, int vvvv, int base_gp, int32_t disp, uint8_t opcode
)
{
    if (!jb_ensure (b, 9)) return ;
    int R = (reg >> 3) & 1 ;
    uint8_t *p = b->data + b->len ;
    size_t k = 0 ;
    if (map == 1 && W == 0)
    {
        p [0] = 0xC5 ;
        p [1] = (uint8_t) (((R ^ 1) << 7) | ((~vvvv & 0xF) << 3) | ((L & 1) << 2) | (pp & 3)) ;
        k = 2 ;
    }
    else
    {
        p [0] = 0xC4 ;
        p [1] = (uint8_t) (((R ^ 1) << 7) | (1 << 6) | (1 << 5) | (map & 0x1F)) ;
        p [2] = (uint8_t) (((W & 1) << 7) | ((~vvvv & 0xF) << 3) | ((L & 1) << 2) | (pp & 3)) ;
        k = 3 ;
    }
    p [k++] = opcode ;
    if (disp == 0)
    {
        p [k++] = (uint8_t) (0x00 | ((reg & 7) << 3) | (base_gp & 7)) ;
    }
    else if (disp >= -128 && disp <= 127)
    {
        p [k++] = (uint8_t) (0x40 | ((reg & 7) << 3) | (base_gp & 7)) ;
        p [k++] = (uint8_t) (int8_t) disp ;
    }
    else
    {
        p [k++] = (uint8_t) (0x80 | ((reg & 7) << 3) | (base_gp & 7)) ;
        memcpy (p + k, &disp, 4) ;
        k += 4 ;
    }
    b->len += k ;
}

/* FP64 emitters */
static inline void emit_vmovsd_ld (JitBuf *b, int dst, int base, int32_t disp)
{ emit_vex_mem (b, 1, 0, 0, 3, dst, 0, base, disp, 0x10) ; }
static inline void emit_vmovsd_st (JitBuf *b, int base, int32_t disp, int src)
{ emit_vex_mem (b, 1, 0, 0, 3, src, 0, base, disp, 0x11) ; }
static inline void emit_vmovupd_ld (JitBuf *b, int L, int dst, int base, int32_t disp)
{ emit_vex_mem (b, 1, 0, L, 1, dst, 0, base, disp, 0x10) ; }
static inline void emit_vmovupd_st (JitBuf *b, int L, int base, int32_t disp, int src)
{ emit_vex_mem (b, 1, 0, L, 1, src, 0, base, disp, 0x11) ; }
static inline void emit_vmovddup_ld (JitBuf *b, int dst, int base, int32_t disp)
{ emit_vex_mem (b, 1, 0, 0, 3, dst, 0, base, disp, 0x12) ; }
static inline void emit_vmovddup_rr (JitBuf *b, int dst, int src)
{ emit_vex_reg (b, 1, 0, 0, 3, dst, 0, src, 0x12) ; }
static inline void emit_vbroadcastsd_ld (JitBuf *b, int dst, int base, int32_t disp)
{ emit_vex_mem (b, 2, 0, 1, 1, dst, 0, base, disp, 0x19) ; }
static inline void emit_vbroadcastsd_rr (JitBuf *b, int dst, int src)
{ emit_vex_reg (b, 2, 0, 1, 1, dst, 0, src, 0x19) ; }
static inline void emit_vxorpd_rr (JitBuf *b, int L, int dst, int s1, int s2)
{ emit_vex_reg (b, 1, 0, L, 1, dst, s1, s2, 0x57) ; }
static inline void emit_vorpd_rr (JitBuf *b, int L, int dst, int s1, int s2)
{ emit_vex_reg (b, 1, 0, L, 1, dst, s1, s2, 0x56) ; }
static inline void emit_vorpd_mem (JitBuf *b, int L, int dst, int s1, int base, int32_t disp)
{ emit_vex_mem (b, 1, 0, L, 1, dst, s1, base, disp, 0x56) ; }
static inline void emit_vaddsd_rr (JitBuf *b, int dst, int s1, int s2)
{ emit_vex_reg (b, 1, 0, 0, 3, dst, s1, s2, 0x58) ; }
static inline void emit_vsubsd_rr (JitBuf *b, int dst, int s1, int s2)
{ emit_vex_reg (b, 1, 0, 0, 3, dst, s1, s2, 0x5C) ; }
static inline void emit_vmulsd_rr (JitBuf *b, int dst, int s1, int s2)
{ emit_vex_reg (b, 1, 0, 0, 3, dst, s1, s2, 0x59) ; }
static inline void emit_vmulsd_mem (JitBuf *b, int dst, int s1, int base, int32_t disp)
{ emit_vex_mem (b, 1, 0, 0, 3, dst, s1, base, disp, 0x59) ; }
static inline void emit_vmulpd_mem (JitBuf *b, int L, int dst, int s1, int base, int32_t disp)
{ emit_vex_mem (b, 1, 0, L, 1, dst, s1, base, disp, 0x59) ; }
static inline void emit_vdivsd_rr (JitBuf *b, int dst, int s1, int s2)
{ emit_vex_reg (b, 1, 0, 0, 3, dst, s1, s2, 0x5E) ; }
static inline void emit_vfnmadd231sd_mem (JitBuf *b, int dst, int mul, int base, int32_t disp)
{ emit_vex_mem (b, 2, 1, 0, 1, dst, mul, base, disp, 0xBD) ; }
static inline void emit_vfnmadd213sd_mem (JitBuf *b, int dst, int mul, int base, int32_t disp)
{ emit_vex_mem (b, 2, 1, 0, 1, dst, mul, base, disp, 0xAD) ; }
static inline void emit_vfnmadd213pd_mem (JitBuf *b, int L, int dst, int mul, int base, int32_t disp)
{ emit_vex_mem (b, 2, 1, L, 1, dst, mul, base, disp, 0xAC) ; }

/* FP32 emitters */
static inline void emit_vmovss_ld (JitBuf *b, int dst, int base, int32_t disp)
{ emit_vex_mem (b, 1, 0, 0, 2, dst, 0, base, disp, 0x10) ; }
static inline void emit_vmovss_st (JitBuf *b, int base, int32_t disp, int src)
{ emit_vex_mem (b, 1, 0, 0, 2, src, 0, base, disp, 0x11) ; }
static inline void emit_vmovups_ld (JitBuf *b, int L, int dst, int base, int32_t disp)
{ emit_vex_mem (b, 1, 0, L, 0, dst, 0, base, disp, 0x10) ; }
static inline void emit_vmovups_st (JitBuf *b, int L, int base, int32_t disp, int src)
{ emit_vex_mem (b, 1, 0, L, 0, src, 0, base, disp, 0x11) ; }
static inline void emit_vbroadcastss_ld (JitBuf *b, int L, int dst, int base, int32_t disp)
{ emit_vex_mem (b, 2, 0, L, 1, dst, 0, base, disp, 0x18) ; }
static inline void emit_vbroadcastss_rr (JitBuf *b, int L, int dst, int src)
{ emit_vex_reg (b, 2, 0, L, 1, dst, 0, src, 0x18) ; }
static inline void emit_vxorps_rr (JitBuf *b, int L, int dst, int s1, int s2)
{ emit_vex_reg (b, 1, 0, L, 0, dst, s1, s2, 0x57) ; }
static inline void emit_vorps_rr (JitBuf *b, int L, int dst, int s1, int s2)
{ emit_vex_reg (b, 1, 0, L, 0, dst, s1, s2, 0x56) ; }
static inline void emit_vaddss_rr (JitBuf *b, int dst, int s1, int s2)
{ emit_vex_reg (b, 1, 0, 0, 2, dst, s1, s2, 0x58) ; }
static inline void emit_vsubss_rr (JitBuf *b, int dst, int s1, int s2)
{ emit_vex_reg (b, 1, 0, 0, 2, dst, s1, s2, 0x5C) ; }
static inline void emit_vmulss_rr (JitBuf *b, int dst, int s1, int s2)
{ emit_vex_reg (b, 1, 0, 0, 2, dst, s1, s2, 0x59) ; }
static inline void emit_vmulss_mem (JitBuf *b, int dst, int s1, int base, int32_t disp)
{ emit_vex_mem (b, 1, 0, 0, 2, dst, s1, base, disp, 0x59) ; }
static inline void emit_vmulps_mem (JitBuf *b, int L, int dst, int s1, int base, int32_t disp)
{ emit_vex_mem (b, 1, 0, L, 0, dst, s1, base, disp, 0x59) ; }
static inline void emit_vdivss_rr (JitBuf *b, int dst, int s1, int s2)
{ emit_vex_reg (b, 1, 0, 0, 2, dst, s1, s2, 0x5E) ; }
static inline void emit_vfnmadd231ss_mem (JitBuf *b, int dst, int mul, int base, int32_t disp)
{ emit_vex_mem (b, 2, 0, 0, 1, dst, mul, base, disp, 0xBD) ; }
static inline void emit_vfnmadd213ss_mem (JitBuf *b, int dst, int mul, int base, int32_t disp)
{ emit_vex_mem (b, 2, 0, 0, 1, dst, mul, base, disp, 0xAD) ; }
static inline void emit_vfnmadd213ps_mem (JitBuf *b, int L, int dst, int mul, int base, int32_t disp)
{ emit_vex_mem (b, 2, 0, L, 1, dst, mul, base, disp, 0xAC) ; }

/* Shared control & GP emitters */
static inline void emit_vmovaps_rr (JitBuf *b, int dst, int src)
{ emit_vex_reg (b, 1, 0, 0, 0, dst, 0, src, 0x28) ; }
static inline void emit_vptest256_rr (JitBuf *b, int s1, int s2)
{ emit_vex_reg (b, 2, 0, 1, 1, s1, 0, s2, 0x17) ; }
static inline void emit_vmovq_rax_xmm (JitBuf *b, int xmm_src)
{ emit_vex_reg (b, 1, 1, 0, 1, xmm_src, 0, GP_RAX, 0x7E) ; }

static inline void emit_vzeroupper (JitBuf *b)
{
    if (!jb_ensure (b, 3)) return ;
    b->data [b->len++] = 0xC5 ;
    b->data [b->len++] = 0xF8 ;
    b->data [b->len++] = 0x77 ;
}

static inline void emit_ret (JitBuf *b)
{
    jb_put (b, 0xC3) ;
}

static inline size_t emit_jz_rel32 (JitBuf *b)
{
    if (!jb_ensure (b, 6)) return 0 ;
    b->data [b->len++] = 0x0F ;
    b->data [b->len++] = 0x84 ;
    size_t patch_pos = b->len ;
    jb_put_i32 (b, 0) ;
    return patch_pos ;
}

static inline void patch_rel32 (JitBuf *b, size_t patch_pos)
{
    if (b->oom || patch_pos == 0) return ;
    int32_t rel = (int32_t) ((int64_t) b->len - (int64_t) (patch_pos + 4)) ;
    memcpy (b->data + patch_pos, &rel, 4) ;
}

static inline void emit_call_rel32_to (JitBuf *b, size_t target_off)
{
    if (!jb_ensure (b, 5)) return ;
    b->data [b->len++] = 0xE8 ;
    int32_t rel = (int32_t) ((int64_t) target_off - (int64_t) (b->len + 4)) ;
    jb_put_i32 (b, rel) ;
}

static inline void emit_lea_gp (JitBuf *b, int dst_gp, int src_gp, int32_t disp)
{
    if (!jb_ensure (b, 7)) return ;
    b->data [b->len++] = 0x48 ;
    b->data [b->len++] = 0x8D ;
    b->data [b->len++] = (uint8_t) (0x80 | ((dst_gp & 7) << 3) | (src_gp & 7)) ;
    jb_put_i32 (b, disp) ;
}

typedef struct
{
    int     src_gp ;
    int     anchor_gp ;
    int     valid ;
    int32_t anchor_bytes ;
} JitAnchor ;

static inline void anchor_resolve
(
    JitBuf *b, JitAnchor *a, int32_t byte_off, int allow_shift,
    int *out_base, int32_t *out_disp
)
{
    if (byte_off >= -128 && byte_off <= 127)
    {
        *out_base = a->src_gp ;
        *out_disp = byte_off ;
        return ;
    }
    if (a->valid)
    {
        int32_t d = byte_off - a->anchor_bytes ;
        if (d >= -128 && d <= 127)
        {
            *out_base = a->anchor_gp ;
            *out_disp = d ;
            return ;
        }
    }
    if (allow_shift)
    {
        a->anchor_bytes = (allow_shift > 0) ? (byte_off + 96) : (byte_off - 96) ;
        a->valid = 1 ;
        emit_lea_gp (b, a->anchor_gp, a->src_gp, a->anchor_bytes) ;
        *out_base = a->anchor_gp ;
        *out_disp = byte_off - a->anchor_bytes ;
        return ;
    }
    *out_base = a->src_gp ;
    *out_disp = byte_off ;
}
#elif defined(__aarch64__)
#include "klu_jit_arm64_emit.h"
#endif /* defined(__x86_64__) / defined(__aarch64__) */

/* -------------------------------------------------------------------------- */
/* Per-KLUmatrix Linear-First Symbolic Re-Order & Mode Tracker                */
/* -------------------------------------------------------------------------- */

typedef struct
{
    KLUmatrix     *km ;
    klu_numeric   *tagged_numeric ;
    int            n ;
    int            nz ;
    int            exp_fast ;
    int            obs_cnt ;
    int            saw_ag0_chg ;
    int            done ;
    int            reordered ;
    int            n_lin_cols ;
    double         ag0_first ;
    unsigned char *nl_col ;
    unsigned char *nl_row ;
    unsigned char *nl_az ;
    double        *rem0 ;
} KluKmTracker ;

/* -------------------------------------------------------------------------- */
/* Per-Numeric Compiled Matrix State                                          */
/* -------------------------------------------------------------------------- */

typedef struct
{
    int u_col_off ;
    int u_len ;
    int u_slot ;
    int l_slot ;
    int l_len ;
    int l_list_off ;
    int l_max_row ;
    int off_col_off ;
    int off_len ;
    int off_slot ;
} JitColMeta ;

typedef struct
{
    int32_t col ;
    int32_t lu_slot ;
} CsrTerm ;

typedef struct
{
    int32_t orig_pos ;
    int32_t lu_slot ;
    int32_t col ;
} KluSyncPair ;

typedef struct
{
    int32_t az_idx ;
    int32_t target ; /* lu_slot for Off, kg for 1x1 singleton */
} KluAzDirectPair ;

typedef struct
{
    klu_numeric *owner ;
    int n ;
    int nblocks ;
    int nz_a ;
    int scale ;
    int is_submatrix ;
    int exp_fast ;
    int is_fp32 ;
    int has_delta_solve ;
    int used_approx_rel ;
    int force_fp64 ;
    int fp32_ir_fail_cnt ;
    int uncompilable ;
    int is_compiled ;
    int lu_unsynced ;
    int recompile_cnt ;
    int ref_seen_cnt ;
    int min_hot_thresh ;
    long long est_flops ;

    /* Guarded dead-fill pruning + warmup nonlinear Az detector */
    uint8_t  *ever_nz ;
    uint8_t  *warmup_nl_az ;
    double   *warmup_prev_az ;
    int       warmup_has_prev ;
    uint32_t *z_guard ;
    int       n_z_guard ;

    /* Contiguous 64B-aligned LU value buffer (FP64 or FP32), col_scratch, & solve buffers */
    void     *lu_alloc ;
    double   *lu_val ;
    float    *lu_val_f32 ;
    size_t    lu_len ;
    void     *col_scratch ;
    double   *x_buf ;
    float    *x_buf_f32 ;
    double   *r_f64 ;
    double   *dx_f64 ;
    double   *r2_f64 ;

    /* Equilibration scales (invRs * Cs) & previous Az cache */
    double   *az_prev ;
    double   *az_scale ;
    double   *az_scaled ;
    float    *az_scaled_f32 ;
    double   *cs_perm ;
    const double *cached_inv_rs_ptr ;
    double    cached_inv_rs0 ;
    unsigned long long cached_inv_rs_ver ;
    uint64_t  cached_inv_rs_hash ;
    int       az_prev_valid ;

    /* Zero-branch 512-unit (AVX-512 zmm bitmask) non-interleaved DAG */
    int        n_layer0 ;
    int        n_layer1 ;
    int        n_units ;
    int        n_l0_units ;
    KluMask512 l0_mask ;
    uint16_t  *unit_of_az ;
    KluMask512 dep_mask [KLU_JIT_MAX_UNITS] ;

    /* L1i-resident Contiguous-CSC / Flat-CSR Engines */
    int          has_flat_lu ;
    int          has_flat_csc ;
    int          has_flat_csr ;
    int         *f_R ;
    int         *f_qinv ;
    int         *f_blk_of_col ;
    uint8_t     *f_is_sing ;
    int32_t     *f_sing_az ;
    JitColMeta  *f_cols ;
    int         *f_u_col_rows ;
    int         *f_row_pool ;
    int         *f_off_rows ;
    int         *f_off_az ;
    int         *f_az_p ;
    KluSyncPair *f_az_scat ;
    size_t       f_pool_len ;

    /* Flat-CSR L1i-resident SpTRSV tables (when Unrolled LU + Flat-CSR Solve) */
    int         *f_off_rp ;
    int         *f_off_slot ;
    int32_t     *f_off_col ;
    int         *f_l_rp ;
    CsrTerm     *f_l_csr ;
    int         *f_u_rp ;
    int         *f_u_slot ;
    int32_t     *f_u_col ;

    /* Per-column O(dirty) incremental state & value-cutoff snapshot */
    uint8_t     *f_col_a_dirty ;
    uint8_t     *f_col_l_dirty ;
    int32_t     *f_col_fdr ;
    int32_t     *f_blk_first_dirty ;
    int32_t     *f_dirty_blks ;
    int32_t     *f_dirty_l_cols ;
    float       *f_lx_prev_f32 ;
    double      *f_lx_prev_f64 ;
    int          f_lx_prev_valid ;

    /* Executable mmap region & function pointers */
    void               *exec_mem ;
    size_t              exec_bytes ;
    size_t              l0_code_bytes ;
    size_t              l1_code_bytes ;
    size_t              sptrsv_code_bytes ;
    klu_jit_unit_fn_t   unit_fn [KLU_JIT_MAX_UNITS] ;
    klu_jit_unit_fn_t   factor_all_fn ;
    klu_jit_sptrsv_fn_t sptrsv_fn ;

    /* Fast fused permute tables for SMPsolve & SMPkluSolveDelta */
    int          *p_in ;
    int          *q_out ;
    const unsigned int *cached_map_ptr ;
    unsigned int  cached_nrhs_len ;
    int           cached_is_id_map ;
    int          *p_rhs ;
    int          *q_rhs ;
    int          *rhs_zero_idx ;
    int           n_rhs_zero ;

    /* Sync-back map to Numeric->LUbx / Udiag / Offx */
    KluSyncPair *off_sync ;
    int          n_off_sync ;
    int         *blk_u_sync_off ;
    KluSyncPair *blk_u_sync ;
    int         *blk_l_sync_off ;
    KluSyncPair *blk_l_sync ;

    /* Telemetry counters (NGSPICE_KLU_JIT_STATS=1) */
    long long orig_lu_nnz ;
    long long act_lu_nnz ;
    long long orig_flops ;
    long long act_flops ;
    long long l0_flops ;
    long long l1_flops ;
    long long fma_reg_1w ;
    long long fma_mem_1w ;
    long long fma_mem_2w ;
    long long fma_mem_4w ;
    double    compile_ms ;
    unsigned long long calls_ref_full ;
    unsigned long long calls_ref_inc ;
    unsigned long long calls_ref_zero ;
    unsigned long long calls_l0_skipped ;
    unsigned long long inc_cols_run ;
    unsigned long long inc_cols_tot ;
    unsigned long long calls_valcut ;
    unsigned long long calls_delta_sep ;
    unsigned long long calls_guard_rejit ;
    unsigned long long calls_sing_fb ;
    unsigned long long calls_solve ;
    unsigned long long calls_ir ;
} KluJitState ;

static KluJitState **g_jit_table = NULL ;
static int g_jit_len = 0 ;
static int g_jit_cap = 0 ;

static KluKmTracker **g_km_table = NULL ;
static int g_km_len = 0 ;
static int g_km_cap = 0 ;

static volatile int g_jit_lock = 0 ;
static __thread int g_tls_jit_bypass = 0 ;

#define KLU_JIT_SUB_RING 256
static klu_numeric *g_sub_ring [KLU_JIT_SUB_RING] ;
static int g_sub_ring_pos = 0 ;

static int g_jit_env_init      = 0 ;
static int g_jit_disabled      = 0 ;
static int g_linfirst_disabled = 0 ;
static int g_linfirst_min_n    = 10000 ;
static int g_jit_stats_en      = 0 ;
static int g_jit_fp32_mode     = 1 ;    /* 0=FP64 only, 1=FP32 on n>=10k, 2=FP32 all */
static int g_jit_env_exp_fast  = 0 ;
static double g_jit_az_rel_ov  = -1.0 ;
static double g_jit_lx_rel_ov  = -1.0 ;
static size_t g_jit_flat_lu_b  = ((size_t) 3600u << 10) ;
#if defined(__aarch64__)
static size_t g_jit_flat_slv_b = ((size_t) 450u << 10) ;
#else
static size_t g_jit_flat_slv_b = ((size_t) 1200u << 10) ;
#endif
static int g_jit_cpu_ok        = 0 ;
static int g_jit_avx512_ok     = 0 ;

static inline void klu_jit_spin_lock (void)
{
    while (__atomic_test_and_set (&g_jit_lock, __ATOMIC_ACQUIRE))
    {
        ngspice_cpu_relax (0u, 0u) ;
    }
}

static inline void klu_jit_spin_unlock (void)
{
    __atomic_clear (&g_jit_lock, __ATOMIC_RELEASE) ;
}

static void klu_jit_init_env (void)
{
    if (__builtin_expect (g_jit_env_init, 1)) return ;
    klu_jit_spin_lock () ;
    if (!g_jit_env_init)
    {
        g_jit_disabled      = (getenv ("NGSPICE_NO_KLU_JIT") != NULL) ? 1 : 0 ;
        g_linfirst_disabled = (getenv ("NGSPICE_NO_KLU_LINFIRST") != NULL) ? 1 : 0 ;
        const char *ef = getenv ("NGSPICE_EXP_FAST") ;
        g_jit_env_exp_fast = (ef && ef [0] != '\0' && ef [0] != '0') ? 1 : 0 ;
        const char *fp = getenv ("NGSPICE_KLU_FP32") ;
        if (fp && fp [0] != '\0') g_jit_fp32_mode = atoi (fp) ;
        const char *lmn = getenv ("NGSPICE_KLU_LINFIRST_MIN_N") ;
        if (lmn && lmn [0] != '\0')
        {
            int v = atoi (lmn) ;
            if (v >= 16) g_linfirst_min_n = v ;
        }
        const char *st = getenv ("NGSPICE_KLU_JIT_STATS") ;
        g_jit_stats_en = (st && st [0] != '\0' && st [0] != '0') ? 1 : 0 ;
        const char *ar = getenv ("NGSPICE_KLU_JIT_REL") ;
        if (ar && ar [0] != '\0') g_jit_az_rel_ov = strtod (ar, NULL) ;
        const char *lr = getenv ("NGSPICE_KLU_JIT_LX_REL") ;
        if (lr && lr [0] != '\0') g_jit_lx_rel_ov = strtod (lr, NULL) ;
        const char *fl = getenv ("NGSPICE_KLU_JIT_FLAT_LU_KB") ;
        if (fl && fl [0] != '\0')
        {
            long kb = strtol (fl, NULL, 10) ;
            if (kb >= 0) g_jit_flat_lu_b = (size_t) kb << 10 ;
        }
        const char *fs = getenv ("NGSPICE_KLU_JIT_FLAT_SOLVE_KB") ;
        if (fs && fs [0] != '\0')
        {
            long kb = strtol (fs, NULL, 10) ;
            if (kb >= 0) g_jit_flat_slv_b = (size_t) kb << 10 ;
        }
#if defined(__x86_64__)
        __builtin_cpu_init () ;
        g_jit_cpu_ok    = (__builtin_cpu_supports ("avx2") && __builtin_cpu_supports ("fma")) ? 1 : 0 ;
#if ARCH_HAS_AVX512
        g_jit_avx512_ok = (__builtin_cpu_supports ("avx512f") &&
                           __builtin_cpu_supports ("avx512vl") &&
                           __builtin_cpu_supports ("avx512dq")) ? 1 : 0 ;
#else
        g_jit_avx512_ok = 0 ;
#endif
#elif defined(__aarch64__)
        g_jit_cpu_ok    = 1 ;
        g_jit_avx512_ok = 1 ; /* ARM64 NEON Contiguous-CSC Flat-LU/SpTRSV always available */
#endif
        g_jit_env_init = 1 ;
    }
    klu_jit_spin_unlock () ;
}

void klu_jit_mark_submatrix (klu_numeric *Numeric)
{
    if (!Numeric) return ;
    klu_jit_spin_lock () ;
    for (int i = 0 ; i < KLU_JIT_SUB_RING ; i++)
    {
        if (g_sub_ring [i] == Numeric)
        {
            klu_jit_spin_unlock () ;
            return ;
        }
    }
    g_sub_ring [g_sub_ring_pos] = Numeric ;
    g_sub_ring_pos = (g_sub_ring_pos + 1) & (KLU_JIT_SUB_RING - 1) ;
    klu_jit_spin_unlock () ;
}

static int klu_jit_is_submatrix (klu_numeric *Numeric)
{
    int found = 0 ;
    klu_jit_spin_lock () ;
    for (int i = 0 ; i < KLU_JIT_SUB_RING ; i++)
    {
        if (g_sub_ring [i] == Numeric) { found = 1 ; break ; }
    }
    klu_jit_spin_unlock () ;
    return found ;
}

static KluJitState *klu_jit_lookup (klu_numeric *Numeric)
{
    if (!Numeric || g_jit_len == 0) return NULL ;
    KluJitState *found = NULL ;
    klu_jit_spin_lock () ;
    for (int i = 0 ; i < g_jit_len ; i++)
    {
        if (g_jit_table [i]->owner == Numeric)
        {
            found = g_jit_table [i] ;
            break ;
        }
    }
    klu_jit_spin_unlock () ;
    return found ;
}

static inline int klu_jit_decide_fp32 (int n, int is_submatrix, int exp_fast, int has_km, int force_fp64)
{
    if (force_fp64 || !has_km || is_submatrix || n < 64 || g_jit_fp32_mode <= 0) return 0 ;
    if (g_jit_fp32_mode >= 2) return 1 ;
    (void) exp_fast ;
    /* Enable Equilibrated FP32 Contiguous-CSC AVX-512 LU + FP64 Delta-Residual IR
     * on VLSI matrices (n >= 10,000, e.g. riscv_picorv32_120ns), where LU spills L2
     * into L3 and Factor is >70% of runtime. On <10k matrices, lu_val fits in 1 MiB L2
     * in FP64 with Belady-cached Unrolled x86-64 JIT and zero SpMV/IR overhead. */
    return (n >= 10000) ? 1 : 0 ;
}

void klu_jit_bind_km (KLUmatrix *km)
{
    klu_jit_init_env () ;
    if (!km || km->KLUmatrixIsComplex != KLUmatrixReal) return ;
    int ef = (km->KLUmatrixExpFast || g_jit_env_exp_fast) ? 1 : 0 ;

    klu_jit_spin_lock () ;
    KluKmTracker *tr = NULL ;
    for (int i = 0 ; i < g_km_len ; i++)
    {
        if (g_km_table [i]->km == km)
        {
            tr = g_km_table [i] ;
            break ;
        }
    }
    if (!tr)
    {
        tr = (KluKmTracker *) calloc (1, sizeof (KluKmTracker)) ;
        if (tr)
        {
            tr->km       = km ;
            tr->exp_fast = ef ;
            if (g_km_len == g_km_cap)
            {
                int ncap = (g_km_cap == 0) ? 16 : g_km_cap * 2 ;
                KluKmTracker **nt = (KluKmTracker **) realloc (
                    g_km_table, (size_t) ncap * sizeof (KluKmTracker *)) ;
                if (nt) { g_km_table = nt ; g_km_cap = ncap ; }
            }
            if (g_km_len < g_km_cap)
                g_km_table [g_km_len++] = tr ;
            else
                free (tr) ;
        }
    }
    else
    {
        tr->exp_fast = ef ;
    }
    if (km->KLUmatrixNumeric)
    {
        for (int i = 0 ; i < g_jit_len ; i++)
        {
            if (g_jit_table [i]->owner == km->KLUmatrixNumeric)
            {
                g_jit_table [i]->exp_fast = ef ;
                break ;
            }
        }
    }
    klu_jit_spin_unlock () ;
}

void klu_jit_set_exp_fast (KLUmatrix *km, int exp_fast)
{
    klu_jit_init_env () ;
    if (!km) return ;
    km->KLUmatrixExpFast = (exp_fast > 0) ? 1u : 0u ;
    klu_jit_bind_km (km) ;
}

/* -------------------------------------------------------------------------- */
/* Flop-Guarded Linear-First AMD Symbolic Re-Analysis (`SMPluFac` hook)       */
/* -------------------------------------------------------------------------- */

static void klu_km_tracker_destroy (KluKmTracker *tr)
{
    if (!tr) return ;
    free (tr->nl_col) ;
    free (tr->nl_row) ;
    free (tr->nl_az) ;
    free (tr->rem0) ;
    free (tr) ;
}

void klu_jit_forget_km (KLUmatrix *km)
{
    if (!km || g_km_len == 0) return ;
    KluKmTracker *victim = NULL ;
    klu_jit_spin_lock () ;
    for (int i = 0 ; i < g_km_len ; i++)
    {
        if (g_km_table [i]->km == km)
        {
            victim = g_km_table [i] ;
            g_km_table [i] = g_km_table [--g_km_len] ;
            break ;
        }
    }
    klu_jit_spin_unlock () ;
    klu_km_tracker_destroy (victim) ;
}

static KLUmatrix *klu_jit_find_km (klu_numeric *Numeric, int *out_exp_fast)
{
    int ef = g_jit_env_exp_fast ? 1 : 0 ;
    KLUmatrix *found_km = NULL ;
    if (Numeric && g_km_len > 0)
    {
        klu_jit_spin_lock () ;
        for (int i = 0 ; i < g_km_len ; i++)
        {
            KluKmTracker *tr = g_km_table [i] ;
            if ((tr->km && tr->km->KLUmatrixNumeric == Numeric &&
                 tr->km->KLUmatrixIsComplex == KLUmatrixReal) ||
                tr->tagged_numeric == Numeric)
            {
                if (tr->km && tr->km->KLUmatrixIsComplex == KLUmatrixReal)
                {
                    found_km = tr->km ;
                    ef = (tr->km->KLUmatrixExpFast || g_jit_env_exp_fast) ? 1 : 0 ;
                }
                else
                {
                    ef = (tr->exp_fast || g_jit_env_exp_fast) ? 1 : 0 ;
                }
                break ;
            }
        }
        klu_jit_spin_unlock () ;
    }
    if (out_exp_fast) *out_exp_fast = ef ;
    return found_km ;
}

static const unsigned char *klu_jit_find_nl_az (klu_numeric *Numeric, int nz_a, int *out_exp_fast)
{
    int ef = g_jit_env_exp_fast ? 1 : 0 ;
    if (!Numeric || g_km_len == 0)
    {
        if (out_exp_fast) *out_exp_fast = ef ;
        return NULL ;
    }
    const unsigned char *res = NULL ;
    klu_jit_spin_lock () ;
    for (int i = 0 ; i < g_km_len ; i++)
    {
        KluKmTracker *tr = g_km_table [i] ;
        if (tr->tagged_numeric == Numeric || (tr->km && tr->km->KLUmatrixNumeric == Numeric))
        {
            int km_ef = (tr->km != NULL) ? (int) tr->km->KLUmatrixExpFast : tr->exp_fast ;
            ef = (km_ef || g_jit_env_exp_fast) ? 1 : 0 ;
            if (tr->nz == nz_a && tr->nl_az != NULL)
                res = tr->nl_az ;
            break ;
        }
    }
    klu_jit_spin_unlock () ;
    if (out_exp_fast) *out_exp_fast = ef ;
    return res ;
}

void klu_jit_maybe_reorder_linear_first (KLUmatrix *km, double gmin)
{
    klu_jit_init_env () ;
    if (!km || km->KLUmatrixIsComplex != KLUmatrixReal)
        return ;
    if ((!km->KLUmatrixResConstValid && !km->KLUmatrixCapUnitValid) ||
        km->KLUmatrixResCapAg0 <= 0.0 ||
        !km->KLUmatrixSymbolic || !km->KLUmatrixNumeric ||
        !km->KLUmatrixCommon || !km->KLUmatrixAp || !km->KLUmatrixAi || !km->KLUmatrixAx)
        return ;

    int n  = (int) km->KLUmatrixN ;
    int nz = (int) km->KLUmatrixNZ ;
    if (n < 200 || nz <= 0 || km->KLUmatrixAp [n] != nz)
        return ;
    if (n < g_linfirst_min_n && gmin != 0.0)
        return ;

    int cur_ef = (km->KLUmatrixExpFast || g_jit_env_exp_fast) ? 1 : 0 ;
    KluKmTracker *tr = NULL ;
    klu_jit_spin_lock () ;
    for (int i = 0 ; i < g_km_len ; i++)
    {
        if (g_km_table [i]->km == km)
        {
            tr = g_km_table [i] ;
            break ;
        }
    }
    if (!tr)
    {
        tr = (KluKmTracker *) calloc (1, sizeof (KluKmTracker)) ;
        if (tr)
        {
            tr->km       = km ;
            tr->exp_fast = cur_ef ;
            if (g_km_len == g_km_cap)
            {
                int ncap = (g_km_cap == 0) ? 16 : g_km_cap * 2 ;
                KluKmTracker **nt = (KluKmTracker **) realloc (
                    g_km_table, (size_t) ncap * sizeof (KluKmTracker *)) ;
                if (nt) { g_km_table = nt ; g_km_cap = ncap ; }
            }
            if (g_km_len < g_km_cap)
                g_km_table [g_km_len++] = tr ;
            else
            {
                free (tr) ;
                tr = NULL ;
            }
        }
    }
    if (tr)
    {
        tr->exp_fast = cur_ef ;
        if (!tr->done && tr->nl_az == NULL)
        {
            tr->n      = n ;
            tr->nz     = nz ;
            tr->nl_col = (unsigned char *) calloc ((size_t) n, 1) ;
            tr->nl_row = (unsigned char *) calloc ((size_t) n, 1) ;
            tr->nl_az  = (unsigned char *) calloc ((size_t) nz, 1) ;
            tr->rem0   = (double *) malloc ((size_t) nz * sizeof (double)) ;
            if (!tr->nl_col || !tr->nl_row || !tr->nl_az || !tr->rem0)
            {
                free (tr->nl_col) ; free (tr->nl_row) ;
                free (tr->nl_az) ;  free (tr->rem0) ;
                tr->nl_col = tr->nl_row = tr->nl_az = NULL ;
                tr->rem0 = NULL ;
                tr->done = 1 ;
            }
        }
    }
    klu_jit_spin_unlock () ;

    if (!tr || tr->done) return ;
    if (tr->n != n || tr->nz != nz) { tr->done = 1 ; return ; }

    const int * restrict Ap       = km->KLUmatrixAp ;
    const int * restrict Ai       = km->KLUmatrixAi ;
    const double * restrict Ax    = km->KLUmatrixAx ;
    const double * restrict rbase = km->KLUmatrixResConstValid ? km->KLUmatrixAxResConst : NULL ;
    const double * restrict cunit = km->KLUmatrixCapUnitValid  ? km->KLUmatrixAxCapUnit  : NULL ;
    const double * restrict ldc   = (km->KLUmatrixLatentCount > 0) ? km->KLUmatrixAxLatentDC  : NULL ;
    const double * restrict lcap  = (km->KLUmatrixLatentCount > 0) ? km->KLUmatrixAxLatentCap : NULL ;
    double ** restrict diag_ptrs  = km->KLUmatrixDiag ;
    double ag0 = km->KLUmatrixResCapAg0 ;

    if (tr->obs_cnt == 0)
        tr->ag0_first = ag0 ;
    else if (ag0 != tr->ag0_first)
        tr->saw_ag0_chg = 1 ;

    for (int col = 0 ; col < n ; col++)
    {
        const double *dptr = (gmin != 0.0 && diag_ptrs != NULL) ? diag_ptrs [col] : NULL ;
        for (int p = Ap [col] ; p < Ap [col + 1] ; p++)
        {
            double base_p = (rbase ? rbase [p] : 0.0)
                          + ag0 * (cunit ? cunit [p] : 0.0)
                          + ((dptr == &Ax [p]) ? gmin : 0.0) ;
            double rem_p  = Ax [p] - base_p ;
            if (tr->obs_cnt == 0)
                tr->rem0 [p] = rem_p ;
            int has_lat = (ldc && ldc [p] != 0.0) || (lcap && lcap [p] != 0.0) ;
            double arem = fabs (rem_p) ;
            int is_const_lin = (n >= 10000)
                ? (fabs (rem_p - tr->rem0 [p]) <= 1e-11 * fabs (tr->rem0 [p]) + 1e-22)
                : (fabs (arem - 1.0) <= 1e-13 && fabs (rem_p - tr->rem0 [p]) <= 1e-13) ;
            int is_pure_rc   = (arem <= 1e-11 * fabs (base_p) + 1e-22) ;
            if (has_lat || (!is_pure_rc && !is_const_lin))
            {
                tr->nl_az  [p]      = 1 ;
                tr->nl_col [col]    = 1 ;
                tr->nl_row [Ai [p]] = 1 ;
            }
        }
    }

    tr->obs_cnt++ ;
    int min_obs = (n >= 4000) ? 3 : 5 ;
    int max_obs = (n >= 4000) ? 6 : 10 ;
    if (tr->obs_cnt < min_obs || (!tr->saw_ag0_chg && tr->obs_cnt < max_obs))
        return ;

    tr->done = 1 ;
    free (tr->rem0) ;
    tr->rem0 = NULL ;
    tr->tagged_numeric = km->KLUmatrixNumeric ;

    int n_lin_cols = 0 ;
    for (int col = 0 ; col < n ; col++)
        if (!tr->nl_col [col]) n_lin_cols++ ;
    tr->n_lin_cols = n_lin_cols ;

    if (g_linfirst_disabled || n < g_linfirst_min_n || n > 100000 || n_lin_cols < (n / 6) || n_lin_cols >= n)
        return ;

    klu_symbolic *Sym_old = km->KLUmatrixSymbolic ;
    klu_common   *Common  = km->KLUmatrixCommon ;
    int nblocks  = Sym_old->nblocks ;
    int maxblock = Sym_old->maxblock ;
    if (nblocks <= 0 || maxblock <= 3)
        return ;

    klu_symbolic *Sym_new = KLU_alloc_symbolic (n, (int *) Ap, (int *) Ai, Common) ;
    if (!Sym_new)
    {
        Common->status = KLU_OK ;
        return ;
    }
    Sym_new->nblocks  = nblocks ;
    Sym_new->maxblock = maxblock ;
    Sym_new->nzoff    = Sym_old->nzoff ;
    Sym_new->ordering = Sym_old->ordering ;
    Sym_new->do_btf   = Sym_old->do_btf ;
    Sym_new->symmetry = Sym_old->symmetry ;
    memcpy (Sym_new->R, Sym_old->R, (size_t) (nblocks + 1) * sizeof (int)) ;

    int *Pinv_old = (int *) malloc ((size_t) n * sizeof (int)) ;
    int *Cp       = (int *) malloc ((size_t) (maxblock + 1) * sizeof (int)) ;
    int *Ci       = (int *) malloc ((size_t) (nz + 1) * sizeof (int)) ;
    int *Pblk_std = (int *) malloc ((size_t) maxblock * sizeof (int)) ;
    int *Pblk_lf  = (int *) malloc ((size_t) maxblock * sizeof (int)) ;
    unsigned char *blk_nl = (unsigned char *) malloc ((size_t) maxblock) ;

    if (!Pinv_old || !Cp || !Ci || !Pblk_std || !Pblk_lf || !blk_nl)
    {
        free (Pinv_old) ; free (Cp) ; free (Ci) ;
        free (Pblk_std) ; free (Pblk_lf) ; free (blk_nl) ;
        klu_free_symbolic (&Sym_new, Common) ;
        Common->status = KLU_OK ;
        return ;
    }

    for (int k = 0 ; k < n ; k++)
        Pinv_old [Sym_old->P [k]] = k ;

    int any_changed = 0 ;
    double tot_lnz = 0.0, tot_flops = 0.0 ;

    for (int b = 0 ; b < nblocks ; b++)
    {
        int k1 = Sym_old->R [b], k2 = Sym_old->R [b + 1], nk = k2 - k1 ;
        if (nk <= 3)
        {
            for (int k = k1 ; k < k2 ; k++)
            {
                Sym_new->P [k] = Sym_old->P [k] ;
                Sym_new->Q [k] = Sym_old->Q [k] ;
            }
            Sym_new->Lnz [b] = Sym_old->Lnz [b] ;
            tot_lnz += (Sym_old->Lnz [b] > 0) ? Sym_old->Lnz [b] : (double) nk ;
            continue ;
        }

        int n_blk_nl = 0 ;
        for (int v = 0 ; v < nk ; v++)
        {
            unsigned char is_nl = (unsigned char) (tr->nl_col [Sym_old->Q [k1 + v]] |
                                                   tr->nl_row [Sym_old->P [k1 + v]]) ;
            blk_nl [v] = is_nl ;
            n_blk_nl += (int) is_nl ;
        }

        if (n_blk_nl == 0 || n_blk_nl == nk)
        {
            for (int k = k1 ; k < k2 ; k++)
            {
                Sym_new->P [k] = Sym_old->P [k] ;
                Sym_new->Q [k] = Sym_old->Q [k] ;
            }
            Sym_new->Lnz [b] = Sym_old->Lnz [b] ;
            tot_lnz += (Sym_old->Lnz [b] > 0) ? Sym_old->Lnz [b] : (double) nk ;
            continue ;
        }

        int pc = 0 ;
        for (int v = 0 ; v < nk ; v++)
        {
            Cp [v] = pc ;
            int oc = Sym_old->Q [k1 + v] ;
            for (int p = Ap [oc] ; p < Ap [oc + 1] ; p++)
            {
                int nr = Pinv_old [Ai [p]] ;
                if (nr >= k1 && nr < k2)
                    Ci [pc++] = nr - k1 ;
            }
        }
        Cp [nk] = pc ;

        double ainfo_std [AMD_INFO], ainfo_lf [AMD_INFO] ;
        klu_amd_nl_mask = NULL ;
        klu_amd_nl_bias = 0 ;
        int r_std = AMD_order (nk, Cp, Ci, Pblk_std, NULL, ainfo_std) ;

        klu_amd_nl_mask = blk_nl ;
        klu_amd_nl_bias = 6 ;
        int r_lf  = AMD_order (nk, Cp, Ci, Pblk_lf, NULL, ainfo_lf) ;
        klu_amd_nl_mask = NULL ;
        klu_amd_nl_bias = 0 ;

        double fl_std = (r_std >= AMD_OK) ? (2.0 * ainfo_std [AMD_NMULTSUBS_LU] + ainfo_std [AMD_NDIV]) : 1e30 ;
        double fl_lf  = (r_lf  >= AMD_OK) ? (2.0 * ainfo_lf  [AMD_NMULTSUBS_LU] + ainfo_lf  [AMD_NDIV]) : 1e30 ;

        if (r_lf >= AMD_OK && fl_lf <= 1.22 * fl_std + 256.0)
        {
            for (int v = 0 ; v < nk ; v++)
            {
                Sym_new->Q [k1 + v] = Sym_old->Q [k1 + Pblk_lf [v]] ;
                Sym_new->P [k1 + v] = Sym_old->P [k1 + Pblk_lf [v]] ;
            }
            Sym_new->Lnz [b] = (double) ((int) ainfo_lf [AMD_LNZ] + nk) ;
            tot_lnz   += Sym_new->Lnz [b] ;
            tot_flops += fl_lf ;
            any_changed = 1 ;
        }
        else
        {
            for (int k = k1 ; k < k2 ; k++)
            {
                Sym_new->P [k] = Sym_old->P [k] ;
                Sym_new->Q [k] = Sym_old->Q [k] ;
            }
            Sym_new->Lnz [b] = Sym_old->Lnz [b] ;
            tot_lnz   += (Sym_old->Lnz [b] > 0) ? Sym_old->Lnz [b] : (double) nk ;
            tot_flops += fl_std ;
        }
    }

    free (Pinv_old) ; free (Cp) ; free (Ci) ;
    free (Pblk_std) ; free (Pblk_lf) ; free (blk_nl) ;

    if (!any_changed)
    {
        klu_free_symbolic (&Sym_new, Common) ;
        Common->status = KLU_OK ;
        return ;
    }

    Sym_new->lnz       = (int) tot_lnz ;
    Sym_new->unz       = (int) tot_lnz ;
    Sym_new->est_flops = tot_flops ;

    int saved_status = Common->status ;
    klu_numeric *Num_new = klu_factor ((int *) Ap, (int *) Ai, (double *) Ax, Sym_new, Common) ;
    if (!Num_new || Common->status != KLU_OK)
    {
        if (Num_new) klu_free_numeric (&Num_new, Common) ;
        klu_free_symbolic (&Sym_new, Common) ;
        Common->status = saved_status ;
        return ;
    }

    if (g_jit_stats_en)
    {
        fprintf (stderr,
            "[KLU_LINFIRST] n=%d lin_cols=%d/%d (%.1f%%) est_flops=%.0f->%.0f\n",
            n, n_lin_cols, n, 100.0 * (double) n_lin_cols / (double) n,
            Sym_old->est_flops, Sym_new->est_flops) ;
    }

    klu_free_numeric (&km->KLUmatrixNumeric, Common) ;
    klu_free_symbolic (&km->KLUmatrixSymbolic, Common) ;
    km->KLUmatrixSymbolic = Sym_new ;
    km->KLUmatrixNumeric  = Num_new ;
    tr->tagged_numeric    = Num_new ;
    tr->reordered         = 1 ;
}

/* -------------------------------------------------------------------------- */
/* State Cleanup & Diagnostics                                                */
/* -------------------------------------------------------------------------- */

static void klu_jit_release_compiled (KluJitState *st)
{
    if (!st) return ;
#if defined(_WIN32)
    if (st->exec_mem && st->exec_bytes > 0)
        VirtualFree (st->exec_mem, 0, MEM_RELEASE) ;
#else
    if (st->exec_mem && st->exec_mem != MAP_FAILED && st->exec_bytes > 0)
        munmap (st->exec_mem, st->exec_bytes) ;
#endif
    st->exec_mem      = NULL ;
    st->exec_bytes    = 0 ;
    st->is_compiled   = 0 ;
    st->factor_all_fn = NULL ;
    st->sptrsv_fn     = NULL ;
    memset (st->unit_fn, 0, sizeof (st->unit_fn)) ;
    st->n_units       = 0 ;
    st->n_l0_units    = 0 ;
    memset (&st->l0_mask, 0, sizeof (st->l0_mask)) ;

    free (st->z_guard) ;           st->z_guard = NULL ; st->n_z_guard = 0 ;
    ng_aligned_free (st->lu_alloc) ; st->lu_alloc = NULL ; st->lu_val = NULL ; st->lu_val_f32 = NULL ; st->lu_len = 0 ;
    ng_aligned_free (st->col_scratch) ; st->col_scratch = NULL ;
    free (st->unit_of_az) ;        st->unit_of_az = NULL ;
    free (st->f_R) ;               st->f_R = NULL ;
    free (st->f_qinv) ;            st->f_qinv = NULL ;
    free (st->f_blk_of_col) ;      st->f_blk_of_col = NULL ;
    free (st->f_is_sing) ;         st->f_is_sing = NULL ;
    free (st->f_sing_az) ;         st->f_sing_az = NULL ;
    free (st->f_cols) ;            st->f_cols = NULL ;
    free (st->f_u_col_rows) ;      st->f_u_col_rows = NULL ;
    free (st->f_row_pool) ;        st->f_row_pool = NULL ;
    free (st->f_off_rows) ;        st->f_off_rows = NULL ;
    free (st->f_off_az) ;          st->f_off_az = NULL ;
    free (st->f_az_p) ;            st->f_az_p = NULL ;
    free (st->f_az_scat) ;         st->f_az_scat = NULL ;
    free (st->f_col_a_dirty) ;     st->f_col_a_dirty = NULL ;
    free (st->f_col_l_dirty) ;     st->f_col_l_dirty = NULL ;
    free (st->f_col_fdr) ;         st->f_col_fdr = NULL ;
    free (st->f_blk_first_dirty) ; st->f_blk_first_dirty = NULL ;
    free (st->f_dirty_blks) ;      st->f_dirty_blks = NULL ;
    free (st->f_dirty_l_cols) ;    st->f_dirty_l_cols = NULL ;
    free (st->f_lx_prev_f32) ;     st->f_lx_prev_f32 = NULL ;
    free (st->f_lx_prev_f64) ;     st->f_lx_prev_f64 = NULL ;
    free (st->f_off_rp) ;          st->f_off_rp = NULL ;
    free (st->f_off_slot) ;        st->f_off_slot = NULL ;
    free (st->f_off_col) ;         st->f_off_col = NULL ;
    free (st->f_l_rp) ;            st->f_l_rp = NULL ;
    free (st->f_l_csr) ;           st->f_l_csr = NULL ;
    free (st->f_u_rp) ;            st->f_u_rp = NULL ;
    free (st->f_u_slot) ;          st->f_u_slot = NULL ;
    free (st->f_u_col) ;           st->f_u_col = NULL ;
    st->f_lx_prev_valid = 0 ;
    st->has_flat_lu     = 0 ;
    st->has_flat_csc    = 0 ;
    st->has_flat_csr    = 0 ;

    free (st->off_sync) ;       st->off_sync = NULL ; st->n_off_sync = 0 ;
    free (st->blk_u_sync_off) ; st->blk_u_sync_off = NULL ;
    free (st->blk_u_sync) ;     st->blk_u_sync = NULL ;
    free (st->blk_l_sync_off) ; st->blk_l_sync_off = NULL ;
    free (st->blk_l_sync) ;     st->blk_l_sync = NULL ;
    st->cached_inv_rs_ptr = NULL ;
    st->az_prev_valid = 0 ;
    st->lu_unsynced   = 0 ;
}

static void klu_jit_destroy_state (KluJitState *st)
{
    if (!st) return ;
    if (g_jit_stats_en && (st->exec_bytes > 0 || st->has_flat_lu) &&
        (st->calls_ref_full + st->calls_ref_inc + st->calls_ref_zero + st->calls_solve) > 0)
    {
        fprintf (stderr,
            "[KLU_JIT_STATS] n=%d nblk=%d %s/%s L0=%d(%lldf) L1=%d(%lldf) | "
            "LU_nnz=%lld->%lld flops=%lld->%lld | "
            "code=%.1fKB compile=%.2fms | "
            "ref(full=%llu inc=%llu[L0skip=%llu,%.1f%%c,vcut=%llu,dsep=%llu] zero=%llu rejit=%llu fb=%llu) slv=%llu(ir=%llu)\n",
            st->n, st->nblocks,
            st->is_fp32 ? "FP32" : "FP64",
            st->has_flat_lu ? "FLAT_CSC" : (st->has_flat_csr ? "JIT+CSR" : "JIT"),
            st->n_layer0, st->l0_flops, st->n_layer1, st->l1_flops,
            st->orig_lu_nnz, st->act_lu_nnz, st->orig_flops, st->act_flops,
            (double) st->exec_bytes / 1024.0,
            st->compile_ms,
            st->calls_ref_full, st->calls_ref_inc, st->calls_l0_skipped,
            st->inc_cols_tot ? (100.0 * (double) st->inc_cols_run / (double) st->inc_cols_tot) : 0.0,
            st->calls_valcut, st->calls_delta_sep,
            st->calls_ref_zero, st->calls_guard_rejit, st->calls_sing_fb,
            st->calls_solve, st->calls_ir) ;
    }
    klu_jit_release_compiled (st) ;
    free (st->ever_nz) ;
    free (st->warmup_nl_az) ;
    free (st->warmup_prev_az) ;
    ng_aligned_free (st->x_buf) ;
    ng_aligned_free (st->x_buf_f32) ;
    ng_aligned_free (st->r_f64) ;
    ng_aligned_free (st->dx_f64) ;
    ng_aligned_free (st->r2_f64) ;
    ng_aligned_free (st->az_prev) ;
    ng_aligned_free (st->az_scale) ;
    ng_aligned_free (st->az_scaled) ;
    ng_aligned_free (st->az_scaled_f32) ;
    ng_aligned_free (st->cs_perm) ;
    free (st->p_in) ;
    free (st->q_out) ;
    free (st->p_rhs) ;
    free (st->q_rhs) ;
    free (st->rhs_zero_idx) ;
    ng_aligned_free (st) ;
}

void klu_jit_free (klu_numeric *Numeric)
{
    if (!Numeric) return ;
    KluJitState *victim = NULL ;
    klu_jit_spin_lock () ;
    for (int i = 0 ; i < KLU_JIT_SUB_RING ; i++)
        if (g_sub_ring [i] == Numeric) g_sub_ring [i] = NULL ;
    for (int i = 0 ; i < g_km_len ; i++)
        if (g_km_table [i]->tagged_numeric == Numeric) g_km_table [i]->tagged_numeric = NULL ;
    for (int i = 0 ; i < g_jit_len ; i++)
    {
        if (g_jit_table [i]->owner == Numeric)
        {
            victim = g_jit_table [i] ;
            g_jit_table [i] = g_jit_table [--g_jit_len] ;
            break ;
        }
    }
    klu_jit_spin_unlock () ;
    klu_jit_destroy_state (victim) ;
}

/* -------------------------------------------------------------------------- */
/* Sorting & Binary Search Helpers                                            */
/* -------------------------------------------------------------------------- */

typedef struct
{
    int row ;
    int orig_pos ;
} RowPosPair ;

static void sort_row_pos (RowPosPair *arr, int n)
{
    for (int i = 1 ; i < n ; i++)
    {
        RowPosPair v = arr [i] ;
        int j = i ;
        while (j > 0 && arr [j - 1].row > v.row)
        {
            arr [j] = arr [j - 1] ;
            j-- ;
        }
        arr [j] = v ;
    }
}

static void sort_sync_by_orig (KluSyncPair *arr, int n)
{
    for (int i = 1 ; i < n ; i++)
    {
        KluSyncPair v = arr [i] ;
        int j = i ;
        while (j > 0 && arr [j - 1].orig_pos > v.orig_pos)
        {
            arr [j] = arr [j - 1] ;
            j-- ;
        }
        arr [j] = v ;
    }
}

static inline int bsearch_int (const int *arr, int n, int key)
{
    int lo = 0, hi = n - 1 ;
    while (lo <= hi)
    {
        int mid = (lo + hi) >> 1 ;
        int v = arr [mid] ;
        if (v == key) return mid ;
        if (v < key) lo = mid + 1 ;
        else         hi = mid - 1 ;
    }
    return -1 ;
}

static inline int lower_bound_int (const int *arr, int n, int key)
{
    int lo = 0, hi = n ;
    while (lo < hi)
    {
        int mid = (lo + hi) >> 1 ;
        if (arr [mid] < key) lo = mid + 1 ;
        else                 hi = mid ;
    }
    return lo ;
}

/* -------------------------------------------------------------------------- */
/* AVX-512 / ARM64 NEON Contiguous Supernode + Alias-Free Sparse Scatter      */
/* -------------------------------------------------------------------------- */

KLU_JIT_AVX512_FMA
static inline void flat_scatter_f32
(
    float * restrict X,
    const int * restrict rows,
    const float * restrict lx,
    float mult,
    int len
)
{
    int p = 0 ;
#if defined(__x86_64__)
    if (len >= 8)
    {
        __m512 vm512 = _mm512_set1_ps (mult) ;
        while (p + 15 < len)
        {
            int r0 = rows [p] ;
            if (rows [p + 15] == r0 + 15)
            {
                do
                {
                    __m512 vx = _mm512_loadu_ps (X + r0) ;
                    __m512 vl = _mm512_loadu_ps (lx + p) ;
                    _mm512_storeu_ps (X + r0, _mm512_fnmadd_ps (vm512, vl, vx)) ;
                    p += 16 ;
                    if (p + 15 >= len) break ;
                    r0 = rows [p] ;
                } while (rows [p + 15] == r0 + 15) ;
                continue ;
            }
            if (rows [p + 7] == r0 + 7)
            {
                __m256 vm256 = _mm512_castps512_ps256 (vm512) ;
                __m256 vx = _mm256_loadu_ps (X + r0) ;
                __m256 vl = _mm256_loadu_ps (lx + p) ;
                _mm256_storeu_ps (X + r0, _mm256_fnmadd_ps (vm256, vl, vx)) ;
                p += 8 ;
                continue ;
            }
            int i0 = r0,           i1 = rows [p + 1], i2 = rows [p + 2], i3 = rows [p + 3] ;
            int i4 = rows [p + 4], i5 = rows [p + 5], i6 = rows [p + 6], i7 = rows [p + 7] ;
            float x0 = X [i0] - mult * lx [p],     x1 = X [i1] - mult * lx [p + 1] ;
            float x2 = X [i2] - mult * lx [p + 2], x3 = X [i3] - mult * lx [p + 3] ;
            float x4 = X [i4] - mult * lx [p + 4], x5 = X [i5] - mult * lx [p + 5] ;
            float x6 = X [i6] - mult * lx [p + 6], x7 = X [i7] - mult * lx [p + 7] ;
            X [i0] = x0 ; X [i1] = x1 ; X [i2] = x2 ; X [i3] = x3 ;
            X [i4] = x4 ; X [i5] = x5 ; X [i6] = x6 ; X [i7] = x7 ;
            p += 8 ;
        }
        if (p + 7 < len && rows [p + 7] == rows [p] + 7)
        {
            int r0 = rows [p] ;
            __m256 vm256 = _mm256_set1_ps (mult) ;
            __m256 vx = _mm256_loadu_ps (X + r0) ;
            __m256 vl = _mm256_loadu_ps (lx + p) ;
            _mm256_storeu_ps (X + r0, _mm256_fnmadd_ps (vm256, vl, vx)) ;
            p += 8 ;
        }
    }
    for ( ; p + 3 < len ; p += 4)
    {
        int i0 = rows [p], i1 = rows [p + 1], i2 = rows [p + 2], i3 = rows [p + 3] ;
        if (i3 == i0 + 3)
        {
            __m128 vm128 = _mm_set1_ps (mult) ;
            __m128 vx = _mm_loadu_ps (X + i0) ;
            __m128 vl = _mm_loadu_ps (lx + p) ;
            _mm_storeu_ps (X + i0, _mm_fnmadd_ps (vm128, vl, vx)) ;
        }
        else
        {
            float x0 = X [i0] - mult * lx [p],     x1 = X [i1] - mult * lx [p + 1] ;
            float x2 = X [i2] - mult * lx [p + 2], x3 = X [i3] - mult * lx [p + 3] ;
            X [i0] = x0 ; X [i1] = x1 ; X [i2] = x2 ; X [i3] = x3 ;
        }
    }
#elif defined(__aarch64__)
    if (len >= 4)
    {
        float32x4_t vm = vdupq_n_f32 (mult) ;
        while (p + 23 < len && rows [p + 23] == rows [p] + 23)
        {
            int r0 = rows [p] ;
            float32x4_t vx0 = vld1q_f32 (X + r0),      vl0 = vld1q_f32 (lx + p) ;
            float32x4_t vx1 = vld1q_f32 (X + r0 + 4),  vl1 = vld1q_f32 (lx + p + 4) ;
            float32x4_t vx2 = vld1q_f32 (X + r0 + 8),  vl2 = vld1q_f32 (lx + p + 8) ;
            float32x4_t vx3 = vld1q_f32 (X + r0 + 12), vl3 = vld1q_f32 (lx + p + 12) ;
            float32x4_t vx4 = vld1q_f32 (X + r0 + 16), vl4 = vld1q_f32 (lx + p + 16) ;
            float32x4_t vx5 = vld1q_f32 (X + r0 + 20), vl5 = vld1q_f32 (lx + p + 20) ;
            vst1q_f32 (X + r0,      vfmsq_f32 (vx0, vm, vl0)) ;
            vst1q_f32 (X + r0 + 4,  vfmsq_f32 (vx1, vm, vl1)) ;
            vst1q_f32 (X + r0 + 8,  vfmsq_f32 (vx2, vm, vl2)) ;
            vst1q_f32 (X + r0 + 12, vfmsq_f32 (vx3, vm, vl3)) ;
            vst1q_f32 (X + r0 + 16, vfmsq_f32 (vx4, vm, vl4)) ;
            vst1q_f32 (X + r0 + 20, vfmsq_f32 (vx5, vm, vl5)) ;
            p += 24 ;
        }
        while (p + 7 < len)
        {
            int r0 = rows [p] ;
            if (p + 23 < len && rows [p + 23] == r0 + 23)
            {
                do
                {
                    float32x4_t vx0 = vld1q_f32 (X + r0),      vl0 = vld1q_f32 (lx + p) ;
                    float32x4_t vx1 = vld1q_f32 (X + r0 + 4),  vl1 = vld1q_f32 (lx + p + 4) ;
                    float32x4_t vx2 = vld1q_f32 (X + r0 + 8),  vl2 = vld1q_f32 (lx + p + 8) ;
                    float32x4_t vx3 = vld1q_f32 (X + r0 + 12), vl3 = vld1q_f32 (lx + p + 12) ;
                    float32x4_t vx4 = vld1q_f32 (X + r0 + 16), vl4 = vld1q_f32 (lx + p + 16) ;
                    float32x4_t vx5 = vld1q_f32 (X + r0 + 20), vl5 = vld1q_f32 (lx + p + 20) ;
                    vst1q_f32 (X + r0,      vfmsq_f32 (vx0, vm, vl0)) ;
                    vst1q_f32 (X + r0 + 4,  vfmsq_f32 (vx1, vm, vl1)) ;
                    vst1q_f32 (X + r0 + 8,  vfmsq_f32 (vx2, vm, vl2)) ;
                    vst1q_f32 (X + r0 + 12, vfmsq_f32 (vx3, vm, vl3)) ;
                    vst1q_f32 (X + r0 + 16, vfmsq_f32 (vx4, vm, vl4)) ;
                    vst1q_f32 (X + r0 + 20, vfmsq_f32 (vx5, vm, vl5)) ;
                    p += 24 ;
                    if (p + 23 >= len) break ;
                    r0 = rows [p] ;
                } while (rows [p + 23] == r0 + 23) ;
                continue ;
            }
            if (p + 15 < len && rows [p + 15] == r0 + 15)
            {
                float32x4_t vx0 = vld1q_f32 (X + r0),      vl0 = vld1q_f32 (lx + p) ;
                float32x4_t vx1 = vld1q_f32 (X + r0 + 4),  vl1 = vld1q_f32 (lx + p + 4) ;
                float32x4_t vx2 = vld1q_f32 (X + r0 + 8),  vl2 = vld1q_f32 (lx + p + 8) ;
                float32x4_t vx3 = vld1q_f32 (X + r0 + 12), vl3 = vld1q_f32 (lx + p + 12) ;
                vst1q_f32 (X + r0,      vfmsq_f32 (vx0, vm, vl0)) ;
                vst1q_f32 (X + r0 + 4,  vfmsq_f32 (vx1, vm, vl1)) ;
                vst1q_f32 (X + r0 + 8,  vfmsq_f32 (vx2, vm, vl2)) ;
                vst1q_f32 (X + r0 + 12, vfmsq_f32 (vx3, vm, vl3)) ;
                p += 16 ;
                continue ;
            }
            if (rows [p + 7] == r0 + 7)
            {
                float32x4_t vx0 = vld1q_f32 (X + r0),     vl0 = vld1q_f32 (lx + p) ;
                float32x4_t vx1 = vld1q_f32 (X + r0 + 4), vl1 = vld1q_f32 (lx + p + 4) ;
                vst1q_f32 (X + r0,     vfmsq_f32 (vx0, vm, vl0)) ;
                vst1q_f32 (X + r0 + 4, vfmsq_f32 (vx1, vm, vl1)) ;
                p += 8 ;
                continue ;
            }
            if (rows [p + 3] == r0 + 3)
            {
                float32x4_t vx = vld1q_f32 (X + r0) ;
                float32x4_t vl = vld1q_f32 (lx + p) ;
                vst1q_f32 (X + r0, vfmsq_f32 (vx, vm, vl)) ;
                p += 4 ;
                continue ;
            }
            int i0 = r0,           i1 = rows [p + 1], i2 = rows [p + 2], i3 = rows [p + 3] ;
            int i4 = rows [p + 4], i5 = rows [p + 5], i6 = rows [p + 6], i7 = rows [p + 7] ;
            float x0 = X [i0] - mult * lx [p],     x1 = X [i1] - mult * lx [p + 1] ;
            float x2 = X [i2] - mult * lx [p + 2], x3 = X [i3] - mult * lx [p + 3] ;
            float x4 = X [i4] - mult * lx [p + 4], x5 = X [i5] - mult * lx [p + 5] ;
            float x6 = X [i6] - mult * lx [p + 6], x7 = X [i7] - mult * lx [p + 7] ;
            X [i0] = x0 ; X [i1] = x1 ; X [i2] = x2 ; X [i3] = x3 ;
            X [i4] = x4 ; X [i5] = x5 ; X [i6] = x6 ; X [i7] = x7 ;
            p += 8 ;
        }
        for ( ; p + 3 < len ; p += 4)
        {
            int i0 = rows [p], i1 = rows [p + 1], i2 = rows [p + 2], i3 = rows [p + 3] ;
            if (i3 == i0 + 3)
            {
                float32x4_t vx = vld1q_f32 (X + i0) ;
                float32x4_t vl = vld1q_f32 (lx + p) ;
                vst1q_f32 (X + i0, vfmsq_f32 (vx, vm, vl)) ;
            }
            else
            {
                float x0 = X [i0] - mult * lx [p],     x1 = X [i1] - mult * lx [p + 1] ;
                float x2 = X [i2] - mult * lx [p + 2], x3 = X [i3] - mult * lx [p + 3] ;
                X [i0] = x0 ; X [i1] = x1 ; X [i2] = x2 ; X [i3] = x3 ;
            }
        }
    }
#endif
    for ( ; p < len ; p++)
        X [rows [p]] -= mult * lx [p] ;
}

KLU_JIT_AVX512_FMA
static inline void flat_scatter_delta_f32
(
    float * restrict X,
    const int * restrict rows,
    const float * restrict lx_new,
    const float * restrict lx_old,
    float u_new,
    float u_old,
    int len
)
{
    int p = 0 ;
#if defined(__x86_64__)
    if (len >= 16)
    {
        __m512 vun = _mm512_set1_ps (u_new) ;
        __m512 vuo = _mm512_set1_ps (u_old) ;
        while (p + 15 < len && rows [p + 15] == rows [p] + 15)
        {
            int r0 = rows [p] ;
            __m512 vx  = _mm512_loadu_ps (X + r0) ;
            __m512 vln = _mm512_loadu_ps (lx_new + p) ;
            __m512 vlo = _mm512_loadu_ps (lx_old + p) ;
            __m512 vd  = _mm512_fmsub_ps (vun, vln, _mm512_mul_ps (vuo, vlo)) ;
            _mm512_storeu_ps (X + r0, _mm512_sub_ps (vx, vd)) ;
            p += 16 ;
        }
    }
#elif defined(__aarch64__)
    if (len >= 4)
    {
        float32x4_t vun = vdupq_n_f32 (u_new) ;
        float32x4_t vuo = vdupq_n_f32 (u_old) ;
        while (p + 23 < len && rows [p + 23] == rows [p] + 23)
        {
            int r0 = rows [p] ;
            float32x4_t vx0 = vld1q_f32 (X + r0),      vx1 = vld1q_f32 (X + r0 + 4) ;
            float32x4_t vx2 = vld1q_f32 (X + r0 + 8),  vx3 = vld1q_f32 (X + r0 + 12) ;
            float32x4_t vx4 = vld1q_f32 (X + r0 + 16), vx5 = vld1q_f32 (X + r0 + 20) ;
            float32x4_t vd0 = vfmsq_f32 (vmulq_f32 (vun, vld1q_f32 (lx_new + p)),      vuo, vld1q_f32 (lx_old + p)) ;
            float32x4_t vd1 = vfmsq_f32 (vmulq_f32 (vun, vld1q_f32 (lx_new + p + 4)),  vuo, vld1q_f32 (lx_old + p + 4)) ;
            float32x4_t vd2 = vfmsq_f32 (vmulq_f32 (vun, vld1q_f32 (lx_new + p + 8)),  vuo, vld1q_f32 (lx_old + p + 8)) ;
            float32x4_t vd3 = vfmsq_f32 (vmulq_f32 (vun, vld1q_f32 (lx_new + p + 12)), vuo, vld1q_f32 (lx_old + p + 12)) ;
            float32x4_t vd4 = vfmsq_f32 (vmulq_f32 (vun, vld1q_f32 (lx_new + p + 16)), vuo, vld1q_f32 (lx_old + p + 16)) ;
            float32x4_t vd5 = vfmsq_f32 (vmulq_f32 (vun, vld1q_f32 (lx_new + p + 20)), vuo, vld1q_f32 (lx_old + p + 20)) ;
            vst1q_f32 (X + r0,      vsubq_f32 (vx0, vd0)) ;
            vst1q_f32 (X + r0 + 4,  vsubq_f32 (vx1, vd1)) ;
            vst1q_f32 (X + r0 + 8,  vsubq_f32 (vx2, vd2)) ;
            vst1q_f32 (X + r0 + 12, vsubq_f32 (vx3, vd3)) ;
            vst1q_f32 (X + r0 + 16, vsubq_f32 (vx4, vd4)) ;
            vst1q_f32 (X + r0 + 20, vsubq_f32 (vx5, vd5)) ;
            p += 24 ;
        }
        if (p + 15 < len && rows [p + 15] == rows [p] + 15)
        {
            int r0 = rows [p] ;
            float32x4_t vx0 = vld1q_f32 (X + r0),      vx1 = vld1q_f32 (X + r0 + 4) ;
            float32x4_t vx2 = vld1q_f32 (X + r0 + 8),  vx3 = vld1q_f32 (X + r0 + 12) ;
            float32x4_t vd0 = vfmsq_f32 (vmulq_f32 (vun, vld1q_f32 (lx_new + p)),      vuo, vld1q_f32 (lx_old + p)) ;
            float32x4_t vd1 = vfmsq_f32 (vmulq_f32 (vun, vld1q_f32 (lx_new + p + 4)),  vuo, vld1q_f32 (lx_old + p + 4)) ;
            float32x4_t vd2 = vfmsq_f32 (vmulq_f32 (vun, vld1q_f32 (lx_new + p + 8)),  vuo, vld1q_f32 (lx_old + p + 8)) ;
            float32x4_t vd3 = vfmsq_f32 (vmulq_f32 (vun, vld1q_f32 (lx_new + p + 12)), vuo, vld1q_f32 (lx_old + p + 12)) ;
            vst1q_f32 (X + r0,      vsubq_f32 (vx0, vd0)) ;
            vst1q_f32 (X + r0 + 4,  vsubq_f32 (vx1, vd1)) ;
            vst1q_f32 (X + r0 + 8,  vsubq_f32 (vx2, vd2)) ;
            vst1q_f32 (X + r0 + 12, vsubq_f32 (vx3, vd3)) ;
            p += 16 ;
        }
        while (p + 7 < len && rows [p + 7] == rows [p] + 7)
        {
            int r0 = rows [p] ;
            float32x4_t vx0 = vld1q_f32 (X + r0),     vx1 = vld1q_f32 (X + r0 + 4) ;
            float32x4_t vd0 = vfmsq_f32 (vmulq_f32 (vun, vld1q_f32 (lx_new + p)),     vuo, vld1q_f32 (lx_old + p)) ;
            float32x4_t vd1 = vfmsq_f32 (vmulq_f32 (vun, vld1q_f32 (lx_new + p + 4)), vuo, vld1q_f32 (lx_old + p + 4)) ;
            vst1q_f32 (X + r0,     vsubq_f32 (vx0, vd0)) ;
            vst1q_f32 (X + r0 + 4, vsubq_f32 (vx1, vd1)) ;
            p += 8 ;
        }
        while (p + 3 < len && rows [p + 3] == rows [p] + 3)
        {
            int r0 = rows [p] ;
            float32x4_t vx  = vld1q_f32 (X + r0) ;
            float32x4_t vd  = vfmsq_f32 (vmulq_f32 (vun, vld1q_f32 (lx_new + p)), vuo, vld1q_f32 (lx_old + p)) ;
            vst1q_f32 (X + r0, vsubq_f32 (vx, vd)) ;
            p += 4 ;
        }
    }
#endif
    for ( ; p + 3 < len ; p += 4)
    {
        int i0 = rows [p], i1 = rows [p + 1], i2 = rows [p + 2], i3 = rows [p + 3] ;
        float x0 = X [i0] - (u_new * lx_new [p]     - u_old * lx_old [p]) ;
        float x1 = X [i1] - (u_new * lx_new [p + 1] - u_old * lx_old [p + 1]) ;
        float x2 = X [i2] - (u_new * lx_new [p + 2] - u_old * lx_old [p + 2]) ;
        float x3 = X [i3] - (u_new * lx_new [p + 3] - u_old * lx_old [p + 3]) ;
        X [i0] = x0 ; X [i1] = x1 ; X [i2] = x2 ; X [i3] = x3 ;
    }
    for ( ; p < len ; p++)
        X [rows [p]] -= (u_new * lx_new [p] - u_old * lx_old [p]) ;
}

KLU_JIT_AVX512_FMA
static inline void flat_scatter_f64
(
    double * restrict X,
    const int * restrict rows,
    const double * restrict lx,
    double mult,
    int len
)
{
    int p = 0 ;
#if defined(__x86_64__)
    if (len >= 8)
    {
        __m512d vm512 = _mm512_set1_pd (mult) ;
        while (p + 7 < len)
        {
            int r0 = rows [p] ;
            if (rows [p + 7] == r0 + 7)
            {
                do
                {
                    __m512d vx = _mm512_loadu_pd (X + r0) ;
                    __m512d vl = _mm512_loadu_pd (lx + p) ;
                    _mm512_storeu_pd (X + r0, _mm512_fnmadd_pd (vm512, vl, vx)) ;
                    p += 8 ;
                    if (p + 7 >= len) break ;
                    r0 = rows [p] ;
                } while (rows [p + 7] == r0 + 7) ;
                continue ;
            }
            int i0 = r0,           i1 = rows [p + 1], i2 = rows [p + 2], i3 = rows [p + 3] ;
            int i4 = rows [p + 4], i5 = rows [p + 5], i6 = rows [p + 6], i7 = rows [p + 7] ;
            double x0 = X [i0] - mult * lx [p],     x1 = X [i1] - mult * lx [p + 1] ;
            double x2 = X [i2] - mult * lx [p + 2], x3 = X [i3] - mult * lx [p + 3] ;
            double x4 = X [i4] - mult * lx [p + 4], x5 = X [i5] - mult * lx [p + 5] ;
            double x6 = X [i6] - mult * lx [p + 6], x7 = X [i7] - mult * lx [p + 7] ;
            X [i0] = x0 ; X [i1] = x1 ; X [i2] = x2 ; X [i3] = x3 ;
            X [i4] = x4 ; X [i5] = x5 ; X [i6] = x6 ; X [i7] = x7 ;
            p += 8 ;
        }
    }
    for ( ; p + 3 < len ; p += 4)
    {
        int i0 = rows [p], i1 = rows [p + 1], i2 = rows [p + 2], i3 = rows [p + 3] ;
        if (i3 == i0 + 3)
        {
            __m256d vm256 = _mm256_set1_pd (mult) ;
            __m256d vx = _mm256_loadu_pd (X + i0) ;
            __m256d vl = _mm256_loadu_pd (lx + p) ;
            _mm256_storeu_pd (X + i0, _mm256_fnmadd_pd (vm256, vl, vx)) ;
        }
        else
        {
            double x0 = X [i0] - mult * lx [p],     x1 = X [i1] - mult * lx [p + 1] ;
            double x2 = X [i2] - mult * lx [p + 2], x3 = X [i3] - mult * lx [p + 3] ;
            X [i0] = x0 ; X [i1] = x1 ; X [i2] = x2 ; X [i3] = x3 ;
        }
    }
#elif defined(__aarch64__)
    if (len >= 2)
    {
        float64x2_t vm = vdupq_n_f64 (mult) ;
        while (p + 11 < len && rows [p + 11] == rows [p] + 11)
        {
            int r0 = rows [p] ;
            float64x2_t vx0 = vld1q_f64 (X + r0),      vl0 = vld1q_f64 (lx + p) ;
            float64x2_t vx1 = vld1q_f64 (X + r0 + 2),  vl1 = vld1q_f64 (lx + p + 2) ;
            float64x2_t vx2 = vld1q_f64 (X + r0 + 4),  vl2 = vld1q_f64 (lx + p + 4) ;
            float64x2_t vx3 = vld1q_f64 (X + r0 + 6),  vl3 = vld1q_f64 (lx + p + 6) ;
            float64x2_t vx4 = vld1q_f64 (X + r0 + 8),  vl4 = vld1q_f64 (lx + p + 8) ;
            float64x2_t vx5 = vld1q_f64 (X + r0 + 10), vl5 = vld1q_f64 (lx + p + 10) ;
            vst1q_f64 (X + r0,      vfmsq_f64 (vx0, vm, vl0)) ;
            vst1q_f64 (X + r0 + 2,  vfmsq_f64 (vx1, vm, vl1)) ;
            vst1q_f64 (X + r0 + 4,  vfmsq_f64 (vx2, vm, vl2)) ;
            vst1q_f64 (X + r0 + 6,  vfmsq_f64 (vx3, vm, vl3)) ;
            vst1q_f64 (X + r0 + 8,  vfmsq_f64 (vx4, vm, vl4)) ;
            vst1q_f64 (X + r0 + 10, vfmsq_f64 (vx5, vm, vl5)) ;
            p += 12 ;
        }
        while (p + 7 < len)
        {
            int r0 = rows [p] ;
            if (p + 11 < len && rows [p + 11] == r0 + 11)
            {
                do
                {
                    float64x2_t vx0 = vld1q_f64 (X + r0),      vl0 = vld1q_f64 (lx + p) ;
                    float64x2_t vx1 = vld1q_f64 (X + r0 + 2),  vl1 = vld1q_f64 (lx + p + 2) ;
                    float64x2_t vx2 = vld1q_f64 (X + r0 + 4),  vl2 = vld1q_f64 (lx + p + 4) ;
                    float64x2_t vx3 = vld1q_f64 (X + r0 + 6),  vl3 = vld1q_f64 (lx + p + 6) ;
                    float64x2_t vx4 = vld1q_f64 (X + r0 + 8),  vl4 = vld1q_f64 (lx + p + 8) ;
                    float64x2_t vx5 = vld1q_f64 (X + r0 + 10), vl5 = vld1q_f64 (lx + p + 10) ;
                    vst1q_f64 (X + r0,      vfmsq_f64 (vx0, vm, vl0)) ;
                    vst1q_f64 (X + r0 + 2,  vfmsq_f64 (vx1, vm, vl1)) ;
                    vst1q_f64 (X + r0 + 4,  vfmsq_f64 (vx2, vm, vl2)) ;
                    vst1q_f64 (X + r0 + 6,  vfmsq_f64 (vx3, vm, vl3)) ;
                    vst1q_f64 (X + r0 + 8,  vfmsq_f64 (vx4, vm, vl4)) ;
                    vst1q_f64 (X + r0 + 10, vfmsq_f64 (vx5, vm, vl5)) ;
                    p += 12 ;
                    if (p + 11 >= len) break ;
                    r0 = rows [p] ;
                } while (rows [p + 11] == r0 + 11) ;
                continue ;
            }
            if (rows [p + 7] == r0 + 7)
            {
                float64x2_t vx0 = vld1q_f64 (X + r0),     vl0 = vld1q_f64 (lx + p) ;
                float64x2_t vx1 = vld1q_f64 (X + r0 + 2), vl1 = vld1q_f64 (lx + p + 2) ;
                float64x2_t vx2 = vld1q_f64 (X + r0 + 4), vl2 = vld1q_f64 (lx + p + 4) ;
                float64x2_t vx3 = vld1q_f64 (X + r0 + 6), vl3 = vld1q_f64 (lx + p + 6) ;
                vst1q_f64 (X + r0,     vfmsq_f64 (vx0, vm, vl0)) ;
                vst1q_f64 (X + r0 + 2, vfmsq_f64 (vx1, vm, vl1)) ;
                vst1q_f64 (X + r0 + 4, vfmsq_f64 (vx2, vm, vl2)) ;
                vst1q_f64 (X + r0 + 6, vfmsq_f64 (vx3, vm, vl3)) ;
                p += 8 ;
                continue ;
            }
            if (rows [p + 3] == r0 + 3)
            {
                float64x2_t vx0 = vld1q_f64 (X + r0),     vl0 = vld1q_f64 (lx + p) ;
                float64x2_t vx1 = vld1q_f64 (X + r0 + 2), vl1 = vld1q_f64 (lx + p + 2) ;
                vst1q_f64 (X + r0,     vfmsq_f64 (vx0, vm, vl0)) ;
                vst1q_f64 (X + r0 + 2, vfmsq_f64 (vx1, vm, vl1)) ;
                p += 4 ;
                continue ;
            }
            int i0 = r0,           i1 = rows [p + 1], i2 = rows [p + 2], i3 = rows [p + 3] ;
            int i4 = rows [p + 4], i5 = rows [p + 5], i6 = rows [p + 6], i7 = rows [p + 7] ;
            double x0 = X [i0] - mult * lx [p],     x1 = X [i1] - mult * lx [p + 1] ;
            double x2 = X [i2] - mult * lx [p + 2], x3 = X [i3] - mult * lx [p + 3] ;
            double x4 = X [i4] - mult * lx [p + 4], x5 = X [i5] - mult * lx [p + 5] ;
            double x6 = X [i6] - mult * lx [p + 6], x7 = X [i7] - mult * lx [p + 7] ;
            X [i0] = x0 ; X [i1] = x1 ; X [i2] = x2 ; X [i3] = x3 ;
            X [i4] = x4 ; X [i5] = x5 ; X [i6] = x6 ; X [i7] = x7 ;
            p += 8 ;
        }
        while (p + 3 < len)
        {
            int r0 = rows [p] ;
            if (rows [p + 3] == r0 + 3)
            {
                float64x2_t vx0 = vld1q_f64 (X + r0),     vl0 = vld1q_f64 (lx + p) ;
                float64x2_t vx1 = vld1q_f64 (X + r0 + 2), vl1 = vld1q_f64 (lx + p + 2) ;
                vst1q_f64 (X + r0,     vfmsq_f64 (vx0, vm, vl0)) ;
                vst1q_f64 (X + r0 + 2, vfmsq_f64 (vx1, vm, vl1)) ;
            }
            else
            {
                int i0 = r0, i1 = rows [p + 1], i2 = rows [p + 2], i3 = rows [p + 3] ;
                double x0 = X [i0] - mult * lx [p],     x1 = X [i1] - mult * lx [p + 1] ;
                double x2 = X [i2] - mult * lx [p + 2], x3 = X [i3] - mult * lx [p + 3] ;
                X [i0] = x0 ; X [i1] = x1 ; X [i2] = x2 ; X [i3] = x3 ;
            }
            p += 4 ;
        }
        if (p + 1 < len && rows [p + 1] == rows [p] + 1)
        {
            int r0 = rows [p] ;
            float64x2_t vx = vld1q_f64 (X + r0) ;
            float64x2_t vl = vld1q_f64 (lx + p) ;
            vst1q_f64 (X + r0, vfmsq_f64 (vx, vm, vl)) ;
            p += 2 ;
        }
    }
#endif
    for ( ; p < len ; p++)
        X [rows [p]] -= mult * lx [p] ;
}

KLU_JIT_AVX512_FMA
static inline void flat_scatter_delta_f64
(
    double * restrict X,
    const int * restrict rows,
    const double * restrict lx_new,
    const double * restrict lx_old,
    double u_new,
    double u_old,
    int len
)
{
    int p = 0 ;
#if defined(__x86_64__)
    if (len >= 8)
    {
        __m512d vun = _mm512_set1_pd (u_new) ;
        __m512d vuo = _mm512_set1_pd (u_old) ;
        while (p + 7 < len && rows [p + 7] == rows [p] + 7)
        {
            int r0 = rows [p] ;
            __m512d vx  = _mm512_loadu_pd (X + r0) ;
            __m512d vln = _mm512_loadu_pd (lx_new + p) ;
            __m512d vlo = _mm512_loadu_pd (lx_old + p) ;
            __m512d vd  = _mm512_fmsub_pd (vun, vln, _mm512_mul_pd (vuo, vlo)) ;
            _mm512_storeu_pd (X + r0, _mm512_sub_pd (vx, vd)) ;
            p += 8 ;
        }
    }
#elif defined(__aarch64__)
    if (len >= 2)
    {
        float64x2_t vun = vdupq_n_f64 (u_new) ;
        float64x2_t vuo = vdupq_n_f64 (u_old) ;
        while (p + 11 < len && rows [p + 11] == rows [p] + 11)
        {
            int r0 = rows [p] ;
            float64x2_t vx0 = vld1q_f64 (X + r0),      vx1 = vld1q_f64 (X + r0 + 2) ;
            float64x2_t vx2 = vld1q_f64 (X + r0 + 4),  vx3 = vld1q_f64 (X + r0 + 6) ;
            float64x2_t vx4 = vld1q_f64 (X + r0 + 8),  vx5 = vld1q_f64 (X + r0 + 10) ;
            float64x2_t vd0 = vfmsq_f64 (vmulq_f64 (vun, vld1q_f64 (lx_new + p)),      vuo, vld1q_f64 (lx_old + p)) ;
            float64x2_t vd1 = vfmsq_f64 (vmulq_f64 (vun, vld1q_f64 (lx_new + p + 2)),  vuo, vld1q_f64 (lx_old + p + 2)) ;
            float64x2_t vd2 = vfmsq_f64 (vmulq_f64 (vun, vld1q_f64 (lx_new + p + 4)),  vuo, vld1q_f64 (lx_old + p + 4)) ;
            float64x2_t vd3 = vfmsq_f64 (vmulq_f64 (vun, vld1q_f64 (lx_new + p + 6)),  vuo, vld1q_f64 (lx_old + p + 6)) ;
            float64x2_t vd4 = vfmsq_f64 (vmulq_f64 (vun, vld1q_f64 (lx_new + p + 8)),  vuo, vld1q_f64 (lx_old + p + 8)) ;
            float64x2_t vd5 = vfmsq_f64 (vmulq_f64 (vun, vld1q_f64 (lx_new + p + 10)), vuo, vld1q_f64 (lx_old + p + 10)) ;
            vst1q_f64 (X + r0,      vsubq_f64 (vx0, vd0)) ;
            vst1q_f64 (X + r0 + 2,  vsubq_f64 (vx1, vd1)) ;
            vst1q_f64 (X + r0 + 4,  vsubq_f64 (vx2, vd2)) ;
            vst1q_f64 (X + r0 + 6,  vsubq_f64 (vx3, vd3)) ;
            vst1q_f64 (X + r0 + 8,  vsubq_f64 (vx4, vd4)) ;
            vst1q_f64 (X + r0 + 10, vsubq_f64 (vx5, vd5)) ;
            p += 12 ;
        }
        if (p + 7 < len && rows [p + 7] == rows [p] + 7)
        {
            int r0 = rows [p] ;
            float64x2_t vx0 = vld1q_f64 (X + r0),     vx1 = vld1q_f64 (X + r0 + 2) ;
            float64x2_t vx2 = vld1q_f64 (X + r0 + 4), vx3 = vld1q_f64 (X + r0 + 6) ;
            float64x2_t vd0 = vfmsq_f64 (vmulq_f64 (vun, vld1q_f64 (lx_new + p)),     vuo, vld1q_f64 (lx_old + p)) ;
            float64x2_t vd1 = vfmsq_f64 (vmulq_f64 (vun, vld1q_f64 (lx_new + p + 2)), vuo, vld1q_f64 (lx_old + p + 2)) ;
            float64x2_t vd2 = vfmsq_f64 (vmulq_f64 (vun, vld1q_f64 (lx_new + p + 4)), vuo, vld1q_f64 (lx_old + p + 4)) ;
            float64x2_t vd3 = vfmsq_f64 (vmulq_f64 (vun, vld1q_f64 (lx_new + p + 6)), vuo, vld1q_f64 (lx_old + p + 6)) ;
            vst1q_f64 (X + r0,     vsubq_f64 (vx0, vd0)) ;
            vst1q_f64 (X + r0 + 2, vsubq_f64 (vx1, vd1)) ;
            vst1q_f64 (X + r0 + 4, vsubq_f64 (vx2, vd2)) ;
            vst1q_f64 (X + r0 + 6, vsubq_f64 (vx3, vd3)) ;
            p += 8 ;
        }
        while (p + 3 < len && rows [p + 3] == rows [p] + 3)
        {
            int r0 = rows [p] ;
            float64x2_t vx0 = vld1q_f64 (X + r0),     vx1 = vld1q_f64 (X + r0 + 2) ;
            float64x2_t vd0 = vfmsq_f64 (vmulq_f64 (vun, vld1q_f64 (lx_new + p)),     vuo, vld1q_f64 (lx_old + p)) ;
            float64x2_t vd1 = vfmsq_f64 (vmulq_f64 (vun, vld1q_f64 (lx_new + p + 2)), vuo, vld1q_f64 (lx_old + p + 2)) ;
            vst1q_f64 (X + r0,     vsubq_f64 (vx0, vd0)) ;
            vst1q_f64 (X + r0 + 2, vsubq_f64 (vx1, vd1)) ;
            p += 4 ;
        }
        while (p + 1 < len && rows [p + 1] == rows [p] + 1)
        {
            int r0 = rows [p] ;
            float64x2_t vx  = vld1q_f64 (X + r0) ;
            float64x2_t vd  = vfmsq_f64 (vmulq_f64 (vun, vld1q_f64 (lx_new + p)), vuo, vld1q_f64 (lx_old + p)) ;
            vst1q_f64 (X + r0, vsubq_f64 (vx, vd)) ;
            p += 2 ;
        }
    }
#endif
    for ( ; p + 3 < len ; p += 4)
    {
        int i0 = rows [p], i1 = rows [p + 1], i2 = rows [p + 2], i3 = rows [p + 3] ;
        double x0 = X [i0] - (u_new * lx_new [p]     - u_old * lx_old [p]) ;
        double x1 = X [i1] - (u_new * lx_new [p + 1] - u_old * lx_old [p + 1]) ;
        double x2 = X [i2] - (u_new * lx_new [p + 2] - u_old * lx_old [p + 2]) ;
        double x3 = X [i3] - (u_new * lx_new [p + 3] - u_old * lx_old [p + 3]) ;
        X [i0] = x0 ; X [i1] = x1 ; X [i2] = x2 ; X [i3] = x3 ;
    }
    for ( ; p < len ; p++)
        X [rows [p]] -= (u_new * lx_new [p] - u_old * lx_old [p]) ;
}

/* -------------------------------------------------------------------------- */
/* L1i-Resident Contiguous-CSC AVX-512/NEON Full & Incremental Flat-LU        */
/* -------------------------------------------------------------------------- */

KLU_JIT_AVX512_FMA
static uint64_t klu_jit_flat_lu_full_f32 (KluJitState *st)
{
    float * restrict lv               = st->lu_val_f32 ;
    const float * restrict azs        = st->az_scaled_f32 ;
    float * restrict X                = (float *) st->col_scratch + 32 ;
    const int * restrict R            = st->f_R ;
    const JitColMeta * restrict cm    = st->f_cols ;
    const int * restrict u_rows_a     = st->f_u_col_rows ;
    const int * restrict l_pool       = st->f_row_pool ;
    const int * restrict off_az       = st->f_off_az ;
    const int * restrict az_p         = st->f_az_p ;
    const KluSyncPair * restrict az_s = st->f_az_scat ;
    const int32_t * restrict sing_az  = st->f_sing_az ;
    uint64_t bad = 0ULL ;

    for (int k = 0 ; k < st->n ; k++)
    {
        int olen = cm [k].off_len ;
        if (olen > 0)
        {
            const int * restrict oaz = off_az + cm [k].off_col_off ;
            float * restrict ox      = lv     + cm [k].off_slot ;
            for (int m = 0 ; m < olen ; m++)
                ox [m] = azs [oaz [m]] ;
        }
    }

    for (int b = 0 ; b < st->nblocks ; b++)
    {
        int k1 = R [b], k2 = R [b + 1], nk = k2 - k1 ;
        if (nk == 1)
        {
            int az_idx = sing_az [k1] ;
            float inv = 1.0f / azs [az_idx] ;
            if (__builtin_expect (!(inv - inv == 0.0f), 0)) bad = 1ULL ;
            lv [k1] = inv ;
            continue ;
        }
        for (int kl = 0 ; kl < nk ; kl++)
        {
            int kg = k1 + kl ;
            for (int p = az_p [kg], p1 = az_p [kg + 1] ; p < p1 ; p++)
                X [az_s [p].orig_pos] = azs [az_s [p].lu_slot] ;

            const int * restrict u_rows = u_rows_a + cm [kg].u_col_off ;
            float * restrict ux         = lv       + cm [kg].u_slot ;
            int ulen = cm [kg].u_len ;
            for (int up = 0 ; up < ulen ; up++)
            {
                int jl = u_rows [up] ;
                float ujk = X [jl] ;
                X [jl] = 0.0f ;
                ux [up] = ujk ;
                if (ujk == 0.0f) continue ;
                int jg = k1 + jl ;
                flat_scatter_f32 (X, l_pool + cm [jg].l_list_off,
                                  lv + cm [jg].l_slot, ujk, cm [jg].l_len) ;
            }

            float ukk = X [kl] ;
            X [kl] = 0.0f ;
            float inv_u = 1.0f / ukk ;
            if (__builtin_expect (!(inv_u - inv_u == 0.0f), 0)) bad = 1ULL ;
            lv [kg] = inv_u ;

            int llen = cm [kg].l_len ;
            const int * restrict l_rows = l_pool + cm [kg].l_list_off ;
            float * restrict lx         = lv     + cm [kg].l_slot ;
            int lp = 0 ;
#if defined(__x86_64__)
            if (llen >= 16)
            {
                __m512 vinv = _mm512_set1_ps (inv_u) ;
                __m512 vzero = _mm512_setzero_ps () ;
                while (lp + 15 < llen && l_rows [lp + 15] == l_rows [lp] + 15)
                {
                    int r0 = l_rows [lp] ;
                    __m512 vx = _mm512_loadu_ps (X + r0) ;
                    _mm512_storeu_ps (X + r0, vzero) ;
                    _mm512_storeu_ps (lx + lp, _mm512_mul_ps (vx, vinv)) ;
                    lp += 16 ;
                }
            }
#elif defined(__aarch64__)
            if (llen >= 4)
            {
                float32x4_t vinv  = vdupq_n_f32 (inv_u) ;
                float32x4_t vzero = vdupq_n_f32 (0.0f) ;
                while (lp + 23 < llen && l_rows [lp + 23] == l_rows [lp] + 23)
                {
                    int r0 = l_rows [lp] ;
                    float32x4_t vx0 = vld1q_f32 (X + r0),      vx1 = vld1q_f32 (X + r0 + 4) ;
                    float32x4_t vx2 = vld1q_f32 (X + r0 + 8),  vx3 = vld1q_f32 (X + r0 + 12) ;
                    float32x4_t vx4 = vld1q_f32 (X + r0 + 16), vx5 = vld1q_f32 (X + r0 + 20) ;
                    vst1q_f32 (X + r0,      vzero) ; vst1q_f32 (X + r0 + 4,  vzero) ;
                    vst1q_f32 (X + r0 + 8,  vzero) ; vst1q_f32 (X + r0 + 12, vzero) ;
                    vst1q_f32 (X + r0 + 16, vzero) ; vst1q_f32 (X + r0 + 20, vzero) ;
                    vst1q_f32 (lx + lp,      vmulq_f32 (vx0, vinv)) ;
                    vst1q_f32 (lx + lp + 4,  vmulq_f32 (vx1, vinv)) ;
                    vst1q_f32 (lx + lp + 8,  vmulq_f32 (vx2, vinv)) ;
                    vst1q_f32 (lx + lp + 12, vmulq_f32 (vx3, vinv)) ;
                    vst1q_f32 (lx + lp + 16, vmulq_f32 (vx4, vinv)) ;
                    vst1q_f32 (lx + lp + 20, vmulq_f32 (vx5, vinv)) ;
                    lp += 24 ;
                }
                if (lp + 15 < llen && l_rows [lp + 15] == l_rows [lp] + 15)
                {
                    int r0 = l_rows [lp] ;
                    float32x4_t vx0 = vld1q_f32 (X + r0),     vx1 = vld1q_f32 (X + r0 + 4) ;
                    float32x4_t vx2 = vld1q_f32 (X + r0 + 8), vx3 = vld1q_f32 (X + r0 + 12) ;
                    vst1q_f32 (X + r0,     vzero) ; vst1q_f32 (X + r0 + 4,  vzero) ;
                    vst1q_f32 (X + r0 + 8, vzero) ; vst1q_f32 (X + r0 + 12, vzero) ;
                    vst1q_f32 (lx + lp,      vmulq_f32 (vx0, vinv)) ;
                    vst1q_f32 (lx + lp + 4,  vmulq_f32 (vx1, vinv)) ;
                    vst1q_f32 (lx + lp + 8,  vmulq_f32 (vx2, vinv)) ;
                    vst1q_f32 (lx + lp + 12, vmulq_f32 (vx3, vinv)) ;
                    lp += 16 ;
                }
                while (lp + 7 < llen && l_rows [lp + 7] == l_rows [lp] + 7)
                {
                    int r0 = l_rows [lp] ;
                    float32x4_t vx0 = vld1q_f32 (X + r0), vx1 = vld1q_f32 (X + r0 + 4) ;
                    vst1q_f32 (X + r0, vzero) ; vst1q_f32 (X + r0 + 4, vzero) ;
                    vst1q_f32 (lx + lp,     vmulq_f32 (vx0, vinv)) ;
                    vst1q_f32 (lx + lp + 4, vmulq_f32 (vx1, vinv)) ;
                    lp += 8 ;
                }
                while (lp + 3 < llen && l_rows [lp + 3] == l_rows [lp] + 3)
                {
                    int r0 = l_rows [lp] ;
                    float32x4_t vx = vld1q_f32 (X + r0) ;
                    vst1q_f32 (X + r0, vzero) ;
                    vst1q_f32 (lx + lp, vmulq_f32 (vx, vinv)) ;
                    lp += 4 ;
                }
            }
#endif
            for ( ; lp < llen ; lp++)
            {
                int rl = l_rows [lp] ;
                float v = X [rl] ;
                X [rl] = 0.0f ;
                lx [lp] = v * inv_u ;
            }
        }
    }

    if (bad == 0ULL && st->f_lx_prev_f32)
    {
        if (st->f_pool_len > 0)
            memcpy (st->f_lx_prev_f32, lv + st->n, st->f_pool_len * sizeof (float)) ;
        st->f_lx_prev_valid = 1 ;
    }
    return bad ;
}

KLU_JIT_AVX512_FMA
static uint64_t klu_jit_flat_lu_full_f64 (KluJitState *st)
{
    double * restrict lv              = st->lu_val ;
    const double * restrict azs       = st->az_scaled ;
    double * restrict X               = (double *) st->col_scratch + 16 ;
    const int * restrict R            = st->f_R ;
    const JitColMeta * restrict cm    = st->f_cols ;
    const int * restrict u_rows_a     = st->f_u_col_rows ;
    const int * restrict l_pool       = st->f_row_pool ;
    const int * restrict off_az       = st->f_off_az ;
    const int * restrict az_p         = st->f_az_p ;
    const KluSyncPair * restrict az_s = st->f_az_scat ;
    const int32_t * restrict sing_az  = st->f_sing_az ;
    uint64_t bad = 0ULL ;

    for (int k = 0 ; k < st->n ; k++)
    {
        int olen = cm [k].off_len ;
        if (olen > 0)
        {
            const int * restrict oaz = off_az + cm [k].off_col_off ;
            double * restrict ox     = lv     + cm [k].off_slot ;
            for (int m = 0 ; m < olen ; m++)
                ox [m] = azs [oaz [m]] ;
        }
    }

    for (int b = 0 ; b < st->nblocks ; b++)
    {
        int k1 = R [b], k2 = R [b + 1], nk = k2 - k1 ;
        if (nk == 1)
        {
            int az_idx = sing_az [k1] ;
            double inv = 1.0 / azs [az_idx] ;
            if (__builtin_expect (!(inv - inv == 0.0), 0)) bad = 1ULL ;
            lv [k1] = inv ;
            continue ;
        }
        for (int kl = 0 ; kl < nk ; kl++)
        {
            int kg = k1 + kl ;
            for (int p = az_p [kg], p1 = az_p [kg + 1] ; p < p1 ; p++)
                X [az_s [p].orig_pos] = azs [az_s [p].lu_slot] ;

            const int * restrict u_rows = u_rows_a + cm [kg].u_col_off ;
            double * restrict ux        = lv       + cm [kg].u_slot ;
            int ulen = cm [kg].u_len ;
            for (int up = 0 ; up < ulen ; up++)
            {
                int jl = u_rows [up] ;
                double ujk = X [jl] ;
                X [jl] = 0.0 ;
                ux [up] = ujk ;
                if (ujk == 0.0) continue ;
                int jg = k1 + jl ;
                flat_scatter_f64 (X, l_pool + cm [jg].l_list_off,
                                  lv + cm [jg].l_slot, ujk, cm [jg].l_len) ;
            }

            double ukk = X [kl] ;
            X [kl] = 0.0 ;
            double inv_u = 1.0 / ukk ;
            if (__builtin_expect (!(inv_u - inv_u == 0.0), 0)) bad = 1ULL ;
            lv [kg] = inv_u ;

            int llen = cm [kg].l_len ;
            const int * restrict l_rows = l_pool + cm [kg].l_list_off ;
            double * restrict lx        = lv     + cm [kg].l_slot ;
            int lp = 0 ;
#if defined(__x86_64__)
            if (llen >= 8)
            {
                __m512d vinv = _mm512_set1_pd (inv_u) ;
                __m512d vzero = _mm512_setzero_pd () ;
                while (lp + 7 < llen && l_rows [lp + 7] == l_rows [lp] + 7)
                {
                    int r0 = l_rows [lp] ;
                    __m512d vx = _mm512_loadu_pd (X + r0) ;
                    _mm512_storeu_pd (X + r0, vzero) ;
                    _mm512_storeu_pd (lx + lp, _mm512_mul_pd (vx, vinv)) ;
                    lp += 8 ;
                }
            }
#elif defined(__aarch64__)
            if (llen >= 2)
            {
                float64x2_t vinv  = vdupq_n_f64 (inv_u) ;
                float64x2_t vzero = vdupq_n_f64 (0.0) ;
                while (lp + 11 < llen && l_rows [lp + 11] == l_rows [lp] + 11)
                {
                    int r0 = l_rows [lp] ;
                    float64x2_t vx0 = vld1q_f64 (X + r0),      vx1 = vld1q_f64 (X + r0 + 2) ;
                    float64x2_t vx2 = vld1q_f64 (X + r0 + 4),  vx3 = vld1q_f64 (X + r0 + 6) ;
                    float64x2_t vx4 = vld1q_f64 (X + r0 + 8),  vx5 = vld1q_f64 (X + r0 + 10) ;
                    vst1q_f64 (X + r0,      vzero) ; vst1q_f64 (X + r0 + 2,  vzero) ;
                    vst1q_f64 (X + r0 + 4,  vzero) ; vst1q_f64 (X + r0 + 6,  vzero) ;
                    vst1q_f64 (X + r0 + 8,  vzero) ; vst1q_f64 (X + r0 + 10, vzero) ;
                    vst1q_f64 (lx + lp,      vmulq_f64 (vx0, vinv)) ;
                    vst1q_f64 (lx + lp + 2,  vmulq_f64 (vx1, vinv)) ;
                    vst1q_f64 (lx + lp + 4,  vmulq_f64 (vx2, vinv)) ;
                    vst1q_f64 (lx + lp + 6,  vmulq_f64 (vx3, vinv)) ;
                    vst1q_f64 (lx + lp + 8,  vmulq_f64 (vx4, vinv)) ;
                    vst1q_f64 (lx + lp + 10, vmulq_f64 (vx5, vinv)) ;
                    lp += 12 ;
                }
                if (lp + 7 < llen && l_rows [lp + 7] == l_rows [lp] + 7)
                {
                    int r0 = l_rows [lp] ;
                    float64x2_t vx0 = vld1q_f64 (X + r0),     vx1 = vld1q_f64 (X + r0 + 2) ;
                    float64x2_t vx2 = vld1q_f64 (X + r0 + 4), vx3 = vld1q_f64 (X + r0 + 6) ;
                    vst1q_f64 (X + r0,     vzero) ; vst1q_f64 (X + r0 + 2, vzero) ;
                    vst1q_f64 (X + r0 + 4, vzero) ; vst1q_f64 (X + r0 + 6, vzero) ;
                    vst1q_f64 (lx + lp,     vmulq_f64 (vx0, vinv)) ;
                    vst1q_f64 (lx + lp + 2, vmulq_f64 (vx1, vinv)) ;
                    vst1q_f64 (lx + lp + 4, vmulq_f64 (vx2, vinv)) ;
                    vst1q_f64 (lx + lp + 6, vmulq_f64 (vx3, vinv)) ;
                    lp += 8 ;
                }
                while (lp + 3 < llen && l_rows [lp + 3] == l_rows [lp] + 3)
                {
                    int r0 = l_rows [lp] ;
                    float64x2_t vx0 = vld1q_f64 (X + r0), vx1 = vld1q_f64 (X + r0 + 2) ;
                    vst1q_f64 (X + r0, vzero) ; vst1q_f64 (X + r0 + 2, vzero) ;
                    vst1q_f64 (lx + lp,     vmulq_f64 (vx0, vinv)) ;
                    vst1q_f64 (lx + lp + 2, vmulq_f64 (vx1, vinv)) ;
                    lp += 4 ;
                }
                while (lp + 1 < llen && l_rows [lp + 1] == l_rows [lp] + 1)
                {
                    int r0 = l_rows [lp] ;
                    float64x2_t vx = vld1q_f64 (X + r0) ;
                    vst1q_f64 (X + r0, vzero) ;
                    vst1q_f64 (lx + lp, vmulq_f64 (vx, vinv)) ;
                    lp += 2 ;
                }
            }
#endif
            for ( ; lp < llen ; lp++)
            {
                int rl = l_rows [lp] ;
                double v = X [rl] ;
                X [rl] = 0.0 ;
                lx [lp] = v * inv_u ;
            }
        }
    }

    if (bad == 0ULL && st->f_lx_prev_f64)
    {
        if (st->f_pool_len > 0)
            memcpy (st->f_lx_prev_f64, lv + st->n, st->f_pool_len * sizeof (double)) ;
        st->f_lx_prev_valid = 1 ;
    }
    return bad ;
}

/* Per-column incremental refactor for Contiguous-CSC Flat-LU (FP32) */
KLU_JIT_AVX512_FMA
static uint64_t klu_jit_flat_lu_inc_f32
(
    KluJitState *st,
    const int *Ap,
    const double *Az,
    double az_rel,
    float lx_rel,
    float lx_abs
)
{
    const int n                       = st->n ;
    float * restrict lv               = st->lu_val_f32 ;
    double * restrict az_prev         = st->az_prev ;
    const double * restrict az_scale  = st->az_scale ;
    float * restrict azs              = st->az_scaled_f32 ;
    const int * restrict qinv         = st->f_qinv ;
    const int * restrict blk_of       = st->f_blk_of_col ;
    const uint8_t * restrict is_sing  = st->f_is_sing ;
    const int32_t * restrict sing_az  = st->f_sing_az ;
    const JitColMeta * restrict cm    = st->f_cols ;
    const int * restrict off_az       = st->f_off_az ;
    const int * restrict az_p         = st->f_az_p ;
    const KluSyncPair * restrict az_s = st->f_az_scat ;
    uint8_t * restrict col_a_dirty    = st->f_col_a_dirty ;
    uint8_t * restrict col_l_dirty    = st->f_col_l_dirty ;
    int32_t * restrict col_fdr        = st->f_col_fdr ;
    int32_t * restrict blk_fdirty     = st->f_blk_first_dirty ;
    int32_t * restrict dirty_blks     = st->f_dirty_blks ;
    int32_t * restrict dirty_l_cols   = st->f_dirty_l_cols ;
    float * restrict lx_prev          = st->f_lx_prev_f32 ;
    int use_valcut                    = (lx_rel > 0.0f && lx_prev != NULL && st->f_lx_prev_valid) ? 1 : 0 ;

    const uint64_t * restrict az_u64  = (const uint64_t *) Az ;
    uint64_t * restrict prev_u64      = (uint64_t *) az_prev ;
    int n_dirty_blks = 0 ;
    int n_a_dirty    = 0 ;
    int any_off_or_sing = 0 ;
    uint64_t bad = 0ULL ;

    /* 1. CSC Column Dirty Scan + Direct Off Copy + Direct Singleton Inversion */
    for (int oldcol = 0 ; oldcol < n ; oldcol++)
    {
        int p0 = Ap [oldcol], p1 = Ap [oldcol + 1] ;
        uint64_t diff = 0ULL ;
        for (int p = p0 ; p < p1 ; p++)
            diff |= (az_u64 [p] ^ prev_u64 [p]) ;
        if (diff == 0ULL) continue ;

        if (az_rel > 0.0)
        {
            int sig = 0 ;
            for (int p = p0 ; p < p1 ; p++)
            {
                if (az_u64 [p] == prev_u64 [p]) continue ;
                double c = Az [p], o = az_prev [p] ;
                if (!(fabs (c - o) <= az_rel * fabs (o))) { sig = 1 ; break ; }
            }
            if (!sig) continue ;
        }

        for (int p = p0 ; p < p1 ; p++)
        {
            double c = Az [p] ;
            az_prev [p] = c ;
            azs [p]     = (float) (c * az_scale [p]) ;
        }

        int kg = qinv [oldcol] ;
        int olen = cm [kg].off_len ;
        if (olen > 0)
        {
            const int * restrict oaz = off_az + cm [kg].off_col_off ;
            float * restrict ox      = lv     + cm [kg].off_slot ;
            for (int m = 0 ; m < olen ; m++)
                ox [m] = azs [oaz [m]] ;
            any_off_or_sing = 1 ;
        }

        if (is_sing [kg])
        {
            float inv = 1.0f / azs [sing_az [kg]] ;
            if (__builtin_expect (!(inv - inv == 0.0f), 0)) bad = 1ULL ;
            lv [kg] = inv ;
            any_off_or_sing = 1 ;
        }
        else
        {
            col_a_dirty [kg] = 1 ;
            n_a_dirty++ ;
            int b = blk_of [kg] ;
            if (blk_fdirty [b] == INT_MAX)
                dirty_blks [n_dirty_blks++] = b ;
            if (kg < blk_fdirty [b])
                blk_fdirty [b] = kg ;
        }
    }

    if (n_dirty_blks == 0)
    {
        if (!any_off_or_sing) st->calls_ref_zero++ ;
        else                  st->calls_ref_inc++ ;
        return bad ;
    }

    /* Keep incremental val_cut/delta_sep active even on mild dt changes when snapshot is valid */
    int full_thresh_pct = use_valcut ? 85 : 45 ;
    if (n_a_dirty * 100 > n * full_thresh_pct)
    {
        for (int bi = 0 ; bi < n_dirty_blks ; bi++)
        {
            int b = dirty_blks [bi] ;
            int k0 = blk_fdirty [b], k2 = st->f_R [b + 1] ;
            blk_fdirty [b] = INT_MAX ;
            memset (col_a_dirty + k0, 0, (size_t) (k2 - k0)) ;
        }
        st->calls_ref_full++ ;
        return bad | klu_jit_flat_lu_full_f32 (st) ;
    }

    /* 2. Incremental Per-Column Refactor over Dirty BTF Blocks */
    float * restrict X            = (float *) st->col_scratch + 32 ;
    const int * restrict R        = st->f_R ;
    const int * restrict u_rows_a = st->f_u_col_rows ;
    const int * restrict l_pool   = st->f_row_pool ;
    int n_dirty_l = 0 ;
    int cols_factored = 0 ;
    int min_dirty_kg = n ;

    for (int bi = 0 ; bi < n_dirty_blks ; bi++)
    {
        int b = dirty_blks [bi] ;
        int k1 = R [b], k2 = R [b + 1], nk = k2 - k1 ;
        int kg_start = blk_fdirty [b] ;
        blk_fdirty [b] = INT_MAX ;
        if (kg_start < min_dirty_kg) min_dirty_kg = kg_start ;

        for (int kg = kg_start ; kg < k2 ; kg++)
        {
            int kl = kg - k1 ;
            uint8_t a_dirty = col_a_dirty [kg] ;
            col_a_dirty [kg] = 0 ;

            const int * restrict u_rows = u_rows_a + cm [kg].u_col_off ;
            float * restrict ux         = lv       + cm [kg].u_slot ;
            int ulen = cm [kg].u_len ;
            int start_up = 0 ;

            if (!a_dirty)
            {
                int r_dirty = nk + 1 ;
                int fup = ulen ;
                int first_ld_up = ulen ;
                int n_chg_u = 0 ;
                for (int up = 0 ; up < ulen ; up++)
                {
                    int jl = u_rows [up] ;
                    if (jl >= r_dirty) { fup = up ; break ; }
                    int jg = k1 + jl ;
                    if (col_l_dirty [jg] && ux [up] != 0.0f)
                    {
                        if (first_ld_up > up) first_ld_up = up ;
                        n_chg_u++ ;
                        int fdr = col_fdr [jg] ;
                        if (fdr < r_dirty) r_dirty = fdr ;
                    }
                }
                if (r_dirty > nk)
                    continue ;

                /* Sparse Separator Delta-Update whenever <=33% of prior U inputs changed */
                if (use_valcut && ulen >= 16 && (ulen - fup + n_chg_u) * 3 <= ulen)
                {
                    int any_scat = 0 ;
                    for (int up = first_ld_up ; up < ulen ; up++)
                    {
                        int jl = u_rows [up] ;
                        int jg = k1 + jl ;
                        float du = X [jl] ;
                        X [jl] = 0.0f ;
                        uint8_t ld = col_l_dirty [jg] ;
                        if (!ld && du == 0.0f) continue ;

                        float u_old = ux [up] ;
                        float u_new = u_old + du ;
                        ux [up] = u_new ;
                        if (u_new == 0.0f && u_old == 0.0f) continue ;
                        int jllen = cm [jg].l_len ;
                        if (jllen <= 0) continue ;
                        const int * restrict jlr = l_pool  + cm [jg].l_list_off ;
                        const float * restrict l_old = lx_prev + (cm [jg].l_slot - n) ;
                        if (!ld)
                        {
                            flat_scatter_f32 (X, jlr, l_old, du, jllen) ;
                        }
                        else
                        {
                            const float * restrict l_new = lv + cm [jg].l_slot ;
                            flat_scatter_delta_f32 (X, jlr, l_new, l_old, u_new, u_old, jllen) ;
                        }
                        any_scat = 1 ;
                    }

                    float dukk = X [kl] ;
                    X [kl] = 0.0f ;
                    int llen = cm [kg].l_len ;
                    const int * restrict l_rows = l_pool + cm [kg].l_list_off ;
                    float * restrict lx         = lv     + cm [kg].l_slot ;

                    if (!any_scat && dukk == 0.0f)
                        continue ;

                    float inv_old = lv [kg] ;
                    float ukk_old = (inv_old != 0.0f) ? (1.0f / inv_old) : 0.0f ;
                    float ukk_new = ukk_old + dukk ;

                    if (ukk_new != 0.0f && (ukk_new - ukk_new == 0.0f) &&
                        fabsf (ukk_new) >= 0.05f * fabsf (ukk_old))
                    {
                        cols_factored++ ;
                        st->calls_delta_sep++ ;
                        float inv_new = (dukk == 0.0f) ? inv_old : (1.0f / ukk_new) ;
                        lv [kg] = inv_new ;
                        const float * restrict lp_prev = lx_prev + (cm [kg].l_slot - n) ;
                        int fdr = nk + 1 ;
                        uint8_t l_prop = 0 ;
                        int lp = 0 ;
#if defined(__x86_64__)
                        if (llen >= 16)
                        {
                            __m512 vzero = _mm512_setzero_ps () ;
                            __m512 vrel  = _mm512_set1_ps (lx_rel) ;
                            __m512 vabs  = _mm512_set1_ps (lx_abs) ;
                            __m512i vsgn = _mm512_set1_epi32 (0x7FFFFFFF) ;
                            __m512 vinvo = _mm512_set1_ps (inv_old) ;
                            __m512 vukko = _mm512_set1_ps (ukk_old) ;
                            __m512 vinvn = _mm512_set1_ps (inv_new) ;
                            while (lp + 15 < llen && l_rows [lp + 15] == l_rows [lp] + 15)
                            {
                                int r0 = l_rows [lp] ;
                                __m512 vdx = _mm512_loadu_ps (X + r0) ;
                                _mm512_storeu_ps (X + r0, vzero) ;
                                __m512 vlo = _mm512_loadu_ps (lx + lp) ;
                                __m512 vnl = (dukk == 0.0f)
                                    ? _mm512_fmadd_ps (vdx, vinvo, vlo)
                                    : _mm512_mul_ps (_mm512_fmadd_ps (vlo, vukko, vdx), vinvn) ;
                                _mm512_storeu_ps (lx + lp, vnl) ;
                                __m512 vpl = _mm512_loadu_ps (lp_prev + lp) ;
                                __m512 vdf = _mm512_castsi512_ps (_mm512_and_epi32 (
                                                 _mm512_castps_si512 (_mm512_sub_ps (vnl, vpl)), vsgn)) ;
                                __m512 vap = _mm512_castsi512_ps (_mm512_and_epi32 (
                                                 _mm512_castps_si512 (vpl), vsgn)) ;
                                __mmask16 m = _mm512_cmp_ps_mask (vdf, _mm512_fmadd_ps (vrel, vap, vabs), _CMP_GT_OQ) ;
                                if (m)
                                {
                                    l_prop = 1 ;
                                    int rhit = r0 + __builtin_ctz ((unsigned int) m) ;
                                    if (rhit < fdr) fdr = rhit ;
                                }
                                lp += 16 ;
                            }
                        }
#elif defined(__aarch64__)
                        if (llen >= 4)
                        {
                            float32x4_t vzero = vdupq_n_f32 (0.0f) ;
                            float32x4_t vrel  = vdupq_n_f32 (lx_rel) ;
                            float32x4_t vabs  = vdupq_n_f32 (lx_abs) ;
                            float32x4_t vinvo = vdupq_n_f32 (inv_old) ;
                            float32x4_t vukko = vdupq_n_f32 (ukk_old) ;
                            float32x4_t vinvn = vdupq_n_f32 (inv_new) ;
                            int zdukk = (dukk == 0.0f) ;
                            while (lp + 23 < llen && l_rows [lp + 23] == l_rows [lp] + 23)
                            {
                                int r0 = l_rows [lp] ;
                                float32x4_t vdx0 = vld1q_f32 (X + r0),      vdx1 = vld1q_f32 (X + r0 + 4) ;
                                float32x4_t vdx2 = vld1q_f32 (X + r0 + 8),  vdx3 = vld1q_f32 (X + r0 + 12) ;
                                float32x4_t vdx4 = vld1q_f32 (X + r0 + 16), vdx5 = vld1q_f32 (X + r0 + 20) ;
                                vst1q_f32 (X + r0,      vzero) ; vst1q_f32 (X + r0 + 4,  vzero) ;
                                vst1q_f32 (X + r0 + 8,  vzero) ; vst1q_f32 (X + r0 + 12, vzero) ;
                                vst1q_f32 (X + r0 + 16, vzero) ; vst1q_f32 (X + r0 + 20, vzero) ;
                                float32x4_t vlo0 = vld1q_f32 (lx + lp),      vlo1 = vld1q_f32 (lx + lp + 4) ;
                                float32x4_t vlo2 = vld1q_f32 (lx + lp + 8),  vlo3 = vld1q_f32 (lx + lp + 12) ;
                                float32x4_t vlo4 = vld1q_f32 (lx + lp + 16), vlo5 = vld1q_f32 (lx + lp + 20) ;
                                float32x4_t vnl0, vnl1, vnl2, vnl3, vnl4, vnl5 ;
                                if (zdukk)
                                {
                                    vnl0 = vfmaq_f32 (vlo0, vdx0, vinvo) ; vnl1 = vfmaq_f32 (vlo1, vdx1, vinvo) ;
                                    vnl2 = vfmaq_f32 (vlo2, vdx2, vinvo) ; vnl3 = vfmaq_f32 (vlo3, vdx3, vinvo) ;
                                    vnl4 = vfmaq_f32 (vlo4, vdx4, vinvo) ; vnl5 = vfmaq_f32 (vlo5, vdx5, vinvo) ;
                                }
                                else
                                {
                                    vnl0 = vmulq_f32 (vfmaq_f32 (vdx0, vlo0, vukko), vinvn) ;
                                    vnl1 = vmulq_f32 (vfmaq_f32 (vdx1, vlo1, vukko), vinvn) ;
                                    vnl2 = vmulq_f32 (vfmaq_f32 (vdx2, vlo2, vukko), vinvn) ;
                                    vnl3 = vmulq_f32 (vfmaq_f32 (vdx3, vlo3, vukko), vinvn) ;
                                    vnl4 = vmulq_f32 (vfmaq_f32 (vdx4, vlo4, vukko), vinvn) ;
                                    vnl5 = vmulq_f32 (vfmaq_f32 (vdx5, vlo5, vukko), vinvn) ;
                                }
                                vst1q_f32 (lx + lp,      vnl0) ; vst1q_f32 (lx + lp + 4,  vnl1) ;
                                vst1q_f32 (lx + lp + 8,  vnl2) ; vst1q_f32 (lx + lp + 12, vnl3) ;
                                vst1q_f32 (lx + lp + 16, vnl4) ; vst1q_f32 (lx + lp + 20, vnl5) ;
                                float32x4_t vpl0 = vld1q_f32 (lp_prev + lp),      vpl1 = vld1q_f32 (lp_prev + lp + 4) ;
                                float32x4_t vpl2 = vld1q_f32 (lp_prev + lp + 8),  vpl3 = vld1q_f32 (lp_prev + lp + 12) ;
                                float32x4_t vpl4 = vld1q_f32 (lp_prev + lp + 16), vpl5 = vld1q_f32 (lp_prev + lp + 20) ;
                                uint32x4_t c0 = vcgtq_f32 (vabdq_f32 (vnl0, vpl0), vfmaq_f32 (vabs, vrel, vabsq_f32 (vpl0))) ;
                                uint32x4_t c1 = vcgtq_f32 (vabdq_f32 (vnl1, vpl1), vfmaq_f32 (vabs, vrel, vabsq_f32 (vpl1))) ;
                                uint32x4_t c2 = vcgtq_f32 (vabdq_f32 (vnl2, vpl2), vfmaq_f32 (vabs, vrel, vabsq_f32 (vpl2))) ;
                                uint32x4_t c3 = vcgtq_f32 (vabdq_f32 (vnl3, vpl3), vfmaq_f32 (vabs, vrel, vabsq_f32 (vpl3))) ;
                                uint32x4_t c4 = vcgtq_f32 (vabdq_f32 (vnl4, vpl4), vfmaq_f32 (vabs, vrel, vabsq_f32 (vpl4))) ;
                                uint32x4_t c5 = vcgtq_f32 (vabdq_f32 (vnl5, vpl5), vfmaq_f32 (vabs, vrel, vabsq_f32 (vpl5))) ;
                                uint32x4_t any = vorrq_u32 (vorrq_u32 (vorrq_u32 (c0, c1), vorrq_u32 (c2, c3)), vorrq_u32 (c4, c5)) ;
                                if (__builtin_expect (vmaxvq_u32 (any) != 0u, 0))
                                {
                                    l_prop = 1 ;
                                    if (r0 < fdr)
                                    {
                                        uint32x4_t hit_c = c0 ;
                                        int vi = 0 ;
                                        if      (vmaxvq_u32 (c0) != 0u) { hit_c = c0 ; vi = 0 ; }
                                        else if (vmaxvq_u32 (c1) != 0u) { hit_c = c1 ; vi = 1 ; }
                                        else if (vmaxvq_u32 (c2) != 0u) { hit_c = c2 ; vi = 2 ; }
                                        else if (vmaxvq_u32 (c3) != 0u) { hit_c = c3 ; vi = 3 ; }
                                        else if (vmaxvq_u32 (c4) != 0u) { hit_c = c4 ; vi = 4 ; }
                                        else                            { hit_c = c5 ; vi = 5 ; }
                                        uint64x2_t u64 = vreinterpretq_u64_u32 (hit_c) ;
                                        uint64_t lo = vgetq_lane_u64 (u64, 0) ;
                                        int lane = (lo != 0ULL)
                                            ? (((lo & 0xFFFFFFFFULL) != 0ULL) ? 0 : 1)
                                            : (((vgetq_lane_u64 (u64, 1) & 0xFFFFFFFFULL) != 0ULL) ? 2 : 3) ;
                                        int rhit = r0 + vi * 4 + lane ;
                                        if (rhit < fdr) fdr = rhit ;
                                    }
                                }
                                lp += 24 ;
                            }
                            while (lp + 3 < llen && l_rows [lp + 3] == l_rows [lp] + 3)
                            {
                                int r0 = l_rows [lp] ;
                                float32x4_t vdx = vld1q_f32 (X + r0) ;
                                vst1q_f32 (X + r0, vzero) ;
                                float32x4_t vlo = vld1q_f32 (lx + lp) ;
                                float32x4_t vnl = zdukk
                                    ? vfmaq_f32 (vlo, vdx, vinvo)
                                    : vmulq_f32 (vfmaq_f32 (vdx, vlo, vukko), vinvn) ;
                                vst1q_f32 (lx + lp, vnl) ;
                                float32x4_t vpl = vld1q_f32 (lp_prev + lp) ;
                                uint32x4_t cmp  = vcgtq_f32 (vabdq_f32 (vnl, vpl), vfmaq_f32 (vabs, vrel, vabsq_f32 (vpl))) ;
                                if (__builtin_expect (vmaxvq_u32 (cmp) != 0u, 0))
                                {
                                    l_prop = 1 ;
                                    if (r0 < fdr)
                                    {
                                        uint64x2_t u64 = vreinterpretq_u64_u32 (cmp) ;
                                        uint64_t lo = vgetq_lane_u64 (u64, 0) ;
                                        int lane = (lo != 0ULL)
                                            ? (((lo & 0xFFFFFFFFULL) != 0ULL) ? 0 : 1)
                                            : (((vgetq_lane_u64 (u64, 1) & 0xFFFFFFFFULL) != 0ULL) ? 2 : 3) ;
                                        if (r0 + lane < fdr) fdr = r0 + lane ;
                                    }
                                }
                                lp += 4 ;
                            }
                        }
#endif
                        for ( ; lp < llen ; lp++)
                        {
                            int rl = l_rows [lp] ;
                            float dx = X [rl] ;
                            X [rl] = 0.0f ;
                            float nl = (dukk == 0.0f)
                                ? (lx [lp] + dx * inv_old)
                                : ((lx [lp] * ukk_old + dx) * inv_new) ;
                            lx [lp] = nl ;
                            float pl = lp_prev [lp] ;
                            if (fabsf (nl - pl) > lx_rel * fabsf (pl) + lx_abs)
                            {
                                l_prop = 1 ;
                                if (rl < fdr) fdr = rl ;
                            }
                        }
                        if (l_prop)
                        {
                            col_l_dirty [kg] = 1 ;
                            col_fdr [kg]     = fdr ;
                            dirty_l_cols [n_dirty_l++] = kg ;
                        }
                        else
                        {
                            st->calls_valcut++ ;
                        }
                        continue ;
                    }
                    /* Near-singular cancellation guard: clear scratch & recompute column directly */
                    for (int lp = 0 ; lp < llen ; lp++) X [l_rows [lp]] = 0.0f ;
                    start_up = 0 ;
                    for (int p = az_p [kg], p1 = az_p [kg + 1] ; p < p1 ; p++)
                        X [az_s [p].orig_pos] = azs [az_s [p].lu_slot] ;
                }
                else
                {
                    int r_cut = (r_dirty < kl) ? r_dirty : kl ;
                    for (int p = az_p [kg], p1 = az_p [kg + 1] ; p < p1 ; p++)
                    {
                        int rl = az_s [p].orig_pos ;
                        if (rl >= r_cut) X [rl] = azs [az_s [p].lu_slot] ;
                    }
                    for (int up = 0 ; up < fup ; up++)
                    {
                        float ujk = ux [up] ;
                        if (ujk == 0.0f) continue ;
                        int jg = k1 + u_rows [up] ;
                        if (cm [jg].l_max_row < r_cut) continue ;
                        int jllen = cm [jg].l_len ;
                        const int * restrict jlr = l_pool + cm [jg].l_list_off ;
                        const float * restrict jlx = (!use_valcut || col_l_dirty [jg])
                            ? (lv + cm [jg].l_slot)
                            : (lx_prev + (cm [jg].l_slot - n)) ;
                        int lo = lower_bound_int (jlr, jllen, r_cut) ;
                        flat_scatter_f32 (X, jlr + lo, jlx + lo, ujk, jllen - lo) ;
                    }
                    start_up = fup ;
                }
            }
            else
            {
                for (int p = az_p [kg], p1 = az_p [kg + 1] ; p < p1 ; p++)
                    X [az_s [p].orig_pos] = azs [az_s [p].lu_slot] ;
            }

            cols_factored++ ;
            for (int up = start_up ; up < ulen ; up++)
            {
                int jl = u_rows [up] ;
                float ujk = X [jl] ;
                X [jl] = 0.0f ;
                ux [up] = ujk ;
                if (ujk == 0.0f) continue ;
                int jg = k1 + jl ;
                const float * restrict jlx = (!use_valcut || col_l_dirty [jg])
                    ? (lv + cm [jg].l_slot)
                    : (lx_prev + (cm [jg].l_slot - n)) ;
                flat_scatter_f32 (X, l_pool + cm [jg].l_list_off, jlx, ujk, cm [jg].l_len) ;
            }

            float ukk = X [kl] ;
            X [kl] = 0.0f ;
            float inv_u = 1.0f / ukk ;
            if (__builtin_expect (!(inv_u - inv_u == 0.0f), 0)) bad = 1ULL ;
            lv [kg] = inv_u ;

            int llen = cm [kg].l_len ;
            const int * restrict l_rows = l_pool + cm [kg].l_list_off ;
            float * restrict lx         = lv     + cm [kg].l_slot ;
            int fdr = nk + 1 ;
            uint8_t l_prop = 0 ;

            if (use_valcut)
            {
                const float * restrict lp_prev = lx_prev + (cm [kg].l_slot - n) ;
                int lp = 0 ;
#if defined(__x86_64__)
                if (llen >= 16)
                {
                    __m512 vinv  = _mm512_set1_ps (inv_u) ;
                    __m512 vzero = _mm512_setzero_ps () ;
                    __m512 vrel  = _mm512_set1_ps (lx_rel) ;
                    __m512 vabs  = _mm512_set1_ps (lx_abs) ;
                    __m512i vsgn = _mm512_set1_epi32 (0x7FFFFFFF) ;
                    while (lp + 15 < llen && l_rows [lp + 15] == l_rows [lp] + 15)
                    {
                        int r0 = l_rows [lp] ;
                        __m512 vx = _mm512_loadu_ps (X + r0) ;
                        _mm512_storeu_ps (X + r0, vzero) ;
                        __m512 vnl = _mm512_mul_ps (vx, vinv) ;
                        _mm512_storeu_ps (lx + lp, vnl) ;
                        __m512 vpl = _mm512_loadu_ps (lp_prev + lp) ;
                        __m512 vdf = _mm512_castsi512_ps (_mm512_and_epi32 (
                                         _mm512_castps_si512 (_mm512_sub_ps (vnl, vpl)), vsgn)) ;
                        __m512 vap = _mm512_castsi512_ps (_mm512_and_epi32 (
                                         _mm512_castps_si512 (vpl), vsgn)) ;
                        __mmask16 m = _mm512_cmp_ps_mask (vdf, _mm512_fmadd_ps (vrel, vap, vabs), _CMP_GT_OQ) ;
                        if (m)
                        {
                            l_prop = 1 ;
                            int rhit = r0 + __builtin_ctz ((unsigned int) m) ;
                            if (rhit < fdr) fdr = rhit ;
                        }
                        lp += 16 ;
                    }
                }
#elif defined(__aarch64__)
                if (llen >= 4)
                {
                    float32x4_t vinv  = vdupq_n_f32 (inv_u) ;
                    float32x4_t vzero = vdupq_n_f32 (0.0f) ;
                    float32x4_t vrel  = vdupq_n_f32 (lx_rel) ;
                    float32x4_t vabs  = vdupq_n_f32 (lx_abs) ;
                    while (lp + 23 < llen && l_rows [lp + 23] == l_rows [lp] + 23)
                    {
                        int r0 = l_rows [lp] ;
                        float32x4_t vx0 = vld1q_f32 (X + r0),      vx1 = vld1q_f32 (X + r0 + 4) ;
                        float32x4_t vx2 = vld1q_f32 (X + r0 + 8),  vx3 = vld1q_f32 (X + r0 + 12) ;
                        float32x4_t vx4 = vld1q_f32 (X + r0 + 16), vx5 = vld1q_f32 (X + r0 + 20) ;
                        vst1q_f32 (X + r0,      vzero) ; vst1q_f32 (X + r0 + 4,  vzero) ;
                        vst1q_f32 (X + r0 + 8,  vzero) ; vst1q_f32 (X + r0 + 12, vzero) ;
                        vst1q_f32 (X + r0 + 16, vzero) ; vst1q_f32 (X + r0 + 20, vzero) ;
                        float32x4_t vnl0 = vmulq_f32 (vx0, vinv), vnl1 = vmulq_f32 (vx1, vinv) ;
                        float32x4_t vnl2 = vmulq_f32 (vx2, vinv), vnl3 = vmulq_f32 (vx3, vinv) ;
                        float32x4_t vnl4 = vmulq_f32 (vx4, vinv), vnl5 = vmulq_f32 (vx5, vinv) ;
                        vst1q_f32 (lx + lp,      vnl0) ; vst1q_f32 (lx + lp + 4,  vnl1) ;
                        vst1q_f32 (lx + lp + 8,  vnl2) ; vst1q_f32 (lx + lp + 12, vnl3) ;
                        vst1q_f32 (lx + lp + 16, vnl4) ; vst1q_f32 (lx + lp + 20, vnl5) ;
                        float32x4_t vpl0 = vld1q_f32 (lp_prev + lp),      vpl1 = vld1q_f32 (lp_prev + lp + 4) ;
                        float32x4_t vpl2 = vld1q_f32 (lp_prev + lp + 8),  vpl3 = vld1q_f32 (lp_prev + lp + 12) ;
                        float32x4_t vpl4 = vld1q_f32 (lp_prev + lp + 16), vpl5 = vld1q_f32 (lp_prev + lp + 20) ;
                        uint32x4_t c0 = vcgtq_f32 (vabdq_f32 (vnl0, vpl0), vfmaq_f32 (vabs, vrel, vabsq_f32 (vpl0))) ;
                        uint32x4_t c1 = vcgtq_f32 (vabdq_f32 (vnl1, vpl1), vfmaq_f32 (vabs, vrel, vabsq_f32 (vpl1))) ;
                        uint32x4_t c2 = vcgtq_f32 (vabdq_f32 (vnl2, vpl2), vfmaq_f32 (vabs, vrel, vabsq_f32 (vpl2))) ;
                        uint32x4_t c3 = vcgtq_f32 (vabdq_f32 (vnl3, vpl3), vfmaq_f32 (vabs, vrel, vabsq_f32 (vpl3))) ;
                        uint32x4_t c4 = vcgtq_f32 (vabdq_f32 (vnl4, vpl4), vfmaq_f32 (vabs, vrel, vabsq_f32 (vpl4))) ;
                        uint32x4_t c5 = vcgtq_f32 (vabdq_f32 (vnl5, vpl5), vfmaq_f32 (vabs, vrel, vabsq_f32 (vpl5))) ;
                        uint32x4_t any = vorrq_u32 (vorrq_u32 (vorrq_u32 (c0, c1), vorrq_u32 (c2, c3)), vorrq_u32 (c4, c5)) ;
                        if (__builtin_expect (vmaxvq_u32 (any) != 0u, 0))
                        {
                            l_prop = 1 ;
                            if (r0 < fdr)
                            {
                                uint32x4_t hit_c = c0 ;
                                int vi = 0 ;
                                if      (vmaxvq_u32 (c0) != 0u) { hit_c = c0 ; vi = 0 ; }
                                else if (vmaxvq_u32 (c1) != 0u) { hit_c = c1 ; vi = 1 ; }
                                else if (vmaxvq_u32 (c2) != 0u) { hit_c = c2 ; vi = 2 ; }
                                else if (vmaxvq_u32 (c3) != 0u) { hit_c = c3 ; vi = 3 ; }
                                else if (vmaxvq_u32 (c4) != 0u) { hit_c = c4 ; vi = 4 ; }
                                else                            { hit_c = c5 ; vi = 5 ; }
                                uint64x2_t u64 = vreinterpretq_u64_u32 (hit_c) ;
                                uint64_t lo = vgetq_lane_u64 (u64, 0) ;
                                int lane = (lo != 0ULL)
                                    ? (((lo & 0xFFFFFFFFULL) != 0ULL) ? 0 : 1)
                                    : (((vgetq_lane_u64 (u64, 1) & 0xFFFFFFFFULL) != 0ULL) ? 2 : 3) ;
                                int rhit = r0 + vi * 4 + lane ;
                                if (rhit < fdr) fdr = rhit ;
                            }
                        }
                        lp += 24 ;
                    }
                    while (lp + 3 < llen && l_rows [lp + 3] == l_rows [lp] + 3)
                    {
                        int r0 = l_rows [lp] ;
                        float32x4_t vx  = vld1q_f32 (X + r0) ;
                        vst1q_f32 (X + r0, vzero) ;
                        float32x4_t vnl = vmulq_f32 (vx, vinv) ;
                        vst1q_f32 (lx + lp, vnl) ;
                        float32x4_t vpl = vld1q_f32 (lp_prev + lp) ;
                        uint32x4_t cmp  = vcgtq_f32 (vabdq_f32 (vnl, vpl), vfmaq_f32 (vabs, vrel, vabsq_f32 (vpl))) ;
                        if (__builtin_expect (vmaxvq_u32 (cmp) != 0u, 0))
                        {
                            l_prop = 1 ;
                            if (r0 < fdr)
                            {
                                uint64x2_t u64 = vreinterpretq_u64_u32 (cmp) ;
                                uint64_t lo = vgetq_lane_u64 (u64, 0) ;
                                int lane = (lo != 0ULL)
                                    ? (((lo & 0xFFFFFFFFULL) != 0ULL) ? 0 : 1)
                                    : (((vgetq_lane_u64 (u64, 1) & 0xFFFFFFFFULL) != 0ULL) ? 2 : 3) ;
                                if (r0 + lane < fdr) fdr = r0 + lane ;
                            }
                        }
                        lp += 4 ;
                    }
                }
#endif
                for ( ; lp < llen ; lp++)
                {
                    int rl = l_rows [lp] ;
                    float nl = X [rl] * inv_u ;
                    X [rl] = 0.0f ;
                    lx [lp] = nl ;
                    float pl = lp_prev [lp] ;
                    if (fabsf (nl - pl) > lx_rel * fabsf (pl) + lx_abs)
                    {
                        l_prop = 1 ;
                        if (rl < fdr) fdr = rl ;
                    }
                }
                if (!l_prop && llen > 0) st->calls_valcut++ ;
            }
            else
            {
                for (int lp = 0 ; lp < llen ; lp++)
                {
                    int rl = l_rows [lp] ;
                    float nl = X [rl] * inv_u ;
                    X [rl] = 0.0f ;
                    if (nl != lx [lp])
                    {
                        lx [lp] = nl ;
                        l_prop = 1 ;
                        if (rl < fdr) fdr = rl ;
                    }
                }
            }

            if (l_prop)
            {
                col_l_dirty [kg] = 1 ;
                col_fdr [kg]     = fdr ;
                dirty_l_cols [n_dirty_l++] = kg ;
            }
        }
    }

    /* 3. O(dirty) snapshot sync & col_l_dirty reset */
    if (use_valcut && bad == 0ULL)
    {
        for (int i = 0 ; i < n_dirty_l ; i++)
        {
            int kg = dirty_l_cols [i] ;
            col_l_dirty [kg] = 0 ;
            int llen = cm [kg].l_len ;
            if (llen > 0)
            {
                int sl = cm [kg].l_slot ;
                memcpy (lx_prev + (sl - n), lv + sl, (size_t) llen * sizeof (float)) ;
            }
        }
    }
    else
    {
        for (int i = 0 ; i < n_dirty_l ; i++)
            col_l_dirty [dirty_l_cols [i]] = 0 ;
        if (bad != 0ULL) st->f_lx_prev_valid = 0 ;
    }

    st->calls_ref_inc++ ;
    if (st->n_layer0 > 0 && min_dirty_kg >= st->n_layer0)
        st->calls_l0_skipped++ ;
    st->inc_cols_run += (unsigned long long) cols_factored ;
    st->inc_cols_tot += (unsigned long long) (st->n_layer0 + st->n_layer1) ;
    return bad ;
}

/* Per-column incremental refactor for Contiguous-CSC Flat-LU (FP64) */
KLU_JIT_AVX512_FMA
static uint64_t klu_jit_flat_lu_inc_f64
(
    KluJitState *st,
    const int *Ap,
    const double *Az,
    double az_rel,
    double lx_rel,
    double lx_abs
)
{
    const int n                       = st->n ;
    double * restrict lv              = st->lu_val ;
    double * restrict az_prev         = st->az_prev ;
    const double * restrict az_scale  = st->az_scale ;
    double * restrict azs             = st->az_scaled ;
    const int * restrict qinv         = st->f_qinv ;
    const int * restrict blk_of       = st->f_blk_of_col ;
    const uint8_t * restrict is_sing  = st->f_is_sing ;
    const int32_t * restrict sing_az  = st->f_sing_az ;
    const JitColMeta * restrict cm    = st->f_cols ;
    const int * restrict off_az       = st->f_off_az ;
    const int * restrict az_p         = st->f_az_p ;
    const KluSyncPair * restrict az_s = st->f_az_scat ;
    uint8_t * restrict col_a_dirty    = st->f_col_a_dirty ;
    uint8_t * restrict col_l_dirty    = st->f_col_l_dirty ;
    int32_t * restrict col_fdr        = st->f_col_fdr ;
    int32_t * restrict blk_fdirty     = st->f_blk_first_dirty ;
    int32_t * restrict dirty_blks     = st->f_dirty_blks ;
    int32_t * restrict dirty_l_cols   = st->f_dirty_l_cols ;
    double * restrict lx_prev         = st->f_lx_prev_f64 ;
    int use_valcut                    = (lx_rel > 0.0 && lx_prev != NULL && st->f_lx_prev_valid) ? 1 : 0 ;

    const uint64_t * restrict az_u64  = (const uint64_t *) Az ;
    uint64_t * restrict prev_u64      = (uint64_t *) az_prev ;
    int n_dirty_blks = 0 ;
    int n_a_dirty    = 0 ;
    int any_off_or_sing = 0 ;
    uint64_t bad = 0ULL ;

    for (int oldcol = 0 ; oldcol < n ; oldcol++)
    {
        int p0 = Ap [oldcol], p1 = Ap [oldcol + 1] ;
        uint64_t diff = 0ULL ;
        for (int p = p0 ; p < p1 ; p++)
            diff |= (az_u64 [p] ^ prev_u64 [p]) ;
        if (diff == 0ULL) continue ;

        if (az_rel > 0.0)
        {
            int sig = 0 ;
            for (int p = p0 ; p < p1 ; p++)
            {
                if (az_u64 [p] == prev_u64 [p]) continue ;
                double c = Az [p], o = az_prev [p] ;
                if (!(fabs (c - o) <= az_rel * fabs (o))) { sig = 1 ; break ; }
            }
            if (!sig) continue ;
        }

        for (int p = p0 ; p < p1 ; p++)
        {
            double c = Az [p] ;
            az_prev [p] = c ;
            azs [p]     = c * az_scale [p] ;
        }

        int kg = qinv [oldcol] ;
        int olen = cm [kg].off_len ;
        if (olen > 0)
        {
            const int * restrict oaz = off_az + cm [kg].off_col_off ;
            double * restrict ox     = lv     + cm [kg].off_slot ;
            for (int m = 0 ; m < olen ; m++)
                ox [m] = azs [oaz [m]] ;
            any_off_or_sing = 1 ;
        }

        if (is_sing [kg])
        {
            double inv = 1.0 / azs [sing_az [kg]] ;
            if (__builtin_expect (!(inv - inv == 0.0), 0)) bad = 1ULL ;
            lv [kg] = inv ;
            any_off_or_sing = 1 ;
        }
        else
        {
            col_a_dirty [kg] = 1 ;
            n_a_dirty++ ;
            int b = blk_of [kg] ;
            if (blk_fdirty [b] == INT_MAX)
                dirty_blks [n_dirty_blks++] = b ;
            if (kg < blk_fdirty [b])
                blk_fdirty [b] = kg ;
        }
    }

    if (n_dirty_blks == 0)
    {
        if (!any_off_or_sing) st->calls_ref_zero++ ;
        else                  st->calls_ref_inc++ ;
        return bad ;
    }

    int full_thresh_pct = use_valcut ? 85 : 45 ;
    if (n_a_dirty * 100 > n * full_thresh_pct)
    {
        for (int bi = 0 ; bi < n_dirty_blks ; bi++)
        {
            int b = dirty_blks [bi] ;
            int k0 = blk_fdirty [b], k2 = st->f_R [b + 1] ;
            blk_fdirty [b] = INT_MAX ;
            memset (col_a_dirty + k0, 0, (size_t) (k2 - k0)) ;
        }
        st->calls_ref_full++ ;
        return bad | klu_jit_flat_lu_full_f64 (st) ;
    }

    double * restrict X           = (double *) st->col_scratch + 16 ;
    const int * restrict R        = st->f_R ;
    const int * restrict u_rows_a = st->f_u_col_rows ;
    const int * restrict l_pool   = st->f_row_pool ;
    int n_dirty_l = 0 ;
    int cols_factored = 0 ;
    int min_dirty_kg = n ;

    for (int bi = 0 ; bi < n_dirty_blks ; bi++)
    {
        int b = dirty_blks [bi] ;
        int k1 = R [b], k2 = R [b + 1], nk = k2 - k1 ;
        int kg_start = blk_fdirty [b] ;
        blk_fdirty [b] = INT_MAX ;
        if (kg_start < min_dirty_kg) min_dirty_kg = kg_start ;

        for (int kg = kg_start ; kg < k2 ; kg++)
        {
            int kl = kg - k1 ;
            uint8_t a_dirty = col_a_dirty [kg] ;
            col_a_dirty [kg] = 0 ;

            const int * restrict u_rows = u_rows_a + cm [kg].u_col_off ;
            double * restrict ux        = lv       + cm [kg].u_slot ;
            int ulen = cm [kg].u_len ;
            int start_up = 0 ;

            if (!a_dirty)
            {
                int r_dirty = nk + 1 ;
                int fup = ulen ;
                int first_ld_up = ulen ;
                int n_chg_u = 0 ;
                for (int up = 0 ; up < ulen ; up++)
                {
                    int jl = u_rows [up] ;
                    if (jl >= r_dirty) { fup = up ; break ; }
                    int jg = k1 + jl ;
                    if (col_l_dirty [jg] && ux [up] != 0.0)
                    {
                        if (first_ld_up > up) first_ld_up = up ;
                        n_chg_u++ ;
                        int fdr = col_fdr [jg] ;
                        if (fdr < r_dirty) r_dirty = fdr ;
                    }
                }
                if (r_dirty > nk)
                    continue ;

                if (use_valcut && ulen >= 16 && (ulen - fup + n_chg_u) * 3 <= ulen)
                {
                    int any_scat = 0 ;
                    for (int up = first_ld_up ; up < ulen ; up++)
                    {
                        int jl = u_rows [up] ;
                        int jg = k1 + jl ;
                        double du = X [jl] ;
                        X [jl] = 0.0 ;
                        uint8_t ld = col_l_dirty [jg] ;
                        if (!ld && du == 0.0) continue ;

                        double u_old = ux [up] ;
                        double u_new = u_old + du ;
                        ux [up] = u_new ;
                        if (u_new == 0.0 && u_old == 0.0) continue ;
                        int jllen = cm [jg].l_len ;
                        if (jllen <= 0) continue ;
                        const int * restrict jlr = l_pool + cm [jg].l_list_off ;
                        const double * restrict l_old = lx_prev + (cm [jg].l_slot - n) ;
                        if (!ld)
                            flat_scatter_f64 (X, jlr, l_old, du, jllen) ;
                        else
                            flat_scatter_delta_f64 (X, jlr, lv + cm [jg].l_slot, l_old, u_new, u_old, jllen) ;
                        any_scat = 1 ;
                    }

                    double dukk = X [kl] ;
                    X [kl] = 0.0 ;
                    int llen = cm [kg].l_len ;
                    const int * restrict l_rows = l_pool + cm [kg].l_list_off ;
                    double * restrict lx        = lv     + cm [kg].l_slot ;

                    if (!any_scat && dukk == 0.0)
                        continue ;

                    double inv_old = lv [kg] ;
                    double ukk_old = (inv_old != 0.0) ? (1.0 / inv_old) : 0.0 ;
                    double ukk_new = ukk_old + dukk ;

                    if (ukk_new != 0.0 && (ukk_new - ukk_new == 0.0) &&
                        fabs (ukk_new) >= 0.01 * fabs (ukk_old))
                    {
                        cols_factored++ ;
                        st->calls_delta_sep++ ;
                        double inv_new = (dukk == 0.0) ? inv_old : (1.0 / ukk_new) ;
                        lv [kg] = inv_new ;
                        const double * restrict lp_prev = lx_prev + (cm [kg].l_slot - n) ;
                        int fdr = nk + 1 ;
                        uint8_t l_prop = 0 ;
                        int lp = 0 ;
#if defined(__aarch64__)
                        if (llen >= 2)
                        {
                            float64x2_t vzero = vdupq_n_f64 (0.0) ;
                            float64x2_t vrel  = vdupq_n_f64 (lx_rel) ;
                            float64x2_t vabs  = vdupq_n_f64 (lx_abs) ;
                            float64x2_t vinvo = vdupq_n_f64 (inv_old) ;
                            float64x2_t vukko = vdupq_n_f64 (ukk_old) ;
                            float64x2_t vinvn = vdupq_n_f64 (inv_new) ;
                            int zdukk = (dukk == 0.0) ;
                            while (lp + 11 < llen && l_rows [lp + 11] == l_rows [lp] + 11)
                            {
                                int r0 = l_rows [lp] ;
                                float64x2_t vdx0 = vld1q_f64 (X + r0),      vdx1 = vld1q_f64 (X + r0 + 2) ;
                                float64x2_t vdx2 = vld1q_f64 (X + r0 + 4),  vdx3 = vld1q_f64 (X + r0 + 6) ;
                                float64x2_t vdx4 = vld1q_f64 (X + r0 + 8),  vdx5 = vld1q_f64 (X + r0 + 10) ;
                                vst1q_f64 (X + r0,      vzero) ; vst1q_f64 (X + r0 + 2,  vzero) ;
                                vst1q_f64 (X + r0 + 4,  vzero) ; vst1q_f64 (X + r0 + 6,  vzero) ;
                                vst1q_f64 (X + r0 + 8,  vzero) ; vst1q_f64 (X + r0 + 10, vzero) ;
                                float64x2_t vlo0 = vld1q_f64 (lx + lp),      vlo1 = vld1q_f64 (lx + lp + 2) ;
                                float64x2_t vlo2 = vld1q_f64 (lx + lp + 4),  vlo3 = vld1q_f64 (lx + lp + 6) ;
                                float64x2_t vlo4 = vld1q_f64 (lx + lp + 8),  vlo5 = vld1q_f64 (lx + lp + 10) ;
                                float64x2_t vnl0, vnl1, vnl2, vnl3, vnl4, vnl5 ;
                                if (zdukk)
                                {
                                    vnl0 = vfmaq_f64 (vlo0, vdx0, vinvo) ; vnl1 = vfmaq_f64 (vlo1, vdx1, vinvo) ;
                                    vnl2 = vfmaq_f64 (vlo2, vdx2, vinvo) ; vnl3 = vfmaq_f64 (vlo3, vdx3, vinvo) ;
                                    vnl4 = vfmaq_f64 (vlo4, vdx4, vinvo) ; vnl5 = vfmaq_f64 (vlo5, vdx5, vinvo) ;
                                }
                                else
                                {
                                    vnl0 = vmulq_f64 (vfmaq_f64 (vdx0, vlo0, vukko), vinvn) ;
                                    vnl1 = vmulq_f64 (vfmaq_f64 (vdx1, vlo1, vukko), vinvn) ;
                                    vnl2 = vmulq_f64 (vfmaq_f64 (vdx2, vlo2, vukko), vinvn) ;
                                    vnl3 = vmulq_f64 (vfmaq_f64 (vdx3, vlo3, vukko), vinvn) ;
                                    vnl4 = vmulq_f64 (vfmaq_f64 (vdx4, vlo4, vukko), vinvn) ;
                                    vnl5 = vmulq_f64 (vfmaq_f64 (vdx5, vlo5, vukko), vinvn) ;
                                }
                                vst1q_f64 (lx + lp,      vnl0) ; vst1q_f64 (lx + lp + 2,  vnl1) ;
                                vst1q_f64 (lx + lp + 4,  vnl2) ; vst1q_f64 (lx + lp + 6,  vnl3) ;
                                vst1q_f64 (lx + lp + 8,  vnl4) ; vst1q_f64 (lx + lp + 10, vnl5) ;
                                float64x2_t vpl0 = vld1q_f64 (lp_prev + lp),      vpl1 = vld1q_f64 (lp_prev + lp + 2) ;
                                float64x2_t vpl2 = vld1q_f64 (lp_prev + lp + 4),  vpl3 = vld1q_f64 (lp_prev + lp + 6) ;
                                float64x2_t vpl4 = vld1q_f64 (lp_prev + lp + 8),  vpl5 = vld1q_f64 (lp_prev + lp + 10) ;
                                uint64x2_t c0 = vcgtq_f64 (vabdq_f64 (vnl0, vpl0), vfmaq_f64 (vabs, vrel, vabsq_f64 (vpl0))) ;
                                uint64x2_t c1 = vcgtq_f64 (vabdq_f64 (vnl1, vpl1), vfmaq_f64 (vabs, vrel, vabsq_f64 (vpl1))) ;
                                uint64x2_t c2 = vcgtq_f64 (vabdq_f64 (vnl2, vpl2), vfmaq_f64 (vabs, vrel, vabsq_f64 (vpl2))) ;
                                uint64x2_t c3 = vcgtq_f64 (vabdq_f64 (vnl3, vpl3), vfmaq_f64 (vabs, vrel, vabsq_f64 (vpl3))) ;
                                uint64x2_t c4 = vcgtq_f64 (vabdq_f64 (vnl4, vpl4), vfmaq_f64 (vabs, vrel, vabsq_f64 (vpl4))) ;
                                uint64x2_t c5 = vcgtq_f64 (vabdq_f64 (vnl5, vpl5), vfmaq_f64 (vabs, vrel, vabsq_f64 (vpl5))) ;
                                uint64x2_t any = vorrq_u64 (vorrq_u64 (vorrq_u64 (c0, c1), vorrq_u64 (c2, c3)), vorrq_u64 (c4, c5)) ;
                                if (__builtin_expect (vmaxvq_u32 (vreinterpretq_u32_u64 (any)) != 0u, 0))
                                {
                                    l_prop = 1 ;
                                    if (r0 < fdr)
                                    {
                                        uint64x2_t hit_c = c0 ;
                                        int vi = 0 ;
                                        if      (vmaxvq_u32 (vreinterpretq_u32_u64 (c0)) != 0u) { hit_c = c0 ; vi = 0 ; }
                                        else if (vmaxvq_u32 (vreinterpretq_u32_u64 (c1)) != 0u) { hit_c = c1 ; vi = 1 ; }
                                        else if (vmaxvq_u32 (vreinterpretq_u32_u64 (c2)) != 0u) { hit_c = c2 ; vi = 2 ; }
                                        else if (vmaxvq_u32 (vreinterpretq_u32_u64 (c3)) != 0u) { hit_c = c3 ; vi = 3 ; }
                                        else if (vmaxvq_u32 (vreinterpretq_u32_u64 (c4)) != 0u) { hit_c = c4 ; vi = 4 ; }
                                        else                                                    { hit_c = c5 ; vi = 5 ; }
                                        int lane = (vgetq_lane_u64 (hit_c, 0) != 0ULL) ? 0 : 1 ;
                                        int rhit = r0 + vi * 2 + lane ;
                                        if (rhit < fdr) fdr = rhit ;
                                    }
                                }
                                lp += 12 ;
                            }
                            while (lp + 1 < llen && l_rows [lp + 1] == l_rows [lp] + 1)
                            {
                                int r0 = l_rows [lp] ;
                                float64x2_t vdx = vld1q_f64 (X + r0) ;
                                vst1q_f64 (X + r0, vzero) ;
                                float64x2_t vlo = vld1q_f64 (lx + lp) ;
                                float64x2_t vnl = zdukk
                                    ? vfmaq_f64 (vlo, vdx, vinvo)
                                    : vmulq_f64 (vfmaq_f64 (vdx, vlo, vukko), vinvn) ;
                                vst1q_f64 (lx + lp, vnl) ;
                                float64x2_t vpl = vld1q_f64 (lp_prev + lp) ;
                                uint64x2_t cmp  = vcgtq_f64 (vabdq_f64 (vnl, vpl), vfmaq_f64 (vabs, vrel, vabsq_f64 (vpl))) ;
                                if (__builtin_expect (vmaxvq_u32 (vreinterpretq_u32_u64 (cmp)) != 0u, 0))
                                {
                                    l_prop = 1 ;
                                    if (r0 < fdr)
                                    {
                                        int lane = (vgetq_lane_u64 (cmp, 0) != 0ULL) ? 0 : 1 ;
                                        if (r0 + lane < fdr) fdr = r0 + lane ;
                                    }
                                }
                                lp += 2 ;
                            }
                        }
#endif
                        for ( ; lp < llen ; lp++)
                        {
                            int rl = l_rows [lp] ;
                            double dx = X [rl] ;
                            X [rl] = 0.0 ;
                            double nl = (dukk == 0.0)
                                ? (lx [lp] + dx * inv_old)
                                : ((lx [lp] * ukk_old + dx) * inv_new) ;
                            lx [lp] = nl ;
                            double pl = lp_prev [lp] ;
                            if (fabs (nl - pl) > lx_rel * fabs (pl) + lx_abs)
                            {
                                l_prop = 1 ;
                                if (rl < fdr) fdr = rl ;
                            }
                        }
                        if (l_prop)
                        {
                            col_l_dirty [kg] = 1 ;
                            col_fdr [kg]     = fdr ;
                            dirty_l_cols [n_dirty_l++] = kg ;
                        }
                        else
                        {
                            st->calls_valcut++ ;
                        }
                        continue ;
                    }
                    for (int lp = 0 ; lp < llen ; lp++) X [l_rows [lp]] = 0.0 ;
                    start_up = 0 ;
                    for (int p = az_p [kg], p1 = az_p [kg + 1] ; p < p1 ; p++)
                        X [az_s [p].orig_pos] = azs [az_s [p].lu_slot] ;
                }
                else
                {
                    int r_cut = (r_dirty < kl) ? r_dirty : kl ;
                    for (int p = az_p [kg], p1 = az_p [kg + 1] ; p < p1 ; p++)
                    {
                        int rl = az_s [p].orig_pos ;
                        if (rl >= r_cut) X [rl] = azs [az_s [p].lu_slot] ;
                    }
                    for (int up = 0 ; up < fup ; up++)
                    {
                        double ujk = ux [up] ;
                        if (ujk == 0.0) continue ;
                        int jg = k1 + u_rows [up] ;
                        if (cm [jg].l_max_row < r_cut) continue ;
                        int jllen = cm [jg].l_len ;
                        const int * restrict jlr = l_pool + cm [jg].l_list_off ;
                        const double * restrict jlx = (!use_valcut || col_l_dirty [jg])
                            ? (lv + cm [jg].l_slot)
                            : (lx_prev + (cm [jg].l_slot - n)) ;
                        int lo = lower_bound_int (jlr, jllen, r_cut) ;
                        flat_scatter_f64 (X, jlr + lo, jlx + lo, ujk, jllen - lo) ;
                    }
                    start_up = fup ;
                }
            }
            else
            {
                for (int p = az_p [kg], p1 = az_p [kg + 1] ; p < p1 ; p++)
                    X [az_s [p].orig_pos] = azs [az_s [p].lu_slot] ;
            }

            cols_factored++ ;
            for (int up = start_up ; up < ulen ; up++)
            {
                int jl = u_rows [up] ;
                double ujk = X [jl] ;
                X [jl] = 0.0 ;
                ux [up] = ujk ;
                if (ujk == 0.0) continue ;
                int jg = k1 + jl ;
                const double * restrict jlx = (!use_valcut || col_l_dirty [jg])
                    ? (lv + cm [jg].l_slot)
                    : (lx_prev + (cm [jg].l_slot - n)) ;
                flat_scatter_f64 (X, l_pool + cm [jg].l_list_off, jlx, ujk, cm [jg].l_len) ;
            }

            double ukk = X [kl] ;
            X [kl] = 0.0 ;
            double inv_u = 1.0 / ukk ;
            if (__builtin_expect (!(inv_u - inv_u == 0.0), 0)) bad = 1ULL ;
            lv [kg] = inv_u ;

            int llen = cm [kg].l_len ;
            const int * restrict l_rows = l_pool + cm [kg].l_list_off ;
            double * restrict lx        = lv     + cm [kg].l_slot ;
            int fdr = nk + 1 ;
            uint8_t l_prop = 0 ;

            if (use_valcut)
            {
                const double * restrict lp_prev = lx_prev + (cm [kg].l_slot - n) ;
                int lp = 0 ;
#if defined(__aarch64__)
                if (llen >= 2)
                {
                    float64x2_t vinv  = vdupq_n_f64 (inv_u) ;
                    float64x2_t vzero = vdupq_n_f64 (0.0) ;
                    float64x2_t vrel  = vdupq_n_f64 (lx_rel) ;
                    float64x2_t vabs  = vdupq_n_f64 (lx_abs) ;
                    while (lp + 11 < llen && l_rows [lp + 11] == l_rows [lp] + 11)
                    {
                        int r0 = l_rows [lp] ;
                        float64x2_t vx0 = vld1q_f64 (X + r0),      vx1 = vld1q_f64 (X + r0 + 2) ;
                        float64x2_t vx2 = vld1q_f64 (X + r0 + 4),  vx3 = vld1q_f64 (X + r0 + 6) ;
                        float64x2_t vx4 = vld1q_f64 (X + r0 + 8),  vx5 = vld1q_f64 (X + r0 + 10) ;
                        vst1q_f64 (X + r0,      vzero) ; vst1q_f64 (X + r0 + 2,  vzero) ;
                        vst1q_f64 (X + r0 + 4,  vzero) ; vst1q_f64 (X + r0 + 6,  vzero) ;
                        vst1q_f64 (X + r0 + 8,  vzero) ; vst1q_f64 (X + r0 + 10, vzero) ;
                        float64x2_t vnl0 = vmulq_f64 (vx0, vinv), vnl1 = vmulq_f64 (vx1, vinv) ;
                        float64x2_t vnl2 = vmulq_f64 (vx2, vinv), vnl3 = vmulq_f64 (vx3, vinv) ;
                        float64x2_t vnl4 = vmulq_f64 (vx4, vinv), vnl5 = vmulq_f64 (vx5, vinv) ;
                        vst1q_f64 (lx + lp,      vnl0) ; vst1q_f64 (lx + lp + 2,  vnl1) ;
                        vst1q_f64 (lx + lp + 4,  vnl2) ; vst1q_f64 (lx + lp + 6,  vnl3) ;
                        vst1q_f64 (lx + lp + 8,  vnl4) ; vst1q_f64 (lx + lp + 10, vnl5) ;
                        float64x2_t vpl0 = vld1q_f64 (lp_prev + lp),      vpl1 = vld1q_f64 (lp_prev + lp + 2) ;
                        float64x2_t vpl2 = vld1q_f64 (lp_prev + lp + 4),  vpl3 = vld1q_f64 (lp_prev + lp + 6) ;
                        float64x2_t vpl4 = vld1q_f64 (lp_prev + lp + 8),  vpl5 = vld1q_f64 (lp_prev + lp + 10) ;
                        uint64x2_t c0 = vcgtq_f64 (vabdq_f64 (vnl0, vpl0), vfmaq_f64 (vabs, vrel, vabsq_f64 (vpl0))) ;
                        uint64x2_t c1 = vcgtq_f64 (vabdq_f64 (vnl1, vpl1), vfmaq_f64 (vabs, vrel, vabsq_f64 (vpl1))) ;
                        uint64x2_t c2 = vcgtq_f64 (vabdq_f64 (vnl2, vpl2), vfmaq_f64 (vabs, vrel, vabsq_f64 (vpl2))) ;
                        uint64x2_t c3 = vcgtq_f64 (vabdq_f64 (vnl3, vpl3), vfmaq_f64 (vabs, vrel, vabsq_f64 (vpl3))) ;
                        uint64x2_t c4 = vcgtq_f64 (vabdq_f64 (vnl4, vpl4), vfmaq_f64 (vabs, vrel, vabsq_f64 (vpl4))) ;
                        uint64x2_t c5 = vcgtq_f64 (vabdq_f64 (vnl5, vpl5), vfmaq_f64 (vabs, vrel, vabsq_f64 (vpl5))) ;
                        uint64x2_t any = vorrq_u64 (vorrq_u64 (vorrq_u64 (c0, c1), vorrq_u64 (c2, c3)), vorrq_u64 (c4, c5)) ;
                        if (__builtin_expect (vmaxvq_u32 (vreinterpretq_u32_u64 (any)) != 0u, 0))
                        {
                            l_prop = 1 ;
                            if (r0 < fdr)
                            {
                                uint64x2_t hit_c = c0 ;
                                int vi = 0 ;
                                if      (vmaxvq_u32 (vreinterpretq_u32_u64 (c0)) != 0u) { hit_c = c0 ; vi = 0 ; }
                                else if (vmaxvq_u32 (vreinterpretq_u32_u64 (c1)) != 0u) { hit_c = c1 ; vi = 1 ; }
                                else if (vmaxvq_u32 (vreinterpretq_u32_u64 (c2)) != 0u) { hit_c = c2 ; vi = 2 ; }
                                else if (vmaxvq_u32 (vreinterpretq_u32_u64 (c3)) != 0u) { hit_c = c3 ; vi = 3 ; }
                                else if (vmaxvq_u32 (vreinterpretq_u32_u64 (c4)) != 0u) { hit_c = c4 ; vi = 4 ; }
                                else                                                    { hit_c = c5 ; vi = 5 ; }
                                int lane = (vgetq_lane_u64 (hit_c, 0) != 0ULL) ? 0 : 1 ;
                                int rhit = r0 + vi * 2 + lane ;
                                if (rhit < fdr) fdr = rhit ;
                            }
                        }
                        lp += 12 ;
                    }
                    while (lp + 1 < llen && l_rows [lp + 1] == l_rows [lp] + 1)
                    {
                        int r0 = l_rows [lp] ;
                        float64x2_t vx  = vld1q_f64 (X + r0) ;
                        vst1q_f64 (X + r0, vzero) ;
                        float64x2_t vnl = vmulq_f64 (vx, vinv) ;
                        vst1q_f64 (lx + lp, vnl) ;
                        float64x2_t vpl = vld1q_f64 (lp_prev + lp) ;
                        uint64x2_t cmp  = vcgtq_f64 (vabdq_f64 (vnl, vpl), vfmaq_f64 (vabs, vrel, vabsq_f64 (vpl))) ;
                        if (__builtin_expect (vmaxvq_u32 (vreinterpretq_u32_u64 (cmp)) != 0u, 0))
                        {
                            l_prop = 1 ;
                            if (r0 < fdr)
                            {
                                int lane = (vgetq_lane_u64 (cmp, 0) != 0ULL) ? 0 : 1 ;
                                if (r0 + lane < fdr) fdr = r0 + lane ;
                            }
                        }
                        lp += 2 ;
                    }
                }
#endif
                for ( ; lp < llen ; lp++)
                {
                    int rl = l_rows [lp] ;
                    double nl = X [rl] * inv_u ;
                    X [rl] = 0.0 ;
                    lx [lp] = nl ;
                    double pl = lp_prev [lp] ;
                    if (fabs (nl - pl) > lx_rel * fabs (pl) + lx_abs)
                    {
                        l_prop = 1 ;
                        if (rl < fdr) fdr = rl ;
                    }
                }
                if (!l_prop && llen > 0) st->calls_valcut++ ;
            }
            else
            {
                for (int lp = 0 ; lp < llen ; lp++)
                {
                    int rl = l_rows [lp] ;
                    double nl = X [rl] * inv_u ;
                    X [rl] = 0.0 ;
                    uint64_t nb, ob ;
                    memcpy (&nb, &nl, 8) ;
                    memcpy (&ob, &lx [lp], 8) ;
                    if (nb != ob)
                    {
                        lx [lp] = nl ;
                        l_prop = 1 ;
                        if (rl < fdr) fdr = rl ;
                    }
                }
            }

            if (l_prop)
            {
                col_l_dirty [kg] = 1 ;
                col_fdr [kg]     = fdr ;
                dirty_l_cols [n_dirty_l++] = kg ;
            }
        }
    }

    if (use_valcut && bad == 0ULL)
    {
        for (int i = 0 ; i < n_dirty_l ; i++)
        {
            int kg = dirty_l_cols [i] ;
            col_l_dirty [kg] = 0 ;
            int llen = cm [kg].l_len ;
            if (llen > 0)
            {
                int sl = cm [kg].l_slot ;
                memcpy (lx_prev + (sl - n), lv + sl, (size_t) llen * sizeof (double)) ;
            }
        }
    }
    else
    {
        for (int i = 0 ; i < n_dirty_l ; i++)
            col_l_dirty [dirty_l_cols [i]] = 0 ;
        if (bad != 0ULL) st->f_lx_prev_valid = 0 ;
    }

    st->calls_ref_inc++ ;
    if (st->n_layer0 > 0 && min_dirty_kg >= st->n_layer0)
        st->calls_l0_skipped++ ;
    st->inc_cols_run += (unsigned long long) cols_factored ;
    st->inc_cols_tot += (unsigned long long) (st->n_layer0 + st->n_layer1) ;
    return bad ;
}

/* -------------------------------------------------------------------------- */
/* Contiguous-CSC Sparse-RHS Zero-Skipping AVX-512 SpTRSV (FP32 & FP64)       */
/* -------------------------------------------------------------------------- */

KLU_JIT_AVX512_FMA
static void klu_jit_flat_csc_sptrsv_f32 (const KluJitState *st, float * restrict X)
{
    const float * restrict lv      = st->lu_val_f32 ;
    const int * restrict R         = st->f_R ;
    const JitColMeta * restrict cm = st->f_cols ;
    const int * restrict l_pool    = st->f_row_pool ;
    const int * restrict u_rows_a  = st->f_u_col_rows ;
    const int * restrict off_rows  = st->f_off_rows ;

    for (int b = st->nblocks - 1 ; b >= 0 ; )
    {
        int k1 = R [b], k2 = R [b + 1], nk = k2 - k1 ;
        if (nk == 1)
        {
            int b_lo = b ;
            while (b_lo > 0 && (R [b_lo] - R [b_lo - 1]) == 1)
                b_lo-- ;
            int r_lo = R [b_lo] ;
            for (int c = k2 - 1 ; c >= r_lo ; c--)
            {
                float xc = X [c] ;
                if (xc == 0.0f) continue ;
                xc *= lv [c] ;
                X [c] = xc ;
                int olen = cm [c].off_len ;
                if (olen > 0)
                    flat_scatter_f32 (X, off_rows + cm [c].off_col_off,
                                      lv + cm [c].off_slot, xc, olen) ;
            }
            b = b_lo - 1 ;
            continue ;
        }

        /* Forward L solve (CSC column-oriented with sparse-RHS zero skip!) */
        float * restrict Xb = X + k1 ;
        for (int c = k1 ; c < k2 ; c++)
        {
            float xc = X [c] ;
            if (xc == 0.0f) continue ;
            int llen = cm [c].l_len ;
            if (llen > 0)
                flat_scatter_f32 (Xb, l_pool + cm [c].l_list_off,
                                  lv + cm [c].l_slot, xc, llen) ;
        }

        /* Backward U + Off solve (CSC column-oriented with sparse-RHS zero skip!) */
        for (int c = k2 - 1 ; c >= k1 ; c--)
        {
            float xc = X [c] ;
            if (xc == 0.0f) continue ;
            xc *= lv [c] ;
            X [c] = xc ;
            int ulen = cm [c].u_len ;
            if (ulen > 0)
                flat_scatter_f32 (Xb, u_rows_a + cm [c].u_col_off,
                                  lv + cm [c].u_slot, xc, ulen) ;
            int olen = cm [c].off_len ;
            if (olen > 0)
                flat_scatter_f32 (X, off_rows + cm [c].off_col_off,
                                  lv + cm [c].off_slot, xc, olen) ;
        }
        b-- ;
    }
}

KLU_JIT_AVX512_FMA
static void klu_jit_flat_csc_sptrsv_f64 (const KluJitState *st, double * restrict X)
{
    const double * restrict lv     = st->lu_val ;
    const int * restrict R         = st->f_R ;
    const JitColMeta * restrict cm = st->f_cols ;
    const int * restrict l_pool    = st->f_row_pool ;
    const int * restrict u_rows_a  = st->f_u_col_rows ;
    const int * restrict off_rows  = st->f_off_rows ;

    for (int b = st->nblocks - 1 ; b >= 0 ; )
    {
        int k1 = R [b], k2 = R [b + 1], nk = k2 - k1 ;
        if (nk == 1)
        {
            int b_lo = b ;
            while (b_lo > 0 && (R [b_lo] - R [b_lo - 1]) == 1)
                b_lo-- ;
            int r_lo = R [b_lo] ;
            for (int c = k2 - 1 ; c >= r_lo ; c--)
            {
                double xc = X [c] ;
                if (xc == 0.0) continue ;
                xc *= lv [c] ;
                X [c] = xc ;
                int olen = cm [c].off_len ;
                if (olen > 0)
                    flat_scatter_f64 (X, off_rows + cm [c].off_col_off,
                                      lv + cm [c].off_slot, xc, olen) ;
            }
            b = b_lo - 1 ;
            continue ;
        }

        double * restrict Xb = X + k1 ;
        for (int c = k1 ; c < k2 ; c++)
        {
            double xc = X [c] ;
            if (xc == 0.0) continue ;
            int llen = cm [c].l_len ;
            if (llen > 0)
                flat_scatter_f64 (Xb, l_pool + cm [c].l_list_off,
                                  lv + cm [c].l_slot, xc, llen) ;
        }

        for (int c = k2 - 1 ; c >= k1 ; c--)
        {
            double xc = X [c] ;
            if (xc == 0.0) continue ;
            xc *= lv [c] ;
            X [c] = xc ;
            int ulen = cm [c].u_len ;
            if (ulen > 0)
                flat_scatter_f64 (Xb, u_rows_a + cm [c].u_col_off,
                                  lv + cm [c].u_slot, xc, ulen) ;
            int olen = cm [c].off_len ;
            if (olen > 0)
                flat_scatter_f64 (X, off_rows + cm [c].off_col_off,
                                  lv + cm [c].off_slot, xc, olen) ;
        }
        b-- ;
    }
}

/* -------------------------------------------------------------------------- */
/* L1i-Resident 4-Accumulator + Sparse-Prefix-Skipping Flat-CSR SpTRSV        */
/* -------------------------------------------------------------------------- */

KLU_JIT_AVX2_FMA
static inline double flat_dot_seq_f64
(
    const double * restrict X,
    const int32_t * restrict cols,
    const double * restrict lv,
    int deg,
    double acc
)
{
#if defined(__aarch64__)
    int m = 0 ;
    if (deg >= 12)
    {
        float64x2_t v0 = vdupq_n_f64 (0.0), v1 = v0, v2 = v0, v3 = v0, v4 = v0, v5 = v0 ;
        for ( ; m + 11 < deg ; m += 12)
        {
            float64x2_t x0 = vcombine_f64 (vld1_f64 (X + cols [m + 0]),  vld1_f64 (X + cols [m + 1])) ;
            float64x2_t x1 = vcombine_f64 (vld1_f64 (X + cols [m + 2]),  vld1_f64 (X + cols [m + 3])) ;
            float64x2_t x2 = vcombine_f64 (vld1_f64 (X + cols [m + 4]),  vld1_f64 (X + cols [m + 5])) ;
            float64x2_t x3 = vcombine_f64 (vld1_f64 (X + cols [m + 6]),  vld1_f64 (X + cols [m + 7])) ;
            float64x2_t x4 = vcombine_f64 (vld1_f64 (X + cols [m + 8]),  vld1_f64 (X + cols [m + 9])) ;
            float64x2_t x5 = vcombine_f64 (vld1_f64 (X + cols [m + 10]), vld1_f64 (X + cols [m + 11])) ;
            v0 = vfmaq_f64 (v0, x0, vld1q_f64 (lv + m + 0)) ;
            v1 = vfmaq_f64 (v1, x1, vld1q_f64 (lv + m + 2)) ;
            v2 = vfmaq_f64 (v2, x2, vld1q_f64 (lv + m + 4)) ;
            v3 = vfmaq_f64 (v3, x3, vld1q_f64 (lv + m + 6)) ;
            v4 = vfmaq_f64 (v4, x4, vld1q_f64 (lv + m + 8)) ;
            v5 = vfmaq_f64 (v5, x5, vld1q_f64 (lv + m + 10)) ;
        }
        for ( ; m + 3 < deg ; m += 4)
        {
            float64x2_t x0 = vcombine_f64 (vld1_f64 (X + cols [m + 0]), vld1_f64 (X + cols [m + 1])) ;
            float64x2_t x1 = vcombine_f64 (vld1_f64 (X + cols [m + 2]), vld1_f64 (X + cols [m + 3])) ;
            v0 = vfmaq_f64 (v0, x0, vld1q_f64 (lv + m + 0)) ;
            v1 = vfmaq_f64 (v1, x1, vld1q_f64 (lv + m + 2)) ;
        }
        float64x2_t sum = vaddq_f64 (vaddq_f64 (vaddq_f64 (v0, v1), vaddq_f64 (v2, v3)), vaddq_f64 (v4, v5)) ;
        acc -= vaddvq_f64 (sum) ;
    }
    else if (deg >= 6)
    {
        double s0 = acc, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, s5 = 0.0 ;
        s0 -= X [cols [0]] * lv [0] ; s1 -= X [cols [1]] * lv [1] ;
        s2 -= X [cols [2]] * lv [2] ; s3 -= X [cols [3]] * lv [3] ;
        s4 -= X [cols [4]] * lv [4] ; s5 -= X [cols [5]] * lv [5] ;
        acc = ((s0 + s1) + (s2 + s3)) + (s4 + s5) ;
        m = 6 ;
    }
    for ( ; m + 1 < deg ; m += 2)
        acc -= X [cols [m]] * lv [m] + X [cols [m + 1]] * lv [m + 1] ;
    if (m < deg)
        acc -= X [cols [m]] * lv [m] ;
    return acc ;
#else
    if (deg >= 4)
    {
        double s0 = acc, s1 = 0.0 ;
        int m = 0 ;
        for ( ; m + 1 < deg ; m += 2)
        {
            s0 -= X [cols [m]]     * lv [m] ;
            s1 -= X [cols [m + 1]] * lv [m + 1] ;
        }
        if (m < deg)
            s0 -= X [cols [m]] * lv [m] ;
        return s0 + s1 ;
    }
    for (int m = 0 ; m < deg ; m++)
        acc -= X [cols [m]] * lv [m] ;
    return acc ;
#endif
}

KLU_JIT_AVX2_FMA
static inline double flat_dot_terms_f64
(
    const double * restrict X,
    const CsrTerm * restrict terms,
    const double * restrict lv,
    int deg,
    double acc
)
{
#if defined(__aarch64__)
    int m = 0 ;
    if (deg >= 12)
    {
        float64x2_t v0 = vdupq_n_f64 (0.0), v1 = v0, v2 = v0, v3 = v0, v4 = v0, v5 = v0 ;
        for ( ; m + 11 < deg ; m += 12)
        {
            float64x2_t x0 = vcombine_f64 (vld1_f64 (X + terms [m + 0].col),  vld1_f64 (X + terms [m + 1].col)) ;
            float64x2_t l0 = vcombine_f64 (vld1_f64 (lv + terms [m + 0].lu_slot), vld1_f64 (lv + terms [m + 1].lu_slot)) ;
            float64x2_t x1 = vcombine_f64 (vld1_f64 (X + terms [m + 2].col),  vld1_f64 (X + terms [m + 3].col)) ;
            float64x2_t l1 = vcombine_f64 (vld1_f64 (lv + terms [m + 2].lu_slot), vld1_f64 (lv + terms [m + 3].lu_slot)) ;
            float64x2_t x2 = vcombine_f64 (vld1_f64 (X + terms [m + 4].col),  vld1_f64 (X + terms [m + 5].col)) ;
            float64x2_t l2 = vcombine_f64 (vld1_f64 (lv + terms [m + 4].lu_slot), vld1_f64 (lv + terms [m + 5].lu_slot)) ;
            float64x2_t x3 = vcombine_f64 (vld1_f64 (X + terms [m + 6].col),  vld1_f64 (X + terms [m + 7].col)) ;
            float64x2_t l3 = vcombine_f64 (vld1_f64 (lv + terms [m + 6].lu_slot), vld1_f64 (lv + terms [m + 7].lu_slot)) ;
            float64x2_t x4 = vcombine_f64 (vld1_f64 (X + terms [m + 8].col),  vld1_f64 (X + terms [m + 9].col)) ;
            float64x2_t l4 = vcombine_f64 (vld1_f64 (lv + terms [m + 8].lu_slot), vld1_f64 (lv + terms [m + 9].lu_slot)) ;
            float64x2_t x5 = vcombine_f64 (vld1_f64 (X + terms [m + 10].col), vld1_f64 (X + terms [m + 11].col)) ;
            float64x2_t l5 = vcombine_f64 (vld1_f64 (lv + terms [m + 10].lu_slot), vld1_f64 (lv + terms [m + 11].lu_slot)) ;
            v0 = vfmaq_f64 (v0, x0, l0) ; v1 = vfmaq_f64 (v1, x1, l1) ;
            v2 = vfmaq_f64 (v2, x2, l2) ; v3 = vfmaq_f64 (v3, x3, l3) ;
            v4 = vfmaq_f64 (v4, x4, l4) ; v5 = vfmaq_f64 (v5, x5, l5) ;
        }
        float64x2_t sum = vaddq_f64 (vaddq_f64 (vaddq_f64 (v0, v1), vaddq_f64 (v2, v3)), vaddq_f64 (v4, v5)) ;
        acc -= vaddvq_f64 (sum) ;
    }
    if (m + 5 < deg)
    {
        double s0 = acc, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, s5 = 0.0 ;
        for ( ; m + 5 < deg ; m += 6)
        {
            s0 -= X [terms [m + 0].col] * lv [terms [m + 0].lu_slot] ;
            s1 -= X [terms [m + 1].col] * lv [terms [m + 1].lu_slot] ;
            s2 -= X [terms [m + 2].col] * lv [terms [m + 2].lu_slot] ;
            s3 -= X [terms [m + 3].col] * lv [terms [m + 3].lu_slot] ;
            s4 -= X [terms [m + 4].col] * lv [terms [m + 4].lu_slot] ;
            s5 -= X [terms [m + 5].col] * lv [terms [m + 5].lu_slot] ;
        }
        acc = ((s0 + s1) + (s2 + s3)) + (s4 + s5) ;
    }
    for ( ; m < deg ; m++)
        acc -= X [terms [m].col] * lv [terms [m].lu_slot] ;
    return acc ;
#else
    if (deg >= 4)
    {
        double s0 = acc, s1 = 0.0 ;
        int m = 0 ;
        for ( ; m + 1 < deg ; m += 2)
        {
            s0 -= X [terms [m].col]     * lv [terms [m].lu_slot] ;
            s1 -= X [terms [m + 1].col] * lv [terms [m + 1].lu_slot] ;
        }
        if (m < deg)
            s0 -= X [terms [m].col] * lv [terms [m].lu_slot] ;
        return s0 + s1 ;
    }
    for (int m = 0 ; m < deg ; m++)
        acc -= X [terms [m].col] * lv [terms [m].lu_slot] ;
    return acc ;
#endif
}

KLU_JIT_AVX2_FMA
static void klu_jit_flat_csr_sptrsv_f64 (const KluJitState *st, double * restrict X)
{
    const double * restrict lv      = st->lu_val ;
    const int * restrict R          = st->f_R ;
    const int * restrict off_rp     = st->f_off_rp ;
    const int * restrict off_slot   = st->f_off_slot ;
    const int32_t * restrict off_c  = st->f_off_col ;
    const int * restrict l_rp       = st->f_l_rp ;
    const CsrTerm * restrict l_csr  = st->f_l_csr ;
    const int * restrict u_rp       = st->f_u_rp ;
    const int * restrict u_slot     = st->f_u_slot ;
    const int32_t * restrict u_c    = st->f_u_col ;

    for (int b = st->nblocks - 1 ; b >= 0 ; )
    {
        int k1 = R [b], k2 = R [b + 1], nk = k2 - k1 ;
        if (nk == 1)
        {
            int b_lo = b ;
            while (b_lo > 0 && (R [b_lo] - R [b_lo - 1]) == 1)
                b_lo-- ;
            for (int r = k2 - 1 ; r >= R [b_lo] ; r--)
            {
                int o0 = off_rp [r], no = off_rp [r + 1] - o0 ;
                double s = (no > 0) ? flat_dot_seq_f64 (X, off_c + o0, lv + off_slot [r], no, X [r]) : X [r] ;
                X [r] = s * lv [r] ;
            }
            b = b_lo - 1 ;
            continue ;
        }

        int blk_fnz = k2 ;
        for (int r = k1 ; r < k2 ; r++)
        {
            int o0 = off_rp [r], no = off_rp [r + 1] - o0 ;
            int l0 = l_rp [r],   nl = l_rp [r + 1] - l0 ;
            double s = X [r] ;
            if (no > 0) s = flat_dot_seq_f64 (X, off_c + o0, lv + off_slot [r], no, s) ;
            if (nl > 0 && r > blk_fnz)
                s = flat_dot_terms_f64 (X, l_csr + l0, lv, nl, s) ;
            X [r] = s ;
            if (s != 0.0 && r < blk_fnz) blk_fnz = r ;
        }

        for (int r = k2 - 1 ; r >= k1 ; r--)
        {
            int u0 = u_rp [r], nu = u_rp [r + 1] - u0 ;
            double s = (nu > 0) ? flat_dot_seq_f64 (X, u_c + u0, lv + u_slot [r], nu, X [r]) : X [r] ;
            X [r] = s * lv [r] ;
        }
        b-- ;
    }
}

KLU_JIT_AVX2_FMA
static inline float flat_dot_seq_f32
(
    const float * restrict X,
    const int32_t * restrict cols,
    const float * restrict lv,
    int deg,
    float acc
)
{
    int m = 0 ;
#if defined(__aarch64__)
    if (deg >= 24)
    {
        float32x4_t v0 = vdupq_n_f32 (0.0f), v1 = v0, v2 = v0, v3 = v0, v4 = v0, v5 = v0 ;
        for ( ; m + 23 < deg ; m += 24)
        {
            float32x4_t x0 = { X [cols [m + 0]],  X [cols [m + 1]],  X [cols [m + 2]],  X [cols [m + 3]] } ;
            float32x4_t x1 = { X [cols [m + 4]],  X [cols [m + 5]],  X [cols [m + 6]],  X [cols [m + 7]] } ;
            float32x4_t x2 = { X [cols [m + 8]],  X [cols [m + 9]],  X [cols [m + 10]], X [cols [m + 11]] } ;
            float32x4_t x3 = { X [cols [m + 12]], X [cols [m + 13]], X [cols [m + 14]], X [cols [m + 15]] } ;
            float32x4_t x4 = { X [cols [m + 16]], X [cols [m + 17]], X [cols [m + 18]], X [cols [m + 19]] } ;
            float32x4_t x5 = { X [cols [m + 20]], X [cols [m + 21]], X [cols [m + 22]], X [cols [m + 23]] } ;
            v0 = vfmaq_f32 (v0, x0, vld1q_f32 (lv + m + 0)) ;
            v1 = vfmaq_f32 (v1, x1, vld1q_f32 (lv + m + 4)) ;
            v2 = vfmaq_f32 (v2, x2, vld1q_f32 (lv + m + 8)) ;
            v3 = vfmaq_f32 (v3, x3, vld1q_f32 (lv + m + 12)) ;
            v4 = vfmaq_f32 (v4, x4, vld1q_f32 (lv + m + 16)) ;
            v5 = vfmaq_f32 (v5, x5, vld1q_f32 (lv + m + 20)) ;
        }
        float32x4_t sum = vaddq_f32 (vaddq_f32 (vaddq_f32 (v0, v1), vaddq_f32 (v2, v3)), vaddq_f32 (v4, v5)) ;
        acc -= vaddvq_f32 (sum) ;
    }
    if (m + 5 < deg)
    {
        float s0 = acc, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f ;
        for ( ; m + 5 < deg ; m += 6)
        {
            s0 -= X [cols [m + 0]] * lv [m + 0] ; s1 -= X [cols [m + 1]] * lv [m + 1] ;
            s2 -= X [cols [m + 2]] * lv [m + 2] ; s3 -= X [cols [m + 3]] * lv [m + 3] ;
            s4 -= X [cols [m + 4]] * lv [m + 4] ; s5 -= X [cols [m + 5]] * lv [m + 5] ;
        }
        acc = ((s0 + s1) + (s2 + s3)) + (s4 + s5) ;
    }
#else
    if (deg >= 4)
    {
        float s0 = acc, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f ;
        for ( ; m + 3 < deg ; m += 4)
        {
            s0 -= X [cols [m]]     * lv [m] ;
            s1 -= X [cols [m + 1]] * lv [m + 1] ;
            s2 -= X [cols [m + 2]] * lv [m + 2] ;
            s3 -= X [cols [m + 3]] * lv [m + 3] ;
        }
        acc = (s0 + s1) + (s2 + s3) ;
    }
#endif
    for ( ; m < deg ; m++)
        acc -= X [cols [m]] * lv [m] ;
    return acc ;
}

KLU_JIT_AVX2_FMA
static inline float flat_dot_terms_f32
(
    const float * restrict X,
    const CsrTerm * restrict terms,
    const float * restrict lv,
    int deg,
    float acc
)
{
    int m = 0 ;
#if defined(__aarch64__)
    if (deg >= 6)
    {
        float s0 = acc, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f ;
        for ( ; m + 5 < deg ; m += 6)
        {
            s0 -= X [terms [m + 0].col] * lv [terms [m + 0].lu_slot] ;
            s1 -= X [terms [m + 1].col] * lv [terms [m + 1].lu_slot] ;
            s2 -= X [terms [m + 2].col] * lv [terms [m + 2].lu_slot] ;
            s3 -= X [terms [m + 3].col] * lv [terms [m + 3].lu_slot] ;
            s4 -= X [terms [m + 4].col] * lv [terms [m + 4].lu_slot] ;
            s5 -= X [terms [m + 5].col] * lv [terms [m + 5].lu_slot] ;
        }
        acc = ((s0 + s1) + (s2 + s3)) + (s4 + s5) ;
    }
#else
    if (deg >= 4)
    {
        float s0 = acc, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f ;
        for ( ; m + 3 < deg ; m += 4)
        {
            s0 -= X [terms [m].col]     * lv [terms [m].lu_slot] ;
            s1 -= X [terms [m + 1].col] * lv [terms [m + 1].lu_slot] ;
            s2 -= X [terms [m + 2].col] * lv [terms [m + 2].lu_slot] ;
            s3 -= X [terms [m + 3].col] * lv [terms [m + 3].lu_slot] ;
        }
        acc = (s0 + s1) + (s2 + s3) ;
    }
#endif
    for ( ; m < deg ; m++)
        acc -= X [terms [m].col] * lv [terms [m].lu_slot] ;
    return acc ;
}

KLU_JIT_AVX2_FMA
static void klu_jit_flat_csr_sptrsv_f32 (const KluJitState *st, float * restrict X)
{
    const float * restrict lv       = st->lu_val_f32 ;
    const int * restrict R          = st->f_R ;
    const int * restrict off_rp     = st->f_off_rp ;
    const int * restrict off_slot   = st->f_off_slot ;
    const int32_t * restrict off_c  = st->f_off_col ;
    const int * restrict l_rp       = st->f_l_rp ;
    const CsrTerm * restrict l_csr  = st->f_l_csr ;
    const int * restrict u_rp       = st->f_u_rp ;
    const int * restrict u_slot     = st->f_u_slot ;
    const int32_t * restrict u_c    = st->f_u_col ;

    for (int b = st->nblocks - 1 ; b >= 0 ; )
    {
        int k1 = R [b], k2 = R [b + 1], nk = k2 - k1 ;
        if (nk == 1)
        {
            int b_lo = b ;
            while (b_lo > 0 && (R [b_lo] - R [b_lo - 1]) == 1)
                b_lo-- ;
            for (int r = k2 - 1 ; r >= R [b_lo] ; r--)
            {
                int o0 = off_rp [r], no = off_rp [r + 1] - o0 ;
                float s = (no > 0) ? flat_dot_seq_f32 (X, off_c + o0, lv + off_slot [r], no, X [r]) : X [r] ;
                X [r] = s * lv [r] ;
            }
            b = b_lo - 1 ;
            continue ;
        }

        int blk_fnz = k2 ;
        for (int r = k1 ; r < k2 ; r++)
        {
            int o0 = off_rp [r], no = off_rp [r + 1] - o0 ;
            int l0 = l_rp [r],   nl = l_rp [r + 1] - l0 ;
            float s = X [r] ;
            if (no > 0) s = flat_dot_seq_f32 (X, off_c + o0, lv + off_slot [r], no, s) ;
            if (nl > 0 && r > blk_fnz)
                s = flat_dot_terms_f32 (X, l_csr + l0, lv, nl, s) ;
            X [r] = s ;
            if (s != 0.0f && r < blk_fnz) blk_fnz = r ;
        }

        for (int r = k2 - 1 ; r >= k1 ; r--)
        {
            int u0 = u_rp [r], nu = u_rp [r + 1] - u0 ;
            float s = (nu > 0) ? flat_dot_seq_f32 (X, u_c + u0, lv + u_slot [r], nu, X [r]) : X [r] ;
            X [r] = s * lv [r] ;
        }
        b-- ;
    }
}

/* -------------------------------------------------------------------------- */
/* Full Refresh of Equilibration az_scale[], az_scaled[], & Full Factor       */
/* -------------------------------------------------------------------------- */

static inline uint64_t klu_jit_hash_inv_rs (const double *invRs, int n)
{
    if (!invRs || n <= 0) return 0ULL ;
    const uint64_t * restrict u = (const uint64_t *) invRs ;
    uint64_t h = 0xcbf29ce484222325ULL ^ ((uint64_t) (uint32_t) n * 0x9e3779b97f4a7c15ULL) ;
    for (int k = 0 ; k < n ; k++)
        h = (h ^ u [k]) * 0x100000001b3ULL ;
    return h ^ (h >> 33) ;
}

static void klu_jit_build_equilibration
(
    KluJitState *st,
    const int *Ap,
    const int *Ai,
    const double *Az,
    const int *Q,
    const double *invRs,
    unsigned long long inv_rs_ver
)
{
    const int n = st->n ;
    double * restrict sc = st->az_scale ;
    double * restrict cs = st->cs_perm ;

    for (int kg = 0 ; kg < n ; kg++)
    {
        int oldcol = Q [kg] ;
        int p0 = Ap [oldcol], p1 = Ap [oldcol + 1] ;
        double col_cs = 1.0 ;
        if (st->is_fp32)
        {
            double cmax = 0.0 ;
            for (int p = p0 ; p < p1 ; p++)
            {
                double rs_mul = invRs ? invRs [Ai [p]] : 1.0 ;
                double av = fabs (Az [p] * rs_mul) ;
                if (av > cmax) cmax = av ;
            }
            if (cmax > 0.0 && isfinite (cmax))
            {
                int exp2 = 0 ;
                (void) frexp (cmax, &exp2) ;
                int sh = 1 - exp2 ;
                if (sh < -500) sh = -500 ;
                if (sh >  500) sh =  500 ;
                col_cs = ldexp (1.0, sh) ;
            }
        }
        cs [kg] = col_cs ;
        if (invRs != NULL)
        {
            for (int p = p0 ; p < p1 ; p++)
                sc [p] = invRs [Ai [p]] * col_cs ;
        }
        else
        {
            for (int p = p0 ; p < p1 ; p++)
                sc [p] = col_cs ;
        }
    }
    st->cached_inv_rs_ptr  = invRs ;
    st->cached_inv_rs0     = invRs ? invRs [0] : 1.0 ;
    st->cached_inv_rs_ver  = inv_rs_ver ;
    st->cached_inv_rs_hash = klu_jit_hash_inv_rs (invRs, n) ;
}

KLU_JIT_AVX512
static void klu_jit_scale_az_avx512
(
    KluJitState *st,
    const double * restrict Az,
    const double * restrict sc,
    int has_inv_rs
)
{
    int nz = st->nz_a ;
#if defined(__x86_64__)
    if (st->is_fp32)
    {
        float * restrict dst = st->az_scaled_f32 ;
        int p = 0 ;
        for ( ; p + 7 < nz ; p += 8)
        {
            __m512d va = _mm512_loadu_pd (Az + p) ;
            __m512d vs = _mm512_loadu_pd (sc + p) ;
            _mm256_storeu_ps (dst + p, _mm512_cvtpd_ps (_mm512_mul_pd (va, vs))) ;
        }
        for ( ; p < nz ; p++)
            dst [p] = (float) (Az [p] * sc [p]) ;
    }
    else if (has_inv_rs)
    {
        double * restrict dst = st->az_scaled ;
        int p = 0 ;
        for ( ; p + 7 < nz ; p += 8)
        {
            __m512d va = _mm512_loadu_pd (Az + p) ;
            __m512d vs = _mm512_loadu_pd (sc + p) ;
            _mm512_storeu_pd (dst + p, _mm512_mul_pd (va, vs)) ;
        }
        for ( ; p < nz ; p++)
            dst [p] = Az [p] * sc [p] ;
    }
    else
    {
        memcpy (st->az_scaled, Az, (size_t) nz * sizeof (double)) ;
    }
#elif defined(__aarch64__)
    if (st->is_fp32)
    {
        float * restrict dst = st->az_scaled_f32 ;
        int p = 0 ;
        for ( ; p + 3 < nz ; p += 4)
        {
            float64x2_t m0 = vmulq_f64 (vld1q_f64 (Az + p),     vld1q_f64 (sc + p)) ;
            float64x2_t m1 = vmulq_f64 (vld1q_f64 (Az + p + 2), vld1q_f64 (sc + p + 2)) ;
            float32x4_t f4 = vcvt_high_f32_f64 (vcvt_f32_f64 (m0), m1) ;
            vst1q_f32 (dst + p, f4) ;
        }
        for ( ; p < nz ; p++)
            dst [p] = (float) (Az [p] * sc [p]) ;
    }
    else if (has_inv_rs)
    {
        double * restrict dst = st->az_scaled ;
        int p = 0 ;
        for ( ; p + 3 < nz ; p += 4)
        {
            vst1q_f64 (dst + p,     vmulq_f64 (vld1q_f64 (Az + p),     vld1q_f64 (sc + p))) ;
            vst1q_f64 (dst + p + 2, vmulq_f64 (vld1q_f64 (Az + p + 2), vld1q_f64 (sc + p + 2))) ;
        }
        for ( ; p < nz ; p++)
            dst [p] = Az [p] * sc [p] ;
    }
    else
    {
        memcpy (st->az_scaled, Az, (size_t) nz * sizeof (double)) ;
    }
#endif
}

static uint64_t klu_jit_run_full_factor
(
    KluJitState *st,
    const int *Ap,
    const int *Ai,
    const double *Az,
    const int *Q,
    const double *invRs,
    unsigned long long inv_rs_ver
)
{
    int nz = st->nz_a ;
    if (!st->az_scale || !st->lu_alloc || (!st->factor_all_fn && !st->has_flat_lu))
        return 1ULL ;

    double cur_rs0 = invRs ? invRs [0] : 1.0 ;
    int need_rebuild = (st->cached_inv_rs_ptr != invRs ||
                        st->cached_inv_rs_ver != inv_rs_ver ||
                        st->cached_inv_rs0 != cur_rs0) ;
    if (!need_rebuild && invRs != NULL && inv_rs_ver == 0ULL)
    {
        if (klu_jit_hash_inv_rs (invRs, st->n) != st->cached_inv_rs_hash)
            need_rebuild = 1 ;
    }
    if (need_rebuild)
        klu_jit_build_equilibration (st, Ap, Ai, Az, Q, invRs, inv_rs_ver) ;

    const double * restrict sc = st->az_scale ;
    if (g_jit_avx512_ok)
    {
        klu_jit_scale_az_avx512 (st, Az, sc, invRs != NULL) ;
    }
    else if (st->is_fp32)
    {
        float * restrict dst = st->az_scaled_f32 ;
        for (int p = 0 ; p < nz ; p++)
            dst [p] = (float) (Az [p] * sc [p]) ;
    }
    else if (invRs != NULL)
    {
        double * restrict dst = st->az_scaled ;
        for (int p = 0 ; p < nz ; p++)
            dst [p] = Az [p] * sc [p] ;
    }
    else
    {
        memcpy (st->az_scaled, Az, (size_t) nz * sizeof (double)) ;
    }

    if (st->az_prev)
    {
        memcpy (st->az_prev, Az, (size_t) nz * sizeof (double)) ;
        st->az_prev_valid = 1 ;
    }
    st->used_approx_rel = 0 ;

    if (st->has_flat_lu)
        return st->is_fp32 ? klu_jit_flat_lu_full_f32 (st) : klu_jit_flat_lu_full_f64 (st) ;
    if (st->is_fp32)
        return st->factor_all_fn (st->lu_val_f32, st->az_scaled_f32, (float *) st->col_scratch + 32) ;
    return st->factor_all_fn (st->lu_val, st->az_scaled, (double *) st->col_scratch + 16) ;
}

/* -------------------------------------------------------------------------- */
/* Materialize JIT lu_val back into Numeric->LUbx / Udiag / Offx on demand    */
/* -------------------------------------------------------------------------- */

static int klu_jit_sync_fp64_for_fallback (KluJitState *st, klu_numeric *Numeric)
{
    if (!st || !Numeric || g_tls_jit_bypass) return 0 ;
    KLUmatrix *km = klu_jit_find_km (Numeric, NULL) ;
    if (km && km->KLUmatrixSymbolic && km->KLUmatrixCommon &&
        km->KLUmatrixAp && km->KLUmatrixAi && km->KLUmatrixAx &&
        (int) km->KLUmatrixN == st->n && km->KLUmatrixAp [st->n] == st->nz_a)
    {
        Numeric->ref_prev_valid = 0 ;
        g_tls_jit_bypass = 1 ;
        int ok = klu_refactor (km->KLUmatrixAp, km->KLUmatrixAi, km->KLUmatrixAx,
                               km->KLUmatrixSymbolic, Numeric, km->KLUmatrixCommon) ;
        g_tls_jit_bypass = 0 ;
        st->lu_unsynced     = 0 ;
        st->az_prev_valid   = 0 ;
        st->f_lx_prev_valid = 0 ;
        st->used_approx_rel = 0 ;
        return ok ;
    }
    klu_jit_sync_numeric (Numeric) ;
    return 0 ;
}

void klu_jit_sync_numeric (klu_numeric *Numeric)
{
    KluJitState *st = klu_jit_lookup (Numeric) ;
    if (!st) return ;
    if ((st->is_fp32 || st->used_approx_rel) && !g_tls_jit_bypass)
    {
        KLUmatrix *km = klu_jit_find_km (Numeric, NULL) ;
        if (km && km->KLUmatrixSymbolic && km->KLUmatrixCommon &&
            km->KLUmatrixAp && km->KLUmatrixAi && km->KLUmatrixAx &&
            (int) km->KLUmatrixN == st->n && km->KLUmatrixAp [st->n] == st->nz_a)
        {
            Numeric->ref_prev_valid = 0 ;
            g_tls_jit_bypass = 1 ;
            (void) klu_refactor (km->KLUmatrixAp, km->KLUmatrixAi, km->KLUmatrixAx,
                                 km->KLUmatrixSymbolic, Numeric, km->KLUmatrixCommon) ;
            g_tls_jit_bypass = 0 ;
            st->lu_unsynced     = 0 ;
            st->az_prev_valid   = 0 ;
            st->f_lx_prev_valid = 0 ;
            st->used_approx_rel = 0 ;
            return ;
        }
    }
    if (!st->lu_unsynced || !st->lu_alloc)
    {
        if (st->is_fp32 || st->used_approx_rel)
            Numeric->ref_prev_valid = 0 ;
        return ;
    }

    const int n = st->n ;
    const int is_f32 = st->is_fp32 ;
    const double * restrict lv     = st->lu_val ;
    const float  * restrict lv_f32 = st->lu_val_f32 ;
    const double * restrict cs     = st->cs_perm ;
    double * restrict Udiag  = (double *) Numeric->Udiag ;
    double * restrict inv_ud = Numeric->ref_inv_udiag ;
    double * restrict Offx   = (double *) Numeric->Offx ;

    for (int k = 0 ; k < n ; k++)
    {
        double inv_u_eq  = is_f32 ? (double) lv_f32 [k] : lv [k] ;
        double inv_u_std = inv_u_eq * (cs ? cs [k] : 1.0) ;
        if (inv_ud) inv_ud [k] = inv_u_std ;
        Udiag [k] = (inv_u_std != 0.0) ? (1.0 / inv_u_std) : 0.0 ;
    }
    if (Numeric->nzoff > 0)
    {
        memset (Offx, 0, (size_t) Numeric->nzoff * sizeof (double)) ;
        for (int i = 0 ; i < st->n_off_sync ; i++)
        {
            int ls  = st->off_sync [i].lu_slot ;
            int col = st->off_sync [i].col ;
            double v = is_f32 ? (double) lv_f32 [ls] : lv [ls] ;
            if (cs) v /= cs [col] ;
            Offx [st->off_sync [i].orig_pos] = v ;
        }
    }
    for (int b = 0 ; b < st->nblocks ; b++)
    {
        Unit *LU = (Unit *) Numeric->LUbx [b] ;
        if (!LU) continue ;
        double * restrict lu_dbl = (double *) LU ;
        int u0 = st->blk_u_sync_off [b], u1 = st->blk_u_sync_off [b + 1] ;
        for (int s = u0 ; s < u1 ; s++)
        {
            int ls  = st->blk_u_sync [s].lu_slot ;
            int col = st->blk_u_sync [s].col ;
            double v = 0.0 ;
            if (ls >= 0)
            {
                v = is_f32 ? (double) lv_f32 [ls] : lv [ls] ;
                if (cs) v /= cs [col] ;
            }
            lu_dbl [st->blk_u_sync [s].orig_pos] = v ;
        }
        int l0 = st->blk_l_sync_off [b], l1 = st->blk_l_sync_off [b + 1] ;
        for (int s = l0 ; s < l1 ; s++)
        {
            int ls = st->blk_l_sync [s].lu_slot ;
            /* Unit-diagonal L is invariant under right column equilibration D_c! */
            double v = (ls >= 0) ? (is_f32 ? (double) lv_f32 [ls] : lv [ls]) : 0.0 ;
            lu_dbl [st->blk_l_sync [s].orig_pos] = v ;
        }
    }
    if (is_f32 || st->used_approx_rel || st->cached_inv_rs_ver != Numeric->ref_inv_rs_ver)
    {
        /* KLU-M2: Invalidate ref_prev_valid so next std refactor runs full exact FP64! */
        Numeric->ref_prev_valid = 0 ;
    }
    else if (Numeric->ref_az_prev && st->az_prev && st->az_prev_valid)
    {
        memcpy (Numeric->ref_az_prev, st->az_prev, (size_t) st->nz_a * sizeof (double)) ;
    }

    Numeric->lu_finite = -1 ;
    st->lu_unsynced = 0 ;
}

/* -------------------------------------------------------------------------- */
/* Dual-Accumulator + 11-Register Belady Optimal Row Dot                      */
/* -------------------------------------------------------------------------- */

#define KLU_SPTRSV_CACHE_SLOTS 11

typedef struct
{
    int      col  [KLU_SPTRSV_CACHE_SLOTS] ;
    int      kind [KLU_SPTRSV_CACHE_SLOTS] ; /* 0=empty, 1=final x[col], 2=block y[col] */
    uint32_t written_mask ;
} JitSptrsvCache ;

static inline void sptrsv_cache_init (JitSptrsvCache *c)
{
    for (int s = 0 ; s < KLU_SPTRSV_CACHE_SLOTS ; s++)
    {
        c->col  [s] = -1 ;
        c->kind [s] = 0 ;
    }
    c->written_mask = 0u ;
}

static inline int sptrsv_cache_find (const JitSptrsvCache *c, int col, int kind_mask)
{
    for (int s = 0 ; s < KLU_SPTRSV_CACHE_SLOTS ; s++)
    {
        if (c->col [s] == col && (c->kind [s] & kind_mask) != 0)
            return 4 + s ;
    }
    return -1 ;
}

static inline void sptrsv_cache_reclaim_down
(
    JitSptrsvCache *c,
    int cur_r,
    const int *x_min_reader
)
{
    for (int s = 0 ; s < KLU_SPTRSV_CACHE_SLOTS ; s++)
    {
        if (c->kind [s] == 1 && x_min_reader [c->col [s]] > cur_r)
        {
            c->col  [s] = -1 ;
            c->kind [s] = 0 ;
        }
        else if (c->kind [s] == 2 && c->col [s] > cur_r)
        {
            c->col  [s] = -1 ;
            c->kind [s] = 0 ;
        }
    }
}

static inline void sptrsv_cache_reclaim_up
(
    JitSptrsvCache *c,
    int cur_r,
    int k2,
    const int *l_max_reader,
    const int *x_min_reader
)
{
    for (int s = 0 ; s < KLU_SPTRSV_CACHE_SLOTS ; s++)
    {
        if (c->kind [s] == 2 && l_max_reader [c->col [s]] < cur_r && c->col [s] < k2 - KLU_SPTRSV_CACHE_SLOTS)
        {
            c->col  [s] = -1 ;
            c->kind [s] = 0 ;
        }
        else if (c->kind [s] == 1 && x_min_reader [c->col [s]] >= k2)
        {
            c->col  [s] = -1 ;
            c->kind [s] = 0 ;
        }
    }
}

static inline int sptrsv_cache_find_free (const JitSptrsvCache *c)
{
    for (int s = 0 ; s < KLU_SPTRSV_CACHE_SLOTS ; s++)
    {
        if (c->kind [s] == 0) return s ;
    }
    return -1 ;
}

static inline int sptrsv_cache_alloc_belady
(
    JitSptrsvCache *c,
    int phase_up,
    int cur_r,
    int k1,
    const int *l_max_reader,
    const int *x_min_reader
)
{
    int free_s = sptrsv_cache_find_free (c) ;
    if (free_s >= 0) return free_s ;

    int best_s = 0 ;
    if (!phase_up)
    {
        /* Walking downward: evict dead y != cur_r first, else x with smallest x_min_reader (farthest future) */
        int best_score = INT_MAX ;
        for (int s = 0 ; s < KLU_SPTRSV_CACHE_SLOTS ; s++)
        {
            int sc ;
            if (c->kind [s] == 2)
                sc = (c->col [s] >= cur_r) ? -2000000000 : (-1000000000 + c->col [s]) ;
            else
                sc = x_min_reader [c->col [s]] ;
            if (sc < best_score)
            {
                best_score = sc ;
                best_s     = s ;
            }
        }
    }
    else
    {
        /* Walking upward in [k1, k2): prefer x needed only in much earlier blocks < k1, or y with largest l_max_reader */
        int best_score = -1 ;
        for (int s = 0 ; s < KLU_SPTRSV_CACHE_SLOTS ; s++)
        {
            int sc ;
            if (c->kind [s] == 1)
                sc = (x_min_reader [c->col [s]] < k1) ? (1000000000 - x_min_reader [c->col [s]]) : 500000000 ;
            else
                sc = (l_max_reader [c->col [s]] >= cur_r) ? l_max_reader [c->col [s]] : 2000000000 ;
            if (sc > best_score)
            {
                best_score = sc ;
                best_s     = s ;
            }
        }
    }
    return best_s ;
}

static inline int sptrsv_load_or_cache_term
(
    JitBuf *b,
    JitAnchor *ax_anchor,
    JitSptrsvCache *cache,
    int col,
    int kind_mask,
    int phase_up,
    int cur_r,
    int k2,
    const int *l_max_reader,
    const int *x_min_reader,
    int scratch_xmm,
    int is_fp32
)
{
    int hit = sptrsv_cache_find (cache, col, kind_mask) ;
    if (hit >= 4) return hit ;

    int esz = is_fp32 ? 4 : 8 ;
    int xb ; int32_t xd ;
    anchor_resolve (b, ax_anchor, col * esz, 0, &xb, &xd) ;

    /* Promote miss into a free xmm4..xmm14 slot if column has future readers! */
    int will_reuse = (!phase_up)
        ? (x_min_reader [col] < cur_r)
        : ((col >= k2) ? (x_min_reader [col] < cur_r) : (l_max_reader [col] > cur_r)) ;
    if (will_reuse)
    {
        int fs = sptrsv_cache_find_free (cache) ;
        if (fs >= 0)
        {
            int dst = 4 + fs ;
            if (is_fp32) emit_vmovss_ld (b, dst, xb, xd) ;
            else         emit_vmovsd_ld (b, dst, xb, xd) ;
            cache->col  [fs] = col ;
            cache->kind [fs] = (phase_up && col < k2) ? 2 : 1 ;
            cache->written_mask |= (1u << fs) ;
            return dst ;
        }
    }

    if (is_fp32) emit_vmovss_ld (b, scratch_xmm, xb, xd) ;
    else         emit_vmovsd_ld (b, scratch_xmm, xb, xd) ;
    return scratch_xmm ;
}

static void emit_row_dot_into_reg
(
    JitBuf *b,
    JitAnchor *ax_anchor,
    JitAnchor *lu_anchor,
    JitSptrsvCache *cache,
    int row_r,
    int row_walk_dir,
    const CsrTerm *terms,
    int deg,
    int csr_base_slot,
    int is_fp32,
    int kind_mask,
    int phase_up,
    int k2,
    const int *l_max_reader,
    const int *x_min_reader,
    int init_cached_reg,
    int out_reg
)
{
    int esz = is_fp32 ? 4 : 8 ;
    if (deg <= 0)
    {
        if (init_cached_reg >= 4)
        {
            if (out_reg != init_cached_reg)
                emit_vmovaps_rr (b, out_reg, init_cached_reg) ;
        }
        else
        {
            int xb ; int32_t xd ;
            anchor_resolve (b, ax_anchor, row_r * esz, row_walk_dir, &xb, &xd) ;
            if (is_fp32) emit_vmovss_ld (b, out_reg, xb, xd) ;
            else         emit_vmovsd_ld (b, out_reg, xb, xd) ;
        }
        return ;
    }

    if (init_cached_reg >= 4)
    {
        emit_vmovaps_rr (b, 0, init_cached_reg) ;
    }
    else
    {
        int xb ; int32_t xd ;
        anchor_resolve (b, ax_anchor, row_r * esz, row_walk_dir, &xb, &xd) ;
        if (is_fp32) emit_vmovss_ld (b, 0, xb, xd) ;
        else         emit_vmovsd_ld (b, 0, xb, xd) ;
    }

    if (deg >= 4)
    {
#if defined(__aarch64__)
        if (deg >= 12)
        {
            /* 6 independent scalar accumulators (v0, v1, v26, v27, v28, v29) saturate
             * Cortex-X925's 6 unified FP pipes on long CSR rows without touching
             * Belady cache regs (v4..v7, v16..v22) or reg 15 abs_mask (v23, v30)! */
            static const int acc_p [6] = { 0, 1, 26, 27, 28, 29 } ;
            for (int k = 1 ; k < 6 ; k++)
                a64_movi_zero_q (b, acc_p [k]) ;
            int m = 0 ;
            for ( ; m + 5 < deg ; m += 6)
            {
                for (int k = 0 ; k < 6 ; k += 2)
                {
                    int lb0, lb1 ; int32_t ld0, ld1 ;
                    int s0 = (terms [m + k].lu_slot     >= csr_base_slot) ? 1 : 0 ;
                    int s1 = (terms [m + k + 1].lu_slot >= csr_base_slot) ? 1 : 0 ;
                    int m0 = sptrsv_load_or_cache_term (b, ax_anchor, cache, terms [m + k].col,
                                                        kind_mask, phase_up, row_r, k2,
                                                        l_max_reader, x_min_reader, 2, is_fp32) ;
                    int m1 = sptrsv_load_or_cache_term (b, ax_anchor, cache, terms [m + k + 1].col,
                                                        kind_mask, phase_up, row_r, k2,
                                                        l_max_reader, x_min_reader, 3, is_fp32) ;
                    anchor_resolve (b, lu_anchor, terms [m + k].lu_slot * esz, s0, &lb0, &ld0) ;
                    emit_a64_fmsub_phys_mem (b, is_fp32, acc_p [k], m0, A64_VTMP0, lb0, ld0) ;
                    anchor_resolve (b, lu_anchor, terms [m + k + 1].lu_slot * esz, s1, &lb1, &ld1) ;
                    emit_a64_fmsub_phys_mem (b, is_fp32, acc_p [k + 1], m1, A64_VTMP1, lb1, ld1) ;
                }
            }
            for (int k = 0 ; m < deg ; m++, k++)
            {
                int lb0 ; int32_t ld0 ;
                int s0 = (terms [m].lu_slot >= csr_base_slot) ? 1 : 0 ;
                int m0 = sptrsv_load_or_cache_term (b, ax_anchor, cache, terms [m].col,
                                                    kind_mask, phase_up, row_r, k2,
                                                    l_max_reader, x_min_reader, (k & 1) ? 3 : 2, is_fp32) ;
                anchor_resolve (b, lu_anchor, terms [m].lu_slot * esz, s0, &lb0, &ld0) ;
                emit_a64_fmsub_phys_mem (b, is_fp32, acc_p [k % 6], m0, (k & 1) ? A64_VTMP1 : A64_VTMP0, lb0, ld0) ;
            }
            int vout = a64_vreg (out_reg) ;
            if (is_fp32)
            {
                a64_fadd_s (b, 0,  0,  1) ;
                a64_fadd_s (b, 26, 26, 27) ;
                a64_fadd_s (b, 28, 28, 29) ;
                a64_fadd_s (b, 0,  0,  26) ;
                a64_fadd_s (b, vout, 0, 28) ;
            }
            else
            {
                a64_fadd_d (b, 0,  0,  1) ;
                a64_fadd_d (b, 26, 26, 27) ;
                a64_fadd_d (b, 28, 28, 29) ;
                a64_fadd_d (b, 0,  0,  26) ;
                a64_fadd_d (b, vout, 0, 28) ;
            }
        }
        else if (deg >= 6)
        {
            static const int acc_p [4] = { 0, 1, 26, 27 } ;
            for (int k = 1 ; k < 4 ; k++)
                a64_movi_zero_q (b, acc_p [k]) ;
            int m = 0 ;
            for ( ; m + 3 < deg ; m += 4)
            {
                for (int k = 0 ; k < 4 ; k += 2)
                {
                    int lb0, lb1 ; int32_t ld0, ld1 ;
                    int s0 = (terms [m + k].lu_slot     >= csr_base_slot) ? 1 : 0 ;
                    int s1 = (terms [m + k + 1].lu_slot >= csr_base_slot) ? 1 : 0 ;
                    int m0 = sptrsv_load_or_cache_term (b, ax_anchor, cache, terms [m + k].col,
                                                        kind_mask, phase_up, row_r, k2,
                                                        l_max_reader, x_min_reader, 2, is_fp32) ;
                    int m1 = sptrsv_load_or_cache_term (b, ax_anchor, cache, terms [m + k + 1].col,
                                                        kind_mask, phase_up, row_r, k2,
                                                        l_max_reader, x_min_reader, 3, is_fp32) ;
                    anchor_resolve (b, lu_anchor, terms [m + k].lu_slot * esz, s0, &lb0, &ld0) ;
                    emit_a64_fmsub_phys_mem (b, is_fp32, acc_p [k], m0, A64_VTMP0, lb0, ld0) ;
                    anchor_resolve (b, lu_anchor, terms [m + k + 1].lu_slot * esz, s1, &lb1, &ld1) ;
                    emit_a64_fmsub_phys_mem (b, is_fp32, acc_p [k + 1], m1, A64_VTMP1, lb1, ld1) ;
                }
            }
            for (int k = 0 ; m < deg ; m++, k++)
            {
                int lb0 ; int32_t ld0 ;
                int s0 = (terms [m].lu_slot >= csr_base_slot) ? 1 : 0 ;
                int m0 = sptrsv_load_or_cache_term (b, ax_anchor, cache, terms [m].col,
                                                    kind_mask, phase_up, row_r, k2,
                                                    l_max_reader, x_min_reader, (k & 1) ? 3 : 2, is_fp32) ;
                anchor_resolve (b, lu_anchor, terms [m].lu_slot * esz, s0, &lb0, &ld0) ;
                emit_a64_fmsub_phys_mem (b, is_fp32, acc_p [k & 3], m0, (k & 1) ? A64_VTMP1 : A64_VTMP0, lb0, ld0) ;
            }
            int vout = a64_vreg (out_reg) ;
            if (is_fp32)
            {
                a64_fadd_s (b, 0,  0,  1) ;
                a64_fadd_s (b, 26, 26, 27) ;
                a64_fadd_s (b, vout, 0, 26) ;
            }
            else
            {
                a64_fadd_d (b, 0,  0,  1) ;
                a64_fadd_d (b, 26, 26, 27) ;
                a64_fadd_d (b, vout, 0, 26) ;
            }
        }
        else
#endif
        {
            if (is_fp32) emit_vxorps_rr (b, 0, 1, 1, 1) ;
            else         emit_vxorpd_rr (b, 0, 1, 1, 1) ;
            int m = 0 ;
            for ( ; m + 1 < deg ; m += 2)
            {
                int lb0, lb1 ;
                int32_t ld0, ld1 ;
                int s0 = (terms [m].lu_slot     >= csr_base_slot) ? 1 : 0 ;
                int s1 = (terms [m + 1].lu_slot >= csr_base_slot) ? 1 : 0 ;
                int m0 = sptrsv_load_or_cache_term (b, ax_anchor, cache, terms [m].col,
                                                    kind_mask, phase_up, row_r, k2,
                                                    l_max_reader, x_min_reader, 2, is_fp32) ;
                int m1 = sptrsv_load_or_cache_term (b, ax_anchor, cache, terms [m + 1].col,
                                                    kind_mask, phase_up, row_r, k2,
                                                    l_max_reader, x_min_reader, 3, is_fp32) ;

                anchor_resolve (b, lu_anchor, terms [m].lu_slot * esz,     s0, &lb0, &ld0) ;
                if (is_fp32) emit_vfnmadd231ss_mem (b, 0, m0, lb0, ld0) ;
                else         emit_vfnmadd231sd_mem (b, 0, m0, lb0, ld0) ;
                anchor_resolve (b, lu_anchor, terms [m + 1].lu_slot * esz, s1, &lb1, &ld1) ;
                if (is_fp32) emit_vfnmadd231ss_mem (b, 1, m1, lb1, ld1) ;
                else         emit_vfnmadd231sd_mem (b, 1, m1, lb1, ld1) ;
            }
            if (m < deg)
            {
                int lb0 ; int32_t ld0 ;
                int s0 = (terms [m].lu_slot >= csr_base_slot) ? 1 : 0 ;
                int m0 = sptrsv_load_or_cache_term (b, ax_anchor, cache, terms [m].col,
                                                    kind_mask, phase_up, row_r, k2,
                                                    l_max_reader, x_min_reader, 2, is_fp32) ;
                anchor_resolve (b, lu_anchor, terms [m].lu_slot * esz, s0, &lb0, &ld0) ;
                if (is_fp32) emit_vfnmadd231ss_mem (b, 0, m0, lb0, ld0) ;
                else         emit_vfnmadd231sd_mem (b, 0, m0, lb0, ld0) ;
            }
            if (is_fp32) emit_vaddss_rr (b, out_reg, 0, 1) ;
            else         emit_vaddsd_rr (b, out_reg, 0, 1) ;
        }
    }
    else
    {
        for (int m = 0 ; m < deg ; m++)
        {
            int lb0 ; int32_t ld0 ;
            int s0 = (terms [m].lu_slot >= csr_base_slot) ? 1 : 0 ;
            int m0 = sptrsv_load_or_cache_term (b, ax_anchor, cache, terms [m].col,
                                                kind_mask, phase_up, row_r, k2,
                                                l_max_reader, x_min_reader, 2, is_fp32) ;
            anchor_resolve (b, lu_anchor, terms [m].lu_slot * esz, s0, &lb0, &ld0) ;
            if (is_fp32) emit_vfnmadd231ss_mem (b, 0, m0, lb0, ld0) ;
            else         emit_vfnmadd231sd_mem (b, 0, m0, lb0, ld0) ;
        }
        if (out_reg != 0)
            emit_vmovaps_rr (b, out_reg, 0) ;
    }
}

/* -------------------------------------------------------------------------- */
/* Emit Straight-Line Branchless LU Unit Function (`unit_fn[u]`, FP64 & FP32) */
/* -------------------------------------------------------------------------- */

static void emit_lu_unit_cols_fn
(
    JitBuf *jb,
    int is_fp32,
    const int *unit_cols,
    int n_unit_cols,
    const int *R,
    const int *block_of_col,
    const int *ref_blk_col,
    const int *ref_blk_p,
    const int *ref_blk_row,
    int use_pruning,
    const uint8_t *ever_nz,
    const JitColMeta *cols,
    const int *u_col_rows,
    const int *u_col_lu_slot,
    const int *row_pool,
    int *col_rows_tmp,
    int *col_a_az_idx,
    int *dst_slots_tmp,
    int *slot_upd_cnt,
    int8_t *slot_pin,
    long long *fma_reg_1w,
    long long *fma_mem_1w,
    long long *fma_mem_2w,
    long long *fma_mem_4w
)
{
    int layer_used_ymm = 0 ;
    int esz   = is_fp32 ? 4 : 8 ;
    int cs_mid = is_fp32 ? 32 : 16 ;
    JitAnchor az_anc = { GP_RSI, GP_RAX, 0, 0 } ;
    JitAnchor lu_anc = { GP_RDI, GP_RCX, 0, 0 } ;

    if (is_fp32)
    {
        emit_vxorps_rr (jb, 1, 15, 15, 15) ;
        emit_vxorps_rr (jb, 0, 14, 14, 14) ;
        emit_vmovss_ld (jb, 13, GP_RDI, -64) ;
    }
    else
    {
        emit_vxorpd_rr (jb, 1, 15, 15, 15) ;
        emit_vxorpd_rr (jb, 0, 14, 14, 14) ;
        emit_vmovsd_ld (jb, 13, GP_RDI, -64) ;
    }

    for (int idx = 0 ; idx < n_unit_cols && !jb->oom ; idx++)
    {
        int kg = unit_cols [idx] ;
        int col_az_cnt = 0 ;
        for (int p = ref_blk_col [kg] ; p < ref_blk_col [kg + 1] ; p++)
        {
            int az_idx = ref_blk_p [p] ;
            if (!use_pruning || ever_nz [az_idx]) col_az_cnt++ ;
        }
        int allow_az_shift = (col_az_cnt >= 3) ? 1 : 0 ;

        int b  = block_of_col [kg] ;
        int k1 = R [b] ;
        int kl = kg - k1 ;

        int ulen = cols [kg].u_len ;
        int llen = cols [kg].l_len ;
        int total_slots = ulen + 1 + llen ;
        const int *u_rows  = u_col_rows    + cols [kg].u_col_off ;
        const int *u_slots = u_col_lu_slot + cols [kg].u_col_off ;
        const int *l_rows  = row_pool      + cols [kg].l_list_off ;

        for (int s = 0 ; s < ulen ; s++) col_rows_tmp [s] = u_rows [s] ;
        col_rows_tmp [ulen] = kl ;
        for (int s = 0 ; s < llen ; s++) col_rows_tmp [ulen + 1 + s] = l_rows [s] ;

        for (int s = 0 ; s < total_slots ; s++) col_a_az_idx [s] = -1 ;
        for (int p = ref_blk_col [kg] ; p < ref_blk_col [kg + 1] ; p++)
        {
            int az_idx = ref_blk_p [p] ;
            if (!use_pruning || ever_nz [az_idx])
            {
                int sl = bsearch_int (col_rows_tmp, total_slots, ref_blk_row [p]) ;
                if (sl >= 0) col_a_az_idx [sl] = az_idx ;
            }
        }

        if (total_slots <= 11)
        {
            for (int s = 0 ; s < total_slots ; s++)
            {
                int reg = 2 + s ;
                int az_idx = col_a_az_idx [s] ;
                if (az_idx >= 0)
                {
                    int sb ; int32_t sd ;
                    anchor_resolve (jb, &az_anc, az_idx * esz, allow_az_shift, &sb, &sd) ;
                    if (is_fp32) emit_vmovss_ld (jb, reg, sb, sd) ;
                    else         emit_vmovsd_ld (jb, reg, sb, sd) ;
                }
                else
                {
                    if (is_fp32) emit_vxorps_rr (jb, 0, reg, reg, reg) ;
                    else         emit_vxorpd_rr (jb, 0, reg, reg, reg) ;
                }
            }

            for (int up = 0 ; up < ulen ; up++)
            {
                int reg_u = 2 + up ;
                int jg    = k1 + u_rows [up] ;
                int ub ; int32_t ud ;
                anchor_resolve (jb, &lu_anc, u_slots [up] * esz, 0, &ub, &ud) ;
                if (is_fp32) emit_vmovss_st (jb, ub, ud, reg_u) ;
                else         emit_vmovsd_st (jb, ub, ud, reg_u) ;

                int jl_len  = cols [jg].l_len ;
                int jl_slot = cols [jg].l_slot ;
                const int *jl_rows = row_pool + cols [jg].l_list_off ;
                int n_hits = 0, slo = up + 1 ;
                for (int lp = 0 ; lp < jl_len ; lp++)
                {
                    int pos = bsearch_int (col_rows_tmp + slo, total_slots - slo, jl_rows [lp]) ;
                    dst_slots_tmp [lp] = (pos >= 0) ? (slo + pos) : -1 ;
                    if (pos >= 0) { slo += pos + 1 ; n_hits++ ; }
                }
                int allow_l_shift = (n_hits >= 3) ? 1 : 0 ;
                for (int lp = 0 ; lp < jl_len ; lp++)
                {
                    int dst_s = dst_slots_tmp [lp] ;
                    if (dst_s >= 0)
                    {
                        int lb ; int32_t ld ;
                        anchor_resolve (jb, &lu_anc, (jl_slot + lp) * esz, allow_l_shift, &lb, &ld) ;
                        if (is_fp32) emit_vfnmadd231ss_mem (jb, 2 + dst_s, reg_u, lb, ld) ;
                        else         emit_vfnmadd231sd_mem (jb, 2 + dst_s, reg_u, lb, ld) ;
                        (*fma_reg_1w)++ ;
                    }
                }
            }

            int reg_diag = 2 + ulen ;
            if (is_fp32)
            {
                emit_vdivss_rr (jb, 0, 13, reg_diag) ;
                emit_vsubss_rr (jb, 1, 0, 0) ;
                emit_vorps_rr  (jb, 0, 14, 14, 1) ;
                emit_vmovss_st (jb, GP_RDI, kg * 4, 0) ;
            }
            else
            {
                emit_vdivsd_rr (jb, 0, 13, reg_diag) ;
                emit_vsubsd_rr (jb, 1, 0, 0) ;
                emit_vorpd_rr  (jb, 0, 14, 14, 1) ;
                emit_vmovsd_st (jb, GP_RDI, kg * 8, 0) ;
            }

            int l_base_slot = cols [kg].l_slot ;
            int allow_l_out = (llen >= 3) ? 1 : 0 ;
            for (int lp = 0 ; lp < llen ; lp++)
            {
                int lb ; int32_t ld ;
                int reg_l = 2 + ulen + 1 + lp ;
                int tmp_r = (reg_l < 8) ? reg_l : (1 + (lp & 1)) ;
                anchor_resolve (jb, &lu_anc, (l_base_slot + lp) * esz, allow_l_out, &lb, &ld) ;
                if (is_fp32)
                {
                    emit_vmulss_rr (jb, tmp_r, 0, reg_l) ;
                    emit_vmovss_st (jb, lb, ld, tmp_r) ;
                }
                else
                {
                    emit_vmulsd_rr (jb, tmp_r, 0, reg_l) ;
                    emit_vmovsd_st (jb, lb, ld, tmp_r) ;
                }
            }
        }
        else
        {
            memset (slot_upd_cnt, 0, (size_t) total_slots * sizeof (int)) ;
            memset (slot_pin, -1, (size_t) total_slots) ;

            for (int up = 0 ; up < ulen ; up++)
            {
                int jg = k1 + u_rows [up] ;
                int jl_len = cols [jg].l_len ;
                const int *jl_rows = row_pool + cols [jg].l_list_off ;
                int slo = up + 1 ;
                for (int lp = 0 ; lp < jl_len ; lp++)
                {
                    int pos = bsearch_int (col_rows_tmp + slo, total_slots - slo, jl_rows [lp]) ;
                    if (pos >= 0)
                    {
                        slot_upd_cnt [slo + pos]++ ;
                        slo += pos + 1 ;
                    }
                }
            }

            slot_pin [ulen] = 2 ;
            int min_pin_thresh = (total_slots <= 24) ? 0 : ((total_slots <= 48) ? 1 : 5) ;
            for (int pr = 3 ; pr <= 12 ; pr++)
            {
                int best_s = -1, best_c = min_pin_thresh ;
                for (int s = 0 ; s < total_slots ; s++)
                {
                    if (slot_pin [s] < 0 && slot_upd_cnt [s] > best_c)
                    {
                        best_c = slot_upd_cnt [s] ;
                        best_s = s ;
                    }
                }
                if (best_s < 0) break ;
                slot_pin [best_s] = (int8_t) pr ;
            }

            for (int s = 0 ; s < total_slots ; s++)
            {
                int pr = slot_pin [s] ;
                if (pr >= 0)
                {
                    int az_idx = col_a_az_idx [s] ;
                    if (az_idx >= 0)
                    {
                        int sb ; int32_t sd ;
                        anchor_resolve (jb, &az_anc, az_idx * esz, allow_az_shift, &sb, &sd) ;
                        if (is_fp32) emit_vmovss_ld (jb, pr, sb, sd) ;
                        else         emit_vmovsd_ld (jb, pr, sb, sd) ;
                    }
                    else
                    {
                        if (is_fp32) emit_vxorps_rr (jb, 0, pr, pr, pr) ;
                        else         emit_vxorpd_rr (jb, 0, pr, pr, pr) ;
                    }
                }
            }

            for (int s = 0 ; s < total_slots ; )
            {
                if (is_fp32 && s + 7 < total_slots &&
                    slot_pin [s] < 0 && slot_pin [s + 1] < 0 && slot_pin [s + 2] < 0 && slot_pin [s + 3] < 0 &&
                    slot_pin [s + 4] < 0 && slot_pin [s + 5] < 0 && slot_pin [s + 6] < 0 && slot_pin [s + 7] < 0 &&
                    col_a_az_idx [s] < 0 && col_a_az_idx [s + 1] < 0 && col_a_az_idx [s + 2] < 0 && col_a_az_idx [s + 3] < 0 &&
                    col_a_az_idx [s + 4] < 0 && col_a_az_idx [s + 5] < 0 && col_a_az_idx [s + 6] < 0 && col_a_az_idx [s + 7] < 0)
                {
                    emit_vmovups_st (jb, 1, GP_RDX, (s - cs_mid) * 4, 15) ;
                    layer_used_ymm = 1 ;
                    s += 8 ;
                }
                else if (s + 3 < total_slots &&
                         slot_pin [s] < 0 && slot_pin [s + 1] < 0 &&
                         slot_pin [s + 2] < 0 && slot_pin [s + 3] < 0 &&
                         col_a_az_idx [s] < 0 && col_a_az_idx [s + 1] < 0 &&
                         col_a_az_idx [s + 2] < 0 && col_a_az_idx [s + 3] < 0)
                {
                    if (is_fp32) emit_vmovups_st (jb, 0, GP_RDX, (s - cs_mid) * 4, 15) ;
                    else       { emit_vmovupd_st (jb, 1, GP_RDX, (s - cs_mid) * 8, 15) ; layer_used_ymm = 1 ; }
                    s += 4 ;
                }
                else
                {
                    if (slot_pin [s] < 0)
                    {
                        int az_idx = col_a_az_idx [s] ;
                        if (az_idx >= 0)
                        {
                            int sb ; int32_t sd ;
                            anchor_resolve (jb, &az_anc, az_idx * esz, allow_az_shift, &sb, &sd) ;
                            if (is_fp32)
                            {
                                emit_vmovss_ld (jb, 0, sb, sd) ;
                                emit_vmovss_st (jb, GP_RDX, (s - cs_mid) * 4, 0) ;
                            }
                            else
                            {
                                emit_vmovsd_ld (jb, 0, sb, sd) ;
                                emit_vmovsd_st (jb, GP_RDX, (s - cs_mid) * 8, 0) ;
                            }
                        }
                        else
                        {
                            if (is_fp32) emit_vmovss_st (jb, GP_RDX, (s - cs_mid) * 4, 15) ;
                            else         emit_vmovsd_st (jb, GP_RDX, (s - cs_mid) * 8, 15) ;
                        }
                    }
                    s++ ;
                }
            }

            for (int up = 0 ; up < ulen ; up++)
            {
                int pr_u = slot_pin [up] ;
                int ub ; int32_t ud ;
                anchor_resolve (jb, &lu_anc, u_slots [up] * esz, 0, &ub, &ud) ;

                int jg = k1 + u_rows [up] ;
                int jl_len = cols [jg].l_len ;
                if (jl_len <= 0)
                {
                    if (pr_u >= 0)
                    {
                        if (is_fp32) emit_vmovss_st (jb, ub, ud, pr_u) ;
                        else         emit_vmovsd_st (jb, ub, ud, pr_u) ;
                    }
                    else
                    {
                        if (is_fp32)
                        {
                            emit_vmovss_ld (jb, 0, GP_RDX, (up - cs_mid) * 4) ;
                            emit_vmovss_st (jb, ub, ud, 0) ;
                        }
                        else
                        {
                            emit_vmovsd_ld (jb, 0, GP_RDX, (up - cs_mid) * 8) ;
                            emit_vmovsd_st (jb, ub, ud, 0) ;
                        }
                    }
                    continue ;
                }

                int jl_slot = cols [jg].l_slot ;
                const int *jl_rows = row_pool + cols [jg].l_list_off ;
                int slo = up + 1, has_8w = 0, has_4w = 0, has_2w = 0, n_l_insns = 0 ;
                for (int lp = 0 ; lp < jl_len ; lp++)
                {
                    int pos = bsearch_int (col_rows_tmp + slo, total_slots - slo, jl_rows [lp]) ;
                    dst_slots_tmp [lp] = (pos >= 0) ? (slo + pos) : -1 ;
                    if (pos >= 0) slo += pos + 1 ;
                }
                for (int lp = 0 ; lp < jl_len ; )
                {
                    int d0 = dst_slots_tmp [lp] ;
                    if (d0 < 0) { lp++ ; continue ; }
                    if (slot_pin [d0] >= 0) { n_l_insns++ ; lp++ ; }
                    else if (is_fp32 && lp + 7 < jl_len && dst_slots_tmp [lp + 7] == d0 + 7 &&
                             slot_pin [d0 + 1] < 0 && slot_pin [d0 + 2] < 0 && slot_pin [d0 + 3] < 0 &&
                             slot_pin [d0 + 4] < 0 && slot_pin [d0 + 5] < 0 && slot_pin [d0 + 6] < 0 && slot_pin [d0 + 7] < 0)
                    { has_8w = 1 ; n_l_insns++ ; lp += 8 ; }
                    else if (lp + 3 < jl_len && dst_slots_tmp [lp + 3] == d0 + 3 &&
                             slot_pin [d0 + 1] < 0 && slot_pin [d0 + 2] < 0 && slot_pin [d0 + 3] < 0)
                    { has_4w = 1 ; n_l_insns++ ; lp += 4 ; }
                    else if (!is_fp32 && lp + 1 < jl_len && dst_slots_tmp [lp + 1] == d0 + 1 &&
                             slot_pin [d0 + 1] < 0)
                    { has_2w = 1 ; n_l_insns++ ; lp += 2 ; }
                    else
                    { n_l_insns++ ; lp++ ; }
                }

                if (is_fp32)
                {
                    if (pr_u >= 0)
                    {
                        emit_vmovss_st (jb, ub, ud, pr_u) ;
                        if (has_8w)      { emit_vbroadcastss_rr (jb, 1, 0, pr_u) ; layer_used_ymm = 1 ; }
                        else if (has_4w) { emit_vbroadcastss_rr (jb, 0, 0, pr_u) ; }
                    }
                    else
                    {
                        if (has_8w)      { emit_vbroadcastss_ld (jb, 1, 0, GP_RDX, (up - cs_mid) * 4) ; layer_used_ymm = 1 ; }
                        else if (has_4w) { emit_vbroadcastss_ld (jb, 0, 0, GP_RDX, (up - cs_mid) * 4) ; }
                        else             { emit_vmovss_ld       (jb, 0, GP_RDX, (up - cs_mid) * 4) ; }
                        emit_vmovss_st (jb, ub, ud, 0) ;
                    }
                }
                else
                {
                    if (pr_u >= 0)
                    {
                        emit_vmovsd_st (jb, ub, ud, pr_u) ;
                        if (has_4w)      { emit_vbroadcastsd_rr (jb, 0, pr_u) ; layer_used_ymm = 1 ; }
                        else if (has_2w) { emit_vmovddup_rr (jb, 0, pr_u) ; }
                    }
                    else
                    {
                        if (has_4w)      { emit_vbroadcastsd_ld (jb, 0, GP_RDX, (up - cs_mid) * 8) ; layer_used_ymm = 1 ; }
                        else if (has_2w) { emit_vmovddup_ld     (jb, 0, GP_RDX, (up - cs_mid) * 8) ; }
                        else             { emit_vmovsd_ld       (jb, 0, GP_RDX, (up - cs_mid) * 8) ; }
                        emit_vmovsd_st (jb, ub, ud, 0) ;
                    }
                }
                int u_scalar_reg = (pr_u >= 0 && !has_8w && !has_4w && !has_2w) ? pr_u : 0 ;
                int allow_l_shift = (n_l_insns >= 3) ? 1 : 0 ;

                for (int lp = 0 ; lp < jl_len ; )
                {
                    int d0 = dst_slots_tmp [lp] ;
                    if (d0 < 0) { lp++ ; continue ; }
                    int lbreg ; int32_t ldisp ;
                    anchor_resolve (jb, &lu_anc, (jl_slot + lp) * esz, allow_l_shift, &lbreg, &ldisp) ;

                    int pr_dst = slot_pin [d0] ;
                    if (pr_dst >= 0)
                    {
                        if (is_fp32) emit_vfnmadd231ss_mem (jb, pr_dst, u_scalar_reg, lbreg, ldisp) ;
                        else         emit_vfnmadd231sd_mem (jb, pr_dst, u_scalar_reg, lbreg, ldisp) ;
                        (*fma_reg_1w)++ ;
                        lp++ ;
                        continue ;
                    }

                    int32_t ddisp = (d0 - cs_mid) * esz ;
#if defined(__aarch64__)
                    {
                        /* Fused Cortex-X925 6x/4x/2x/1x 128-bit scatter runs (ZERO MOV, LDP/STP pairs!) */
                        int vlanes = is_fp32 ? 4 : 2 ;
                        int max_run = 1 ;
                        while (lp + max_run < jl_len && max_run < 6 * vlanes &&
                               dst_slots_tmp [lp + max_run] == d0 + max_run &&
                               slot_pin [d0 + max_run] < 0)
                            max_run++ ;
                        int nvec = max_run / vlanes ;
                        if (nvec >= 6)      nvec = 6 ;
                        else if (nvec >= 4) nvec = 4 ;
                        else if (nvec >= 2) nvec = 2 ;
                        if (nvec >= 1)
                        {
                            emit_a64_scatter_run (jb, is_fp32, nvec, lbreg, ldisp, GP_RDX, ddisp) ;
                            if (nvec * vlanes >= 4) (*fma_mem_4w) += (nvec * vlanes) / 4 ;
                            else                    (*fma_mem_2w)++ ;
                            lp += nvec * vlanes ;
                        }
                        else
                        {
                            if (is_fp32)
                            {
                                emit_vmovss_ld        (jb, 1, lbreg, ldisp) ;
                                emit_vfnmadd213ss_mem (jb, 1, u_scalar_reg, GP_RDX, ddisp) ;
                                emit_vmovss_st        (jb, GP_RDX, ddisp, 1) ;
                            }
                            else
                            {
                                emit_vmovsd_ld        (jb, 1, lbreg, ldisp) ;
                                emit_vfnmadd213sd_mem (jb, 1, u_scalar_reg, GP_RDX, ddisp) ;
                                emit_vmovsd_st        (jb, GP_RDX, ddisp, 1) ;
                            }
                            (*fma_mem_1w)++ ;
                            lp++ ;
                        }
                    }
#else
                    if (is_fp32 && lp + 7 < jl_len && dst_slots_tmp [lp + 7] == d0 + 7 &&
                        slot_pin [d0 + 1] < 0 && slot_pin [d0 + 2] < 0 && slot_pin [d0 + 3] < 0 &&
                        slot_pin [d0 + 4] < 0 && slot_pin [d0 + 5] < 0 && slot_pin [d0 + 6] < 0 && slot_pin [d0 + 7] < 0)
                    {
                        emit_vmovups_ld       (jb, 1, 1, lbreg, ldisp) ;
                        emit_vfnmadd213ps_mem (jb, 1, 1, 0, GP_RDX, ddisp) ;
                        emit_vmovups_st       (jb, 1, GP_RDX, ddisp, 1) ;
                        (*fma_mem_4w) += 2 ;
                        lp += 8 ;
                    }
                    else if (lp + 3 < jl_len && dst_slots_tmp [lp + 3] == d0 + 3 &&
                             slot_pin [d0 + 1] < 0 && slot_pin [d0 + 2] < 0 && slot_pin [d0 + 3] < 0)
                    {
                        if (is_fp32)
                        {
                            emit_vmovups_ld       (jb, 0, 1, lbreg, ldisp) ;
                            emit_vfnmadd213ps_mem (jb, 0, 1, 0, GP_RDX, ddisp) ;
                            emit_vmovups_st       (jb, 0, GP_RDX, ddisp, 1) ;
                        }
                        else
                        {
                            emit_vmovupd_ld       (jb, 1, 1, lbreg, ldisp) ;
                            emit_vfnmadd213pd_mem (jb, 1, 1, 0, GP_RDX, ddisp) ;
                            emit_vmovupd_st       (jb, 1, GP_RDX, ddisp, 1) ;
                        }
                        (*fma_mem_4w)++ ;
                        lp += 4 ;
                    }
                    else if (!is_fp32 && lp + 1 < jl_len && dst_slots_tmp [lp + 1] == d0 + 1 &&
                             slot_pin [d0 + 1] < 0)
                    {
                        emit_vmovupd_ld       (jb, 0, 1, lbreg, ldisp) ;
                        emit_vfnmadd213pd_mem (jb, 0, 1, 0, GP_RDX, ddisp) ;
                        emit_vmovupd_st       (jb, 0, GP_RDX, ddisp, 1) ;
                        (*fma_mem_2w)++ ;
                        lp += 2 ;
                    }
                    else
                    {
                        if (is_fp32)
                        {
                            emit_vmovss_ld        (jb, 1, lbreg, ldisp) ;
                            emit_vfnmadd213ss_mem (jb, 1, u_scalar_reg, GP_RDX, ddisp) ;
                            emit_vmovss_st        (jb, GP_RDX, ddisp, 1) ;
                        }
                        else
                        {
                            emit_vmovsd_ld        (jb, 1, lbreg, ldisp) ;
                            emit_vfnmadd213sd_mem (jb, 1, u_scalar_reg, GP_RDX, ddisp) ;
                            emit_vmovsd_st        (jb, GP_RDX, ddisp, 1) ;
                        }
                        (*fma_mem_1w)++ ;
                        lp++ ;
                    }
#endif
                }
            }

            if (is_fp32)
            {
                emit_vdivss_rr (jb, 0, 13, 2) ;
                emit_vsubss_rr (jb, 1, 0, 0) ;
                emit_vorps_rr  (jb, 0, 14, 14, 1) ;
                emit_vmovss_st (jb, GP_RDI, kg * 4, 0) ;
            }
            else
            {
                emit_vdivsd_rr (jb, 0, 13, 2) ;
                emit_vsubsd_rr (jb, 1, 0, 0) ;
                emit_vorpd_rr  (jb, 0, 14, 14, 1) ;
                emit_vmovsd_st (jb, GP_RDI, kg * 8, 0) ;
            }

            int l_base_slot = cols [kg].l_slot ;
            int need_bcast8 = 0, need_bcast4 = 0, need_bcast2 = 0, n_l_stores = 0 ;
            for (int lp = 0 ; lp < llen ; )
            {
                int s = ulen + 1 + lp ;
                n_l_stores++ ;
                if (slot_pin [s] >= 0) { lp++ ; continue ; }
                if (is_fp32 && lp + 7 < llen &&
                    slot_pin [s + 1] < 0 && slot_pin [s + 2] < 0 && slot_pin [s + 3] < 0 &&
                    slot_pin [s + 4] < 0 && slot_pin [s + 5] < 0 && slot_pin [s + 6] < 0 && slot_pin [s + 7] < 0)
                { need_bcast8 = 1 ; lp += 8 ; }
                else if (lp + 3 < llen && slot_pin [s + 1] < 0 && slot_pin [s + 2] < 0 && slot_pin [s + 3] < 0)
                { need_bcast4 = 1 ; lp += 4 ; }
                else if (!is_fp32 && lp + 1 < llen && slot_pin [s + 1] < 0)
                { need_bcast2 = 1 ; lp += 2 ; }
                else
                { lp++ ; }
            }
            if (is_fp32)
            {
                if (need_bcast8)      { emit_vbroadcastss_rr (jb, 1, 0, 0) ; layer_used_ymm = 1 ; }
                else if (need_bcast4) { emit_vbroadcastss_rr (jb, 0, 0, 0) ; }
            }
            else
            {
                if (need_bcast4)      { emit_vbroadcastsd_rr (jb, 0, 0) ; layer_used_ymm = 1 ; }
                else if (need_bcast2) { emit_vmovddup_rr (jb, 0, 0) ; }
            }

            int allow_l_out = (n_l_stores >= 3) ? 1 : 0 ;
            for (int lp = 0 ; lp < llen ; )
            {
                int s = ulen + 1 + lp ;
                int lbreg ; int32_t ldisp ;
                anchor_resolve (jb, &lu_anc, (l_base_slot + lp) * esz, allow_l_out, &lbreg, &ldisp) ;
                int pr = slot_pin [s] ;
                if (pr >= 0)
                {
                    if (is_fp32)
                    {
                        emit_vmulss_rr (jb, 1, 0, pr) ;
                        emit_vmovss_st (jb, lbreg, ldisp, 1) ;
                    }
                    else
                    {
                        emit_vmulsd_rr (jb, 1, 0, pr) ;
                        emit_vmovsd_st (jb, lbreg, ldisp, 1) ;
                    }
                    lp++ ;
                }
#if defined(__aarch64__)
                else
                {
                    int vlanes = is_fp32 ? 4 : 2 ;
                    int max_run = 1 ;
                    while (lp + max_run < llen && max_run < 6 * vlanes && slot_pin [s + max_run] < 0)
                        max_run++ ;
                    int nvec = max_run / vlanes ;
                    if (nvec >= 6)      nvec = 6 ;
                    else if (nvec >= 4) nvec = 4 ;
                    else if (nvec >= 2) nvec = 2 ;
                    if (nvec >= 1)
                    {
                        emit_a64_scale_run (jb, is_fp32, nvec, GP_RDX, (s - cs_mid) * esz, lbreg, ldisp) ;
                        lp += nvec * vlanes ;
                    }
                    else
                    {
                        if (is_fp32)
                        {
                            emit_vmulss_mem (jb, 1, 0, GP_RDX, (s - cs_mid) * 4) ;
                            emit_vmovss_st  (jb, lbreg, ldisp, 1) ;
                        }
                        else
                        {
                            emit_vmulsd_mem (jb, 1, 0, GP_RDX, (s - cs_mid) * 8) ;
                            emit_vmovsd_st  (jb, lbreg, ldisp, 1) ;
                        }
                        lp++ ;
                    }
                }
#else
                else if (is_fp32 && lp + 7 < llen &&
                         slot_pin [s + 1] < 0 && slot_pin [s + 2] < 0 && slot_pin [s + 3] < 0 &&
                         slot_pin [s + 4] < 0 && slot_pin [s + 5] < 0 && slot_pin [s + 6] < 0 && slot_pin [s + 7] < 0)
                {
                    emit_vmulps_mem (jb, 1, 1, 0, GP_RDX, (s - cs_mid) * 4) ;
                    emit_vmovups_st (jb, 1, lbreg, ldisp, 1) ;
                    lp += 8 ;
                }
                else if (lp + 3 < llen && slot_pin [s + 1] < 0 && slot_pin [s + 2] < 0 && slot_pin [s + 3] < 0)
                {
                    if (is_fp32)
                    {
                        emit_vmulps_mem (jb, 0, 1, 0, GP_RDX, (s - cs_mid) * 4) ;
                        emit_vmovups_st (jb, 0, lbreg, ldisp, 1) ;
                    }
                    else
                    {
                        emit_vmulpd_mem (jb, 1, 1, 0, GP_RDX, (s - cs_mid) * 8) ;
                        emit_vmovupd_st (jb, 1, lbreg, ldisp, 1) ;
                    }
                    lp += 4 ;
                }
                else if (!is_fp32 && lp + 1 < llen && slot_pin [s + 1] < 0)
                {
                    emit_vmulpd_mem (jb, 0, 1, 0, GP_RDX, (s - cs_mid) * 8) ;
                    emit_vmovupd_st (jb, 0, lbreg, ldisp, 1) ;
                    lp += 2 ;
                }
                else
                {
                    if (is_fp32)
                    {
                        emit_vmulss_mem (jb, 1, 0, GP_RDX, (s - cs_mid) * 4) ;
                        emit_vmovss_st  (jb, lbreg, ldisp, 1) ;
                    }
                    else
                    {
                        emit_vmulsd_mem (jb, 1, 0, GP_RDX, (s - cs_mid) * 8) ;
                        emit_vmovsd_st  (jb, lbreg, ldisp, 1) ;
                    }
                    lp++ ;
                }
#endif
            }
        }
    }

    emit_vmovq_rax_xmm (jb, 14) ;
    if (layer_used_ymm) emit_vzeroupper (jb) ;
    emit_ret (jb) ;
}

static void slice_cols_by_weight
(
    const int *cols_arr,
    int n_cols,
    const long long *col_flops,
    long long base_w,
    int n_slices,
    int *slice_off
)
{
    slice_off [0] = 0 ;
    if (n_slices <= 0 || n_cols <= 0) return ;
    if (n_slices >= n_cols)
    {
        for (int s = 0 ; s < n_cols ; s++) slice_off [s] = s ;
        for (int s = n_cols ; s <= n_slices ; s++) slice_off [s] = n_cols ;
        return ;
    }
    long long tot_w = 0 ;
    for (int i = 0 ; i < n_cols ; i++)
        tot_w += col_flops [cols_arr [i]] + base_w ;

    int cur = 0 ;
    long long rem_w = tot_w ;
    for (int s = 0 ; s < n_slices - 1 ; s++)
    {
        int rem_s = n_slices - s ;
        int max_end = n_cols - (rem_s - 1) ;
        long long target = rem_w / rem_s ;
        if (target < 1) target = 1 ;
        long long acc = 0 ;
        int end = cur ;
        while (end < max_end)
        {
            long long w = col_flops [cols_arr [end]] + base_w ;
            if (end > cur && acc + (w >> 1) >= target) break ;
            acc += w ;
            end++ ;
        }
        if (end <= cur) end = cur + 1 ;
        slice_off [s + 1] = end ;
        rem_w -= acc ;
        if (rem_w < 0) rem_w = 0 ;
        cur = end ;
    }
    slice_off [n_slices] = n_cols ;
}

/* -------------------------------------------------------------------------- */
/* Core Matrix Compiler: Equilibration + Contiguous-CSC Flat OR Unrolled JIT  */
/* -------------------------------------------------------------------------- */

static int klu_jit_compile
(
    KluJitState *st,
    const int *Ap,
    const int *Ai,
    const double *Az,
    klu_symbolic *Symbolic,
    klu_numeric *Numeric
)
{
#ifdef USE_OMP
    double t0 = g_jit_stats_en ? omp_get_wtime () : 0.0 ;
#else
    double t0 = 0.0 ;
#endif

    klu_jit_release_compiled (st) ;

    const int n       = Symbolic->n ;
    const int nblocks = Symbolic->nblocks ;
    const int nz_a    = Numeric->ref_nz ;
    const int *R      = Symbolic->R ;
    const int *Q      = Symbolic->Q ;
    const int *Pnum   = Numeric->Pnum ;
    const int *Offp   = Numeric->Offp ;
    const int *Offi   = Numeric->Offi ;
    const int *ref_off_p   = Numeric->ref_off_p ;
    const int *ref_blk_col = Numeric->ref_blk_col ;
    const int *ref_blk_p   = Numeric->ref_blk_p ;
    const int *ref_blk_row = Numeric->ref_blk_row ;
    const double *invRs    = (st->scale > 0) ? Numeric->ref_inv_rs : NULL ;

    int km_ef = 0 ;
    const unsigned char *km_nl_az = klu_jit_find_nl_az (Numeric, nz_a, &km_ef) ;
    int has_km = (klu_jit_find_km (Numeric, &km_ef) != NULL) ? 1 : 0 ;
    st->exp_fast = km_ef ;
    st->is_fp32  = klu_jit_decide_fp32 (n, st->is_submatrix, st->exp_fast, has_km, st->force_fp64) ;
    const int is_fp32 = st->is_fp32 ;
    const int esz     = is_fp32 ? 4 : 8 ;
    (void) esz ;

    long long raw_lu_nnz = (long long) Numeric->lnz + (long long) Numeric->unz + (long long) Numeric->nzoff ;
    if (n <= 0 || nz_a <= 0 || raw_lu_nnz > 20000000LL)
    {
        st->uncompilable = 1 ;
        return 0 ;
    }

    /* 1. Build Guarded Zero Set `z_guard` (skip dead-fill pruning on >= 10k VLSI matrices) */
    int use_pruning = (st->recompile_cnt < 6 && n < 10000) ;
    for (int b = 0 ; b < nblocks ; b++)
    {
        if (R [b + 1] - R [b] == 1)
        {
            int kg = R [b] ;
            for (int p = ref_blk_col [kg] ; p < ref_blk_col [kg + 1] ; p++)
                st->ever_nz [ref_blk_p [p]] = 1 ;
        }
    }

    uint32_t *z_guard = NULL ;
    int n_z_guard = 0 ;
    if (use_pruning)
    {
        int z_cnt = 0 ;
        for (int p = 0 ; p < nz_a ; p++)
            if (!st->ever_nz [p]) z_cnt++ ;
        if (z_cnt > 0)
        {
            z_guard = (uint32_t *) malloc ((size_t) z_cnt * sizeof (uint32_t)) ;
            if (z_guard)
            {
                for (int p = 0 ; p < nz_a ; p++)
                    if (!st->ever_nz [p]) z_guard [n_z_guard++] = (uint32_t) p ;
            }
            else
            {
                use_pruning = 0 ;
            }
        }
    }

    /* 2. Analyze Active Pattern & Assign CSC `L` Slots `[n .. n+l_act)` */
    size_t total_orig_u = 0, total_orig_l = 0 ;
    int n_singletons = 0 ;
    for (int b = 0 ; b < nblocks ; b++)
    {
        int k1 = R [b], k2 = R [b + 1] ;
        if (k2 - k1 == 1) n_singletons++ ;
        else if (k2 - k1 > 1)
        {
            for (int k = k1 ; k < k2 ; k++)
            {
                total_orig_u += (size_t) Numeric->Ulen [k] ;
                total_orig_l += (size_t) Numeric->Llen [k] ;
            }
        }
    }

    JitColMeta *cols       = (JitColMeta *) calloc ((size_t) n, sizeof (JitColMeta)) ;
    int *row_pool          = (int *) malloc ((total_orig_l + 16) * sizeof (int)) ;
    size_t pool_len        = 0 ;

    size_t off_cap         = (size_t) Numeric->nzoff + 1 ;
    int *off_col_rows      = (int *) malloc (off_cap * sizeof (int)) ;
    int *off_col_az        = (int *) malloc (off_cap * sizeof (int)) ;
    int *off_col_opos      = (int *) malloc (off_cap * sizeof (int)) ;
    int *off_col_lu_slot   = (int *) malloc (off_cap * sizeof (int)) ;

    size_t u_cap           = total_orig_u + 1 ;
    int *u_col_rows        = (int *) malloc (u_cap * sizeof (int)) ;
    int *u_col_lu_slot     = (int *) malloc (u_cap * sizeof (int)) ;
    int *u_sync_act_idx    = (int *) malloc (u_cap * sizeof (int)) ;
    long long *col_flops   = (long long *) calloc ((size_t) n, sizeof (long long)) ;

    KluSyncPair *off_sync  = (KluSyncPair *) malloc (off_cap * sizeof (KluSyncPair)) ;
    int *blk_u_sync_off    = (int *) calloc ((size_t) (nblocks + 1), sizeof (int)) ;
    int *blk_l_sync_off    = (int *) calloc ((size_t) (nblocks + 1), sizeof (int)) ;
    KluSyncPair *blk_u_sync = (KluSyncPair *) malloc (u_cap * sizeof (KluSyncPair)) ;
    KluSyncPair *blk_l_sync = (KluSyncPair *) malloc ((total_orig_l + 1) * sizeof (KluSyncPair)) ;

    int max_nk = Symbolic->maxblock > 0 ? Symbolic->maxblock : n ;
    RowPosPair *tmp_pairs = (RowPosPair *) malloc ((size_t) (max_nk + 16) * sizeof (RowPosPair)) ;
    uint8_t *row_act      = (uint8_t *) calloc ((size_t) (max_nk + 16), 1) ;
    int *touch_list       = (int *) malloc ((size_t) (max_nk + 16) * sizeof (int)) ;

    if (!cols || !row_pool || !off_col_rows || !off_col_az || !off_col_opos || !off_col_lu_slot ||
        !u_col_rows || !u_col_lu_slot || !u_sync_act_idx || !col_flops ||
        !off_sync || !blk_u_sync_off || !blk_l_sync_off || !blk_u_sync || !blk_l_sync ||
        !tmp_pairs || !row_act || !touch_list ||
        Numeric->ref_poff != Numeric->nzoff || Offp [n] != Numeric->nzoff)
    {
        free (z_guard) ; free (cols) ; free (row_pool) ;
        free (off_col_rows) ; free (off_col_az) ; free (off_col_opos) ; free (off_col_lu_slot) ;
        free (u_col_rows) ; free (u_col_lu_slot) ; free (u_sync_act_idx) ; free (col_flops) ;
        free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
        free (blk_u_sync) ; free (blk_l_sync) ;
        free (tmp_pairs) ; free (row_act) ; free (touch_list) ;
        st->uncompilable = 1 ;
        return 0 ;
    }

    int off_act_total = 0 ;
    for (int k = 0 ; k < n ; k++)
    {
        int p0 = Offp [k], p1 = Offp [k + 1] ;
        cols [k].off_col_off = off_act_total ;
        cols [k].l_max_row   = -1 ;
        int cnt = 0 ;
        for (int p = p0 ; p < p1 ; p++)
        {
            int az_idx = ref_off_p [p] ;
            if (!use_pruning || st->ever_nz [az_idx])
            {
                off_col_rows    [off_act_total + cnt] = Offi [p] ;
                off_col_az      [off_act_total + cnt] = az_idx ;
                off_col_opos    [off_act_total + cnt] = p ;
                off_col_lu_slot [off_act_total + cnt] = -1 ;
                off_sync        [off_act_total + cnt].col = k ;
                cnt++ ;
            }
        }
        /* Keep off_col_rows strictly ascending per column so contiguous supernode
         * checks (rows[p+k] == rows[p] + k) in flat_scatter_f{32,64} are exact! */
        if (cnt > 1)
        {
            int *r_arr = off_col_rows + off_act_total ;
            int *a_arr = off_col_az   + off_act_total ;
            int *o_arr = off_col_opos + off_act_total ;
            static const int gaps [8] = { 701, 301, 132, 57, 23, 10, 4, 1 } ;
            for (int gi = 0 ; gi < 8 ; gi++)
            {
                int gap = gaps [gi] ;
                if (gap >= cnt) continue ;
                for (int i = gap ; i < cnt ; i++)
                {
                    int rv = r_arr [i], av = a_arr [i], ov = o_arr [i] ;
                    int j = i ;
                    while (j >= gap && r_arr [j - gap] > rv)
                    {
                        r_arr [j] = r_arr [j - gap] ;
                        a_arr [j] = a_arr [j - gap] ;
                        o_arr [j] = o_arr [j - gap] ;
                        j -= gap ;
                    }
                    r_arr [j] = rv ;
                    a_arr [j] = av ;
                    o_arr [j] = ov ;
                }
            }
        }
        cols [k].off_len = cnt ;
        off_act_total += cnt ;
    }

    size_t cur_lu_slot    = (size_t) n ;
    long long orig_lu_nnz = n + Numeric->nzoff ;
    long long act_lu_nnz  = n + off_act_total ;
    long long orig_flops  = 0 ;
    long long act_flops   = 0 ;
    int u_act_total = 0 ;
    int u_sync_cur = 0, l_sync_cur = 0 ;

    for (int b = 0 ; b < nblocks ; b++)
    {
        blk_u_sync_off [b] = u_sync_cur ;
        blk_l_sync_off [b] = l_sync_cur ;
        int k1 = R [b], k2 = R [b + 1], nk = k2 - k1 ;
        if (nk == 1)
        {
            if (ref_blk_col [k1 + 1] - ref_blk_col [k1] != 1)
            {
                free (z_guard) ; free (cols) ; free (row_pool) ;
                free (off_col_rows) ; free (off_col_az) ; free (off_col_opos) ; free (off_col_lu_slot) ;
                free (u_col_rows) ; free (u_col_lu_slot) ; free (u_sync_act_idx) ; free (col_flops) ;
                free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
                free (blk_u_sync) ; free (blk_l_sync) ;
                free (tmp_pairs) ; free (row_act) ; free (touch_list) ;
                st->uncompilable = 1 ;
                return 0 ;
            }
            continue ;
        }
        if (nk <= 0) continue ;

        Unit *LU = (Unit *) Numeric->LUbx [b] ;
        const double *lu_dbl = (const double *) LU ;
        const int *Lip_b  = Numeric->Lip  + k1 ;
        const int *Llen_b = Numeric->Llen + k1 ;
        const int *Uip_b  = Numeric->Uip  + k1 ;
        const int *Ulen_b = Numeric->Ulen + k1 ;

        for (int kl = 0 ; kl < nk ; kl++)
        {
            int kg = k1 + kl ;
            int *Ui_orig, *Li_orig, ulen_o, llen_o ;
            double *Ux_orig, *Lx_orig ;
            GET_POINTER (LU, Uip_b, Ulen_b, Ui_orig, Ux_orig, kl, ulen_o) ;
            GET_POINTER (LU, Lip_b, Llen_b, Li_orig, Lx_orig, kl, llen_o) ;
            orig_lu_nnz += ulen_o + llen_o ;
            for (int up = 0 ; up < ulen_o ; up++)
                orig_flops += Llen_b [Ui_orig [up]] ;

            for (int up = 0 ; up < ulen_o ; up++)
            {
                tmp_pairs [up].row      = Ui_orig [up] ;
                tmp_pairs [up].orig_pos = (int) ((Ux_orig + up) - lu_dbl) ;
            }
            if (ulen_o > 1) sort_row_pos (tmp_pairs, ulen_o) ;

            int n_touch = 0 ;
            int t0_b = ref_blk_col [kg], t1_b = ref_blk_col [kg + 1] ;
            for (int p = t0_b ; p < t1_b ; p++)
            {
                int az_idx = ref_blk_p [p] ;
                if (!use_pruning || st->ever_nz [az_idx])
                {
                    int rl = ref_blk_row [p] ;
                    if (!row_act [rl]) { row_act [rl] = 1 ; touch_list [n_touch++] = rl ; }
                }
            }
            if (!row_act [kl]) { row_act [kl] = 1 ; touch_list [n_touch++] = kl ; }

            cols [kg].u_col_off = u_act_total ;
            int u_act = 0 ;
            long long my_fl = 0 ;
            for (int up = 0 ; up < ulen_o ; up++)
            {
                int jl   = tmp_pairs [up].row ;
                int opos = tmp_pairs [up].orig_pos ;
                blk_u_sync [u_sync_cur].orig_pos = opos ;
                blk_u_sync [u_sync_cur].col      = kg ;
                if (!use_pruning || row_act [jl])
                {
                    int uidx = u_act_total + u_act ;
                    u_col_rows [uidx]    = jl ;
                    u_col_lu_slot [uidx] = -1 ;
                    u_sync_act_idx [u_sync_cur] = uidx ;
                    u_act++ ;
                    u_sync_cur++ ;

                    int jg = k1 + jl ;
                    int jl_len = cols [jg].l_len ;
                    const int *jl_rows = row_pool + cols [jg].l_list_off ;
                    my_fl += jl_len ;
                    if (use_pruning)
                    {
                        for (int lp = 0 ; lp < jl_len ; lp++)
                        {
                            int rl = jl_rows [lp] ;
                            if (!row_act [rl]) { row_act [rl] = 1 ; touch_list [n_touch++] = rl ; }
                        }
                    }
                }
                else
                {
                    u_sync_act_idx [u_sync_cur] = -1 ;
                    u_sync_cur++ ;
                }
            }
            cols [kg].u_len = u_act ;
            u_act_total    += u_act ;
            col_flops [kg]  = my_fl ;
            act_flops      += my_fl ;

            for (int lp = 0 ; lp < llen_o ; lp++)
            {
                tmp_pairs [lp].row      = Li_orig [lp] ;
                tmp_pairs [lp].orig_pos = (int) ((Lx_orig + lp) - lu_dbl) ;
            }
            if (llen_o > 1) sort_row_pos (tmp_pairs, llen_o) ;

            cols [kg].l_slot     = (int) cur_lu_slot ;
            cols [kg].l_list_off = (int) pool_len ;
            int l_act = 0 ;
            for (int lp = 0 ; lp < llen_o ; lp++)
            {
                int rl   = tmp_pairs [lp].row ;
                int opos = tmp_pairs [lp].orig_pos ;
                blk_l_sync [l_sync_cur].orig_pos = opos ;
                blk_l_sync [l_sync_cur].col      = kg ;
                if (!use_pruning || row_act [rl])
                {
                    int slot_here = (int) cur_lu_slot + l_act ;
                    row_pool [pool_len++] = rl ;
                    l_act++ ;
                    blk_l_sync [l_sync_cur].lu_slot = slot_here ;
                    l_sync_cur++ ;
                }
                else
                {
                    blk_l_sync [l_sync_cur].lu_slot = -1 ;
                    l_sync_cur++ ;
                }
            }
            cols [kg].l_len = l_act ;
            cols [kg].l_max_row = (l_act > 0) ? row_pool [cols [kg].l_list_off + l_act - 1] : -1 ;
            cur_lu_slot += (size_t) l_act ;
            act_lu_nnz  += u_act + l_act ;

            for (int ti = 0 ; ti < n_touch ; ti++)
                row_act [touch_list [ti]] = 0 ;
        }
    }
    blk_u_sync_off [nblocks] = u_sync_cur ;
    blk_l_sync_off [nblocks] = l_sync_cur ;
    free (tmp_pairs) ; free (row_act) ; free (touch_list) ;

    if ((cur_lu_slot + (size_t) off_act_total + (size_t) u_act_total) > (size_t) 200000000u)
    {
        free (z_guard) ; free (cols) ; free (row_pool) ;
        free (off_col_rows) ; free (off_col_az) ; free (off_col_opos) ; free (off_col_lu_slot) ;
        free (u_col_rows) ; free (u_col_lu_slot) ; free (u_sync_act_idx) ; free (col_flops) ;
        free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
        free (blk_u_sync) ; free (blk_l_sync) ;
        st->uncompilable = 1 ;
        return 0 ;
    }

    /* Decide execution tier BEFORE assigning U/Off slots:
     *   - VLSI / >3.6 MB LU code (n >= 10,000, e.g. riscv): Contiguous-CSC AVX-512 Per-Column Flat Engine
     *   - <10,000 matrices (pll, sar12, sdm16, ti12, opa1k): Register-Pinned Unrolled x86-64 JIT for LU,
     *     paired with L1i-resident 4-Accumulator Flat-CSR SpTRSV whenever SpTRSV code > 450 KB (sdm16, ti12)
     *     so Unrolled LU machine code stays resident in Zen 5's 1 MiB L2 cache without SpTRSV eviction! */
#if defined(__aarch64__)
    /* On AArch64 RISC load-store, unrolled LU averages ~14-15 B/flop (FP64) / ~10 B/flop (FP32).
     * Keep Tier-A unrolled LU inside ~3.2 MiB (covers pll_ring, sar12, sdm16), and keep
     * unrolled SpTRSV <= 450 KB (L1i/L2-safe, so sdm16 uses Flat-CSR SpTRSV without evicting LU!),
     * while large >3.2 MiB LU / >=10k decks (ti12, riscv) use Tier-B Contiguous-CSC Flat-LU! */
    size_t est_lu_bytes = (size_t) act_flops * (is_fp32 ? 10u : 14u)
                        + ((size_t) off_act_total + pool_len + (size_t) u_act_total) * 10u
                        + (size_t) n * 32u ;
    size_t est_sptrsv_bytes = ((size_t) off_act_total + pool_len + (size_t) u_act_total) * (is_fp32 ? 11u : 15u)
                            + (size_t) n * 24u ;
    int use_flat_lu  = (g_jit_avx512_ok && (est_lu_bytes > g_jit_flat_lu_b || n >= 10000)) ? 1 : 0 ;
    int use_flat_csr = (!use_flat_lu && est_sptrsv_bytes > g_jit_flat_slv_b) ? 1 : 0 ;
#else
    size_t est_lu_bytes = (size_t) act_flops * (is_fp32 ? 5u : 7u)
                        + ((size_t) off_act_total + pool_len + (size_t) u_act_total) * 8u
                        + (size_t) n * 24u ;
    size_t est_sptrsv_bytes = ((size_t) off_act_total + pool_len + (size_t) u_act_total) * (is_fp32 ? 11u : 15u)
                            + (size_t) n * 24u ;
    int use_flat_lu  = (g_jit_avx512_ok && (est_lu_bytes > g_jit_flat_lu_b || n >= 10000)) ? 1 : 0 ;
    int use_flat_csr = (!use_flat_lu && est_sptrsv_bytes > g_jit_flat_slv_b) ? 1 : 0 ;
#endif
    if (!use_flat_lu)
    {
        size_t need_code = est_lu_bytes + (use_flat_csr ? 0u : est_sptrsv_bytes) ;
        if (need_code > KLU_JIT_MAX_CODE_BYTES)
        {
            if (g_jit_avx512_ok)
            {
                use_flat_lu  = 1 ;
                use_flat_csr = 0 ;
            }
            else
            {
                free (z_guard) ; free (cols) ; free (row_pool) ;
                free (off_col_rows) ; free (off_col_az) ; free (off_col_opos) ; free (off_col_lu_slot) ;
                free (u_col_rows) ; free (u_col_lu_slot) ; free (u_sync_act_idx) ; free (col_flops) ;
                free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
                free (blk_u_sync) ; free (blk_l_sync) ;
                st->uncompilable = 1 ;
                return 0 ;
            }
        }
    }

    CsrTerm *off_csr = NULL, *l_csr = NULL, *u_csr = NULL ;
    int *off_rp = NULL, *l_rp = NULL, *u_rp = NULL ;
    int csr_base_slot = (int) cur_lu_slot ;
    (void) csr_base_slot ;

    if (use_flat_lu)
    {
        /* Contiguous-CSC slot assignment for U(:, k) and Off(:, k) */
        for (int k = 0 ; k < n ; k++)
        {
            cols [k].u_slot = (int) cur_lu_slot ;
            int ubase = cols [k].u_col_off, ulen = cols [k].u_len ;
            for (int m = 0 ; m < ulen ; m++)
                u_col_lu_slot [ubase + m] = (int) cur_lu_slot++ ;
        }
        for (int k = 0 ; k < n ; k++)
        {
            cols [k].off_slot = (int) cur_lu_slot ;
            int obase = cols [k].off_col_off, olen = cols [k].off_len ;
            for (int m = 0 ; m < olen ; m++)
                off_col_lu_slot [obase + m] = (int) cur_lu_slot++ ;
        }
    }
    else
    {
        /* Row-Major CSR slot assignment for Unrolled `jit_sptrsv` */
        off_rp            = (int *) calloc ((size_t) (n + 1), sizeof (int)) ;
        l_rp              = (int *) calloc ((size_t) (n + 1), sizeof (int)) ;
        u_rp              = (int *) calloc ((size_t) (n + 1), sizeof (int)) ;
        off_csr           = (CsrTerm *) malloc ((size_t) (off_act_total + 1) * sizeof (CsrTerm)) ;
        int *off_csr_back = (int *) malloc ((size_t) (off_act_total + 1) * sizeof (int)) ;
        l_csr             = (CsrTerm *) malloc ((pool_len + 1) * sizeof (CsrTerm)) ;
        u_csr             = (CsrTerm *) malloc ((size_t) (u_act_total + 1) * sizeof (CsrTerm)) ;
        int *u_csr_back   = (int *) malloc ((size_t) (u_act_total + 1) * sizeof (int)) ;
        int *csr_cur      = (int *) malloc ((size_t) (n + 1) * sizeof (int)) ;

        if (!off_rp || !l_rp || !u_rp || !off_csr || !off_csr_back ||
            !l_csr || !u_csr || !u_csr_back || !csr_cur)
        {
            free (off_rp) ; free (l_rp) ; free (u_rp) ;
            free (off_csr) ; free (off_csr_back) ; free (l_csr) ; free (u_csr) ; free (u_csr_back) ; free (csr_cur) ;
            free (z_guard) ; free (cols) ; free (row_pool) ;
            free (off_col_rows) ; free (off_col_az) ; free (off_col_opos) ; free (off_col_lu_slot) ;
            free (u_col_rows) ; free (u_col_lu_slot) ; free (u_sync_act_idx) ; free (col_flops) ;
            free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
            free (blk_u_sync) ; free (blk_l_sync) ;
            return 0 ;
        }

        for (int i = 0 ; i < off_act_total ; i++)
            off_rp [off_col_rows [i] + 1]++ ;
        for (int r = 0 ; r < n ; r++)
            off_rp [r + 1] += off_rp [r] ;
        memcpy (csr_cur, off_rp, (size_t) n * sizeof (int)) ;
        for (int c = 0 ; c < n ; c++)
        {
            int base = cols [c].off_col_off, olen = cols [c].off_len ;
            for (int m = 0 ; m < olen ; m++)
            {
                int idx = base + m ;
                int pos = csr_cur [off_col_rows [idx]]++ ;
                off_csr [pos].col     = c ;
                off_csr [pos].lu_slot = -1 ;
                off_csr_back [pos]    = idx ;
            }
        }

        for (int b = 0 ; b < nblocks ; b++)
        {
            int k1 = R [b], k2 = R [b + 1] ;
            if (k2 - k1 <= 1) continue ;
            for (int c = k1 ; c < k2 ; c++)
            {
                const int *lrows = row_pool + cols [c].l_list_off ;
                for (int m = 0 ; m < cols [c].l_len ; m++)
                    l_rp [k1 + lrows [m] + 1]++ ;
                const int *urows = u_col_rows + cols [c].u_col_off ;
                for (int m = 0 ; m < cols [c].u_len ; m++)
                    u_rp [k1 + urows [m] + 1]++ ;
            }
        }
        for (int r = 0 ; r < n ; r++)
        {
            l_rp [r + 1] += l_rp [r] ;
            u_rp [r + 1] += u_rp [r] ;
        }
        memcpy (csr_cur, l_rp, (size_t) n * sizeof (int)) ;
        for (int b = 0 ; b < nblocks ; b++)
        {
            int k1 = R [b], k2 = R [b + 1] ;
            if (k2 - k1 <= 1) continue ;
            for (int c = k1 ; c < k2 ; c++)
            {
                const int *lrows = row_pool + cols [c].l_list_off ;
                int lslot = cols [c].l_slot ;
                for (int m = 0 ; m < cols [c].l_len ; m++)
                {
                    int pos = csr_cur [k1 + lrows [m]]++ ;
                    l_csr [pos].col     = c ;
                    l_csr [pos].lu_slot = lslot + m ;
                }
            }
        }
        memcpy (csr_cur, u_rp, (size_t) n * sizeof (int)) ;
        for (int b = 0 ; b < nblocks ; b++)
        {
            int k1 = R [b], k2 = R [b + 1] ;
            if (k2 - k1 <= 1) continue ;
            for (int c = k1 ; c < k2 ; c++)
            {
                int ubase = cols [c].u_col_off, ulen = cols [c].u_len ;
                for (int m = 0 ; m < ulen ; m++)
                {
                    int uidx = ubase + m ;
                    int pos  = csr_cur [k1 + u_col_rows [uidx]]++ ;
                    u_csr [pos].col     = c ;
                    u_csr [pos].lu_slot = -1 ;
                    u_csr_back [pos]    = uidx ;
                }
            }
        }

        for (int b = nblocks - 1 ; b >= 0 ; )
        {
            int k1 = R [b], k2 = R [b + 1], nk = k2 - k1 ;
            if (nk == 1)
            {
                int b_lo = b ;
                while (b_lo > 0 && (R [b_lo] - R [b_lo - 1]) == 1)
                    b_lo-- ;
                for (int r = k2 - 1 ; r >= R [b_lo] ; r--)
                {
                    for (int pos = off_rp [r] ; pos < off_rp [r + 1] ; pos++)
                    {
                        int slot = (int) cur_lu_slot++ ;
                        off_csr [pos].lu_slot               = slot ;
                        off_col_lu_slot [off_csr_back [pos]] = slot ;
                    }
                }
                b = b_lo - 1 ;
            }
            else
            {
                for (int r = k1 ; r < k2 ; r++)
                {
                    for (int pos = off_rp [r] ; pos < off_rp [r + 1] ; pos++)
                    {
                        int slot = (int) cur_lu_slot++ ;
                        off_csr [pos].lu_slot               = slot ;
                        off_col_lu_slot [off_csr_back [pos]] = slot ;
                    }
                }
                for (int r = k2 - 1 ; r >= k1 ; r--)
                {
                    for (int pos = u_rp [r] ; pos < u_rp [r + 1] ; pos++)
                    {
                        int slot = (int) cur_lu_slot++ ;
                        u_csr [pos].lu_slot             = slot ;
                        u_col_lu_slot [u_csr_back [pos]] = slot ;
                    }
                }
                b-- ;
            }
        }

        free (off_csr_back) ;
        free (u_csr_back) ;
        free (csr_cur) ;
    }

    for (int i = 0 ; i < off_act_total ; i++)
    {
        off_sync [i].orig_pos = off_col_opos [i] ;
        off_sync [i].lu_slot  = off_col_lu_slot [i] ;
    }
    int n_off_sync = off_act_total ;
    for (int s = 0 ; s < u_sync_cur ; s++)
    {
        int uidx = u_sync_act_idx [s] ;
        blk_u_sync [s].lu_slot = (uidx >= 0) ? u_col_lu_slot [uidx] : -1 ;
    }

    free (off_col_opos) ;
    free (u_sync_act_idx) ;

    /* 3. Layer 0 (Passive RC Prefix) / Layer 1 Analysis */
    const uint8_t *warm_nl_az = st->warmup_nl_az ;
    int *block_of_col   = (int *) malloc ((size_t) n * sizeof (int)) ;
    uint8_t *col_layer  = (uint8_t *) calloc ((size_t) n, 1) ;
    int *layer0_cols    = (int *) malloc ((size_t) (n + 1) * sizeof (int)) ;
    int *layer1_cols    = (int *) malloc ((size_t) (n + 1) * sizeof (int)) ;
    KluAzDirectPair *sing_lin_list = (KluAzDirectPair *) malloc ((size_t) (n_singletons + 1) * sizeof (KluAzDirectPair)) ;
    KluAzDirectPair *sing_nl_list  = (KluAzDirectPair *) malloc ((size_t) (n_singletons + 1) * sizeof (KluAzDirectPair)) ;

    if (!block_of_col || !col_layer || !layer0_cols || !layer1_cols || !sing_lin_list || !sing_nl_list)
    {
        free (block_of_col) ; free (col_layer) ; free (layer0_cols) ; free (layer1_cols) ;
        free (sing_lin_list) ; free (sing_nl_list) ;
        free (off_rp) ; free (l_rp) ; free (u_rp) ; free (off_csr) ; free (l_csr) ; free (u_csr) ;
        free (off_col_rows) ; free (off_col_az) ; free (off_col_lu_slot) ;
        free (u_col_rows) ; free (u_col_lu_slot) ; free (col_flops) ;
        free (z_guard) ; free (cols) ; free (row_pool) ;
        free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
        free (blk_u_sync) ; free (blk_l_sync) ;
        return 0 ;
    }

    int n_layer0 = 0, n_layer1 = 0, n_sing_lin = 0, n_sing_nl = 0 ;
    long long l0_flops = 0, l1_flops = 0 ;

    for (int b = 0 ; b < nblocks ; b++)
    {
        int k1 = R [b], k2 = R [b + 1], nk = k2 - k1 ;
        for (int k = k1 ; k < k2 ; k++) block_of_col [k] = b ;

        if (nk == 1)
        {
            int az_idx = ref_blk_p [ref_blk_col [k1]] ;
            int is_nl = (km_nl_az != NULL) ? (int) km_nl_az [az_idx]
                      : ((warm_nl_az != NULL) ? (int) warm_nl_az [az_idx] : 1) ;
            if (!is_nl)
            {
                sing_lin_list [n_sing_lin].az_idx = az_idx ;
                sing_lin_list [n_sing_lin].target = k1 ;
                n_sing_lin++ ;
            }
            else
            {
                sing_nl_list [n_sing_nl].az_idx = az_idx ;
                sing_nl_list [n_sing_nl].target = k1 ;
                n_sing_nl++ ;
            }
            continue ;
        }

        for (int kg = k1 ; kg < k2 ; kg++)
        {
            int is_nl = 0 ;
            if (km_nl_az != NULL)
            {
                for (int p = ref_blk_col [kg] ; p < ref_blk_col [kg + 1] ; p++)
                {
                    int az_idx = ref_blk_p [p] ;
                    if ((!use_pruning || st->ever_nz [az_idx]) && km_nl_az [az_idx])
                    { is_nl = 1 ; break ; }
                }
            }
            else if (warm_nl_az != NULL)
            {
                for (int p = ref_blk_col [kg] ; p < ref_blk_col [kg + 1] ; p++)
                {
                    int az_idx = ref_blk_p [p] ;
                    if ((!use_pruning || st->ever_nz [az_idx]) && warm_nl_az [az_idx])
                    { is_nl = 1 ; break ; }
                }
            }
            else
            {
                is_nl = 1 ;
            }

            if (!is_nl)
            {
                const int *u_rows = u_col_rows + cols [kg].u_col_off ;
                int ulen = cols [kg].u_len ;
                for (int up = 0 ; up < ulen ; up++)
                {
                    int jg = k1 + u_rows [up] ;
                    if (cols [jg].l_len > 0 && col_layer [jg] == 1)
                    { is_nl = 1 ; break ; }
                }
            }

            col_layer [kg] = (uint8_t) is_nl ;
            if (is_nl == 0)
            {
                layer0_cols [n_layer0++] = kg ;
                l0_flops += col_flops [kg] ;
            }
            else
            {
                layer1_cols [n_layer1++] = kg ;
                l1_flops += col_flops [kg] ;
            }
        }
    }
    free (col_layer) ;

    /* ---------------------------------------------------------------------- */
    /* 4A. Build Contiguous-CSC Per-Column Incremental Flat Engine            */
    /* ---------------------------------------------------------------------- */
    uint16_t *unit_of_az = NULL ;
    int n_units = 0, n_l0_units = 0 ;
    KluMask512 l0_mask ;
    memset (&l0_mask, 0, sizeof (l0_mask)) ;
    long long fma_reg_1w = 0, fma_mem_1w = 0, fma_mem_2w = 0, fma_mem_4w = 0 ;
    size_t l0_bytes = 0, l1_bytes = 0, sptrsv_bytes = 0 ;
    void *exec_mem = NULL ;
    size_t mmap_sz = 0 ;

    if (use_flat_lu)
    {
        free (col_flops) ;
        free (layer0_cols) ;
        free (layer1_cols) ;
        free (sing_lin_list) ;
        free (sing_nl_list) ;
        free (off_col_lu_slot) ;
        free (u_col_lu_slot) ;

        int *f_R                 = (int *) malloc ((size_t) (nblocks + 1) * sizeof (int)) ;
        int *f_qinv              = (int *) malloc ((size_t) n * sizeof (int)) ;
        uint8_t *f_is_sing       = (uint8_t *) calloc ((size_t) n, 1) ;
        int32_t *f_sing_az       = (int32_t *) calloc ((size_t) n, sizeof (int32_t)) ;
        int *f_az_p              = (int *) calloc ((size_t) (n + 1), sizeof (int)) ;
        KluSyncPair *f_az_s      = (KluSyncPair *) malloc ((size_t) (nz_a + 1) * sizeof (KluSyncPair)) ;
        uint8_t *f_col_a_dirty   = (uint8_t *) calloc ((size_t) n, 1) ;
        uint8_t *f_col_l_dirty   = (uint8_t *) calloc ((size_t) n, 1) ;
        int32_t *f_col_fdr       = (int32_t *) calloc ((size_t) n, sizeof (int32_t)) ;
        int32_t *f_blk_fdirty    = (int32_t *) malloc ((size_t) (nblocks + 1) * sizeof (int32_t)) ;
        int32_t *f_dirty_blks    = (int32_t *) malloc ((size_t) (nblocks + 1) * sizeof (int32_t)) ;
        int32_t *f_dirty_l_cols  = (int32_t *) malloc ((size_t) (n + 1) * sizeof (int32_t)) ;
        int *col_rows_tmp        = (int *) malloc ((size_t) (max_nk + 16) * sizeof (int)) ;
        float *f_lx_prev_f32     = is_fp32  ? (float *)  calloc (pool_len + 1, sizeof (float))  : NULL ;
        double *f_lx_prev_f64    = !is_fp32 ? (double *) calloc (pool_len + 1, sizeof (double)) : NULL ;

        if (!f_R || !f_qinv || !f_is_sing || !f_sing_az || !f_az_p || !f_az_s ||
            !f_col_a_dirty || !f_col_l_dirty || !f_col_fdr || !f_blk_fdirty ||
            !f_dirty_blks || !f_dirty_l_cols || !col_rows_tmp ||
            (is_fp32 && !f_lx_prev_f32) || (!is_fp32 && !f_lx_prev_f64))
        {
            free (f_R) ; free (f_qinv) ; free (f_is_sing) ; free (f_sing_az) ;
            free (f_az_p) ; free (f_az_s) ; free (f_col_a_dirty) ; free (f_col_l_dirty) ;
            free (f_col_fdr) ; free (f_blk_fdirty) ; free (f_dirty_blks) ;
            free (f_dirty_l_cols) ; free (col_rows_tmp) ;
            free (f_lx_prev_f32) ; free (f_lx_prev_f64) ;
            free (block_of_col) ; free (cols) ; free (row_pool) ;
            free (u_col_rows) ; free (off_col_rows) ; free (off_col_az) ;
            free (z_guard) ; free (off_sync) ; free (blk_u_sync_off) ;
            free (blk_l_sync_off) ; free (blk_u_sync) ; free (blk_l_sync) ;
            return 0 ;
        }

        memcpy (f_R, R, (size_t) (nblocks + 1) * sizeof (int)) ;
        for (int b = 0 ; b < nblocks ; b++)
        {
            f_blk_fdirty [b] = INT_MAX ;
            if (R [b + 1] - R [b] == 1)
            {
                int k1 = R [b] ;
                f_is_sing [k1] = 1 ;
                f_sing_az [k1] = ref_blk_p [ref_blk_col [k1]] ;
            }
        }
        for (int k = 0 ; k < n ; k++)
            f_qinv [Q [k]] = k ;

        int cur_az = 0 ;
        for (int k = 0 ; k < n ; k++)
        {
            f_az_p [k] = cur_az ;
            int b = block_of_col [k], k1 = R [b], nk = R [b + 1] - k1 ;
            if (nk <= 1) continue ;
            int kl = k - k1, ulen = cols [k].u_len, llen = cols [k].l_len ;
            int total_slots = ulen + 1 + llen ;
            const int *ur = u_col_rows + cols [k].u_col_off ;
            const int *lr = row_pool   + cols [k].l_list_off ;
            for (int s = 0 ; s < ulen ; s++) col_rows_tmp [s] = ur [s] ;
            col_rows_tmp [ulen] = kl ;
            for (int s = 0 ; s < llen ; s++) col_rows_tmp [ulen + 1 + s] = lr [s] ;
            int cstart = cur_az ;
            for (int p = ref_blk_col [k] ; p < ref_blk_col [k + 1] ; p++)
            {
                int az_idx = ref_blk_p [p] ;
                if (!use_pruning || st->ever_nz [az_idx])
                {
                    int rl = ref_blk_row [p] ;
                    if (bsearch_int (col_rows_tmp, total_slots, rl) >= 0)
                    {
                        f_az_s [cur_az].orig_pos = rl ;
                        f_az_s [cur_az].lu_slot  = az_idx ;
                        f_az_s [cur_az].col      = k ;
                        cur_az++ ;
                    }
                }
            }
            if (cur_az - cstart > 1)
                sort_sync_by_orig (f_az_s + cstart, cur_az - cstart) ;
        }
        f_az_p [n] = cur_az ;
        free (col_rows_tmp) ;

        st->has_flat_lu       = 1 ;
        st->has_flat_csc      = 1 ;
        st->f_R               = f_R ;
        st->f_qinv            = f_qinv ;
        st->f_blk_of_col      = block_of_col ;
        st->f_is_sing         = f_is_sing ;
        st->f_sing_az         = f_sing_az ;
        st->f_cols            = cols ;
        st->f_u_col_rows      = u_col_rows ;
        st->f_row_pool        = row_pool ;
        st->f_off_rows        = off_col_rows ;
        st->f_off_az          = off_col_az ;
        st->f_az_p            = f_az_p ;
        st->f_az_scat         = f_az_s ;
        st->f_pool_len        = pool_len ;
        st->f_col_a_dirty     = f_col_a_dirty ;
        st->f_col_l_dirty     = f_col_l_dirty ;
        st->f_col_fdr         = f_col_fdr ;
        st->f_blk_first_dirty = f_blk_fdirty ;
        st->f_dirty_blks      = f_dirty_blks ;
        st->f_dirty_l_cols    = f_dirty_l_cols ;
        st->f_lx_prev_f32     = f_lx_prev_f32 ;
        st->f_lx_prev_f64     = f_lx_prev_f64 ;
    }
    else
    {
        /* ------------------------------------------------------------------ */
        /* 4B. Build L2-Resident 512-Unit Unrolled Machine-Code Tier          */
        /* ------------------------------------------------------------------ */
        free (off_col_rows) ;
        int *col_to_unit = (int *) malloc ((size_t) n * sizeof (int)) ;
        unit_of_az       = (uint16_t *) malloc ((size_t) nz_a * sizeof (uint16_t)) ;
        int *col_rows_tmp  = (int *) malloc ((size_t) (max_nk + 16) * sizeof (int)) ;
        int *col_a_az_idx  = (int *) malloc ((size_t) (max_nk + 16) * sizeof (int)) ;
        int *dst_slots_tmp = (int *) malloc ((size_t) (max_nk + 16) * sizeof (int)) ;
        int *slot_upd_cnt  = (int *) malloc ((size_t) (max_nk + 16) * sizeof (int)) ;
        int8_t *slot_pin   = (int8_t *) malloc ((size_t) (max_nk + 16)) ;
        CsrTerm *row_buf   = (CsrTerm *) malloc ((size_t) (n + 16) * sizeof (CsrTerm)) ;

        if (!col_to_unit || !unit_of_az || !col_rows_tmp || !col_a_az_idx ||
            !dst_slots_tmp || !slot_upd_cnt || !slot_pin || !row_buf)
        {
            free (col_to_unit) ; free (unit_of_az) ;
            free (col_rows_tmp) ; free (col_a_az_idx) ; free (dst_slots_tmp) ;
            free (slot_upd_cnt) ; free (slot_pin) ; free (row_buf) ;
            free (block_of_col) ; free (layer0_cols) ; free (layer1_cols) ;
            free (sing_lin_list) ; free (sing_nl_list) ; free (col_flops) ;
            free (off_col_az) ; free (off_col_lu_slot) ;
            free (off_rp) ; free (l_rp) ; free (u_rp) ;
            free (off_csr) ; free (l_csr) ; free (u_csr) ;
            free (u_col_rows) ; free (u_col_lu_slot) ;
            free (z_guard) ; free (cols) ; free (row_pool) ;
            free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
            free (blk_u_sync) ; free (blk_l_sync) ;
            return 0 ;
        }

        memset (unit_of_az, 0xFF, (size_t) nz_a * sizeof (uint16_t)) ;
        for (int k = 0 ; k < n ; k++) col_to_unit [k] = -1 ;

        int reserve_leaf = (n_sing_lin > 0 ? 1 : 0)
                         + (n_sing_nl  > 0 ? 1 : 0)
                         + (off_act_total > 0 ? 1 : 0) ;
        int avail_lu = KLU_JIT_MAX_UNITS - reserve_leaf ;
        int n_u0 = 0, n_u1 = 0 ;

        if (n_layer0 > 0 && n_layer1 > 0)
        {
            long long w0 = l0_flops + 8LL * n_layer0 ;
            long long w1 = l1_flops + 12LL * n_layer1 ;
            int est0 = (int) ((w0 * avail_lu + (w0 + w1) / 2) / (w0 + w1)) ;
            if (est0 < 1) est0 = 1 ;
            if (est0 > 128) est0 = 128 ;
            if (est0 > n_layer0) est0 = n_layer0 ;
            if (avail_lu - est0 > n_layer1)
                est0 = (n_layer0 < (avail_lu - n_layer1)) ? n_layer0 : (avail_lu - n_layer1) ;
            if (est0 >= avail_lu) est0 = avail_lu - 1 ;
            n_u0 = est0 ;
            n_u1 = (n_layer1 < (avail_lu - n_u0)) ? n_layer1 : (avail_lu - n_u0) ;
        }
        else if (n_layer0 > 0)
        {
            n_u0 = (n_layer0 < avail_lu) ? n_layer0 : avail_lu ;
        }
        else if (n_layer1 > 0)
        {
            n_u1 = (n_layer1 < avail_lu) ? n_layer1 : avail_lu ;
        }

        int u0_slice [KLU_JIT_MAX_UNITS + 1] ;
        int u1_slice [KLU_JIT_MAX_UNITS + 1] ;
        slice_cols_by_weight (layer0_cols, n_layer0, col_flops, 8LL,  n_u0, u0_slice) ;
        slice_cols_by_weight (layer1_cols, n_layer1, col_flops, 12LL, n_u1, u1_slice) ;

        int u_sing_lin = -1, u_sing_nl = -1, u_off = -1 ;
        if (n_sing_lin > 0)
        {
            u_sing_lin = n_units++ ;
            l0_mask.w [u_sing_lin >> 6] |= (1ULL << (u_sing_lin & 63)) ;
            for (int i = 0 ; i < n_sing_lin ; i++)
                unit_of_az [sing_lin_list [i].az_idx] = (uint16_t) u_sing_lin ;
        }

        int u_l0_base = n_units ;
        for (int s = 0 ; s < n_u0 ; s++)
        {
            int u = n_units++ ;
            l0_mask.w [u >> 6] |= (1ULL << (u & 63)) ;
            for (int idx = u0_slice [s] ; idx < u0_slice [s + 1] ; idx++)
                col_to_unit [layer0_cols [idx]] = u ;
        }
        n_l0_units = n_units ;

        int u_l1_base = n_units ;
        for (int s = 0 ; s < n_u1 ; s++)
        {
            int u = n_units++ ;
            for (int idx = u1_slice [s] ; idx < u1_slice [s + 1] ; idx++)
                col_to_unit [layer1_cols [idx]] = u ;
        }

        if (n_sing_nl > 0)
        {
            u_sing_nl = n_units++ ;
            for (int i = 0 ; i < n_sing_nl ; i++)
                unit_of_az [sing_nl_list [i].az_idx] = (uint16_t) u_sing_nl ;
        }
        if (off_act_total > 0)
        {
            u_off = n_units++ ;
            for (int i = 0 ; i < off_act_total ; i++)
                unit_of_az [off_col_az [i]] = (uint16_t) u_off ;
        }

        for (int b = 0 ; b < nblocks ; b++)
        {
            int k1 = R [b], k2 = R [b + 1] ;
            if (k2 - k1 <= 1) continue ;
            for (int kg = k1 ; kg < k2 ; kg++)
            {
                uint16_t u = (uint16_t) col_to_unit [kg] ;
                for (int p = ref_blk_col [kg] ; p < ref_blk_col [kg + 1] ; p++)
                {
                    int az_idx = ref_blk_p [p] ;
                    if (!use_pruning || st->ever_nz [az_idx])
                        unit_of_az [az_idx] = u ;
                }
            }
        }

        memset (st->dep_mask, 0, sizeof (st->dep_mask)) ;
        for (int u = 0 ; u < n_units ; u++)
            st->dep_mask [u].w [u >> 6] = (1ULL << (u & 63)) ;

        for (int b = 0 ; b < nblocks ; b++)
        {
            int k1 = R [b], k2 = R [b + 1] ;
            if (k2 - k1 <= 1) continue ;
            for (int kg = k1 ; kg < k2 ; kg++)
            {
                int u = col_to_unit [kg] ;
                const int *u_rows = u_col_rows + cols [kg].u_col_off ;
                int ulen = cols [kg].u_len ;
                for (int up = 0 ; up < ulen ; up++)
                {
                    int jg = k1 + u_rows [up] ;
                    if (cols [jg].l_len <= 0) continue ;
                    int uj = col_to_unit [jg] ;
                    if (uj >= 0 && uj < u)
                        st->dep_mask [uj].w [u >> 6] |= (1ULL << (u & 63)) ;
                }
            }
        }
        for (int u = u_l1_base + n_u1 - 1 ; u >= 0 ; u--)
        {
            for (int v = u + 1 ; v < u_l1_base + n_u1 ; v++)
            {
                if ((st->dep_mask [u].w [v >> 6] >> (v & 63)) & 1ULL)
                {
                    for (int q = 0 ; q < KLU_JIT_MASK_WORDS ; q++)
                        st->dep_mask [u].w [q] |= st->dep_mask [v].w [q] ;
                }
            }
        }
        free (col_to_unit) ;
        free (col_flops) ;

        JitBuf jb ;
        size_t init_jb = est_lu_bytes + (use_flat_csr ? 0u : est_sptrsv_bytes) + 65536u ;
        jb_init (&jb, init_jb) ;
        size_t unit_code_off [KLU_JIT_MAX_UNITS] ;
        memset (unit_code_off, 0, sizeof (unit_code_off)) ;

        for (int u = 0 ; u < n_units && !jb.oom ; u++)
        {
            jb_align16 (&jb) ;
            unit_code_off [u] = jb.len ;
            size_t u_start = jb.len ;

            if (u == u_sing_lin || u == u_sing_nl)
            {
                const KluAzDirectPair *slist = (u == u_sing_lin) ? sing_lin_list : sing_nl_list ;
                int nsing = (u == u_sing_lin) ? n_sing_lin : n_sing_nl ;
                JitAnchor az_anc = { GP_RSI, GP_RAX, 0, 0 } ;
                JitAnchor lu_anc = { GP_RDI, GP_RCX, 0, 0 } ;
                if (is_fp32)
                {
                    emit_vxorps_rr (&jb, 0, 14, 14, 14) ;
                    emit_vmovss_ld (&jb, 13, GP_RDI, -64) ;
                }
                else
                {
                    emit_vxorpd_rr (&jb, 0, 14, 14, 14) ;
                    emit_vmovsd_ld (&jb, 13, GP_RDI, -64) ;
                }
                for (int i = 0 ; i < nsing && !jb.oom ; i++)
                {
                    int sb, db ; int32_t sd, dd ;
                    anchor_resolve (&jb, &az_anc, slist [i].az_idx * esz, 1, &sb, &sd) ;
                    anchor_resolve (&jb, &lu_anc, slist [i].target * esz, 1, &db, &dd) ;
                    if (is_fp32)
                    {
                        emit_vmovss_ld (&jb, 0, sb, sd) ;
                        emit_vdivss_rr (&jb, 0, 13, 0) ;
                        emit_vsubss_rr (&jb, 1, 0, 0) ;
                        emit_vorps_rr  (&jb, 0, 14, 14, 1) ;
                        emit_vmovss_st (&jb, db, dd, 0) ;
                    }
                    else
                    {
                        emit_vmovsd_ld (&jb, 0, sb, sd) ;
                        emit_vdivsd_rr (&jb, 0, 13, 0) ;
                        emit_vsubsd_rr (&jb, 1, 0, 0) ;
                        emit_vorpd_rr  (&jb, 0, 14, 14, 1) ;
                        emit_vmovsd_st (&jb, db, dd, 0) ;
                    }
                }
                emit_vmovq_rax_xmm (&jb, 14) ;
                emit_ret (&jb) ;
            }
            else if (u == u_off)
            {
                JitAnchor az_anc = { GP_RSI, GP_RAX, 0, 0 } ;
                JitAnchor lu_anc = { GP_RDI, GP_RCX, 0, 0 } ;
                for (int i = 0 ; i < off_act_total && !jb.oom ; i++)
                {
                    int sb, db ; int32_t sd, dd ;
                    anchor_resolve (&jb, &az_anc, off_col_az      [i] * esz, 1, &sb, &sd) ;
                    anchor_resolve (&jb, &lu_anc, off_col_lu_slot [i] * esz, 1, &db, &dd) ;
                    if (is_fp32)
                    {
                        emit_vmovss_ld (&jb, 0, sb, sd) ;
                        emit_vmovss_st (&jb, db, dd, 0) ;
                    }
                    else
                    {
                        emit_vmovsd_ld (&jb, 0, sb, sd) ;
                        emit_vmovsd_st (&jb, db, dd, 0) ;
                    }
                }
#if defined(__x86_64__)
                jb_put (&jb, 0x31) ; jb_put (&jb, 0xC0) ;
                emit_ret (&jb) ;
#elif defined(__aarch64__)
                emit_ret_zero (&jb) ;
#endif
            }
            else if (u >= u_l0_base && u < u_l0_base + n_u0)
            {
                int s = u - u_l0_base ;
                emit_lu_unit_cols_fn (&jb, is_fp32, layer0_cols + u0_slice [s], u0_slice [s + 1] - u0_slice [s],
                                      R, block_of_col, ref_blk_col, ref_blk_p, ref_blk_row,
                                      use_pruning, st->ever_nz, cols, u_col_rows, u_col_lu_slot, row_pool,
                                      col_rows_tmp, col_a_az_idx, dst_slots_tmp, slot_upd_cnt, slot_pin,
                                      &fma_reg_1w, &fma_mem_1w, &fma_mem_2w, &fma_mem_4w) ;
            }
            else
            {
                int s = u - u_l1_base ;
                emit_lu_unit_cols_fn (&jb, is_fp32, layer1_cols + u1_slice [s], u1_slice [s + 1] - u1_slice [s],
                                      R, block_of_col, ref_blk_col, ref_blk_p, ref_blk_row,
                                      use_pruning, st->ever_nz, cols, u_col_rows, u_col_lu_slot, row_pool,
                                      col_rows_tmp, col_a_az_idx, dst_slots_tmp, slot_upd_cnt, slot_pin,
                                      &fma_reg_1w, &fma_mem_1w, &fma_mem_2w, &fma_mem_4w) ;
            }

            if (u < n_l0_units) l0_bytes += (jb.len - u_start) ;
            else                l1_bytes += (jb.len - u_start) ;
        }

        free (sing_lin_list) ;
        free (sing_nl_list) ;
        free (off_col_az) ;
        free (off_col_lu_slot) ;
        free (layer0_cols) ;
        free (layer1_cols) ;

        jb_align64 (&jb) ;
        size_t factor_all_off = jb.len ;
#if defined(__x86_64__)
        jb_put (&jb, 0x53) ;
        jb_put (&jb, 0x31) ; jb_put (&jb, 0xDB) ;
        for (int u = 0 ; u < n_units && !jb.oom ; u++)
        {
            emit_call_rel32_to (&jb, unit_code_off [u]) ;
            jb_put (&jb, 0x48) ; jb_put (&jb, 0x09) ; jb_put (&jb, 0xC3) ;
        }
        jb_put (&jb, 0x48) ; jb_put (&jb, 0x89) ; jb_put (&jb, 0xD8) ;
        jb_put (&jb, 0x5B) ;
        emit_ret (&jb) ;
#elif defined(__aarch64__)
        emit_factor_all_a64 (&jb, unit_code_off, n_units) ;
#endif

        /* Emit Unrolled Row-Major CSR `jit_sptrsv` ONLY when !use_flat_csr (compact L2-resident code) */
        size_t sptrsv_off = 0 ;
        int slv_used_ymm = 0 ;

        if (!use_flat_csr && !jb.oom)
        {
            int *l_max_reader = (int *) malloc ((size_t) (n + 1) * sizeof (int)) ;
            int *x_min_reader = (int *) malloc ((size_t) (n + 1) * sizeof (int)) ;
            if (!l_max_reader || !x_min_reader)
            {
                free (l_max_reader) ; free (x_min_reader) ;
                jb.oom = 1 ;
            }
            else
            {
                for (int c = 0 ; c < n ; c++)
                {
                    int b_c = block_of_col [c] ;
                    l_max_reader [c] = (cols [c].l_len > 0) ? (R [b_c] + cols [c].l_max_row) : -1 ;
                    x_min_reader [c] = INT_MAX ;
                }
                for (int r = 0 ; r < n ; r++)
                {
                    for (int pos = off_rp [r] ; pos < off_rp [r + 1] ; pos++)
                    {
                        int c = off_csr [pos].col ;
                        if (r < x_min_reader [c]) x_min_reader [c] = r ;
                    }
                    for (int pos = u_rp [r] ; pos < u_rp [r + 1] ; pos++)
                    {
                        int c = u_csr [pos].col ;
                        if (r < x_min_reader [c]) x_min_reader [c] = r ;
                    }
                }
            }

            jb_align64 (&jb) ;
            sptrsv_off = jb.len ;
            JitAnchor ax_anc = { GP_RSI, GP_RAX, 0, 0 } ;
            JitAnchor lu_anc = { GP_RDI, GP_RCX, 0, 0 } ;
            JitAnchor ud_anc = { GP_RDI, GP_RDX, 0, 0 } ;
            int loaded_absmask = 0 ;
            JitSptrsvCache scache ;
            sptrsv_cache_init (&scache) ;

            for (int b = nblocks - 1 ; b >= 0 && !jb.oom ; )
            {
                int k1 = R [b], k2 = R [b + 1], nk = k2 - k1 ;
                if (nk == 1)
                {
                    int b_lo = b ;
                    while (b_lo > 0 && (R [b_lo] - R [b_lo - 1]) == 1)
                        b_lo-- ;
                    int r_hi = k2 - 1, r_lo = R [b_lo] ;

                    for (int r = r_hi ; r >= r_lo && !jb.oom ; )
                    {
                        if (is_fp32 && r - 7 >= r_lo && off_rp [r + 1] == off_rp [r - 7])
                        {
                            sptrsv_cache_reclaim_down (&scache, r, x_min_reader) ;
                            int xb, db ; int32_t xd, dd ;
                            anchor_resolve (&jb, &ax_anc, (r - 7) * 4, -1, &xb, &xd) ;
                            anchor_resolve (&jb, &ud_anc, (r - 7) * 4, -1, &db, &dd) ;
                            emit_vmovups_ld (&jb, 1, 0, xb, xd) ;
                            emit_vmulps_mem (&jb, 1, 0, 0, db, dd) ;
                            emit_vmovups_st (&jb, 1, xb, xd, 0) ;
                            slv_used_ymm = 1 ;
                            r -= 8 ;
                            continue ;
                        }
                        if (r - 3 >= r_lo && off_rp [r + 1] == off_rp [r - 3])
                        {
                            sptrsv_cache_reclaim_down (&scache, r, x_min_reader) ;
                            int xb, db ; int32_t xd, dd ;
                            anchor_resolve (&jb, &ax_anc, (r - 3) * esz, -1, &xb, &xd) ;
                            anchor_resolve (&jb, &ud_anc, (r - 3) * esz, -1, &db, &dd) ;
                            if (is_fp32)
                            {
                                emit_vmovups_ld (&jb, 0, 0, xb, xd) ;
                                emit_vmulps_mem (&jb, 0, 0, 0, db, dd) ;
                                emit_vmovups_st (&jb, 0, xb, xd, 0) ;
                            }
                            else
                            {
                                emit_vmovupd_ld (&jb, 1, 0, xb, xd) ;
                                emit_vmulpd_mem (&jb, 1, 0, 0, db, dd) ;
                                emit_vmovupd_st (&jb, 1, xb, xd, 0) ;
                                slv_used_ymm = 1 ;
                            }
                            r -= 4 ;
                            continue ;
                        }

                        sptrsv_cache_reclaim_down (&scache, r, x_min_reader) ;
                        int o0 = off_rp [r], o1 = off_rp [r + 1] ;
                        emit_row_dot_into_reg (&jb, &ax_anc, &lu_anc, &scache, r, -1,
                                               off_csr + o0, o1 - o0, csr_base_slot, is_fp32,
                                               1, 0, k2, l_max_reader, x_min_reader, -1, 0) ;
                        int dst_r = 0 ;
                        if (x_min_reader [r] < r)
                        {
                            int sl = sptrsv_cache_alloc_belady (&scache, 0, r, k1, l_max_reader, x_min_reader) ;
                            dst_r = 4 + sl ;
                            scache.col  [sl] = r ;
                            scache.kind [sl] = 1 ;
                            scache.written_mask |= (1u << sl) ;
                        }
                        int db, xb ; int32_t dd, xd ;
                        anchor_resolve (&jb, &ud_anc, r * esz, -1, &db, &dd) ;
                        if (is_fp32) emit_vmulss_mem (&jb, dst_r, 0, db, dd) ;
                        else         emit_vmulsd_mem (&jb, dst_r, 0, db, dd) ;
                        anchor_resolve (&jb, &ax_anc, r * esz, -1, &xb, &xd) ;
                        if (is_fp32) emit_vmovss_st (&jb, xb, xd, dst_r) ;
                        else         emit_vmovsd_st (&jb, xb, xd, dst_r) ;
                        r-- ;
                    }
                    b = b_lo - 1 ;
                    continue ;
                }

                for (int s = 0 ; s < KLU_SPTRSV_CACHE_SLOTS ; s++)
                {
                    if (scache.kind [s] == 2) { scache.col [s] = -1 ; scache.kind [s] = 0 ; }
                }
                for (int r = k1 ; r < k2 && !jb.oom ; )
                {
                    /* Window-local Off check: unlocks 8-row vptest zero-skip even when block has Vsource Off entries! */
                    if (r + 8 <= k2 && off_rp [r + 8] == off_rp [r])
                    {
                        int min_l_col = r + 8, sum_l_deg = 0 ;
                        for (int w = 0 ; w < 8 ; w++)
                        {
                            int p0 = l_rp [r + w], p1 = l_rp [r + w + 1] ;
                            sum_l_deg += (p1 - p0) ;
                            if (p1 > p0 && l_csr [p0].col < min_l_col)
                                min_l_col = l_csr [p0].col ;
                        }
                        if (sum_l_deg == 0) { r += 8 ; continue ; }
                        if (min_l_col >= r && sum_l_deg >= 8)
                        {
                            sptrsv_cache_reclaim_up (&scache, r, k2, l_max_reader, x_min_reader) ;
                            if (!loaded_absmask)
                            {
                                if (is_fp32) emit_vmovups_ld (&jb, 1, 15, GP_RDI, -32) ;
                                else         emit_vmovupd_ld (&jb, 1, 15, GP_RDI, -32) ;
                                loaded_absmask = 1 ;
                                slv_used_ymm   = 1 ;
                            }
                            int xb ; int32_t xd ;
                            anchor_resolve (&jb, &ax_anc, r * esz, 1, &xb, &xd) ;
                            if (is_fp32)
                            {
                                emit_vmovups_ld (&jb, 1, 0, xb, xd) ;
                            }
                            else
                            {
                                emit_vmovupd_ld (&jb, 1, 0, xb, xd) ;
                                int xb2 ; int32_t xd2 ;
                                anchor_resolve (&jb, &ax_anc, (r + 4) * 8, 0, &xb2, &xd2) ;
                                emit_vorpd_mem (&jb, 1, 0, 0, xb2, xd2) ;
                            }
                            emit_vptest256_rr (&jb, 15, 0) ;
                            JitSptrsvCache saved_scache = scache ;
                            scache.written_mask = 0u ;
                            size_t p_skip = emit_jz_rel32 (&jb) ;
                            for (int w = 0 ; w < 8 ; w++)
                            {
                                int rw = r + w ;
                                int l0 = l_rp [rw], l1 = l_rp [rw + 1] ;
                                if (l1 > l0)
                                {
                                    sptrsv_cache_reclaim_up (&scache, rw, k2, l_max_reader, x_min_reader) ;
                                    emit_row_dot_into_reg (&jb, &ax_anc, &lu_anc, &scache, rw, 1,
                                                           l_csr + l0, l1 - l0, csr_base_slot, is_fp32,
                                                           3, 1, k2, l_max_reader, x_min_reader, -1, 0) ;
                                    int dst_rw = 0 ;
                                    if (l_max_reader [rw] > rw || rw >= k2 - KLU_SPTRSV_CACHE_SLOTS)
                                    {
                                        int slw = sptrsv_cache_alloc_belady (&scache, 1, rw, k1, l_max_reader, x_min_reader) ;
                                        dst_rw = 4 + slw ;
                                        emit_vmovaps_rr (&jb, dst_rw, 0) ;
                                        scache.col  [slw] = rw ;
                                        scache.kind [slw] = 2 ;
                                        scache.written_mask |= (1u << slw) ;
                                    }
                                    int xbw ; int32_t xdw ;
                                    anchor_resolve (&jb, &ax_anc, rw * esz, 1, &xbw, &xdw) ;
                                    if (is_fp32) emit_vmovss_st (&jb, xbw, xdw, dst_rw) ;
                                    else         emit_vmovsd_st (&jb, xbw, xdw, dst_rw) ;
                                }
                            }
                            patch_rel32 (&jb, p_skip) ;
                            /* Formal dataflow join: keep untouched registers, invalidate any slot written on taken/non-taken split */
                            uint32_t wmask = scache.written_mask ;
                            scache = saved_scache ;
                            for (int s = 0 ; s < KLU_SPTRSV_CACHE_SLOTS ; s++)
                            {
                                if (wmask & (1u << s))
                                {
                                    scache.col  [s] = -1 ;
                                    scache.kind [s] = 0 ;
                                }
                            }
                            ax_anc.valid = 0 ;
                            lu_anc.valid = 0 ;
                            ud_anc.valid = 0 ;
                            r += 8 ;
                            continue ;
                        }
                    }

                    int o0 = off_rp [r], o1 = off_rp [r + 1] ;
                    int l0 = l_rp [r],   l1 = l_rp [r + 1] ;
                    int deg = (o1 - o0) + (l1 - l0) ;
                    if (deg > 0)
                    {
                        sptrsv_cache_reclaim_up (&scache, r, k2, l_max_reader, x_min_reader) ;
                        /* Note: allocate dst_r AFTER emit_row_dot_into_reg reads terms so we NEVER evict an input operand of row r! */
                        if (o1 > o0 && l1 > l0)
                        {
                            int n_o = o1 - o0, n_l = l1 - l0 ;
                            memcpy (row_buf,       off_csr + o0, (size_t) n_o * sizeof (CsrTerm)) ;
                            memcpy (row_buf + n_o, l_csr   + l0, (size_t) n_l * sizeof (CsrTerm)) ;
                            emit_row_dot_into_reg (&jb, &ax_anc, &lu_anc, &scache, r, 1,
                                                   row_buf, deg, csr_base_slot, is_fp32,
                                                   3, 1, k2, l_max_reader, x_min_reader, -1, 0) ;
                        }
                        else if (o1 > o0)
                        {
                            emit_row_dot_into_reg (&jb, &ax_anc, &lu_anc, &scache, r, 1,
                                                   off_csr + o0, o1 - o0, csr_base_slot, is_fp32,
                                                   3, 1, k2, l_max_reader, x_min_reader, -1, 0) ;
                        }
                        else
                        {
                            emit_row_dot_into_reg (&jb, &ax_anc, &lu_anc, &scache, r, 1,
                                                   l_csr + l0, l1 - l0, csr_base_slot, is_fp32,
                                                   3, 1, k2, l_max_reader, x_min_reader, -1, 0) ;
                        }
                        int store_r = 0 ;
                        if (l_max_reader [r] > r || r >= k2 - KLU_SPTRSV_CACHE_SLOTS)
                        {
                            int sl = sptrsv_cache_alloc_belady (&scache, 1, r, k1, l_max_reader, x_min_reader) ;
                            store_r = 4 + sl ;
                            emit_vmovaps_rr (&jb, store_r, 0) ;
                            scache.col  [sl] = r ;
                            scache.kind [sl] = 2 ;
                            scache.written_mask |= (1u << sl) ;
                        }
                        int xb ; int32_t xd ;
                        anchor_resolve (&jb, &ax_anc, r * esz, 1, &xb, &xd) ;
                        if (is_fp32) emit_vmovss_st (&jb, xb, xd, store_r) ;
                        else         emit_vmovsd_st (&jb, xb, xd, store_r) ;
                    }
                    r++ ;
                }

                for (int r = k2 - 1 ; r >= k1 && !jb.oom ; )
                {
                    if (is_fp32 && r - 7 >= k1 && u_rp [r + 1] == u_rp [r - 7])
                    {
                        sptrsv_cache_reclaim_down (&scache, r, x_min_reader) ;
                        int xb, db ; int32_t xd, dd ;
                        anchor_resolve (&jb, &ax_anc, (r - 7) * 4, -1, &xb, &xd) ;
                        anchor_resolve (&jb, &ud_anc, (r - 7) * 4, -1, &db, &dd) ;
                        emit_vmovups_ld (&jb, 1, 0, xb, xd) ;
                        emit_vmulps_mem (&jb, 1, 0, 0, db, dd) ;
                        emit_vmovups_st (&jb, 1, xb, xd, 0) ;
                        slv_used_ymm = 1 ;
                        r -= 8 ;
                        continue ;
                    }
                    if (r - 3 >= k1 && u_rp [r + 1] == u_rp [r - 3])
                    {
                        sptrsv_cache_reclaim_down (&scache, r, x_min_reader) ;
                        int xb, db ; int32_t xd, dd ;
                        anchor_resolve (&jb, &ax_anc, (r - 3) * esz, -1, &xb, &xd) ;
                        anchor_resolve (&jb, &ud_anc, (r - 3) * esz, -1, &db, &dd) ;
                        if (is_fp32)
                        {
                            emit_vmovups_ld (&jb, 0, 0, xb, xd) ;
                            emit_vmulps_mem (&jb, 0, 0, 0, db, dd) ;
                            emit_vmovups_st (&jb, 0, xb, xd, 0) ;
                        }
                        else
                        {
                            emit_vmovupd_ld (&jb, 1, 0, xb, xd) ;
                            emit_vmulpd_mem (&jb, 1, 0, 0, db, dd) ;
                            emit_vmovupd_st (&jb, 1, xb, xd, 0) ;
                            slv_used_ymm = 1 ;
                        }
                        r -= 4 ;
                        continue ;
                    }

                    sptrsv_cache_reclaim_down (&scache, r, x_min_reader) ;
                    int u0 = u_rp [r], u1 = u_rp [r + 1] ;
                    int init_r = sptrsv_cache_find (&scache, r, 2) ;
                    if (init_r >= 4)
                    {
                        /* y[r] is being consumed right now; free its slot so it can hold x[r]! */
                        scache.col  [init_r - 4] = -1 ;
                        scache.kind [init_r - 4] = 0 ;
                    }
                    int db, xb ; int32_t dd, xd ;
                    if (u1 == u0 && init_r >= 4)
                    {
                        int dst_r = (x_min_reader [r] < r) ? init_r : 0 ;
                        anchor_resolve (&jb, &ud_anc, r * esz, -1, &db, &dd) ;
                        if (is_fp32) emit_vmulss_mem (&jb, dst_r, init_r, db, dd) ;
                        else         emit_vmulsd_mem (&jb, dst_r, init_r, db, dd) ;
                        if (dst_r >= 4)
                        {
                            scache.col  [dst_r - 4] = r ;
                            scache.kind [dst_r - 4] = 1 ;
                            scache.written_mask |= (1u << (dst_r - 4)) ;
                        }
                        anchor_resolve (&jb, &ax_anc, r * esz, -1, &xb, &xd) ;
                        if (is_fp32) emit_vmovss_st (&jb, xb, xd, dst_r) ;
                        else         emit_vmovsd_st (&jb, xb, xd, dst_r) ;
                    }
                    else
                    {
                        emit_row_dot_into_reg (&jb, &ax_anc, &lu_anc, &scache, r, -1,
                                               u_csr + u0, u1 - u0, csr_base_slot, is_fp32,
                                               1, 0, k2, l_max_reader, x_min_reader, init_r, 0) ;
                        int dst_r = 0 ;
                        if (x_min_reader [r] < r)
                        {
                            int sl = sptrsv_cache_alloc_belady (&scache, 0, r, k1, l_max_reader, x_min_reader) ;
                            dst_r = 4 + sl ;
                            scache.col  [sl] = r ;
                            scache.kind [sl] = 1 ;
                            scache.written_mask |= (1u << sl) ;
                        }
                        anchor_resolve (&jb, &ud_anc, r * esz, -1, &db, &dd) ;
                        if (is_fp32) emit_vmulss_mem (&jb, dst_r, 0, db, dd) ;
                        else         emit_vmulsd_mem (&jb, dst_r, 0, db, dd) ;
                        anchor_resolve (&jb, &ax_anc, r * esz, -1, &xb, &xd) ;
                        if (is_fp32) emit_vmovss_st (&jb, xb, xd, dst_r) ;
                        else         emit_vmovsd_st (&jb, xb, xd, dst_r) ;
                    }
                    r-- ;
                }
                b-- ;
            }

            free (l_max_reader) ;
            free (x_min_reader) ;
            if (slv_used_ymm) emit_vzeroupper (&jb) ;
            emit_ret (&jb) ;
        }

        size_t total_code = jb.len ;
        sptrsv_bytes = use_flat_csr ? 0u : (total_code - sptrsv_off) ;

        if (use_flat_csr && !jb.oom)
        {
            int *f_R           = (int *) malloc ((size_t) (nblocks + 1) * sizeof (int)) ;
            int *f_off_slot    = (int *) calloc ((size_t) (n + 1), sizeof (int)) ;
            int32_t *f_off_col = (int32_t *) malloc ((size_t) (off_act_total + 1) * sizeof (int32_t)) ;
            int *f_u_slot      = (int *) calloc ((size_t) (n + 1), sizeof (int)) ;
            int32_t *f_u_col   = (int32_t *) malloc ((size_t) (u_act_total + 1) * sizeof (int32_t)) ;
            if (!f_R || !f_off_slot || !f_off_col || !f_u_slot || !f_u_col)
            {
                free (f_R) ; free (f_off_slot) ; free (f_off_col) ; free (f_u_slot) ; free (f_u_col) ;
                free (off_rp) ; free (l_rp) ; free (u_rp) ;
                free (off_csr) ; free (l_csr) ; free (u_csr) ;
                free (u_col_rows) ; free (u_col_lu_slot) ;
                free (block_of_col) ; free (cols) ; free (row_pool) ;
                free (col_rows_tmp) ; free (col_a_az_idx) ; free (dst_slots_tmp) ;
                free (slot_upd_cnt) ; free (slot_pin) ; free (row_buf) ;
                jb_free (&jb) ;
                free (unit_of_az) ; free (z_guard) ;
                free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
                free (blk_u_sync) ; free (blk_l_sync) ;
                return 0 ;
            }
            memcpy (f_R, R, (size_t) (nblocks + 1) * sizeof (int)) ;
            for (int r = 0 ; r < n ; r++)
            {
                int o0 = off_rp [r], o1 = off_rp [r + 1] ;
                if (o1 > o0) f_off_slot [r] = off_csr [o0].lu_slot ;
                for (int pos = o0 ; pos < o1 ; pos++)
                    f_off_col [pos] = off_csr [pos].col ;

                int u0 = u_rp [r], u1 = u_rp [r + 1] ;
                if (u1 > u0) f_u_slot [r] = u_csr [u0].lu_slot ;
                for (int pos = u0 ; pos < u1 ; pos++)
                    f_u_col [pos] = u_csr [pos].col ;
            }
            st->has_flat_csr = 1 ;
            st->f_R          = f_R ;
            st->f_off_rp     = off_rp ;
            st->f_off_slot   = f_off_slot ;
            st->f_off_col    = f_off_col ;
            st->f_l_rp       = l_rp ;
            st->f_l_csr      = l_csr ;
            st->f_u_rp       = u_rp ;
            st->f_u_slot     = f_u_slot ;
            st->f_u_col      = f_u_col ;
            free (off_csr) ; free (u_csr) ;
        }
        else
        {
            free (off_rp) ; free (l_rp) ; free (u_rp) ;
            free (off_csr) ; free (l_csr) ; free (u_csr) ;
        }
        free (u_col_rows) ; free (u_col_lu_slot) ;
        free (block_of_col) ; free (cols) ; free (row_pool) ;
        free (col_rows_tmp) ; free (col_a_az_idx) ; free (dst_slots_tmp) ;
        free (slot_upd_cnt) ; free (slot_pin) ; free (row_buf) ;

        if (jb.oom || total_code == 0 || total_code > KLU_JIT_MAX_CODE_BYTES)
        {
            jb_free (&jb) ;
            free (unit_of_az) ;
            free (z_guard) ;
            free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
            free (blk_u_sync) ; free (blk_l_sync) ;
            klu_jit_release_compiled (st) ;
            st->uncompilable = 1 ;
            return 0 ;
        }

#if defined(__APPLE__) && defined(__aarch64__)
        size_t page_sz = 16384 ;
        mmap_sz = (total_code + page_sz - 1) & ~(page_sz - 1) ;
        exec_mem = mmap (NULL, mmap_sz, PROT_READ | PROT_WRITE | PROT_EXEC,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0) ;
        if (exec_mem == MAP_FAILED)
        {
            jb_free (&jb) ;
            free (unit_of_az) ;
            free (z_guard) ;
            free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
            free (blk_u_sync) ; free (blk_l_sync) ;
            klu_jit_release_compiled (st) ;
            return 0 ;
        }
        pthread_jit_write_protect_np (0) ;
        memcpy (exec_mem, jb.data, total_code) ;
        pthread_jit_write_protect_np (1) ;
        jb_free (&jb) ;
        sys_icache_invalidate (exec_mem, total_code) ;
#elif defined(_WIN32)
        size_t page_sz = 4096 ;
        mmap_sz = (total_code + page_sz - 1) & ~(page_sz - 1) ;
        exec_mem = VirtualAlloc (NULL, mmap_sz, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) ;
        if (!exec_mem)
        {
            jb_free (&jb) ;
            free (unit_of_az) ;
            free (z_guard) ;
            free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
            free (blk_u_sync) ; free (blk_l_sync) ;
            klu_jit_release_compiled (st) ;
            return 0 ;
        }
        memcpy (exec_mem, jb.data, total_code) ;
        jb_free (&jb) ;
        DWORD old_prot = 0 ;
        if (!VirtualProtect (exec_mem, mmap_sz, PAGE_EXECUTE_READ, &old_prot))
        {
            VirtualFree (exec_mem, 0, MEM_RELEASE) ;
            free (unit_of_az) ;
            free (z_guard) ;
            free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
            free (blk_u_sync) ; free (blk_l_sync) ;
            klu_jit_release_compiled (st) ;
            return 0 ;
        }
        FlushInstructionCache (GetCurrentProcess (), exec_mem, total_code) ;
#else
        size_t page_sz = 4096 ;
        mmap_sz = (total_code + page_sz - 1) & ~(page_sz - 1) ;
        exec_mem = mmap (NULL, mmap_sz, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) ;
        if (exec_mem == MAP_FAILED)
        {
            jb_free (&jb) ;
            free (unit_of_az) ;
            free (z_guard) ;
            free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
            free (blk_u_sync) ; free (blk_l_sync) ;
            klu_jit_release_compiled (st) ;
            return 0 ;
        }
        memcpy (exec_mem, jb.data, total_code) ;
        jb_free (&jb) ;
#if defined(__aarch64__)
        __builtin___clear_cache ((char *) exec_mem, (char *) exec_mem + total_code) ;
#endif

        if (mprotect (exec_mem, mmap_sz, PROT_READ | PROT_EXEC) != 0)
        {
            munmap (exec_mem, mmap_sz) ;
            free (unit_of_az) ;
            free (z_guard) ;
            free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
            free (blk_u_sync) ; free (blk_l_sync) ;
            klu_jit_release_compiled (st) ;
            return 0 ;
        }
#endif

        uint8_t *code_base = (uint8_t *) exec_mem ;
        for (int u = 0 ; u < n_units ; u++)
            st->unit_fn [u] = (klu_jit_unit_fn_t) (void *) (code_base + unit_code_off [u]) ;
        st->factor_all_fn = (klu_jit_unit_fn_t) (void *) (code_base + factor_all_off) ;
        st->sptrsv_fn     = use_flat_csr ? NULL : (klu_jit_sptrsv_fn_t) (void *) (code_base + sptrsv_off) ;
    }

    /* 5. Allocate 64B-Aligned LU Buffer, Scratch, Equilibration & Solve Buffers */
    void *lu_raw = NULL ;
    size_t lu_bytes = is_fp32
        ? ((KLU_JIT_HEADER_FLOATS + cur_lu_slot + 16u) * sizeof (float))
        : ((KLU_JIT_HEADER_DOUBLES + cur_lu_slot + 8u) * sizeof (double)) ;
    if (ng_posix_memalign (&lu_raw, 64, lu_bytes) != 0 || !lu_raw)
    {
        if (exec_mem) { st->exec_mem = exec_mem ; st->exec_bytes = mmap_sz ; }
        free (unit_of_az) ; free (z_guard) ;
        free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
        free (blk_u_sync) ; free (blk_l_sync) ;
        klu_jit_release_compiled (st) ;
        return 0 ;
    }
    memset (lu_raw, 0, lu_bytes) ;
    if (is_fp32)
    {
        float *la = (float *) lu_raw ;
        la [0] = 1.0f ;
        uint32_t abs_m32 = 0x7FFFFFFFu ;
        for (int lane = 8 ; lane < 16 ; lane++)
            memcpy (&la [lane], &abs_m32, sizeof (uint32_t)) ;
        st->lu_val_f32 = la + KLU_JIT_HEADER_FLOATS ;
        st->lu_val     = NULL ;
    }
    else
    {
        double *la = (double *) lu_raw ;
        la [0] = 1.0 ;
        uint64_t abs_m64 = 0x7FFFFFFFFFFFFFFFULL ;
        for (int lane = 4 ; lane < 8 ; lane++)
            memcpy (&la [lane], &abs_m64, sizeof (uint64_t)) ;
        st->lu_val     = la + KLU_JIT_HEADER_DOUBLES ;
        st->lu_val_f32 = NULL ;
    }

    void *cs_raw = NULL ;
    size_t cs_bytes = is_fp32
        ? ((((size_t) max_nk + 95u) & ~15u) * sizeof (float))
        : ((((size_t) max_nk + 47u) & ~7u)  * sizeof (double)) ;
    if (ng_posix_memalign (&cs_raw, 64, cs_bytes) != 0 || !cs_raw)
    {
        ng_aligned_free (lu_raw) ;
        if (exec_mem) { st->exec_mem = exec_mem ; st->exec_bytes = mmap_sz ; }
        free (unit_of_az) ; free (z_guard) ;
        free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
        free (blk_u_sync) ; free (blk_l_sync) ;
        klu_jit_release_compiled (st) ;
        return 0 ;
    }
    memset (cs_raw, 0, cs_bytes) ;

    size_t n_pad_d  = ((size_t) n + 15u) & ~7u ;
    size_t n_pad_f  = ((size_t) n + 31u) & ~15u ;
    size_t nz_pad_d = ((size_t) nz_a + 15u) & ~7u ;
    size_t nz_pad_f = ((size_t) nz_a + 31u) & ~15u ;

    if (!st->x_buf)
    {
        void *p = NULL ;
        if (ng_posix_memalign (&p, 64, n_pad_d * sizeof (double)) == 0 && p)
        { memset (p, 0, n_pad_d * sizeof (double)) ; st->x_buf = (double *) p ; }
    }
    if (is_fp32 && !st->x_buf_f32)
    {
        void *p = NULL ;
        if (ng_posix_memalign (&p, 64, n_pad_f * sizeof (float)) == 0 && p)
        { memset (p, 0, n_pad_f * sizeof (float)) ; st->x_buf_f32 = (float *) p ; }
    }
    if (!st->r_f64)
    {
        void *p = NULL ;
        if (ng_posix_memalign (&p, 64, n_pad_d * sizeof (double)) == 0 && p)
        { memset (p, 0, n_pad_d * sizeof (double)) ; st->r_f64 = (double *) p ; }
    }
    if (!st->dx_f64)
    {
        void *p = NULL ;
        if (ng_posix_memalign (&p, 64, n_pad_d * sizeof (double)) == 0 && p)
        { memset (p, 0, n_pad_d * sizeof (double)) ; st->dx_f64 = (double *) p ; }
    }
    if (is_fp32 && !st->r2_f64)
    {
        void *p = NULL ;
        if (ng_posix_memalign (&p, 64, n_pad_d * sizeof (double)) == 0 && p)
        { memset (p, 0, n_pad_d * sizeof (double)) ; st->r2_f64 = (double *) p ; }
    }
    if (!st->az_prev)
    {
        void *p = NULL ;
        if (ng_posix_memalign (&p, 64, nz_pad_d * sizeof (double)) == 0 && p)
        { memset (p, 0, nz_pad_d * sizeof (double)) ; st->az_prev = (double *) p ; }
    }
    if (!st->az_scale)
    {
        void *p = NULL ;
        if (ng_posix_memalign (&p, 64, nz_pad_d * sizeof (double)) == 0 && p)
            st->az_scale = (double *) p ;
    }
    if (!st->cs_perm)
    {
        void *p = NULL ;
        if (ng_posix_memalign (&p, 64, n_pad_d * sizeof (double)) == 0 && p)
            st->cs_perm = (double *) p ;
    }
    if (is_fp32 && !st->az_scaled_f32)
    {
        void *p = NULL ;
        if (ng_posix_memalign (&p, 64, nz_pad_f * sizeof (float)) == 0 && p)
            st->az_scaled_f32 = (float *) p ;
    }
    if (!is_fp32 && !st->az_scaled)
    {
        void *p = NULL ;
        if (ng_posix_memalign (&p, 64, nz_pad_d * sizeof (double)) == 0 && p)
            st->az_scaled = (double *) p ;
    }
    if (!st->p_in)
    {
        st->p_in  = (int *) malloc ((size_t) n * sizeof (int)) ;
        st->q_out = (int *) malloc ((size_t) n * sizeof (int)) ;
        if (st->p_in && st->q_out)
        {
            memcpy (st->p_in,  Pnum, (size_t) n * sizeof (int)) ;
            memcpy (st->q_out, Q,    (size_t) n * sizeof (int)) ;
        }
    }

    if (!st->x_buf || !st->r_f64 || !st->dx_f64 || !st->az_prev || !st->az_scale || !st->cs_perm ||
        !st->p_in || !st->q_out ||
        (is_fp32 && (!st->x_buf_f32 || !st->r2_f64 || !st->az_scaled_f32)) ||
        (!is_fp32 && !st->az_scaled))
    {
        free (cs_raw) ; free (lu_raw) ;
        if (exec_mem) { st->exec_mem = exec_mem ; st->exec_bytes = mmap_sz ; }
        free (unit_of_az) ; free (z_guard) ;
        free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
        free (blk_u_sync) ; free (blk_l_sync) ;
        klu_jit_release_compiled (st) ;
        return 0 ;
    }

    st->exec_mem          = exec_mem ;
    st->exec_bytes        = mmap_sz ;
    st->l0_code_bytes     = l0_bytes ;
    st->l1_code_bytes     = l1_bytes ;
    st->sptrsv_code_bytes = sptrsv_bytes ;
    st->z_guard           = z_guard ;
    st->n_z_guard         = n_z_guard ;
    st->lu_alloc          = lu_raw ;
    st->lu_len            = cur_lu_slot ;
    st->col_scratch       = cs_raw ;
    st->n_layer0          = n_layer0 ;
    st->n_layer1          = n_layer1 ;
    st->n_units           = n_units ;
    st->n_l0_units        = n_l0_units ;
    st->l0_mask           = l0_mask ;
    st->unit_of_az        = unit_of_az ;
    st->off_sync          = off_sync ;
    st->n_off_sync        = n_off_sync ;
    st->blk_u_sync_off    = blk_u_sync_off ;
    st->blk_u_sync        = blk_u_sync ;
    st->blk_l_sync_off    = blk_l_sync_off ;
    st->blk_l_sync        = blk_l_sync ;
    st->orig_lu_nnz       = orig_lu_nnz ;
    st->act_lu_nnz        = act_lu_nnz ;
    st->orig_flops        = orig_flops ;
    st->act_flops         = act_flops ;
    st->l0_flops          = l0_flops ;
    st->l1_flops          = l1_flops ;
    st->fma_reg_1w        = fma_reg_1w ;
    st->fma_mem_1w        = fma_mem_1w ;
    st->fma_mem_2w        = fma_mem_2w ;
    st->fma_mem_4w        = fma_mem_4w ;
    st->is_compiled       = 1 ;
    st->cached_inv_rs_ptr = NULL ;
    st->cached_inv_rs_ver = 0ULL ;

    uint64_t bad = klu_jit_run_full_factor (st, Ap, Ai, Az, Q, invRs, Numeric->ref_inv_rs_ver) ;
    if (bad != 0ULL)
    {
        klu_jit_release_compiled (st) ;
        return 0 ;
    }
    st->lu_unsynced = 0 ;

#ifdef USE_OMP
    if (g_jit_stats_en) st->compile_ms += (omp_get_wtime () - t0) * 1000.0 ;
#else
    (void) t0 ;
#endif
    return 1 ;
}

/* -------------------------------------------------------------------------- */
/* Hook 1: Post-Standard-Refactor Hotness Gate & Compiler                     */
/* -------------------------------------------------------------------------- */

void klu_jit_post_std_refactor
(
    const int *Ap,
    const int *Ai,
    const double *Az,
    klu_symbolic *Symbolic,
    klu_numeric *Numeric,
    klu_common *Common
)
{
    klu_jit_init_env () ;
    if (g_jit_disabled || !g_jit_cpu_ok || g_tls_jit_bypass) return ;
    if (!Ap || !Ai || !Az || !Symbolic || !Numeric || !Common) return ;
    if (Symbolic->n < 200 && !klu_jit_is_submatrix (Numeric)) return ;
    if (Common->status != KLU_OK) return ;
    if (Common->scale > 0 && (!Numeric->ref_prev_valid || !Numeric->ref_inv_rs || !Numeric->ref_inv_rs_perm))
        return ;
    if (!Numeric->ref_blk_col || Numeric->ref_nz != Ap [Symbolic->n])
        return ;

#ifdef USE_OMP
    if (Symbolic->n >= 2048 &&
        ((long long) Numeric->lnz + (long long) Numeric->unz) >= 100000LL &&
        omp_get_max_threads () > 1)
    {
        return ;
    }
#endif

    KluJitState *st = klu_jit_lookup (Numeric) ;
    if (!st)
    {
        long long raw_lu = (long long) Numeric->lnz + (long long) Numeric->unz + (long long) Numeric->nzoff ;
        if (raw_lu > 20000000LL) return ;

        void *st_raw = NULL ;
        if (ng_posix_memalign (&st_raw, 64, sizeof (KluJitState)) != 0 || !st_raw)
            return ;
        memset (st_raw, 0, sizeof (KluJitState)) ;
        st = (KluJitState *) st_raw ;
        st->owner        = Numeric ;
        st->n            = Symbolic->n ;
        st->nblocks      = Symbolic->nblocks ;
        st->nz_a         = Numeric->ref_nz ;
        st->scale        = Common->scale ;
        int init_ef = 0 ;
        (void) klu_jit_find_km (Numeric, &init_ef) ;
        st->is_submatrix = klu_jit_is_submatrix (Numeric) ;
        st->exp_fast     = st->is_submatrix ? (g_jit_env_exp_fast ? 1 : 0) : init_ef ;

        int min_hot ;
        if (st->is_submatrix)
            min_hot = 96 ;
        else if (st->n >= 10000 || raw_lu >= 300000LL)
            min_hot = 4 ;   /* VLSI Flat-CSC engine builds tables in <3ms; amortizes immediately! */
        else
            min_hot = 48 ;
        const char *mh_env = getenv ("NGSPICE_KLU_JIT_MIN_HOT") ;
        if (mh_env && mh_env [0] != '\0')
        {
            int v = atoi (mh_env) ;
            if (v >= 1) min_hot = v ;
        }
        st->min_hot_thresh = min_hot ;
        st->ever_nz        = (uint8_t *) calloc ((size_t) st->nz_a, 1) ;
        st->warmup_nl_az   = (uint8_t *) calloc ((size_t) st->nz_a, 1) ;
        st->warmup_prev_az = (double *) malloc ((size_t) st->nz_a * sizeof (double)) ;
        if (!st->ever_nz || !st->warmup_nl_az || !st->warmup_prev_az)
        {
            free (st->ever_nz) ; free (st->warmup_nl_az) ; free (st->warmup_prev_az) ;
            free (st) ;
            return ;
        }

        klu_jit_spin_lock () ;
        if (g_jit_len == g_jit_cap)
        {
            int ncap = (g_jit_cap == 0) ? 32 : g_jit_cap * 2 ;
            KluJitState **nt = (KluJitState **) realloc (g_jit_table, (size_t) ncap * sizeof (KluJitState *)) ;
            if (!nt)
            {
                klu_jit_spin_unlock () ;
                free (st->ever_nz) ; free (st->warmup_nl_az) ; free (st->warmup_prev_az) ;
                free (st) ;
                return ;
            }
            g_jit_table = nt ;
            g_jit_cap   = ncap ;
        }
        g_jit_table [g_jit_len++] = st ;
        klu_jit_spin_unlock () ;
    }

    int cur_ef = 0 ;
    int has_km = (klu_jit_find_km (Numeric, &cur_ef) != NULL) ? 1 : 0 ;
    st->exp_fast = st->is_submatrix ? (g_jit_env_exp_fast ? 1 : 0) : cur_ef ;
    if (st->uncompilable) return ;

    if (st->is_compiled)
    {
        int want_f32 = klu_jit_decide_fp32 (st->n, st->is_submatrix, st->exp_fast, has_km, st->force_fp64) ;
        const uint64_t * restrict az_u64 = (const uint64_t *) Az ;
        int need_rejit = (want_f32 != st->is_fp32) ;
        for (int m = 0 ; !need_rejit && m < st->n_z_guard ; m++)
        {
            if ((az_u64 [st->z_guard [m]] & 0x7FFFFFFFFFFFFFFFULL) != 0ULL)
                need_rejit = 1 ;
        }
        if (!need_rejit)
        {
            const double *invRs = (st->scale > 0) ? Numeric->ref_inv_rs : NULL ;
            /* KLU-C2: Always invalidate & rebuild equilibration cache after std refactor! */
            st->cached_inv_rs_ptr = NULL ;
            st->cached_inv_rs_ver = 0ULL ;
            if (klu_jit_run_full_factor (st, Ap, Ai, Az, Symbolic->Q, invRs, Numeric->ref_inv_rs_ver) == 0ULL)
                st->lu_unsynced = 0 ;
            else
                klu_jit_release_compiled (st) ;
            return ;
        }
        st->recompile_cnt++ ;
    }
    else
    {
        if (st->n < 10000)
        {
            const uint64_t * restrict az_u64 = (const uint64_t *) Az ;
            for (int p = 0 ; p < st->nz_a ; p++)
            {
                if ((az_u64 [p] & 0x7FFFFFFFFFFFFFFFULL) != 0ULL)
                    st->ever_nz [p] = 1 ;
            }
        }
        if (st->warmup_has_prev && st->warmup_prev_az)
        {
            const uint64_t * restrict az_u64   = (const uint64_t *) Az ;
            const uint64_t * restrict prev_u64 = (const uint64_t *) st->warmup_prev_az ;
            int n_chg = 0 ;
            for (int p = 0 ; p < st->nz_a ; p++)
                if (az_u64 [p] != prev_u64 [p]) n_chg++ ;
            if (n_chg > 0 && n_chg * 20 < st->nz_a * 9)
            {
                for (int p = 0 ; p < st->nz_a ; p++)
                    if (az_u64 [p] != prev_u64 [p]) st->warmup_nl_az [p] = 1 ;
            }
        }
        if (st->warmup_prev_az)
        {
            memcpy (st->warmup_prev_az, Az, (size_t) st->nz_a * sizeof (double)) ;
            st->warmup_has_prev = 1 ;
        }

        st->ref_seen_cnt++ ;
        if (st->ref_seen_cnt < st->min_hot_thresh)
            return ;
    }

    if (st->n < 10000)
    {
        const uint64_t * restrict az_u64 = (const uint64_t *) Az ;
        for (int p = 0 ; p < st->nz_a ; p++)
        {
            if ((az_u64 [p] & 0x7FFFFFFFFFFFFFFFULL) != 0ULL)
                st->ever_nz [p] = 1 ;
        }
    }
    if (klu_jit_compile (st, Ap, Ai, Az, Symbolic, Numeric))
    {
        free (st->warmup_prev_az) ;
        st->warmup_prev_az = NULL ;
    }
}

#if defined(__x86_64__)
/* -------------------------------------------------------------------------- */
/* Zero-Branch Dirty-Unit Scan + Pre-Scaling for Unrolled JIT Tier            */
/* -------------------------------------------------------------------------- */

__attribute__((target("avx512f,avx512vl,avx512dq")))
static void klu_jit_scan_and_scale_units_avx512
(
    const double * restrict Az,
    double * restrict az_prev,
    const double * restrict az_scale,
    double * restrict az_scaled,
    float * restrict az_scaled_f32,
    const uint16_t * restrict umap,
    int nz,
    int is_fp32,
    int has_scale,
    uint64_t * restrict out_w
)
{
    uint64_t dw [KLU_JIT_MASK_WORDS] = { 0ULL } ;
    const uint64_t * restrict az_u64 = (const uint64_t *) Az ;
    uint64_t * restrict prev_u64     = (uint64_t *) az_prev ;
    int p = 0 ;
    for ( ; p + 7 < nz ; p += 8)
    {
        __m512i cur = _mm512_loadu_si512 ((const void *) (az_u64 + p)) ;
        __m512i old = _mm512_loadu_si512 ((const void *) (prev_u64 + p)) ;
        unsigned int m = (unsigned int) _mm512_cmpneq_epi64_mask (cur, old) ;
        if (m)
        {
            _mm512_storeu_si512 ((void *) (prev_u64 + p), cur) ;
            __m512d cd = _mm512_castsi512_pd (cur) ;
            if (has_scale || is_fp32)
                cd = _mm512_mul_pd (cd, _mm512_loadu_pd (az_scale + p)) ;
            if (is_fp32)
                _mm256_storeu_ps (az_scaled_f32 + p, _mm512_cvtpd_ps (cd)) ;
            else
                _mm512_storeu_pd (az_scaled + p, cd) ;

            while (m)
            {
                int lane = __builtin_ctz (m) ;
                m &= m - 1u ;
                uint16_t u = umap [p + lane] ;
                if (u < KLU_JIT_MAX_UNITS)
                    dw [u >> 6] |= (1ULL << (u & 63)) ;
            }
        }
    }
    for ( ; p < nz ; p++)
    {
        uint64_t c = az_u64 [p] ;
        if (c != prev_u64 [p])
        {
            prev_u64 [p] = c ;
            double sv = (has_scale || is_fp32) ? (Az [p] * az_scale [p]) : Az [p] ;
            if (is_fp32) az_scaled_f32 [p] = (float) sv ;
            else         az_scaled [p]     = sv ;
            uint16_t u = umap [p] ;
            if (u < KLU_JIT_MAX_UNITS)
                dw [u >> 6] |= (1ULL << (u & 63)) ;
        }
    }
    memcpy (out_w, dw, sizeof (dw)) ;
}

__attribute__((target("avx512f,avx512vl,avx512dq")))
static void klu_jit_scan_and_scale_units_rel_avx512
(
    const double * restrict Az,
    double * restrict az_prev,
    const double * restrict az_scale,
    double * restrict az_scaled,
    float * restrict az_scaled_f32,
    const uint16_t * restrict umap,
    int nz,
    int is_fp32,
    int has_scale,
    double rel_tol,
    uint64_t * restrict out_w
)
{
    uint64_t dw [KLU_JIT_MASK_WORDS] = { 0ULL } ;
    const uint64_t * restrict az_u64 = (const uint64_t *) Az ;
    uint64_t * restrict prev_u64     = (uint64_t *) az_prev ;
    __m512d vrel = _mm512_set1_pd (rel_tol) ;
    int p = 0 ;
    for ( ; p + 7 < nz ; p += 8)
    {
        __m512i cur = _mm512_loadu_si512 ((const void *) (az_u64 + p)) ;
        __m512i old = _mm512_loadu_si512 ((const void *) (prev_u64 + p)) ;
        unsigned int neq = (unsigned int) _mm512_cmpneq_epi64_mask (cur, old) ;
        if (neq)
        {
            __m512d cd   = _mm512_castsi512_pd (cur) ;
            __m512d od   = _mm512_castsi512_pd (old) ;
            __m512d diff = _mm512_abs_pd (_mm512_sub_pd (cd, od)) ;
            __m512d thr  = _mm512_mul_pd (_mm512_abs_pd (od), vrel) ;
            unsigned int sig = neq & (~(unsigned int) _mm512_cmp_pd_mask (diff, thr, _CMP_LE_OQ) & 0xFFu) ;
            if (sig)
            {
                __mmask8 msig = (__mmask8) sig ;
                _mm512_mask_storeu_epi64 ((void *) (prev_u64 + p), msig, cur) ;
                __m512d svd = (has_scale || is_fp32)
                    ? _mm512_mul_pd (cd, _mm512_loadu_pd (az_scale + p))
                    : cd ;
                if (is_fp32)
                    _mm256_mask_storeu_ps (az_scaled_f32 + p, msig, _mm512_cvtpd_ps (svd)) ;
                else
                    _mm512_mask_storeu_pd (az_scaled + p, msig, svd) ;
                while (sig)
                {
                    int lane = __builtin_ctz (sig) ;
                    sig &= sig - 1u ;
                    uint16_t u = umap [p + lane] ;
                    if (u < KLU_JIT_MAX_UNITS)
                        dw [u >> 6] |= (1ULL << (u & 63)) ;
                }
            }
        }
    }
    for ( ; p < nz ; p++)
    {
        double c = Az [p], o = az_prev [p] ;
        if (!(fabs (c - o) <= rel_tol * fabs (o)))
        {
            az_prev [p] = c ;
            double sv = (has_scale || is_fp32) ? (c * az_scale [p]) : c ;
            if (is_fp32) az_scaled_f32 [p] = (float) sv ;
            else         az_scaled [p]     = sv ;
            uint16_t u = umap [p] ;
            if (u < KLU_JIT_MAX_UNITS)
                dw [u >> 6] |= (1ULL << (u & 63)) ;
        }
    }
    memcpy (out_w, dw, sizeof (dw)) ;
}

__attribute__((target("avx2")))
static void klu_jit_scan_and_scale_units
(
    const double * restrict Az,
    double * restrict az_prev,
    const double * restrict az_scale,
    double * restrict az_scaled,
    float * restrict az_scaled_f32,
    const uint16_t * restrict umap,
    int nz,
    int is_fp32,
    int has_scale,
    double rel_tol,
    uint64_t * restrict out_w
)
{
    if (g_jit_avx512_ok)
    {
        if (rel_tol <= 0.0)
            klu_jit_scan_and_scale_units_avx512 (Az, az_prev, az_scale, az_scaled,
                                                 az_scaled_f32, umap, nz, is_fp32,
                                                 has_scale, out_w) ;
        else
            klu_jit_scan_and_scale_units_rel_avx512 (Az, az_prev, az_scale, az_scaled,
                                                     az_scaled_f32, umap, nz, is_fp32,
                                                     has_scale, rel_tol, out_w) ;
        return ;
    }
    uint64_t dw [KLU_JIT_MASK_WORDS] = { 0ULL } ;
    const uint64_t * restrict az_u64 = (const uint64_t *) Az ;
    uint64_t * restrict prev_u64     = (uint64_t *) az_prev ;
    int n_vec = nz >> 2 ;

    if (rel_tol <= 0.0)
    {
        const __m256i *va = (const __m256i *) az_u64 ;
        __m256i *vp       = (__m256i *) prev_u64 ;
        for (int v = 0 ; v < n_vec ; v++)
        {
            __m256i cur = _mm256_loadu_si256 (&va [v]) ;
            __m256i old = _mm256_loadu_si256 (&vp [v]) ;
            __m256i eq  = _mm256_cmpeq_epi64 (cur, old) ;
            int diff_mask = (~_mm256_movemask_pd (_mm256_castsi256_pd (eq))) & 0xF ;
            if (diff_mask)
            {
                int base = v << 2 ;
                _mm256_storeu_si256 (&vp [v], cur) ;
                __m256d cd = _mm256_castsi256_pd (cur) ;
                if (has_scale || is_fp32)
                    cd = _mm256_mul_pd (cd, _mm256_loadu_pd (az_scale + base)) ;
                if (is_fp32)
                    _mm_storeu_ps (az_scaled_f32 + base, _mm256_cvtpd_ps (cd)) ;
                else
                    _mm256_storeu_pd (az_scaled + base, cd) ;

                while (diff_mask)
                {
                    int lane = __builtin_ctz (diff_mask) ;
                    diff_mask &= diff_mask - 1 ;
                    uint16_t u = umap [base + lane] ;
                    if (u < KLU_JIT_MAX_UNITS)
                        dw [u >> 6] |= (1ULL << (u & 63)) ;
                }
            }
        }
        for (int p = n_vec << 2 ; p < nz ; p++)
        {
            uint64_t c = az_u64 [p] ;
            if (c != prev_u64 [p])
            {
                prev_u64 [p] = c ;
                double sv = (has_scale || is_fp32) ? (Az [p] * az_scale [p]) : Az [p] ;
                if (is_fp32) az_scaled_f32 [p] = (float) sv ;
                else         az_scaled [p]     = sv ;
                uint16_t u = umap [p] ;
                if (u < KLU_JIT_MAX_UNITS)
                    dw [u >> 6] |= (1ULL << (u & 63)) ;
            }
        }
    }
    else
    {
        __m256d vrel  = _mm256_set1_pd (rel_tol) ;
        __m256d vsign = _mm256_castsi256_pd (_mm256_set1_epi64x (0x7FFFFFFFFFFFFFFFLL)) ;
        const __m256i *va = (const __m256i *) az_u64 ;
        __m256i *vp       = (__m256i *) prev_u64 ;
        for (int v = 0 ; v < n_vec ; v++)
        {
            __m256i cur = _mm256_loadu_si256 (&va [v]) ;
            __m256i old = _mm256_loadu_si256 (&vp [v]) ;
            __m256i eq  = _mm256_cmpeq_epi64 (cur, old) ;
            if ((~_mm256_movemask_pd (_mm256_castsi256_pd (eq))) & 0xF)
            {
                int base = v << 2 ;
                __m256d cd   = _mm256_castsi256_pd (cur) ;
                __m256d od   = _mm256_castsi256_pd (old) ;
                __m256d diff = _mm256_and_pd (_mm256_sub_pd (cd, od), vsign) ;
                __m256d thr  = _mm256_mul_pd (_mm256_and_pd (od, vsign), vrel) ;
                __m256d le   = _mm256_cmp_pd (diff, thr, _CMP_LE_OQ) ;
                int sig_mask = (~_mm256_movemask_pd (le)) & 0xF ;
                if (sig_mask)
                {
                    while (sig_mask)
                    {
                        int lane = __builtin_ctz (sig_mask) ;
                        sig_mask &= sig_mask - 1 ;
                        int idx = base + lane ;
                        double c = Az [idx] ;
                        az_prev [idx] = c ;
                        double sv = (has_scale || is_fp32) ? (c * az_scale [idx]) : c ;
                        if (is_fp32) az_scaled_f32 [idx] = (float) sv ;
                        else         az_scaled [idx]     = sv ;
                        uint16_t u = umap [idx] ;
                        if (u < KLU_JIT_MAX_UNITS)
                            dw [u >> 6] |= (1ULL << (u & 63)) ;
                    }
                }
            }
        }
        for (int p = n_vec << 2 ; p < nz ; p++)
        {
            double c = Az [p], o = az_prev [p] ;
            if (!(fabs (c - o) <= rel_tol * fabs (o)))
            {
                az_prev [p] = c ;
                double sv = (has_scale || is_fp32) ? (c * az_scale [p]) : c ;
                if (is_fp32) az_scaled_f32 [p] = (float) sv ;
                else         az_scaled [p]     = sv ;
                uint16_t u = umap [p] ;
                if (u < KLU_JIT_MAX_UNITS)
                    dw [u >> 6] |= (1ULL << (u & 63)) ;
            }
        }
    }

    memcpy (out_w, dw, sizeof (dw)) ;
}
#elif defined(__aarch64__)
static void klu_jit_scan_and_scale_units
(
    const double * restrict Az,
    double * restrict az_prev,
    const double * restrict az_scale,
    double * restrict az_scaled,
    float * restrict az_scaled_f32,
    const uint16_t * restrict umap,
    int nz,
    int is_fp32,
    int has_scale,
    double rel_tol,
    uint64_t * restrict out_w
)
{
    uint64_t dw [KLU_JIT_MASK_WORDS] = { 0ULL } ;
    const uint64_t * restrict az_u64 = (const uint64_t *) Az ;
    uint64_t * restrict prev_u64     = (uint64_t *) az_prev ;
    int p = 0 ;

    if (rel_tol <= 0.0)
    {
        /* 6x uint64x2_t (12 doubles/iter): 3x fewer vminvq_u32 cross-lane reductions! */
        for ( ; p + 11 < nz ; p += 12)
        {
            uint64x2_t c0 = vld1q_u64 (az_u64 + p),      o0 = vld1q_u64 (prev_u64 + p) ;
            uint64x2_t c1 = vld1q_u64 (az_u64 + p + 2),  o1 = vld1q_u64 (prev_u64 + p + 2) ;
            uint64x2_t c2 = vld1q_u64 (az_u64 + p + 4),  o2 = vld1q_u64 (prev_u64 + p + 4) ;
            uint64x2_t c3 = vld1q_u64 (az_u64 + p + 6),  o3 = vld1q_u64 (prev_u64 + p + 6) ;
            uint64x2_t c4 = vld1q_u64 (az_u64 + p + 8),  o4 = vld1q_u64 (prev_u64 + p + 8) ;
            uint64x2_t c5 = vld1q_u64 (az_u64 + p + 10), o5 = vld1q_u64 (prev_u64 + p + 10) ;
            uint64x2_t e0 = vceqq_u64 (c0, o0), e1 = vceqq_u64 (c1, o1) ;
            uint64x2_t e2 = vceqq_u64 (c2, o2), e3 = vceqq_u64 (c3, o3) ;
            uint64x2_t e4 = vceqq_u64 (c4, o4), e5 = vceqq_u64 (c5, o5) ;
            uint64x2_t eq = vandq_u64 (vandq_u64 (vandq_u64 (e0, e1), vandq_u64 (e2, e3)), vandq_u64 (e4, e5)) ;
            if (__builtin_expect (vminvq_u32 (vreinterpretq_u32_u64 (eq)) != 0u, 1))
                continue ;

            vst1q_u64 (prev_u64 + p,      c0) ; vst1q_u64 (prev_u64 + p + 2,  c1) ;
            vst1q_u64 (prev_u64 + p + 4,  c2) ; vst1q_u64 (prev_u64 + p + 6,  c3) ;
            vst1q_u64 (prev_u64 + p + 8,  c4) ; vst1q_u64 (prev_u64 + p + 10, c5) ;
            float64x2_t d0 = vreinterpretq_f64_u64 (c0), d1 = vreinterpretq_f64_u64 (c1) ;
            float64x2_t d2 = vreinterpretq_f64_u64 (c2), d3 = vreinterpretq_f64_u64 (c3) ;
            float64x2_t d4 = vreinterpretq_f64_u64 (c4), d5 = vreinterpretq_f64_u64 (c5) ;
            if (has_scale || is_fp32)
            {
                d0 = vmulq_f64 (d0, vld1q_f64 (az_scale + p)) ;
                d1 = vmulq_f64 (d1, vld1q_f64 (az_scale + p + 2)) ;
                d2 = vmulq_f64 (d2, vld1q_f64 (az_scale + p + 4)) ;
                d3 = vmulq_f64 (d3, vld1q_f64 (az_scale + p + 6)) ;
                d4 = vmulq_f64 (d4, vld1q_f64 (az_scale + p + 8)) ;
                d5 = vmulq_f64 (d5, vld1q_f64 (az_scale + p + 10)) ;
            }
            if (is_fp32)
            {
                vst1q_f32 (az_scaled_f32 + p,     vcvt_high_f32_f64 (vcvt_f32_f64 (d0), d1)) ;
                vst1q_f32 (az_scaled_f32 + p + 4, vcvt_high_f32_f64 (vcvt_f32_f64 (d2), d3)) ;
                vst1q_f32 (az_scaled_f32 + p + 8, vcvt_high_f32_f64 (vcvt_f32_f64 (d4), d5)) ;
            }
            else
            {
                vst1q_f64 (az_scaled + p,      d0) ; vst1q_f64 (az_scaled + p + 2,  d1) ;
                vst1q_f64 (az_scaled + p + 4,  d2) ; vst1q_f64 (az_scaled + p + 6,  d3) ;
                vst1q_f64 (az_scaled + p + 8,  d4) ; vst1q_f64 (az_scaled + p + 10, d5) ;
            }
#define KLU_MARK_EQ_PAIR(EV, OFF) do { \
                if (vminvq_u32 (vreinterpretq_u32_u64 (EV)) == 0u) { \
                    if (vgetq_lane_u64 ((EV), 0) == 0ULL) { uint16_t u = umap [p + (OFF) + 0] ; if (u < KLU_JIT_MAX_UNITS) dw [u >> 6] |= (1ULL << (u & 63)) ; } \
                    if (vgetq_lane_u64 ((EV), 1) == 0ULL) { uint16_t u = umap [p + (OFF) + 1] ; if (u < KLU_JIT_MAX_UNITS) dw [u >> 6] |= (1ULL << (u & 63)) ; } \
                } } while (0)
            KLU_MARK_EQ_PAIR (e0, 0) ;  KLU_MARK_EQ_PAIR (e1, 2) ;
            KLU_MARK_EQ_PAIR (e2, 4) ;  KLU_MARK_EQ_PAIR (e3, 6) ;
            KLU_MARK_EQ_PAIR (e4, 8) ;  KLU_MARK_EQ_PAIR (e5, 10) ;
#undef KLU_MARK_EQ_PAIR
        }
        for ( ; p + 3 < nz ; p += 4)
        {
            uint64x2_t c0 = vld1q_u64 (az_u64 + p) ;
            uint64x2_t o0 = vld1q_u64 (prev_u64 + p) ;
            uint64x2_t c1 = vld1q_u64 (az_u64 + p + 2) ;
            uint64x2_t o1 = vld1q_u64 (prev_u64 + p + 2) ;
            uint64x2_t eq = vandq_u64 (vceqq_u64 (c0, o0), vceqq_u64 (c1, o1)) ;
            if (__builtin_expect (vminvq_u32 (vreinterpretq_u32_u64 (eq)) != 0u, 1))
                continue ;

            vst1q_u64 (prev_u64 + p,     c0) ;
            vst1q_u64 (prev_u64 + p + 2, c1) ;
            float64x2_t d0 = vreinterpretq_f64_u64 (c0) ;
            float64x2_t d1 = vreinterpretq_f64_u64 (c1) ;
            if (has_scale || is_fp32)
            {
                d0 = vmulq_f64 (d0, vld1q_f64 (az_scale + p)) ;
                d1 = vmulq_f64 (d1, vld1q_f64 (az_scale + p + 2)) ;
            }
            if (is_fp32)
                vst1q_f32 (az_scaled_f32 + p, vcvt_high_f32_f64 (vcvt_f32_f64 (d0), d1)) ;
            else
            {
                vst1q_f64 (az_scaled + p,     d0) ;
                vst1q_f64 (az_scaled + p + 2, d1) ;
            }

            if (vgetq_lane_u64 (c0, 0) != vgetq_lane_u64 (o0, 0))
            { uint16_t u = umap [p + 0] ; if (u < KLU_JIT_MAX_UNITS) dw [u >> 6] |= (1ULL << (u & 63)) ; }
            if (vgetq_lane_u64 (c0, 1) != vgetq_lane_u64 (o0, 1))
            { uint16_t u = umap [p + 1] ; if (u < KLU_JIT_MAX_UNITS) dw [u >> 6] |= (1ULL << (u & 63)) ; }
            if (vgetq_lane_u64 (c1, 0) != vgetq_lane_u64 (o1, 0))
            { uint16_t u = umap [p + 2] ; if (u < KLU_JIT_MAX_UNITS) dw [u >> 6] |= (1ULL << (u & 63)) ; }
            if (vgetq_lane_u64 (c1, 1) != vgetq_lane_u64 (o1, 1))
            { uint16_t u = umap [p + 3] ; if (u < KLU_JIT_MAX_UNITS) dw [u >> 6] |= (1ULL << (u & 63)) ; }
        }
        for ( ; p < nz ; p++)
        {
            uint64_t c = az_u64 [p] ;
            if (c != prev_u64 [p])
            {
                prev_u64 [p] = c ;
                double sv = (has_scale || is_fp32) ? (Az [p] * az_scale [p]) : Az [p] ;
                if (is_fp32) az_scaled_f32 [p] = (float) sv ;
                else         az_scaled [p]     = sv ;
                uint16_t u = umap [p] ;
                if (u < KLU_JIT_MAX_UNITS)
                    dw [u >> 6] |= (1ULL << (u & 63)) ;
            }
        }
    }
    else
    {
        float64x2_t vrel = vdupq_n_f64 (rel_tol) ;
        for ( ; p + 11 < nz ; p += 12)
        {
            uint64x2_t c0 = vld1q_u64 (az_u64 + p),      o0 = vld1q_u64 (prev_u64 + p) ;
            uint64x2_t c1 = vld1q_u64 (az_u64 + p + 2),  o1 = vld1q_u64 (prev_u64 + p + 2) ;
            uint64x2_t c2 = vld1q_u64 (az_u64 + p + 4),  o2 = vld1q_u64 (prev_u64 + p + 4) ;
            uint64x2_t c3 = vld1q_u64 (az_u64 + p + 6),  o3 = vld1q_u64 (prev_u64 + p + 6) ;
            uint64x2_t c4 = vld1q_u64 (az_u64 + p + 8),  o4 = vld1q_u64 (prev_u64 + p + 8) ;
            uint64x2_t c5 = vld1q_u64 (az_u64 + p + 10), o5 = vld1q_u64 (prev_u64 + p + 10) ;
            uint64x2_t eq = vandq_u64 (
                vandq_u64 (vandq_u64 (vceqq_u64 (c0, o0), vceqq_u64 (c1, o1)),
                           vandq_u64 (vceqq_u64 (c2, o2), vceqq_u64 (c3, o3))),
                vandq_u64 (vceqq_u64 (c4, o4), vceqq_u64 (c5, o5))) ;
            if (__builtin_expect (vminvq_u32 (vreinterpretq_u32_u64 (eq)) != 0u, 1))
                continue ;

            float64x2_t cd0 = vreinterpretq_f64_u64 (c0), od0 = vreinterpretq_f64_u64 (o0) ;
            float64x2_t cd1 = vreinterpretq_f64_u64 (c1), od1 = vreinterpretq_f64_u64 (o1) ;
            float64x2_t cd2 = vreinterpretq_f64_u64 (c2), od2 = vreinterpretq_f64_u64 (o2) ;
            float64x2_t cd3 = vreinterpretq_f64_u64 (c3), od3 = vreinterpretq_f64_u64 (o3) ;
            float64x2_t cd4 = vreinterpretq_f64_u64 (c4), od4 = vreinterpretq_f64_u64 (o4) ;
            float64x2_t cd5 = vreinterpretq_f64_u64 (c5), od5 = vreinterpretq_f64_u64 (o5) ;
            uint64x2_t le0 = vcleq_f64 (vabdq_f64 (cd0, od0), vmulq_f64 (vabsq_f64 (od0), vrel)) ;
            uint64x2_t le1 = vcleq_f64 (vabdq_f64 (cd1, od1), vmulq_f64 (vabsq_f64 (od1), vrel)) ;
            uint64x2_t le2 = vcleq_f64 (vabdq_f64 (cd2, od2), vmulq_f64 (vabsq_f64 (od2), vrel)) ;
            uint64x2_t le3 = vcleq_f64 (vabdq_f64 (cd3, od3), vmulq_f64 (vabsq_f64 (od3), vrel)) ;
            uint64x2_t le4 = vcleq_f64 (vabdq_f64 (cd4, od4), vmulq_f64 (vabsq_f64 (od4), vrel)) ;
            uint64x2_t le5 = vcleq_f64 (vabdq_f64 (cd5, od5), vmulq_f64 (vabsq_f64 (od5), vrel)) ;
            uint64x2_t all_le = vandq_u64 (vandq_u64 (vandq_u64 (le0, le1), vandq_u64 (le2, le3)), vandq_u64 (le4, le5)) ;
            if (vminvq_u32 (vreinterpretq_u32_u64 (all_le)) != 0u)
                continue ;

#define KLU_MARK_LE_PAIR(LV, OFF) do { \
                if (vminvq_u32 (vreinterpretq_u32_u64 (LV)) == 0u) { \
                    for (int lane = 0 ; lane < 2 ; lane++) { \
                        uint64_t m = (lane == 0) ? vgetq_lane_u64 ((LV), 0) : vgetq_lane_u64 ((LV), 1) ; \
                        if (!m) { \
                            int idx = p + (OFF) + lane ; double c = Az [idx] ; az_prev [idx] = c ; \
                            double sv = (has_scale || is_fp32) ? (c * az_scale [idx]) : c ; \
                            if (is_fp32) az_scaled_f32 [idx] = (float) sv ; else az_scaled [idx] = sv ; \
                            uint16_t u = umap [idx] ; if (u < KLU_JIT_MAX_UNITS) dw [u >> 6] |= (1ULL << (u & 63)) ; \
                        } \
                    } \
                } } while (0)
            KLU_MARK_LE_PAIR (le0, 0) ;  KLU_MARK_LE_PAIR (le1, 2) ;
            KLU_MARK_LE_PAIR (le2, 4) ;  KLU_MARK_LE_PAIR (le3, 6) ;
            KLU_MARK_LE_PAIR (le4, 8) ;  KLU_MARK_LE_PAIR (le5, 10) ;
#undef KLU_MARK_LE_PAIR
        }
        for ( ; p + 3 < nz ; p += 4)
        {
            uint64x2_t c0 = vld1q_u64 (az_u64 + p) ;
            uint64x2_t o0 = vld1q_u64 (prev_u64 + p) ;
            uint64x2_t c1 = vld1q_u64 (az_u64 + p + 2) ;
            uint64x2_t o1 = vld1q_u64 (prev_u64 + p + 2) ;
            uint64x2_t eq = vandq_u64 (vceqq_u64 (c0, o0), vceqq_u64 (c1, o1)) ;
            if (__builtin_expect (vminvq_u32 (vreinterpretq_u32_u64 (eq)) != 0u, 1))
                continue ;

            float64x2_t cd0 = vreinterpretq_f64_u64 (c0), od0 = vreinterpretq_f64_u64 (o0) ;
            float64x2_t cd1 = vreinterpretq_f64_u64 (c1), od1 = vreinterpretq_f64_u64 (o1) ;
            uint64x2_t le0 = vcleq_f64 (vabdq_f64 (cd0, od0), vmulq_f64 (vabsq_f64 (od0), vrel)) ;
            uint64x2_t le1 = vcleq_f64 (vabdq_f64 (cd1, od1), vmulq_f64 (vabsq_f64 (od1), vrel)) ;
            uint64x2_t all_le = vandq_u64 (le0, le1) ;
            if (vminvq_u32 (vreinterpretq_u32_u64 (all_le)) != 0u)
                continue ;

            uint64_t m0 = vgetq_lane_u64 (le0, 0), m1 = vgetq_lane_u64 (le0, 1) ;
            uint64_t m2 = vgetq_lane_u64 (le1, 0), m3 = vgetq_lane_u64 (le1, 1) ;
            uint64_t masks [4] = { m0, m1, m2, m3 } ;
            for (int lane = 0 ; lane < 4 ; lane++)
            {
                if (!masks [lane])
                {
                    int idx = p + lane ;
                    double c = Az [idx] ;
                    az_prev [idx] = c ;
                    double sv = (has_scale || is_fp32) ? (c * az_scale [idx]) : c ;
                    if (is_fp32) az_scaled_f32 [idx] = (float) sv ;
                    else         az_scaled [idx]     = sv ;
                    uint16_t u = umap [idx] ;
                    if (u < KLU_JIT_MAX_UNITS)
                        dw [u >> 6] |= (1ULL << (u & 63)) ;
                }
            }
        }
        for ( ; p < nz ; p++)
        {
            double c = Az [p], o = az_prev [p] ;
            if (!(fabs (c - o) <= rel_tol * fabs (o)))
            {
                az_prev [p] = c ;
                double sv = (has_scale || is_fp32) ? (c * az_scale [p]) : c ;
                if (is_fp32) az_scaled_f32 [p] = (float) sv ;
                else         az_scaled [p]     = sv ;
                uint16_t u = umap [p] ;
                if (u < KLU_JIT_MAX_UNITS)
                    dw [u >> 6] |= (1ULL << (u & 63)) ;
            }
        }
    }
    memcpy (out_w, dw, sizeof (dw)) ;
}
#endif /* defined(__x86_64__) / defined(__aarch64__) */

/* -------------------------------------------------------------------------- */
/* Hook 2: Fast Incremental JIT / Contiguous-CSC Refactorization              */
/* -------------------------------------------------------------------------- */

int klu_jit_try_refactor
(
    const int *Ap,
    const int *Ai,
    const double *Az,
    klu_symbolic *Symbolic,
    klu_numeric *Numeric,
    klu_common *Common
)
{
    if (__builtin_expect (g_jit_disabled || !g_jit_cpu_ok || g_jit_len == 0 || g_tls_jit_bypass, 0))
        return 0 ;
    if (!Ap || !Ai || !Az || !Symbolic || !Numeric || !Common)
        return 0 ;

    KluJitState *st = klu_jit_lookup (Numeric) ;
    if (!st || st->uncompilable || !st->is_compiled || (!st->factor_all_fn && !st->has_flat_lu) || !st->col_scratch)
        return 0 ;
    if (st->n != Symbolic->n || st->nz_a != Ap [st->n] || st->scale != Common->scale)
        return 0 ;
    if (st->scale > 0 && (!Numeric->ref_prev_valid || !Numeric->ref_inv_rs || !Numeric->ref_inv_rs_perm))
        return 0 ;

#ifdef USE_OMP
    if (st->n >= 2048 &&
        ((long long) Numeric->lnz + (long long) Numeric->unz) >= 100000LL &&
        omp_get_max_threads () > 1)
    {
        klu_jit_sync_numeric (Numeric) ;
        return 0 ;
    }
#endif

    int cur_ef = 0 ;
    int has_km = (klu_jit_find_km (Numeric, &cur_ef) != NULL) ? 1 : 0 ;
    st->exp_fast = st->is_submatrix ? (g_jit_env_exp_fast ? 1 : 0) : cur_ef ;
    int want_f32 = klu_jit_decide_fp32 (st->n, st->is_submatrix, st->exp_fast, has_km, st->force_fp64) ;
    if (__builtin_expect (want_f32 != st->is_fp32, 0))
    {
        if (!klu_jit_compile (st, Ap, Ai, Az, Symbolic, Numeric))
            return 0 ;
        Common->status = KLU_OK ;
        Common->numerical_rank = st->n ;
        Common->singular_col   = st->n ;
        Numeric->ref_inv_udiag_valid = 1 ;
        st->lu_unsynced = 1 ;
        return 1 ;
    }

    /* 1. O(K) Zero-Guard Check for Dead-Fill Pruned Az Entries */
    const uint64_t * restrict az_u64 = (const uint64_t *) Az ;
    if (st->n_z_guard > 0)
    {
        const uint32_t * restrict zg = st->z_guard ;
        int ng = st->n_z_guard ;
        uint64_t nz_or = 0 ;
        int m = 0 ;
        for ( ; m + 3 < ng ; m += 4)
            nz_or |= az_u64 [zg [m]] | az_u64 [zg [m + 1]] | az_u64 [zg [m + 2]] | az_u64 [zg [m + 3]] ;
        for ( ; m < ng ; m++)
            nz_or |= az_u64 [zg [m]] ;

        if (__builtin_expect ((nz_or & 0x7FFFFFFFFFFFFFFFULL) != 0ULL, 0))
        {
            for (int p = 0 ; p < st->nz_a ; p++)
            {
                if ((az_u64 [p] & 0x7FFFFFFFFFFFFFFFULL) != 0ULL)
                    st->ever_nz [p] = 1 ;
            }
            st->recompile_cnt++ ;
            st->calls_guard_rejit++ ;
            if (!klu_jit_compile (st, Ap, Ai, Az, Symbolic, Numeric))
                return 0 ;
            Common->status = KLU_OK ;
            Common->numerical_rank = st->n ;
            Common->singular_col   = st->n ;
            Numeric->ref_inv_udiag_valid = 1 ;
            st->lu_unsynced = 1 ;
            return 1 ;
        }
    }

    const double *invRs = (st->scale > 0) ? Numeric->ref_inv_rs : NULL ;
    unsigned long long inv_rs_ver = Numeric->ref_inv_rs_ver ;
    double cur_rs0 = invRs ? invRs [0] : 1.0 ;
    uint64_t bad = 0ULL ;

    /* Choose bounded relative tolerance ONLY when exact FP64 Delta-Residual solve is active */
    double az_rel = 0.0, lx_rel = 0.0 ;
    if (g_jit_az_rel_ov >= 0.0)
    {
        az_rel = g_jit_az_rel_ov ;
        lx_rel = (g_jit_lx_rel_ov >= 0.0) ? g_jit_lx_rel_ov : (4.0 * az_rel) ;
    }
    else if (st->is_fp32 && st->has_delta_solve && !st->is_submatrix)
    {
        if (st->exp_fast)
        {
            az_rel = 1.5e-4 ;
            lx_rel = 6.0e-4 ;
        }
        else
        {
            az_rel = 5.0e-5 ;
            lx_rel = 2.0e-4 ;
        }
        if (g_jit_lx_rel_ov >= 0.0) lx_rel = g_jit_lx_rel_ov ;
    }

    if (st->az_prev_valid && st->az_prev &&
        st->cached_inv_rs_ptr == invRs && st->cached_inv_rs_ver == inv_rs_ver &&
        st->cached_inv_rs0 == cur_rs0)
    {
        if (az_rel > 0.0 || lx_rel > 0.0)
            st->used_approx_rel = 1 ;
        if (st->has_flat_lu)
        {
            if (st->is_fp32)
                bad = klu_jit_flat_lu_inc_f32 (st, Ap, Az, az_rel, (float) lx_rel, 1.0e-11f) ;
            else
                bad = klu_jit_flat_lu_inc_f64 (st, Ap, Az, az_rel, lx_rel, 1.0e-13) ;
        }
        else if (st->n_units > 1)
        {
            KluMask512 d_mask ;
            klu_jit_scan_and_scale_units (Az, st->az_prev, st->az_scale,
                                          st->az_scaled, st->az_scaled_f32,
                                          st->unit_of_az, st->nz_a, st->is_fp32,
                                          invRs != NULL, az_rel, d_mask.w) ;

            uint64_t any_d = d_mask.w [0] | d_mask.w [1] | d_mask.w [2] | d_mask.w [3]
                           | d_mask.w [4] | d_mask.w [5] | d_mask.w [6] | d_mask.w [7] ;
            if (any_d == 0ULL)
            {
                st->calls_ref_zero++ ;
                Common->status = KLU_OK ;
                Common->numerical_rank = st->n ;
                Common->singular_col   = st->n ;
                Numeric->ref_inv_udiag_valid = 1 ;
                return 1 ;
            }

            KluMask512 prop = d_mask ;
            for (int q = 0 ; q < KLU_JIT_MASK_WORDS ; q++)
            {
                uint64_t tmp = d_mask.w [q] ;
                int base_u = q << 6 ;
                while (tmp)
                {
                    int u = base_u + __builtin_ctzll (tmp) ;
                    const uint64_t * restrict dm = st->dep_mask [u].w ;
                    prop.w [0] |= dm [0] ; prop.w [1] |= dm [1] ;
                    prop.w [2] |= dm [2] ; prop.w [3] |= dm [3] ;
                    prop.w [4] |= dm [4] ; prop.w [5] |= dm [5] ;
                    prop.w [6] |= dm [6] ; prop.w [7] |= dm [7] ;
                    tmp &= tmp - 1ULL ;
                }
            }

            void *lv_ptr = st->is_fp32 ? (void *) st->lu_val_f32 : (void *) st->lu_val ;
            const void *az_ptr = st->is_fp32 ? (const void *) st->az_scaled_f32 : (const void *) st->az_scaled ;
            void *cs_mid = st->is_fp32
                ? (void *) ((float *) st->col_scratch + 32)
                : (void *) ((double *) st->col_scratch + 16) ;

            int n_dirty = 0 ;
            for (int q = 0 ; q < KLU_JIT_MASK_WORDS ; q++)
                n_dirty += __builtin_popcountll (prop.w [q]) ;

            if (n_dirty >= st->n_units)
            {
                bad = st->factor_all_fn (lv_ptr, az_ptr, cs_mid) ;
                st->calls_ref_full++ ;
            }
            else
            {
                uint64_t l0_hit = 0ULL ;
                for (int q = 0 ; q < KLU_JIT_MASK_WORDS ; q++)
                {
                    uint64_t run_w = prop.w [q] ;
                    l0_hit |= (run_w & st->l0_mask.w [q]) ;
                    int base_u = q << 6 ;
                    while (run_w)
                    {
                        int u = base_u + __builtin_ctzll (run_w) ;
                        bad |= st->unit_fn [u] (lv_ptr, az_ptr, cs_mid) ;
                        run_w &= run_w - 1ULL ;
                    }
                }
                st->calls_ref_inc++ ;
                if (l0_hit == 0ULL)
                    st->calls_l0_skipped++ ;
                st->inc_cols_run += (unsigned long long) n_dirty ;
                st->inc_cols_tot += (unsigned long long) st->n_units ;
            }
        }
        else
        {
            bad = klu_jit_run_full_factor (st, Ap, Ai, Az, Symbolic->Q, invRs, inv_rs_ver) ;
            st->calls_ref_full++ ;
        }
    }
    else
    {
        bad = klu_jit_run_full_factor (st, Ap, Ai, Az, Symbolic->Q, invRs, inv_rs_ver) ;
        st->calls_ref_full++ ;
    }

    if (__builtin_expect (bad != 0ULL, 0))
    {
        st->calls_sing_fb++ ;
        st->az_prev_valid   = 0 ;
        st->f_lx_prev_valid = 0 ;
        st->lu_unsynced     = 0 ;
        Numeric->ref_prev_valid = 0 ;
        return 0 ;
    }

    Common->status = KLU_OK ;
    Common->numerical_rank = st->n ;
    Common->singular_col   = st->n ;
    Numeric->ref_inv_udiag_valid = 1 ;
    st->lu_unsynced = 1 ;
    return 1 ;
}

/* -------------------------------------------------------------------------- */
/* Core Equilibrated FP32 / FP64 Compressed Linear Solve + FP64 Residual      */
/* -------------------------------------------------------------------------- */

/* Solve M * dx_out = r_in (both in compressed 0..n-1 KLU indexing).
 * Returns 1 on finite success, 0 on NaN/Inf. Sets *max_dx_out = max_j |dx_out[j]|. */
static int klu_jit_solve_compressed_vec
(
    KluJitState *st,
    klu_numeric *Numeric,
    const double * restrict r_in,
    double * restrict dx_out,
    double *max_dx_out
)
{
    const int n = st->n ;
    const int * restrict Pnum = st->p_in ;
    const int * restrict Q    = st->q_out ;
    const double * restrict iRs = (st->scale > 0) ? Numeric->ref_inv_rs_perm : NULL ;
    if (st->scale > 0 && !iRs) return 0 ;

    if (st->is_fp32)
    {
        float  * restrict X_f32 = st->x_buf_f32 ;
        const double * restrict cs = st->cs_perm ;
        double max_in = 0.0 ;

        /* Single-pass fused iRs scaling + FP32 cast directly into X_f32 */
        if (iRs)
        {
            for (int k = 0 ; k < n ; k++)
            {
                double v = r_in [Pnum [k]] * iRs [k] ;
                double av = fabs (v) ;
                if (__builtin_expect (!(av < 1.0e290), 0)) return 0 ;
                if (av > max_in) max_in = av ;
                X_f32 [k] = (float) v ;
            }
        }
        else
        {
            for (int k = 0 ; k < n ; k++)
            {
                double v = r_in [Pnum [k]] ;
                double av = fabs (v) ;
                if (__builtin_expect (!(av < 1.0e290), 0)) return 0 ;
                if (av > max_in) max_in = av ;
                X_f32 [k] = (float) v ;
            }
        }

        if (max_in == 0.0)
        {
            memset (dx_out, 0, (size_t) n * sizeof (double)) ;
            if (max_dx_out) *max_dx_out = 0.0 ;
            return 1 ;
        }

        double out_scale = 1.0 ;
        if (__builtin_expect (max_in < 1.0e-18 || max_in > 1.0e18, 0))
        {
            int exp2 = 0 ;
            (void) frexp (max_in, &exp2) ;
            double in_scale = ldexp (1.0, -exp2) ;
            out_scale       = ldexp (1.0,  exp2) ;
            if (iRs)
            {
                for (int k = 0 ; k < n ; k++)
                    X_f32 [k] = (float) ((r_in [Pnum [k]] * iRs [k]) * in_scale) ;
            }
            else
            {
                for (int k = 0 ; k < n ; k++)
                    X_f32 [k] = (float) (r_in [Pnum [k]] * in_scale) ;
            }
        }

        if (st->has_flat_csc)
            klu_jit_flat_csc_sptrsv_f32 (st, X_f32) ;
        else if (st->has_flat_csr)
            klu_jit_flat_csr_sptrsv_f32 (st, X_f32) ;
        else
            st->sptrsv_fn (st->lu_val_f32, X_f32) ;

        double max_dx = 0.0 ;
        if (out_scale == 1.0)
        {
            for (int k = 0 ; k < n ; k++)
            {
                double v = (double) X_f32 [k] * cs [k] ;
                double av = fabs (v) ;
                if (__builtin_expect (!(av < 1.0e150), 0)) return 0 ;
                if (av > max_dx) max_dx = av ;
                dx_out [Q [k]] = v ;
            }
        }
        else
        {
            for (int k = 0 ; k < n ; k++)
            {
                double v = (double) X_f32 [k] * (cs [k] * out_scale) ;
                double av = fabs (v) ;
                if (__builtin_expect (!(av < 1.0e150), 0)) return 0 ;
                if (av > max_dx) max_dx = av ;
                dx_out [Q [k]] = v ;
            }
        }
        if (max_dx_out) *max_dx_out = max_dx ;
        return 1 ;
    }
    else
    {
        double * restrict X = st->x_buf ;
        uint64_t nz_or = 0ULL ;
        if (iRs)
        {
            for (int k = 0 ; k < n ; k++)
            {
                double v = r_in [Pnum [k]] * iRs [k] ;
                X [k] = v ;
                uint64_t ub ;
                memcpy (&ub, &v, 8) ;
                nz_or |= ub ;
            }
        }
        else
        {
            for (int k = 0 ; k < n ; k++)
            {
                double v = r_in [Pnum [k]] ;
                X [k] = v ;
                uint64_t ub ;
                memcpy (&ub, &v, 8) ;
                nz_or |= ub ;
            }
        }

        if ((nz_or & 0x7FFFFFFFFFFFFFFFULL) == 0ULL)
        {
            memset (dx_out, 0, (size_t) n * sizeof (double)) ;
            if (max_dx_out) *max_dx_out = 0.0 ;
            return 1 ;
        }

        if (st->has_flat_csc)
            klu_jit_flat_csc_sptrsv_f64 (st, X) ;
        else if (st->has_flat_csr)
            klu_jit_flat_csr_sptrsv_f64 (st, X) ;
        else
            st->sptrsv_fn (st->lu_val, X) ;

        double max_dx = 0.0 ;
        for (int k = 0 ; k < n ; k++)
        {
            double v = X [k] ;
            double av = fabs (v) ;
            if (!(av < 1.0e150)) return 0 ;
            if (av > max_dx) max_dx = av ;
            dx_out [Q [k]] = v ;
        }
        if (max_dx_out) *max_dx_out = max_dx ;
        return 1 ;
    }
}

/* Compute exact IEEE-754 FP64 compressed residual r_out = b_comp - A_f64 * x_comp */
static void klu_jit_residual_compressed_f64
(
    int n,
    const int * restrict Ap,
    const int * restrict Ai,
    const double * restrict Ax,
    const double * restrict b_comp,
    const double * restrict x_comp,
    double * restrict r_out
)
{
    memcpy (r_out, b_comp, (size_t) n * sizeof (double)) ;
    for (int j = 0 ; j < n ; j++)
    {
        double xj = x_comp [j] ;
        if (xj == 0.0) continue ;
        int p = Ap [j], pend = Ap [j + 1] ;
        for ( ; p + 3 < pend ; p += 4)
        {
            int i0 = Ai [p], i1 = Ai [p + 1], i2 = Ai [p + 2], i3 = Ai [p + 3] ;
            double r0 = r_out [i0] - Ax [p]     * xj ;
            double r1 = r_out [i1] - Ax [p + 1] * xj ;
            double r2 = r_out [i2] - Ax [p + 2] * xj ;
            double r3 = r_out [i3] - Ax [p + 3] * xj ;
            r_out [i0] = r0 ; r_out [i1] = r1 ; r_out [i2] = r2 ; r_out [i3] = r3 ;
        }
        for ( ; p < pend ; p++)
            r_out [Ai [p]] -= Ax [p] * xj ;
    }
}

static int klu_jit_ensure_rhs_map
(
    KluJitState *st,
    const unsigned int *map_new_to_old,
    unsigned int nrhs_len
)
{
    if (st->cached_map_ptr == map_new_to_old && st->cached_nrhs_len == nrhs_len &&
        st->p_rhs && st->q_rhs)
        return 1 ;

    const int n = st->n ;
    free (st->p_rhs) ;
    free (st->q_rhs) ;
    free (st->rhs_zero_idx) ;
    st->p_rhs = (int *) malloc ((size_t) n * sizeof (int)) ;
    st->q_rhs = (int *) malloc ((size_t) n * sizeof (int)) ;
    uint8_t *covered = (uint8_t *) calloc ((size_t) (nrhs_len + 1), 1) ;
    if (!st->p_rhs || !st->q_rhs || !covered)
    {
        free (covered) ;
        return 0 ;
    }

    int is_id = 1 ;
    for (int k = 0 ; k < n ; k++)
    {
        if (map_new_to_old [k + 1] != (unsigned int) (k + 1)) is_id = 0 ;
        unsigned int pin  = map_new_to_old [st->p_in [k] + 1] ;
        unsigned int qout = map_new_to_old [st->q_out [k] + 1] ;
        st->p_rhs [k] = (int) pin ;
        st->q_rhs [k] = (int) qout ;
        if (qout < nrhs_len) covered [qout] = 1 ;
    }
    covered [0] = 1 ;
    int zc = 0 ;
    for (unsigned int idx = 1 ; idx < nrhs_len ; idx++)
        if (!covered [idx]) zc++ ;
    st->rhs_zero_idx = (int *) malloc ((size_t) (zc + 1) * sizeof (int)) ;
    st->n_rhs_zero = 0 ;
    if (st->rhs_zero_idx)
    {
        for (unsigned int idx = 1 ; idx < nrhs_len ; idx++)
            if (!covered [idx]) st->rhs_zero_idx [st->n_rhs_zero++] = (int) idx ;
    }
    free (covered) ;
    st->cached_map_ptr   = map_new_to_old ;
    st->cached_nrhs_len  = nrhs_len ;
    st->cached_is_id_map = is_id ;
    return 1 ;
}

/* -------------------------------------------------------------------------- */
/* Hook 3: Compiled Single-RHS SpTRSV (`klu_solve`, `SMPkluChordSolve`)       */
/* -------------------------------------------------------------------------- */

int klu_jit_try_solve
(
    klu_symbolic *Symbolic,
    klu_numeric *Numeric,
    int d,
    int nrhs,
    double *Bz,
    klu_common *Common
)
{
    if (__builtin_expect (nrhs != 1 || g_jit_disabled || g_jit_len == 0, 0))
    {
        if (nrhs != 1 && g_jit_len > 0) klu_jit_sync_numeric (Numeric) ;
        return 0 ;
    }
    if (!Symbolic || !Numeric || !Common || !Bz || d < Symbolic->n)
        return 0 ;

    KluJitState *st = klu_jit_lookup (Numeric) ;
    if (!st || st->uncompilable || !st->az_prev_valid ||
        (!st->sptrsv_fn && !st->has_flat_csc && !st->has_flat_csr) || !st->x_buf)
        return 0 ;

    /* KLU-H2: Never return unrefined FP32 error to direct non-delta klu_solve callers! */
    if (st->is_fp32)
    {
        (void) klu_jit_sync_fp64_for_fallback (st, Numeric) ;
        return 0 ;
    }

    double max_dx = 0.0 ;
    if (!klu_jit_solve_compressed_vec (st, Numeric, Bz, Bz, &max_dx))
    {
        klu_jit_sync_numeric (Numeric) ;
        return 0 ;
    }
    Common->status = KLU_OK ;
    st->calls_solve++ ;
    return 1 ;
}

int klu_jit_try_chord_solve
(
    klu_symbolic *Symbolic,
    klu_numeric *Numeric,
    int n,
    double *Bz,
    klu_common *Common
)
{
    if (__builtin_expect (g_jit_disabled || g_jit_len == 0, 0))
        return 0 ;
    if (!Symbolic || !Numeric || !Common || !Bz || n != Symbolic->n)
        return 0 ;

    KluJitState *st = klu_jit_lookup (Numeric) ;
    if (!st || st->uncompilable || !st->az_prev_valid ||
        (!st->sptrsv_fn && !st->has_flat_csc && !st->has_flat_csr) || !st->x_buf)
        return 0 ;

    double max_dx = 0.0 ;
    if (!klu_jit_solve_compressed_vec (st, Numeric, Bz, Bz, &max_dx))
        return 0 ;
    Common->status = KLU_OK ;
    st->calls_solve++ ;
    return 1 ;
}

/* -------------------------------------------------------------------------- */
/* Hook 4: Direct `SMPsolve` (with 1-Step FP64 IR when `st->is_fp32 == 1`)    */
/* -------------------------------------------------------------------------- */

int klu_jit_try_smp_solve
(
    klu_symbolic *Symbolic,
    klu_numeric *Numeric,
    klu_common *Common,
    const unsigned int *map_new_to_old,
    unsigned int n_u,
    unsigned int nrhs_len,
    double *RHS
)
{
    if (__builtin_expect (g_jit_disabled || g_jit_len == 0, 0))
        return 0 ;
    if (!Symbolic || !Numeric || !Common || !map_new_to_old || !RHS || (int) n_u != Symbolic->n)
        return 0 ;

    KluJitState *st = klu_jit_lookup (Numeric) ;
    if (!st || st->uncompilable || st->is_fp32 || !st->az_prev_valid ||
        (!st->sptrsv_fn && !st->has_flat_csc && !st->has_flat_csr) || !st->x_buf)
        return 0 ;

    if (!klu_jit_ensure_rhs_map (st, map_new_to_old, nrhs_len))
        return 0 ;

    const int n = st->n ;
    double * restrict X   = st->x_buf ;
    const int * restrict Pr = st->p_rhs ;
    const int * restrict Qr = st->q_rhs ;
    RHS [0] = 0.0 ;

    {
        const double * restrict rhs_in = RHS ;
        if (st->scale > 0)
        {
            const double * restrict iRs = Numeric->ref_inv_rs_perm ;
            if (!iRs) { klu_jit_sync_numeric (Numeric) ; return 0 ; }
            int k = 0 ;
            for ( ; k + 3 < n ; k += 4)
            {
                X [k]     = rhs_in [Pr [k]]     * iRs [k] ;
                X [k + 1] = rhs_in [Pr [k + 1]] * iRs [k + 1] ;
                X [k + 2] = rhs_in [Pr [k + 2]] * iRs [k + 2] ;
                X [k + 3] = rhs_in [Pr [k + 3]] * iRs [k + 3] ;
            }
            for ( ; k < n ; k++)
                X [k] = rhs_in [Pr [k]] * iRs [k] ;
        }
        else
        {
            int k = 0 ;
            for ( ; k + 3 < n ; k += 4)
            {
                X [k]     = rhs_in [Pr [k]] ;
                X [k + 1] = rhs_in [Pr [k + 1]] ;
                X [k + 2] = rhs_in [Pr [k + 2]] ;
                X [k + 3] = rhs_in [Pr [k + 3]] ;
            }
            for ( ; k < n ; k++)
                X [k] = rhs_in [Pr [k]] ;
        }
    }

    if (st->has_flat_csc)
        klu_jit_flat_csc_sptrsv_f64 (st, X) ;
    else if (st->has_flat_csr)
        klu_jit_flat_csr_sptrsv_f64 (st, X) ;
    else
        st->sptrsv_fn (st->lu_val, X) ;

    {
        double * restrict rhs_out = RHS ;
        int k = 0 ;
        for ( ; k + 3 < n ; k += 4)
        {
            rhs_out [Qr [k]]     = X [k] ;
            rhs_out [Qr [k + 1]] = X [k + 1] ;
            rhs_out [Qr [k + 2]] = X [k + 2] ;
            rhs_out [Qr [k + 3]] = X [k + 3] ;
        }
        for ( ; k < n ; k++)
            rhs_out [Qr [k]] = X [k] ;

        const int * restrict zidx = st->rhs_zero_idx ;
        const int nz_gaps = st->n_rhs_zero ;
        for (int g = 0 ; g < nz_gaps ; g++)
            rhs_out [zidx [g]] = 0.0 ;
    }

    Common->status = KLU_OK ;
    st->calls_solve++ ;
    return 1 ;
}

int klu_jit_try_smp_solve_km (KLUmatrix *km, double *RHS)
{
    if (__builtin_expect (g_jit_disabled || g_jit_len == 0, 0) || !km || !RHS)
        return 0 ;
    klu_symbolic *Symbolic = km->KLUmatrixSymbolic ;
    klu_numeric  *Numeric  = km->KLUmatrixNumeric ;
    klu_common   *Common   = km->KLUmatrixCommon ;
    const unsigned int *map = km->KLUmatrixNodeCollapsingNewToOld ;
    unsigned int n_u = km->KLUmatrixN ;
    unsigned int nrhs_len = km->KLUmatrixNrhs ;
    if (!Symbolic || !Numeric || !Common || !map || (int) n_u != Symbolic->n)
        return 0 ;

    KluJitState *st = klu_jit_lookup (Numeric) ;
    /* Use Delta-Residual solve ONLY when equilibrated FP32 LU is active (so FP64
     * L2-resident matrices avoid any Ax * Xold SpMV overhead in SMPsolve!) */
    if (!st || !st->is_fp32 || st->uncompilable || !st->az_prev_valid ||
        (!st->sptrsv_fn && !st->has_flat_csc && !st->has_flat_csr))
        return 0 ;

    if (!st->is_fp32)
        return klu_jit_try_smp_solve (Symbolic, Numeric, Common, map, n_u, nrhs_len, RHS) ;

    if (!km->KLUmatrixAp || !km->KLUmatrixAi || !km->KLUmatrixAx)
        return 0 ;
    if (!st->r2_f64)
    {
        (void) klu_jit_sync_fp64_for_fallback (st, Numeric) ;
        return 0 ;
    }
    if (!klu_jit_ensure_rhs_map (st, map, nrhs_len))
        return 0 ;

    const int n = st->n ;
    double * restrict b_comp = st->r_f64 ;
    double * restrict x1     = st->dx_f64 ;
    RHS [0] = 0.0 ;

    if (st->cached_is_id_map)
    {
        memcpy (b_comp, RHS + 1, (size_t) n * sizeof (double)) ;
    }
    else
    {
        for (int j = 0 ; j < n ; j++)
        {
            unsigned int idx = map [j + 1] ;
            b_comp [j] = idx ? RHS [idx] : 0.0 ;
        }
    }

    double max_x1 = 0.0 ;
    if (!klu_jit_solve_compressed_vec (st, Numeric, b_comp, x1, &max_x1))
    {
        if (++st->fp32_ir_fail_cnt >= 2) st->force_fp64 = 1 ;
        (void) klu_jit_sync_fp64_for_fallback (st, Numeric) ;
        return 0 ;
    }

    /* 1-step FP64 Iterative Refinement for direct non-delta solve -> 1e-14 precision.
     * KLU-H1: Reject & fall back cleanly to exact FP64 KLU if IR fails to contract! */
    if (max_x1 > 0.0)
    {
        klu_jit_residual_compressed_f64 (n, km->KLUmatrixAp, km->KLUmatrixAi,
                                         km->KLUmatrixAx, b_comp, x1, st->r2_f64) ;
        double max_dx2 = 0.0 ;
        int ok_ir = klu_jit_solve_compressed_vec (st, Numeric, st->r2_f64, b_comp, &max_dx2) ;
        if (!ok_ir || !(max_dx2 < 0.5 * max_x1 + 1.0e-12))
        {
            if (++st->fp32_ir_fail_cnt >= 2) st->force_fp64 = 1 ;
            (void) klu_jit_sync_fp64_for_fallback (st, Numeric) ;
            return 0 ;
        }
        for (int j = 0 ; j < n ; j++)
            x1 [j] += b_comp [j] ;
        st->calls_ir++ ;
    }

    if (st->cached_is_id_map)
    {
        memcpy (RHS + 1, x1, (size_t) n * sizeof (double)) ;
    }
    else
    {
        for (int j = 0 ; j < n ; j++)
        {
            unsigned int idx = map [j + 1] ;
            if (idx) RHS [idx] = x1 [j] ;
        }
    }
    const int * restrict zidx = st->rhs_zero_idx ;
    for (int g = 0 ; g < st->n_rhs_zero ; g++)
        RHS [zidx [g]] = 0.0 ;

    Common->status = KLU_OK ;
    st->calls_solve++ ;
    return 1 ;
}

/* -------------------------------------------------------------------------- */
/* Hook 5: Fused FP64 Delta-Residual Newton Solve (`SMPkluSolveDelta`)        */
/*   r_f64 = RHS - A_f64 * Xold                                               */
/*   dx    = (L * U)^{-1} r_f64   (FP32 or FP64 + Sparse-RHS Zero Skip)       */
/*   RHS   = Xold + dx            (Full IEEE-754 FP64 Fixed Point!)           */
/* -------------------------------------------------------------------------- */

int klu_jit_try_smp_solve_delta
(
    KLUmatrix *km,
    double *RHS,
    const double *Xold,
    int exp_fast
)
{
    if (__builtin_expect (g_jit_disabled || g_jit_len == 0, 0) || !km || !RHS || !Xold)
        return 0 ;
    klu_symbolic *Symbolic = km->KLUmatrixSymbolic ;
    klu_numeric  *Numeric  = km->KLUmatrixNumeric ;
    klu_common   *Common   = km->KLUmatrixCommon ;
    const unsigned int *map = km->KLUmatrixNodeCollapsingNewToOld ;
    const int * restrict Ap = km->KLUmatrixAp ;
    const int * restrict Ai = km->KLUmatrixAi ;
    const double * restrict Ax = km->KLUmatrixAx ;
    unsigned int n_u = km->KLUmatrixN ;
    unsigned int nrhs_len = km->KLUmatrixNrhs ;

    if (!Symbolic || !Numeric || !Common || !map || !Ap || !Ai || !Ax || (int) n_u != Symbolic->n)
        return 0 ;

    KluJitState *st = klu_jit_lookup (Numeric) ;
    /* Use Delta-Residual solve ONLY when equilibrated FP32 LU is active (so FP64
     * L2-resident matrices avoid any Ax * Xold SpMV overhead in SMPsolve!) */
    if (!st || !st->is_fp32 || st->uncompilable || !st->az_prev_valid ||
        (!st->sptrsv_fn && !st->has_flat_csc && !st->has_flat_csr))
        return 0 ;

    if (!st->r2_f64)
    {
        (void) klu_jit_sync_fp64_for_fallback (st, Numeric) ;
        return 0 ;
    }
    if (!klu_jit_ensure_rhs_map (st, map, nrhs_len))
        return 0 ;

    km->KLUmatrixExpFast = (exp_fast > 0) ? 1u : 0u ;
    int ef = (exp_fast > 0 || g_jit_env_exp_fast) ? 1 : 0 ;
    st->exp_fast = ef ;
    st->has_delta_solve = 1 ;

    const int n = st->n ;
    double * restrict r_comp = st->r_f64 ;
    double * restrict dx     = st->dx_f64 ;

    /* 1. Compute exact IEEE-754 FP64 KCL imbalance r_comp = b - A_f64 * Xold */
    if (st->cached_is_id_map)
    {
        memcpy (r_comp, RHS + 1, (size_t) n * sizeof (double)) ;
        for (int j = 0 ; j < n ; j++)
        {
            double xj = Xold [j + 1] ;
            if (xj == 0.0) continue ;
            if (__builtin_expect (!(fabs (xj) < 1.0e150), 0)) return 0 ;
            int p = Ap [j], pend = Ap [j + 1] ;
            for ( ; p + 3 < pend ; p += 4)
            {
                int i0 = Ai [p], i1 = Ai [p + 1], i2 = Ai [p + 2], i3 = Ai [p + 3] ;
                double r0 = r_comp [i0] - Ax [p]     * xj ;
                double r1 = r_comp [i1] - Ax [p + 1] * xj ;
                double r2 = r_comp [i2] - Ax [p + 2] * xj ;
                double r3 = r_comp [i3] - Ax [p + 3] * xj ;
                r_comp [i0] = r0 ; r_comp [i1] = r1 ; r_comp [i2] = r2 ; r_comp [i3] = r3 ;
            }
            for ( ; p < pend ; p++)
                r_comp [Ai [p]] -= Ax [p] * xj ;
        }
    }
    else
    {
        for (int j = 0 ; j < n ; j++)
        {
            unsigned int idx = map [j + 1] ;
            r_comp [j] = idx ? RHS [idx] : 0.0 ;
        }
        for (int j = 0 ; j < n ; j++)
        {
            unsigned int idx = map [j + 1] ;
            double xj = idx ? Xold [idx] : 0.0 ;
            if (xj == 0.0) continue ;
            if (__builtin_expect (!(fabs (xj) < 1.0e150), 0)) return 0 ;
            int p = Ap [j], pend = Ap [j + 1] ;
            for ( ; p + 3 < pend ; p += 4)
            {
                int i0 = Ai [p], i1 = Ai [p + 1], i2 = Ai [p + 2], i3 = Ai [p + 3] ;
                double r0 = r_comp [i0] - Ax [p]     * xj ;
                double r1 = r_comp [i1] - Ax [p + 1] * xj ;
                double r2 = r_comp [i2] - Ax [p + 2] * xj ;
                double r3 = r_comp [i3] - Ax [p + 3] * xj ;
                r_comp [i0] = r0 ; r_comp [i1] = r1 ; r_comp [i2] = r2 ; r_comp [i3] = r3 ;
            }
            for ( ; p < pend ; p++)
                r_comp [Ai [p]] -= Ax [p] * xj ;
        }
    }

    /* 2. Solve M * dx = r_comp (Equilibrated FP32 or FP64 + Sparse-RHS Zero Skip) */
    double max_dx = 0.0 ;
    if (!klu_jit_solve_compressed_vec (st, Numeric, r_comp, dx, &max_dx))
    {
        if (++st->fp32_ir_fail_cnt >= 2) st->force_fp64 = 1 ;
        (void) klu_jit_sync_fp64_for_fallback (st, Numeric) ;
        return 0 ;
    }

    /* 3. Adaptive 1-Step FP64 Iterative Refinement when using FP32 LU:
     *    - default mode (!ef): refine whenever max_dx > 1e-5 (-> full 1e-14 FP64 step!)
     *    - exp_fast mode (ef): refine >5e-3 on VLSI (n>=10k) and >5e-4 on switched-cap/mixed (<10k)
     *    - KLU-H1: Reject & fall back cleanly to exact FP64 KLU if IR fails to contract! */
    double ir_lim = !ef ? 1.0e-5 : ((n >= 10000) ? 5.0e-3 : 5.0e-4) ;
    if (st->is_fp32 && max_dx > ir_lim)
    {
        klu_jit_residual_compressed_f64 (n, Ap, Ai, Ax, r_comp, dx, st->r2_f64) ;
        double max_dx2 = 0.0 ;
        int ok_ir = klu_jit_solve_compressed_vec (st, Numeric, st->r2_f64, r_comp, &max_dx2) ;
        if (!ok_ir || !(max_dx2 < 0.5 * max_dx))
        {
            if (++st->fp32_ir_fail_cnt >= 2) st->force_fp64 = 1 ;
            (void) klu_jit_sync_fp64_for_fallback (st, Numeric) ;
            return 0 ;
        }
        for (int j = 0 ; j < n ; j++)
            dx [j] += r_comp [j] ;
        st->calls_ir++ ;
    }

    /* 4. Commit x_new = Xold + dx in full IEEE-754 FP64 */
    RHS [0] = 0.0 ;
    if (st->cached_is_id_map)
    {
        for (int j = 0 ; j < n ; j++)
            RHS [j + 1] = Xold [j + 1] + dx [j] ;
    }
    else
    {
        for (int j = 0 ; j < n ; j++)
        {
            unsigned int idx = map [j + 1] ;
            if (idx) RHS [idx] = Xold [idx] + dx [j] ;
        }
    }
    const int * restrict zidx = st->rhs_zero_idx ;
    for (int g = 0 ; g < st->n_rhs_zero ; g++)
        RHS [zidx [g]] = 0.0 ;

    Common->status = KLU_OK ;
    st->calls_solve++ ;
    return 1 ;
}

#else
typedef int klu_jit_x64_empty_tu_guard_ ;
#endif /* KLU_JIT_X64_AVAILABLE */
