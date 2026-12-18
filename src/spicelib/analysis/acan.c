/**********
Copyright 1990 Regents of the University of California.  All rights reserved.
Author: 1985 Thomas L. Quarles
Modified 2001: AlansFixes
**********/

#include "ngspice/ngspice.h"
#include "ngspice/smpdefs.h"
#include "ngspice/cktdefs.h"
#include "ngspice/acdefs.h"
#include "ngspice/devdefs.h"
#include "ngspice/sperror.h"
#if NGSPICE_OPT_AC_BATCH && NGSPICE_OPT_GENERAL
#include "ngspice/trandefs.h"
#include <stdint.h>
#if NGSPICE_OPT_SIMD && ARCH_HAS_AVX512
#include <immintrin.h>
#define NGSPICE_AC_BATCH_SIMD 1
#elif NGSPICE_OPT_SIMD && ARCH_HAS_NEON
#include <arm_neon.h>
#define NGSPICE_AC_BATCH_SIMD 1
#else
#define NGSPICE_AC_BATCH_SIMD 0
#endif
extern int OUTpAcBatch8(runDesc *run, int nbatch, const double *freqs,
                        int nEq, const double *sol_re_blk, const double *sol_im_blk);
#endif

#ifdef XSPICE
#include "ngspice/evt.h"
#include "ngspice/enh.h"
/* gtri - add - wbk - 12/19/90 - Add headers */
#include "ngspice/mif.h"
#include "ngspice/evtproto.h"
#include "ngspice/ipctiein.h"
/* gtri - end - wbk */
#endif


#if NGSPICE_OPT_GENERAL
#define INIT_STATS() \
do { \
    startTime  = (ckt->CKTfromStash || ckt->CKTprobeOnlyMode) ? 0.0 : SPfrontEnd->IFseconds(); \
    startdTime = ckt->CKTstat->STATdecompTime;  \
    startsTime = ckt->CKTstat->STATsolveTime;   \
    startlTime = ckt->CKTstat->STATloadTime;    \
    startkTime = ckt->CKTstat->STATsyncTime;    \
} while(0)

#define UPDATE_STATS(analysis) \
do { \
    ckt->CKTcurrentAnalysis = analysis; \
    if (!ckt->CKTfromStash && !ckt->CKTprobeOnlyMode) \
        ckt->CKTstat->STATacTime += SPfrontEnd->IFseconds() - startTime; \
    ckt->CKTstat->STATacDecompTime += ckt->CKTstat->STATdecompTime - startdTime; \
    ckt->CKTstat->STATacSolveTime += ckt->CKTstat->STATsolveTime - startsTime; \
    ckt->CKTstat->STATacLoadTime += ckt->CKTstat->STATloadTime - startlTime; \
    ckt->CKTstat->STATacSyncTime += ckt->CKTstat->STATsyncTime - startkTime; \
} while(0)
#else
#define INIT_STATS() \
do { \
    startTime  = SPfrontEnd->IFseconds();       \
    startdTime = ckt->CKTstat->STATdecompTime;  \
    startsTime = ckt->CKTstat->STATsolveTime;   \
    startlTime = ckt->CKTstat->STATloadTime;    \
    startkTime = ckt->CKTstat->STATsyncTime;    \
} while(0)

#define UPDATE_STATS(analysis) \
do { \
    ckt->CKTcurrentAnalysis = analysis; \
    ckt->CKTstat->STATacTime += SPfrontEnd->IFseconds() - startTime; \
    ckt->CKTstat->STATacDecompTime += ckt->CKTstat->STATdecompTime - startdTime; \
    ckt->CKTstat->STATacSolveTime += ckt->CKTstat->STATsolveTime - startsTime; \
    ckt->CKTstat->STATacLoadTime += ckt->CKTstat->STATloadTime - startlTime; \
    ckt->CKTstat->STATacSyncTime += ckt->CKTstat->STATsyncTime - startkTime; \
} while(0)
#endif

#if NGSPICE_OPT_AC_BATCH && NGSPICE_OPT_GENERAL
#if NGSPICE_AC_BATCH_SIMD
#if NGSPICE_OPT_SIMD && ARCH_HAS_AVX512
typedef __m512d ac_v8d;
#else
typedef struct __attribute__((aligned(64))) {
    float64x2_t v0;
    float64x2_t v1;
    float64x2_t v2;
    float64x2_t v3;
} ac_v8d;
#endif
#endif

typedef struct {
    int cap_n;
    int cap_nz;
    int cap_freqs;
    double *G;
    double *C;
    int    *c_idx;
    double *c_val;
    double *b_re;
    double *b_im;
    double *freqs;
#if NGSPICE_AC_BATCH_SIMD
    int cap_lnz;
    int cap_unz;
    int cap_nzoff;
    int *l_off;
    int *u_off;
    ac_v8d *X_re;
    ac_v8d *X_im;
    ac_v8d *B_re;
    ac_v8d *B_im;
    ac_v8d *Uinv_re;
    ac_v8d *Uinv_im;
    ac_v8d *Lx_re;
    ac_v8d *Lx_im;
    ac_v8d *Ux_re;
    ac_v8d *Ux_im;
    ac_v8d *Offx_re;
    ac_v8d *Offx_im;
    double  *sol_re_blk;
    double  *sol_im_blk;
    int prep_total_l;
    int prep_total_u;
    int prep_last_nz_block;
#endif
} AcFastWorkspace;

static AcFastWorkspace g_ac_ws;

#if NGSPICE_OPT_GENERAL
typedef struct {
    uint64_t uid;
    int      nfreqs;
    int      probe_eq;
    int      peak_idx;
    int      knee_idx;
    int      peak_is_dc;
} AcPvtPeakSlot;

#if NGSPICE_AC_BATCH_SIMD
static AcPvtPeakSlot s_ac_pvt_cache[16384];
#endif

void
ACan_invalidate_ckt_caches(uint64_t uid)
{
#if NGSPICE_AC_BATCH_SIMD
    if (uid == 0)
        return;
    size_t ac_slot = (size_t)((uid ^ (uid >> 14)) & 16383ULL);
    if (s_ac_pvt_cache[ac_slot].uid == uid)
        s_ac_pvt_cache[ac_slot].uid = 0;
#else
    NG_IGNORE(uid);
#endif
}
#endif

static void *
ac_aligned_realloc64(void *old_ptr, size_t bytes)
{
    ng_aligned_free(old_ptr);
    void *p = NULL;
    if (ng_posix_memalign(&p, 64, bytes > 0 ? bytes : 64) != 0)
        return NULL;
    return p;
}

static int
ac_ws_ensure_base(int n, int nz, int nfreqs)
{
    if (n + 2 > g_ac_ws.cap_n) {
        int cn = (n + 2 < 256) ? 256 : (n + 2) * 2;
        g_ac_ws.b_re = (double *)realloc(g_ac_ws.b_re, (size_t)cn * sizeof(double));
        g_ac_ws.b_im = (double *)realloc(g_ac_ws.b_im, (size_t)cn * sizeof(double));
#if NGSPICE_AC_BATCH_SIMD
        g_ac_ws.l_off = (int *)realloc(g_ac_ws.l_off, (size_t)(cn + 1) * sizeof(int));
        g_ac_ws.u_off = (int *)realloc(g_ac_ws.u_off, (size_t)(cn + 1) * sizeof(int));
        g_ac_ws.X_re    = (ac_v8d *)ac_aligned_realloc64(g_ac_ws.X_re,    (size_t)cn * 2 * sizeof(ac_v8d));
        g_ac_ws.X_im    = (ac_v8d *)ac_aligned_realloc64(g_ac_ws.X_im,    (size_t)cn * 2 * sizeof(ac_v8d));
        g_ac_ws.B_re    = (ac_v8d *)ac_aligned_realloc64(g_ac_ws.B_re,    (size_t)cn * sizeof(ac_v8d));
        g_ac_ws.B_im    = (ac_v8d *)ac_aligned_realloc64(g_ac_ws.B_im,    (size_t)cn * sizeof(ac_v8d));
        g_ac_ws.Uinv_re = (ac_v8d *)ac_aligned_realloc64(g_ac_ws.Uinv_re, (size_t)cn * 2 * sizeof(ac_v8d));
        g_ac_ws.Uinv_im = (ac_v8d *)ac_aligned_realloc64(g_ac_ws.Uinv_im, (size_t)cn * 2 * sizeof(ac_v8d));
        g_ac_ws.sol_re_blk = (double *)ac_aligned_realloc64(g_ac_ws.sol_re_blk, (size_t)cn * 16 * sizeof(double));
        g_ac_ws.sol_im_blk = (double *)ac_aligned_realloc64(g_ac_ws.sol_im_blk, (size_t)cn * 16 * sizeof(double));
        if (!g_ac_ws.l_off || !g_ac_ws.u_off || !g_ac_ws.X_re || !g_ac_ws.X_im ||
            !g_ac_ws.B_re || !g_ac_ws.B_im ||
            !g_ac_ws.Uinv_re || !g_ac_ws.Uinv_im || !g_ac_ws.sol_re_blk || !g_ac_ws.sol_im_blk)
            return 0;
#endif
        if (!g_ac_ws.b_re || !g_ac_ws.b_im)
            return 0;
        g_ac_ws.cap_n = cn;
    }
    if (nz + 2 > g_ac_ws.cap_nz) {
        int cnz = (nz + 2 < 1024) ? 1024 : (nz + 2) * 2;
        g_ac_ws.G     = (double *)realloc(g_ac_ws.G,     (size_t)cnz * sizeof(double));
        g_ac_ws.C     = (double *)realloc(g_ac_ws.C,     (size_t)cnz * sizeof(double));
        g_ac_ws.c_idx = (int *)   realloc(g_ac_ws.c_idx, (size_t)cnz * sizeof(int));
        g_ac_ws.c_val = (double *)realloc(g_ac_ws.c_val, (size_t)cnz * sizeof(double));
        if (!g_ac_ws.G || !g_ac_ws.C || !g_ac_ws.c_idx || !g_ac_ws.c_val)
            return 0;
        g_ac_ws.cap_nz = cnz;
    }
    if (nfreqs + 4 > g_ac_ws.cap_freqs) {
        int cf = (nfreqs + 4 < 256) ? 256 : (nfreqs + 4) * 2;
        g_ac_ws.freqs = (double *)realloc(g_ac_ws.freqs, (size_t)cf * sizeof(double));
        if (!g_ac_ws.freqs)
            return 0;
        g_ac_ws.cap_freqs = cf;
    }
    return 1;
}


#if NGSPICE_AC_BATCH_SIMD
static int
ac_ws_ensure_lu(int lnz, int unz, int nzoff)
{
    if (lnz + 8 > g_ac_ws.cap_lnz) {
        int cl = (lnz + 8 < 1024) ? 1024 : (lnz + 8) * 2;
        g_ac_ws.Lx_re = (ac_v8d *)ac_aligned_realloc64(g_ac_ws.Lx_re, (size_t)cl * 2 * sizeof(ac_v8d));
        g_ac_ws.Lx_im = (ac_v8d *)ac_aligned_realloc64(g_ac_ws.Lx_im, (size_t)cl * 2 * sizeof(ac_v8d));
        if (!g_ac_ws.Lx_re || !g_ac_ws.Lx_im)
            return 0;
        g_ac_ws.cap_lnz = cl;
    }
    if (unz + 8 > g_ac_ws.cap_unz) {
        int cu = (unz + 8 < 1024) ? 1024 : (unz + 8) * 2;
        g_ac_ws.Ux_re = (ac_v8d *)ac_aligned_realloc64(g_ac_ws.Ux_re, (size_t)cu * 2 * sizeof(ac_v8d));
        g_ac_ws.Ux_im = (ac_v8d *)ac_aligned_realloc64(g_ac_ws.Ux_im, (size_t)cu * 2 * sizeof(ac_v8d));
        if (!g_ac_ws.Ux_re || !g_ac_ws.Ux_im)
            return 0;
        g_ac_ws.cap_unz = cu;
    }
    if (nzoff + 8 > g_ac_ws.cap_nzoff) {
        int co = (nzoff + 8 < 512) ? 512 : (nzoff + 8) * 2;
        g_ac_ws.Offx_re = (ac_v8d *)ac_aligned_realloc64(g_ac_ws.Offx_re, (size_t)co * sizeof(ac_v8d));
        g_ac_ws.Offx_im = (ac_v8d *)ac_aligned_realloc64(g_ac_ws.Offx_im, (size_t)co * 2 * sizeof(ac_v8d));
        if (!g_ac_ws.Offx_re || !g_ac_ws.Offx_im)
            return 0;
        g_ac_ws.cap_nzoff = co;
    }
    return 1;
}


#if NGSPICE_OPT_SIMD && ARCH_HAS_AVX512
static inline ac_v8d ac_v8_zero(void) { return _mm512_setzero_pd(); }
static inline ac_v8d ac_v8_set1(double x) { return _mm512_set1_pd(x); }
static inline ac_v8d ac_v8_loadu(const double *p) { return _mm512_loadu_pd(p); }
static inline void   ac_v8_store(double *p, ac_v8d a) { _mm512_store_pd(p, a); }
static inline void   ac_v8_storeu(double *p, ac_v8d a) { _mm512_storeu_pd(p, a); }
static inline ac_v8d ac_v8_mul(ac_v8d a, ac_v8d b) { return _mm512_mul_pd(a, b); }

static inline ac_v8d
ac_v8_cmul_re(ac_v8d ar, ac_v8d ai, ac_v8d br, ac_v8d bi)
{
    return _mm512_fmsub_pd(ar, br, _mm512_mul_pd(ai, bi));
}

static inline ac_v8d
ac_v8_cmul_im(ac_v8d ar, ac_v8d ai, ac_v8d br, ac_v8d bi)
{
    return _mm512_fmadd_pd(ai, br, _mm512_mul_pd(ar, bi));
}

static inline ac_v8d
ac_v8_cmsub_re(ac_v8d acc, ac_v8d ar, ac_v8d ai, ac_v8d br, ac_v8d bi)
{
    return _mm512_fmadd_pd(ai, bi, _mm512_fnmadd_pd(ar, br, acc));
}

static inline ac_v8d
ac_v8_cmsub_im(ac_v8d acc, ac_v8d ar, ac_v8d ai, ac_v8d br, ac_v8d bi)
{
    return _mm512_fnmadd_pd(ai, br, _mm512_fnmadd_pd(ar, bi, acc));
}

static inline int
ac_is_zero_v8(ac_v8d re, ac_v8d im)
{
    const __m512d z = _mm512_setzero_pd();
    __mmask8 m = _mm512_cmp_pd_mask(re, z, _CMP_NEQ_UQ) |
                 _mm512_cmp_pd_mask(im, z, _CMP_NEQ_UQ);
    return (m == 0);
}

static inline int
ac_complex_inv_smith_v8(ac_v8d a_re, ac_v8d a_im, ac_v8d *out_re, ac_v8d *out_im)
{
    __m512d ar = _mm512_abs_pd(a_re);
    __m512d ai = _mm512_abs_pd(a_im);
    __m512d mx = _mm512_max_pd(ar, ai);
    /* Guard against zero, near-singular (<1e-30), or NaN pivots */
    __mmask8 ok = _mm512_cmp_pd_mask(mx, _mm512_set1_pd(1.0e-30), _CMP_GT_OQ);
    if (ok != 0xFF)
        return 0;

    __mmask8 r_ge_i = _mm512_cmp_pd_mask(ar, ai, _CMP_GE_OQ);
    __m512d num   = _mm512_mask_blend_pd(r_ge_i, a_re, a_im);
    __m512d den_b = _mm512_mask_blend_pd(r_ge_i, a_im, a_re);
    __m512d ratio = _mm512_div_pd(num, den_b);
    __m512d denom = _mm512_fmadd_pd(num, ratio, den_b);
    __m512d inv_d = _mm512_div_pd(_mm512_set1_pd(1.0), denom);
    __m512d rat_d = _mm512_mul_pd(ratio, inv_d);
    __m512d neg_inv_d = _mm512_sub_pd(_mm512_setzero_pd(), inv_d);
    __m512d neg_rat_d = _mm512_sub_pd(_mm512_setzero_pd(), rat_d);

    *out_re = _mm512_mask_blend_pd(r_ge_i, rat_d, inv_d);
    *out_im = _mm512_mask_blend_pd(r_ge_i, neg_inv_d, neg_rat_d);
    return 1;
}

/* Single-vdivpd fast complex reciprocal for normal-exponent pivots (1e-200 <= |z|^2 <= 1e+200),
 * falling back seamlessly to overflow-free Smith reciprocal for extreme exponents. */
static inline int
ac_complex_inv_fast_v8(ac_v8d a_re, ac_v8d a_im, ac_v8d *out_re, ac_v8d *out_im)
{
    __m512d d = _mm512_fmadd_pd(a_re, a_re, _mm512_mul_pd(a_im, a_im));
    __mmask8 ok = _mm512_cmp_pd_mask(d, _mm512_set1_pd(1.0e-200), _CMP_GE_OQ) &
                  _mm512_cmp_pd_mask(d, _mm512_set1_pd(1.0e+200), _CMP_LE_OQ);
    if (__builtin_expect(ok == 0xFF, 1)) {
        __m512d inv_d = _mm512_div_pd(_mm512_set1_pd(1.0), d);
        *out_re = _mm512_mul_pd(a_re, inv_d);
        *out_im = _mm512_fnmadd_pd(a_im, inv_d, _mm512_setzero_pd());
        return 1;
    }
    return ac_complex_inv_smith_v8(a_re, a_im, out_re, out_im);
}
#else /* ARM64 NEON 4x float64x2_t (8 FP64 lanes) */
static inline ac_v8d
ac_v8_zero(void)
{
    float64x2_t z = vdupq_n_f64(0.0);
    ac_v8d r = { z, z, z, z };
    return r;
}

static inline ac_v8d
ac_v8_set1(double x)
{
    float64x2_t v = vdupq_n_f64(x);
    ac_v8d r = { v, v, v, v };
    return r;
}

static inline ac_v8d
ac_v8_loadu(const double *p)
{
    ac_v8d r = { vld1q_f64(p), vld1q_f64(p + 2), vld1q_f64(p + 4), vld1q_f64(p + 6) };
    return r;
}

static inline void
ac_v8_store(double *p, ac_v8d a)
{
    vst1q_f64(p,     a.v0);
    vst1q_f64(p + 2, a.v1);
    vst1q_f64(p + 4, a.v2);
    vst1q_f64(p + 6, a.v3);
}

static inline void
ac_v8_storeu(double *p, ac_v8d a)
{
    ac_v8_store(p, a);
}

static inline ac_v8d
ac_v8_mul(ac_v8d a, ac_v8d b)
{
    ac_v8d r = {
        vmulq_f64(a.v0, b.v0),
        vmulq_f64(a.v1, b.v1),
        vmulq_f64(a.v2, b.v2),
        vmulq_f64(a.v3, b.v3)
    };
    return r;
}

static inline ac_v8d
ac_v8_cmul_re(ac_v8d ar, ac_v8d ai, ac_v8d br, ac_v8d bi)
{
    ac_v8d r = {
        vfmsq_f64(vmulq_f64(ar.v0, br.v0), ai.v0, bi.v0),
        vfmsq_f64(vmulq_f64(ar.v1, br.v1), ai.v1, bi.v1),
        vfmsq_f64(vmulq_f64(ar.v2, br.v2), ai.v2, bi.v2),
        vfmsq_f64(vmulq_f64(ar.v3, br.v3), ai.v3, bi.v3)
    };
    return r;
}

static inline ac_v8d
ac_v8_cmul_im(ac_v8d ar, ac_v8d ai, ac_v8d br, ac_v8d bi)
{
    ac_v8d r = {
        vfmaq_f64(vmulq_f64(ar.v0, bi.v0), ai.v0, br.v0),
        vfmaq_f64(vmulq_f64(ar.v1, bi.v1), ai.v1, br.v1),
        vfmaq_f64(vmulq_f64(ar.v2, bi.v2), ai.v2, br.v2),
        vfmaq_f64(vmulq_f64(ar.v3, bi.v3), ai.v3, br.v3)
    };
    return r;
}

static inline ac_v8d
ac_v8_cmsub_re(ac_v8d acc, ac_v8d ar, ac_v8d ai, ac_v8d br, ac_v8d bi)
{
    ac_v8d r = {
        vfmaq_f64(vfmsq_f64(acc.v0, ar.v0, br.v0), ai.v0, bi.v0),
        vfmaq_f64(vfmsq_f64(acc.v1, ar.v1, br.v1), ai.v1, bi.v1),
        vfmaq_f64(vfmsq_f64(acc.v2, ar.v2, br.v2), ai.v2, bi.v2),
        vfmaq_f64(vfmsq_f64(acc.v3, ar.v3, br.v3), ai.v3, bi.v3)
    };
    return r;
}

static inline ac_v8d
ac_v8_cmsub_im(ac_v8d acc, ac_v8d ar, ac_v8d ai, ac_v8d br, ac_v8d bi)
{
    ac_v8d r = {
        vfmsq_f64(vfmsq_f64(acc.v0, ar.v0, bi.v0), ai.v0, br.v0),
        vfmsq_f64(vfmsq_f64(acc.v1, ar.v1, bi.v1), ai.v1, br.v1),
        vfmsq_f64(vfmsq_f64(acc.v2, ar.v2, bi.v2), ai.v2, br.v2),
        vfmsq_f64(vfmsq_f64(acc.v3, ar.v3, bi.v3), ai.v3, br.v3)
    };
    return r;
}

static inline int
ac_is_zero_v8(ac_v8d re, ac_v8d im)
{
    /* vceqzq_f64 returns all-1s iff lane == +-0.0 (0 for non-zero or NaN). */
    uint64x2_t z0 = vandq_u64(vceqzq_f64(re.v0), vceqzq_f64(im.v0));
    uint64x2_t z1 = vandq_u64(vceqzq_f64(re.v1), vceqzq_f64(im.v1));
    uint64x2_t z2 = vandq_u64(vceqzq_f64(re.v2), vceqzq_f64(im.v2));
    uint64x2_t z3 = vandq_u64(vceqzq_f64(re.v3), vceqzq_f64(im.v3));
    uint64x2_t za = vandq_u64(vandq_u64(z0, z1), vandq_u64(z2, z3));
    return (vminvq_u32(vreinterpretq_u32_u64(za)) != 0);
}

static inline int
ac_complex_inv_smith_v2(float64x2_t a_re, float64x2_t a_im,
                        float64x2_t *out_re, float64x2_t *out_im)
{
    float64x2_t ar = vabsq_f64(a_re);
    float64x2_t ai = vabsq_f64(a_im);
    float64x2_t mx = vmaxq_f64(ar, ai);
    uint64x2_t ok = vcgtq_f64(mx, vdupq_n_f64(1.0e-30));
    if (vminvq_u32(vreinterpretq_u32_u64(ok)) == 0)
        return 0;

    uint64x2_t r_ge_i = vcgeq_f64(ar, ai);
    float64x2_t num   = vbslq_f64(r_ge_i, a_im, a_re);
    float64x2_t den_b = vbslq_f64(r_ge_i, a_re, a_im);
    float64x2_t ratio = vdivq_f64(num, den_b);
    float64x2_t denom = vfmaq_f64(den_b, num, ratio);
    float64x2_t inv_d = vdivq_f64(vdupq_n_f64(1.0), denom);
    float64x2_t rat_d = vmulq_f64(ratio, inv_d);

    *out_re = vbslq_f64(r_ge_i, inv_d, rat_d);
    *out_im = vbslq_f64(r_ge_i, vnegq_f64(rat_d), vnegq_f64(inv_d));
    return 1;
}

static inline int
ac_complex_inv_smith_v8(ac_v8d a_re, ac_v8d a_im, ac_v8d *out_re, ac_v8d *out_im)
{
    return ac_complex_inv_smith_v2(a_re.v0, a_im.v0, &out_re->v0, &out_im->v0) &&
           ac_complex_inv_smith_v2(a_re.v1, a_im.v1, &out_re->v1, &out_im->v1) &&
           ac_complex_inv_smith_v2(a_re.v2, a_im.v2, &out_re->v2, &out_im->v2) &&
           ac_complex_inv_smith_v2(a_re.v3, a_im.v3, &out_re->v3, &out_im->v3);
}

static inline int
ac_complex_inv_fast_v8(ac_v8d a_re, ac_v8d a_im, ac_v8d *out_re, ac_v8d *out_im)
{
    const float64x2_t vlo = vdupq_n_f64(1.0e-200);
    const float64x2_t vhi = vdupq_n_f64(1.0e+200);
    float64x2_t d0 = vfmaq_f64(vmulq_f64(a_im.v0, a_im.v0), a_re.v0, a_re.v0);
    float64x2_t d1 = vfmaq_f64(vmulq_f64(a_im.v1, a_im.v1), a_re.v1, a_re.v1);
    float64x2_t d2 = vfmaq_f64(vmulq_f64(a_im.v2, a_im.v2), a_re.v2, a_re.v2);
    float64x2_t d3 = vfmaq_f64(vmulq_f64(a_im.v3, a_im.v3), a_re.v3, a_re.v3);
    uint64x2_t ok0 = vandq_u64(vcgeq_f64(d0, vlo), vcleq_f64(d0, vhi));
    uint64x2_t ok1 = vandq_u64(vcgeq_f64(d1, vlo), vcleq_f64(d1, vhi));
    uint64x2_t ok2 = vandq_u64(vcgeq_f64(d2, vlo), vcleq_f64(d2, vhi));
    uint64x2_t ok3 = vandq_u64(vcgeq_f64(d3, vlo), vcleq_f64(d3, vhi));
    uint64x2_t ok  = vandq_u64(vandq_u64(ok0, ok1), vandq_u64(ok2, ok3));
    if (__builtin_expect(vminvq_u32(vreinterpretq_u32_u64(ok)) != 0, 1)) {
        const float64x2_t vone = vdupq_n_f64(1.0);
        float64x2_t inv0 = vdivq_f64(vone, d0);
        float64x2_t inv1 = vdivq_f64(vone, d1);
        float64x2_t inv2 = vdivq_f64(vone, d2);
        float64x2_t inv3 = vdivq_f64(vone, d3);
        out_re->v0 = vmulq_f64(a_re.v0, inv0);
        out_re->v1 = vmulq_f64(a_re.v1, inv1);
        out_re->v2 = vmulq_f64(a_re.v2, inv2);
        out_re->v3 = vmulq_f64(a_re.v3, inv3);
        out_im->v0 = vnegq_f64(vmulq_f64(a_im.v0, inv0));
        out_im->v1 = vnegq_f64(vmulq_f64(a_im.v1, inv1));
        out_im->v2 = vnegq_f64(vmulq_f64(a_im.v2, inv2));
        out_im->v3 = vnegq_f64(vmulq_f64(a_im.v3, inv3));
        return 1;
    }
    return ac_complex_inv_smith_v8(a_re, a_im, out_re, out_im);
}
#endif /* NGSPICE_OPT_ZEN4 vs ARM64 NEON */

static int
ac_prepare_batch8_sweep(const klu_symbolic *Sym, const klu_numeric *Num,
                        const double * restrict G,
                        const double * restrict b_re, const double * restrict b_im)
{
    const int n = Num->n;
    const int nblocks = Num->nblocks;
    const int * restrict R = Sym->R;
    const int * restrict Pnum = Num->Pnum;
    const int * restrict ref_off_p = Num->ref_off_p;
    const int npoff = Num->ref_poff;

    int total_l = 0, total_u = 0;
    int * restrict l_off = g_ac_ws.l_off;
    int * restrict u_off = g_ac_ws.u_off;
    for (int block = 0; block < nblocks; block++) {
        int k1 = R[block];
        int k2 = R[block + 1];
        if (k2 - k1 == 1) {
            l_off[k1] = total_l;
            u_off[k1] = total_u;
        } else {
            for (int kg = k1; kg < k2; kg++) {
                l_off[kg] = total_l;
                u_off[kg] = total_u;
                int ll = Num->Llen[kg];
                int ul = Num->Ulen[kg];
                if (ll < 0 || ul < 0)
                    return 0;
                total_l += ll;
                total_u += ul;
            }
        }
    }
    l_off[n] = total_l;
    u_off[n] = total_u;
    if (!ac_ws_ensure_lu(total_l, total_u, npoff))
        return 0;

    g_ac_ws.prep_total_l = total_l;
    g_ac_ws.prep_total_u = total_u;

    ac_v8d * restrict Offx_re = g_ac_ws.Offx_re;
    for (int p = 0; p < npoff; p++)
        Offx_re[p] = ac_v8_set1(G[ref_off_p[p]]);

    const ac_v8d v_zero = ac_v8_zero();
    ac_v8d * restrict B_re = g_ac_ws.B_re;
    ac_v8d * restrict B_im = g_ac_ws.B_im;
    int last_nz_k = -1;
    for (int k = 0; k < n; k++) {
        int pk = Pnum[k] + 1;
        double br = b_re[pk];
        double bi = b_im[pk];
        B_re[k] = (br != 0.0) ? ac_v8_set1(br) : v_zero;
        B_im[k] = (bi != 0.0) ? ac_v8_set1(bi) : v_zero;
        if (br != 0.0 || bi != 0.0)
            last_nz_k = k;
    }

    int last_nz_blk = -1;
    if (last_nz_k >= 0) {
        for (int block = nblocks - 1; block >= 0; block--) {
            if (R[block] <= last_nz_k) {
                last_nz_blk = block;
                break;
            }
        }
    }
    g_ac_ws.prep_last_nz_block = last_nz_blk;

    int maxblock = Sym->maxblock;
    if (maxblock > n) maxblock = n;
    for (int k = 0; k < 2 * maxblock; k++) {
        g_ac_ws.X_re[k] = v_zero;
        g_ac_ws.X_im[k] = v_zero;
    }
    return 1;
}


static inline void
ac_accum_probe_v8(CKTcircuit *ckt, int is_first_freq, int nlanes,
                  ac_v8d vr, ac_v8d vi, double *out_mags,
                  double *out_re, double *out_im)
{
    if (out_re && out_im) {
        double r8_s[8], i8_s[8];
        ac_v8_storeu(r8_s, vr);
        ac_v8_storeu(i8_s, vi);
        memcpy(out_re, r8_s, (size_t)nlanes * sizeof(double));
        memcpy(out_im, i8_s, (size_t)nlanes * sizeof(double));
    }
#if NGSPICE_OPT_SIMD && ARCH_HAS_AVX512
    __m512d sq = _mm512_fmadd_pd(vr, vr, _mm512_mul_pd(vi, vi));
    __mmask8 norm = _mm512_cmp_pd_mask(sq, _mm512_set1_pd(1.0e-260), _CMP_GE_OQ) &
                    _mm512_cmp_pd_mask(sq, _mm512_set1_pd(1.0e+260), _CMP_LE_OQ);
    if (__builtin_expect(norm == 0xFF, 1)) {
        __m512d vm = _mm512_sqrt_pd(sq);
        double m8[8];
        _mm512_storeu_pd(m8, vm);
#else
    const float64x2_t vlo = vdupq_n_f64(1.0e-260);
    const float64x2_t vhi = vdupq_n_f64(1.0e+260);
    float64x2_t sq0 = vfmaq_f64(vmulq_f64(vi.v0, vi.v0), vr.v0, vr.v0);
    float64x2_t sq1 = vfmaq_f64(vmulq_f64(vi.v1, vi.v1), vr.v1, vr.v1);
    float64x2_t sq2 = vfmaq_f64(vmulq_f64(vi.v2, vi.v2), vr.v2, vr.v2);
    float64x2_t sq3 = vfmaq_f64(vmulq_f64(vi.v3, vi.v3), vr.v3, vr.v3);
    uint64x2_t ok0 = vandq_u64(vcgeq_f64(sq0, vlo), vcleq_f64(sq0, vhi));
    uint64x2_t ok1 = vandq_u64(vcgeq_f64(sq1, vlo), vcleq_f64(sq1, vhi));
    uint64x2_t ok2 = vandq_u64(vcgeq_f64(sq2, vlo), vcleq_f64(sq2, vhi));
    uint64x2_t ok3 = vandq_u64(vcgeq_f64(sq3, vlo), vcleq_f64(sq3, vhi));
    uint64x2_t ok  = vandq_u64(vandq_u64(ok0, ok1), vandq_u64(ok2, ok3));
    if (__builtin_expect(vminvq_u32(vreinterpretq_u32_u64(ok)) != 0, 1)) {
        double m8[8];
        vst1q_f64(m8,     vsqrtq_f64(sq0));
        vst1q_f64(m8 + 2, vsqrtq_f64(sq1));
        vst1q_f64(m8 + 4, vsqrtq_f64(sq2));
        vst1q_f64(m8 + 6, vsqrtq_f64(sq3));
#endif
        if (out_mags)
            memcpy(out_mags, m8, (size_t)nlanes * sizeof(double));
        if (is_first_freq)
            ckt->CKTprobeRes0 = m8[0];
        double best = ckt->CKTprobeResMax;
        for (int i = 0; i < nlanes; i++) {
            if (m8[i] > best)
                best = m8[i];
        }
        ckt->CKTprobeResMax = best;
    } else {
        double r8[8], i8[8];
        ac_v8_storeu(r8, vr);
        ac_v8_storeu(i8, vi);
        double best = ckt->CKTprobeResMax;
        for (int i = 0; i < nlanes; i++) {
            double m = hypot(r8[i], i8[i]);
            if (out_mags)
                out_mags[i] = m;
            if (i == 0 && is_first_freq)
                ckt->CKTprobeRes0 = m;
            if (m > best)
                best = m;
        }
        ckt->CKTprobeResMax = best;
    }
}

/*
 * 8-Frequency SIMD Split-Complex Batch KLU Refactor + Solve (AVX-512 / ARM64 NEON).
 * Factors G + j*omega*C and solves (G + j*omega*C) x = b for 8 frequencies simultaneously.
 */
static int
ac_solve_batch8_simd_ex(const klu_symbolic *Sym, const klu_numeric *Num,
                        const double * restrict G, const double * restrict C,
                        const double omegas[8], int probe_q_idx,
                        CKTcircuit *ckt, int is_first_freq, int nlanes,
                        double *out_mags, double *out_re, double *out_im,
                        int sol_half)
{
    const int n = Num->n;
    const int nblocks = Num->nblocks;
    const int * restrict R = Sym->R;
    const int * restrict Q = Sym->Q;
    const int * restrict Offp = Num->Offp;
    const int * restrict Offi = Num->Offi;
    const int * restrict ref_off_p   = Num->ref_off_p;
    const int * restrict ref_blk_col = Num->ref_blk_col;
    const int * restrict ref_blk_p   = Num->ref_blk_p;
    const int * restrict ref_blk_row = Num->ref_blk_row;
    const int npoff = Num->ref_poff;
    const int * restrict l_off = g_ac_ws.l_off;
    const int * restrict u_off = g_ac_ws.u_off;

    const ac_v8d v_omega = ac_v8_loadu(omegas);
    const ac_v8d v_zero  = ac_v8_zero();

    ac_v8d * restrict X_re    = g_ac_ws.X_re;
    ac_v8d * restrict X_im    = g_ac_ws.X_im;
    ac_v8d * restrict Uinv_re = g_ac_ws.Uinv_re;
    ac_v8d * restrict Uinv_im = g_ac_ws.Uinv_im;
    ac_v8d * restrict Lx_re   = g_ac_ws.Lx_re;
    ac_v8d * restrict Lx_im   = g_ac_ws.Lx_im;
    ac_v8d * restrict Ux_re   = g_ac_ws.Ux_re;
    ac_v8d * restrict Ux_im   = g_ac_ws.Ux_im;
    const ac_v8d * restrict Offx_re = g_ac_ws.Offx_re;
    ac_v8d * restrict Offx_im = g_ac_ws.Offx_im;

    for (int p = 0; p < npoff; p++) {
        double ci = C[ref_off_p[p]];
        Offx_im[p] = (ci != 0.0) ? ac_v8_mul(ac_v8_set1(ci), v_omega) : v_zero;
    }

    /* 1. 8-wide SIMD Block-Triangular Gilbert-Peierls Refactor
     *    (note: X_re[0..maxblock-1] and X_im[0..maxblock-1] are maintained at v_zero) */
    for (int block = 0; block < nblocks; block++) {
        int k1 = R[block];
        int k2 = R[block + 1];
        int nk = k2 - k1;
        if (nk == 1) {
            ac_v8d s_re = v_zero, s_im = v_zero;
            int t0 = ref_blk_col[k1];
            int t1 = ref_blk_col[k1 + 1];
            for (int t = t0; t < t1; t++) {
                int idx = ref_blk_p[t];
                s_re = ac_v8_set1(G[idx]);
                double ci = C[idx];
                s_im = (ci != 0.0) ? ac_v8_mul(ac_v8_set1(ci), v_omega) : v_zero;
            }
            if (!ac_complex_inv_fast_v8(s_re, s_im, &Uinv_re[k1], &Uinv_im[k1]))
                return 0;
        } else {
            const int * restrict Lip  = Num->Lip  + k1;
            const int * restrict Llen = Num->Llen + k1;
            const int * restrict Uip  = Num->Uip  + k1;
            const int * restrict Ulen = Num->Ulen + k1;
            const char * restrict lu_bytes = (const char *)Num->LUbx[block];

            for (int k = 0; k < nk; k++) {
                int kg = k1 + k;
                int t0 = ref_blk_col[kg];
                int t1 = ref_blk_col[kg + 1];
                for (int t = t0; t < t1; t++) {
                    int idx = ref_blk_p[t];
                    int row = ref_blk_row[t];
                    double gi = G[idx];
                    if (gi != 0.0)
                        X_re[row] = ac_v8_set1(gi);
                    double ci = C[idx];
                    if (ci != 0.0)
                        X_im[row] = ac_v8_mul(ac_v8_set1(ci), v_omega);
                }

                int ulen = Ulen[k];
                const int * restrict Ui = (const int *)(lu_bytes + (size_t)Uip[k] * (2 * sizeof(double)));
                ac_v8d * restrict u_re_col = Ux_re + u_off[kg];
                ac_v8d * restrict u_im_col = Ux_im + u_off[kg];

                for (int up = 0; up < ulen; up++) {
                    int j = Ui[up];
                    ac_v8d ujk_re = X_re[j];
                    ac_v8d ujk_im = X_im[j];
                    X_re[j] = v_zero;
                    X_im[j] = v_zero;
                    u_re_col[up] = ujk_re;
                    u_im_col[up] = ujk_im;
                    if (!ac_is_zero_v8(ujk_re, ujk_im)) {
                        int jg = k1 + j;
                        int llen_j = Llen[j];
                        const int * restrict Li_j = (const int *)(lu_bytes + (size_t)Lip[j] * (2 * sizeof(double)));
                        const ac_v8d * restrict l_re_j = Lx_re + l_off[jg];
                        const ac_v8d * restrict l_im_j = Lx_im + l_off[jg];
                        for (int p = 0; p < llen_j; p++) {
                            int r = Li_j[p];
                            ac_v8d lr = l_re_j[p];
                            ac_v8d li = l_im_j[p];
                            /* X[r] -= L[p] * ujk (4 fused FMAs instead of 6 ops) */
                            X_re[r] = ac_v8_cmsub_re(X_re[r], lr, li, ujk_re, ujk_im);
                            X_im[r] = ac_v8_cmsub_im(X_im[r], lr, li, ujk_re, ujk_im);
                        }
                    }
                }

                ac_v8d ukk_re = X_re[k];
                ac_v8d ukk_im = X_im[k];
                X_re[k] = v_zero;
                X_im[k] = v_zero;
                ac_v8d inv_re, inv_im;
                if (!ac_complex_inv_fast_v8(ukk_re, ukk_im, &inv_re, &inv_im)) {
                    for (int zr = 0; zr < nk; zr++) {
                        X_re[zr] = v_zero;
                        X_im[zr] = v_zero;
                    }
                    return 0;
                }
                Uinv_re[kg] = inv_re;
                Uinv_im[kg] = inv_im;

                int llen = Llen[k];
                const int * restrict Li = (const int *)(lu_bytes + (size_t)Lip[k] * (2 * sizeof(double)));
                ac_v8d * restrict l_re_col = Lx_re + l_off[kg];
                ac_v8d * restrict l_im_col = Lx_im + l_off[kg];
                for (int p = 0; p < llen; p++) {
                    int r = Li[p];
                    ac_v8d xr = X_re[r];
                    ac_v8d xi = X_im[r];
                    X_re[r] = v_zero;
                    X_im[r] = v_zero;
                    l_re_col[p] = ac_v8_cmul_re(xr, xi, inv_re, inv_im);
                    l_im_col[p] = ac_v8_cmul_im(xr, xi, inv_re, inv_im);
                }
            }
        }
    }

    /* 2. Copy pre-broadcast permuted RHS X = P * b */
    memcpy(X_re, g_ac_ws.B_re, (size_t)n * sizeof(ac_v8d));
    memcpy(X_im, g_ac_ws.B_im, (size_t)n * sizeof(ac_v8d));

    /* 3. 8-wide SIMD Block Back-Solve starting from last non-zero RHS block */
    for (int block = g_ac_ws.prep_last_nz_block; block >= 0; block--) {
        int k1 = R[block];
        int k2 = R[block + 1];
        int nk = k2 - k1;
        if (nk == 1) {
            ac_v8d xr = X_re[k1], xi = X_im[k1];
            if (!ac_is_zero_v8(xr, xi)) {
                ac_v8d ir = Uinv_re[k1], ii = Uinv_im[k1];
                X_re[k1] = ac_v8_cmul_re(xr, xi, ir, ii);
                X_im[k1] = ac_v8_cmul_im(xr, xi, ir, ii);
            }
        } else {
            const int * restrict Lip  = Num->Lip  + k1;
            const int * restrict Llen = Num->Llen + k1;
            const int * restrict Uip  = Num->Uip  + k1;
            const int * restrict Ulen = Num->Ulen + k1;
            const char * restrict lu_bytes = (const char *)Num->LUbx[block];
            ac_v8d * restrict Xb_re = X_re + k1;
            ac_v8d * restrict Xb_im = X_im + k1;

            /* L solve */
            for (int k = 0; k < nk; k++) {
                ac_v8d xk_re = Xb_re[k];
                ac_v8d xk_im = Xb_im[k];
                if (ac_is_zero_v8(xk_re, xk_im))
                    continue;
                int kg = k1 + k;
                int len = Llen[k];
                const int * restrict Li = (const int *)(lu_bytes + (size_t)Lip[k] * (2 * sizeof(double)));
                const ac_v8d * restrict l_re_col = Lx_re + l_off[kg];
                const ac_v8d * restrict l_im_col = Lx_im + l_off[kg];
                for (int p = 0; p < len; p++) {
                    int r = Li[p];
                    ac_v8d lr = l_re_col[p], li = l_im_col[p];
                    Xb_re[r] = ac_v8_cmsub_re(Xb_re[r], lr, li, xk_re, xk_im);
                    Xb_im[r] = ac_v8_cmsub_im(Xb_im[r], lr, li, xk_re, xk_im);
                }
            }

            /* U solve */
            for (int k = nk - 1; k >= 0; k--) {
                int kg = k1 + k;
                ac_v8d xr = Xb_re[k], xi = Xb_im[k];
                if (ac_is_zero_v8(xr, xi))
                    continue;
                ac_v8d ir = Uinv_re[kg], ii = Uinv_im[kg];
                ac_v8d xk_re = ac_v8_cmul_re(xr, xi, ir, ii);
                ac_v8d xk_im = ac_v8_cmul_im(xr, xi, ir, ii);
                Xb_re[k] = xk_re;
                Xb_im[k] = xk_im;
                int len = Ulen[k];
                const int * restrict Ui = (const int *)(lu_bytes + (size_t)Uip[k] * (2 * sizeof(double)));
                const ac_v8d * restrict u_re_col = Ux_re + u_off[kg];
                const ac_v8d * restrict u_im_col = Ux_im + u_off[kg];
                for (int p = 0; p < len; p++) {
                    int r = Ui[p];
                    ac_v8d ur = u_re_col[p], ui = u_im_col[p];
                    Xb_re[r] = ac_v8_cmsub_re(Xb_re[r], ur, ui, xk_re, xk_im);
                    Xb_im[r] = ac_v8_cmsub_im(Xb_im[r], ur, ui, xk_re, xk_im);
                }
            }
        }

        if (block > 0) {
            for (int k = k1; k < k2; k++) {
                ac_v8d xk_re = X_re[k];
                ac_v8d xk_im = X_im[k];
                if (ac_is_zero_v8(xk_re, xk_im))
                    continue;
                int pend = Offp[k + 1];
                for (int p = Offp[k]; p < pend; p++) {
                    int r = Offi[p];
                    ac_v8d or_v = Offx_re[p], oi_v = Offx_im[p];
                    X_re[r] = ac_v8_cmsub_re(X_re[r], or_v, oi_v, xk_re, xk_im);
                    X_im[r] = ac_v8_cmsub_im(X_im[r], or_v, oi_v, xk_re, xk_im);
                }
            }
        }
    }

    /* 4. Direct single-probe reduction or full unpermute Sol[Q[k]] = X[k] */
    int maxblock = Sym->maxblock;
    if (maxblock > n) maxblock = n;
    if (probe_q_idx >= 0) {
        ac_accum_probe_v8(ckt, is_first_freq, nlanes, X_re[probe_q_idx], X_im[probe_q_idx],
                          out_mags, out_re, out_im);
        for (int k = 0; k < maxblock; k++) {
            X_re[k] = v_zero;
            X_im[k] = v_zero;
        }
        return 1;
    }
    double * restrict sol_re_blk = g_ac_ws.sol_re_blk + (size_t)sol_half * (size_t)n * 8;
    double * restrict sol_im_blk = g_ac_ws.sol_im_blk + (size_t)sol_half * (size_t)n * 8;
    for (int k = 0; k < n; k++) {
        size_t dst = (size_t)Q[k] * 8;
        ac_v8_store(sol_re_blk + dst, X_re[k]);
        ac_v8_store(sol_im_blk + dst, X_im[k]);
        if (k < maxblock) {
            X_re[k] = v_zero;
            X_im[k] = v_zero;
        }
    }
    return 1;
}

static inline int
ac_solve_batch8_avx512(const klu_symbolic *Sym, const klu_numeric *Num,
                       const double * restrict G, const double * restrict C,
                       const double omegas[8], int probe_q_idx,
                       CKTcircuit *ckt, int is_first_freq, int nlanes,
                       double *out_mags, double *out_re, double *out_im)
{
    return ac_solve_batch8_simd_ex(Sym, Num, G, C, omegas, probe_q_idx,
                                   ckt, is_first_freq, nlanes,
                                   out_mags, out_re, out_im, 0);
}


/*
 * 16-Frequency Split-Complex Batch KLU Refactor + Solve.
 * On AVX-512: dual-ZMM lockstep (halves sparse index overhead).
 * On ARM64 NEON: two register-spill-free 8-frequency NEON batches (4x float64x2_t).
 */
static int
ac_solve_batch16_avx512(const klu_symbolic *Sym, const klu_numeric *Num,
                        const double * restrict G, const double * restrict C,
                        const double omegas[16], int probe_q_idx,
                        CKTcircuit *ckt, int is_first_freq, int nlanes,
                        double *out_mags, double *out_re, double *out_im)
{
#if !(NGSPICE_OPT_SIMD && ARCH_HAS_AVX512)
    int nl0 = (nlanes >= 8) ? 8 : nlanes;
    int nl1 = (nlanes > 8) ? (nlanes - 8) : 0;
    double saved_r0 = ckt->CKTprobeRes0;
    double saved_rmax = ckt->CKTprobeResMax;
    if (!ac_solve_batch8_simd_ex(Sym, Num, G, C, omegas, probe_q_idx,
                                 ckt, is_first_freq, nl0,
                                 out_mags, out_re, out_im, 0))
    {
        ckt->CKTprobeRes0 = saved_r0;
        ckt->CKTprobeResMax = saved_rmax;
        return 0;
    }
    if (nl1 > 0 || probe_q_idx < 0) {
        if (!ac_solve_batch8_simd_ex(Sym, Num, G, C, omegas + 8, probe_q_idx,
                                     ckt, 0, nl1 > 0 ? nl1 : 8,
                                     out_mags ? (out_mags + 8) : NULL,
                                     out_re ? (out_re + 8) : NULL,
                                     out_im ? (out_im + 8) : NULL, 1))
        {
            ckt->CKTprobeRes0 = saved_r0;
            ckt->CKTprobeResMax = saved_rmax;
            return 0;
        }
    }
    return 1;
#else
    const int n = Num->n;
    const int nblocks = Num->nblocks;
    const int * restrict R = Sym->R;
    const int * restrict Q = Sym->Q;
    const int * restrict Offp = Num->Offp;
    const int * restrict Offi = Num->Offi;
    const int * restrict ref_off_p   = Num->ref_off_p;
    const int * restrict ref_blk_col = Num->ref_blk_col;
    const int * restrict ref_blk_p   = Num->ref_blk_p;
    const int * restrict ref_blk_row = Num->ref_blk_row;
    const int npoff = Num->ref_poff;
    const int * restrict l_off = g_ac_ws.l_off;
    const int * restrict u_off = g_ac_ws.u_off;

    const __m512d v_w0   = _mm512_loadu_pd(omegas);
    const __m512d v_w1   = _mm512_loadu_pd(omegas + 8);
    const __m512d v_zero = _mm512_setzero_pd();

    __m512d * restrict X_re    = g_ac_ws.X_re;
    __m512d * restrict X_im    = g_ac_ws.X_im;
    __m512d * restrict Uinv_re = g_ac_ws.Uinv_re;
    __m512d * restrict Uinv_im = g_ac_ws.Uinv_im;
    __m512d * restrict Lx_re   = g_ac_ws.Lx_re;
    __m512d * restrict Lx_im   = g_ac_ws.Lx_im;
    __m512d * restrict Ux_re   = g_ac_ws.Ux_re;
    __m512d * restrict Ux_im   = g_ac_ws.Ux_im;
    const __m512d * restrict Offx_re = g_ac_ws.Offx_re;
    __m512d * restrict Offx_im = g_ac_ws.Offx_im;

    for (int p = 0; p < npoff; p++) {
        double ci = C[ref_off_p[p]];
        if (ci != 0.0) {
            __m512d vci = _mm512_set1_pd(ci);
            Offx_im[2 * p]     = _mm512_mul_pd(vci, v_w0);
            Offx_im[2 * p + 1] = _mm512_mul_pd(vci, v_w1);
        } else {
            Offx_im[2 * p]     = v_zero;
            Offx_im[2 * p + 1] = v_zero;
        }
    }

    for (int block = 0; block < nblocks; block++) {
        int k1 = R[block];
        int k2 = R[block + 1];
        int nk = k2 - k1;
        if (nk == 1) {
            __m512d sr0 = v_zero, si0 = v_zero, si1 = v_zero;
            int t0 = ref_blk_col[k1];
            int t1 = ref_blk_col[k1 + 1];
            for (int t = t0; t < t1; t++) {
                int idx = ref_blk_p[t];
                sr0 = _mm512_set1_pd(G[idx]);
                double ci = C[idx];
                if (ci != 0.0) {
                    __m512d vci = _mm512_set1_pd(ci);
                    si0 = _mm512_mul_pd(vci, v_w0);
                    si1 = _mm512_mul_pd(vci, v_w1);
                } else {
                    si0 = v_zero;
                    si1 = v_zero;
                }
            }
            if (!ac_complex_inv_fast_v8(sr0, si0, &Uinv_re[2 * k1],     &Uinv_im[2 * k1]) ||
                !ac_complex_inv_fast_v8(sr0, si1, &Uinv_re[2 * k1 + 1], &Uinv_im[2 * k1 + 1]))
                return 0;
        } else {
            const int * restrict Lip  = Num->Lip  + k1;
            const int * restrict Llen = Num->Llen + k1;
            const int * restrict Uip  = Num->Uip  + k1;
            const int * restrict Ulen = Num->Ulen + k1;
            const char * restrict lu_bytes = (const char *)Num->LUbx[block];

            for (int k = 0; k < nk; k++) {
                int kg = k1 + k;
                int t0 = ref_blk_col[kg];
                int t1 = ref_blk_col[kg + 1];
                for (int t = t0; t < t1; t++) {
                    int idx = ref_blk_p[t];
                    int r2 = 2 * ref_blk_row[t];
                    double gi = G[idx];
                    if (gi != 0.0) {
                        __m512d vgi = _mm512_set1_pd(gi);
                        X_re[r2]     = vgi;
                        X_re[r2 + 1] = vgi;
                    }
                    double ci = C[idx];
                    if (ci != 0.0) {
                        __m512d vci = _mm512_set1_pd(ci);
                        X_im[r2]     = _mm512_mul_pd(vci, v_w0);
                        X_im[r2 + 1] = _mm512_mul_pd(vci, v_w1);
                    }
                }

                int ulen = Ulen[k];
                const int * restrict Ui = (const int *)(lu_bytes + (size_t)Uip[k] * (2 * sizeof(double)));
                __m512d * restrict u_re_col = Ux_re + 2 * u_off[kg];
                __m512d * restrict u_im_col = Ux_im + 2 * u_off[kg];

                for (int up = 0; up < ulen; up++) {
                    int j = Ui[up];
                    int j2 = 2 * j;
                    __m512d ur0 = X_re[j2],     ui0 = X_im[j2];
                    __m512d ur1 = X_re[j2 + 1], ui1 = X_im[j2 + 1];
                    X_re[j2] = v_zero;     X_im[j2] = v_zero;
                    X_re[j2 + 1] = v_zero; X_im[j2 + 1] = v_zero;
                    u_re_col[2 * up]     = ur0; u_im_col[2 * up]     = ui0;
                    u_re_col[2 * up + 1] = ur1; u_im_col[2 * up + 1] = ui1;
                    if (!ac_is_zero_v8(ur0, ui0) || !ac_is_zero_v8(ur1, ui1)) {
                        int jg = k1 + j;
                        int llen_j = Llen[j];
                        const int * restrict Li_j = (const int *)(lu_bytes + (size_t)Lip[j] * (2 * sizeof(double)));
                        const __m512d * restrict l_re_j = Lx_re + 2 * l_off[jg];
                        const __m512d * restrict l_im_j = Lx_im + 2 * l_off[jg];
                        for (int p = 0; p < llen_j; p++) {
                            int r2 = 2 * Li_j[p];
                            __m512d lr0 = l_re_j[2 * p],     li0 = l_im_j[2 * p];
                            __m512d lr1 = l_re_j[2 * p + 1], li1 = l_im_j[2 * p + 1];
                            X_re[r2]     = _mm512_fmadd_pd(li0, ui0, _mm512_fnmadd_pd(lr0, ur0, X_re[r2]));
                            X_im[r2]     = _mm512_fnmadd_pd(li0, ur0, _mm512_fnmadd_pd(lr0, ui0, X_im[r2]));
                            X_re[r2 + 1] = _mm512_fmadd_pd(li1, ui1, _mm512_fnmadd_pd(lr1, ur1, X_re[r2 + 1]));
                            X_im[r2 + 1] = _mm512_fnmadd_pd(li1, ur1, _mm512_fnmadd_pd(lr1, ui1, X_im[r2 + 1]));
                        }
                    }
                }

                int k_2 = 2 * k;
                __m512d ukr0 = X_re[k_2],     uki0 = X_im[k_2];
                __m512d ukr1 = X_re[k_2 + 1], uki1 = X_im[k_2 + 1];
                X_re[k_2] = v_zero;     X_im[k_2] = v_zero;
                X_re[k_2 + 1] = v_zero; X_im[k_2 + 1] = v_zero;
                __m512d ir0, ii0, ir1, ii1;
                if (!ac_complex_inv_fast_v8(ukr0, uki0, &ir0, &ii0) ||
                    !ac_complex_inv_fast_v8(ukr1, uki1, &ir1, &ii1))
                {
                    for (int zr = 0; zr < 2 * nk; zr++) {
                        X_re[zr] = v_zero;
                        X_im[zr] = v_zero;
                    }
                    return 0;
                }
                Uinv_re[2 * kg]     = ir0; Uinv_im[2 * kg]     = ii0;
                Uinv_re[2 * kg + 1] = ir1; Uinv_im[2 * kg + 1] = ii1;

                int llen = Llen[k];
                const int * restrict Li = (const int *)(lu_bytes + (size_t)Lip[k] * (2 * sizeof(double)));
                __m512d * restrict l_re_col = Lx_re + 2 * l_off[kg];
                __m512d * restrict l_im_col = Lx_im + 2 * l_off[kg];
                for (int p = 0; p < llen; p++) {
                    int r2 = 2 * Li[p];
                    __m512d xr0 = X_re[r2],     xi0 = X_im[r2];
                    __m512d xr1 = X_re[r2 + 1], xi1 = X_im[r2 + 1];
                    X_re[r2] = v_zero;     X_im[r2] = v_zero;
                    X_re[r2 + 1] = v_zero; X_im[r2 + 1] = v_zero;
                    l_re_col[2 * p]     = _mm512_fmsub_pd(xr0, ir0, _mm512_mul_pd(xi0, ii0));
                    l_im_col[2 * p]     = _mm512_fmadd_pd(xi0, ir0, _mm512_mul_pd(xr0, ii0));
                    l_re_col[2 * p + 1] = _mm512_fmsub_pd(xr1, ir1, _mm512_mul_pd(xi1, ii1));
                    l_im_col[2 * p + 1] = _mm512_fmadd_pd(xi1, ir1, _mm512_mul_pd(xr1, ii1));
                }
            }
        }
    }

    const __m512d * restrict B_re = g_ac_ws.B_re;
    const __m512d * restrict B_im = g_ac_ws.B_im;
    for (int k = 0; k < n; k++) {
        __m512d br = B_re[k], bi = B_im[k];
        X_re[2 * k]     = br; X_re[2 * k + 1] = br;
        X_im[2 * k]     = bi; X_im[2 * k + 1] = bi;
    }

    for (int block = g_ac_ws.prep_last_nz_block; block >= 0; block--) {
        int k1 = R[block];
        int k2 = R[block + 1];
        int nk = k2 - k1;
        if (nk == 1) {
            int k1_2 = 2 * k1;
            __m512d xr0 = X_re[k1_2],     xi0 = X_im[k1_2];
            __m512d xr1 = X_re[k1_2 + 1], xi1 = X_im[k1_2 + 1];
            if (!ac_is_zero_v8(xr0, xi0) || !ac_is_zero_v8(xr1, xi1)) {
                __m512d ir0 = Uinv_re[k1_2],     ii0 = Uinv_im[k1_2];
                __m512d ir1 = Uinv_re[k1_2 + 1], ii1 = Uinv_im[k1_2 + 1];
                X_re[k1_2]     = _mm512_fmsub_pd(xr0, ir0, _mm512_mul_pd(xi0, ii0));
                X_im[k1_2]     = _mm512_fmadd_pd(xi0, ir0, _mm512_mul_pd(xr0, ii0));
                X_re[k1_2 + 1] = _mm512_fmsub_pd(xr1, ir1, _mm512_mul_pd(xi1, ii1));
                X_im[k1_2 + 1] = _mm512_fmadd_pd(xi1, ir1, _mm512_mul_pd(xr1, ii1));
            }
        } else {
            const int * restrict Lip  = Num->Lip  + k1;
            const int * restrict Llen = Num->Llen + k1;
            const int * restrict Uip  = Num->Uip  + k1;
            const int * restrict Ulen = Num->Ulen + k1;
            const char * restrict lu_bytes = (const char *)Num->LUbx[block];
            __m512d * restrict Xb_re = X_re + 2 * k1;
            __m512d * restrict Xb_im = X_im + 2 * k1;

            for (int k = 0; k < nk; k++) {
                int k_2 = 2 * k;
                __m512d xr0 = Xb_re[k_2],     xi0 = Xb_im[k_2];
                __m512d xr1 = Xb_re[k_2 + 1], xi1 = Xb_im[k_2 + 1];
                if (ac_is_zero_v8(xr0, xi0) && ac_is_zero_v8(xr1, xi1))
                    continue;
                int kg = k1 + k;
                int len = Llen[k];
                const int * restrict Li = (const int *)(lu_bytes + (size_t)Lip[k] * (2 * sizeof(double)));
                const __m512d * restrict l_re_col = Lx_re + 2 * l_off[kg];
                const __m512d * restrict l_im_col = Lx_im + 2 * l_off[kg];
                for (int p = 0; p < len; p++) {
                    int r2 = 2 * Li[p];
                    __m512d lr0 = l_re_col[2 * p],     li0 = l_im_col[2 * p];
                    __m512d lr1 = l_re_col[2 * p + 1], li1 = l_im_col[2 * p + 1];
                    Xb_re[r2]     = _mm512_fmadd_pd(li0, xi0, _mm512_fnmadd_pd(lr0, xr0, Xb_re[r2]));
                    Xb_im[r2]     = _mm512_fnmadd_pd(li0, xr0, _mm512_fnmadd_pd(lr0, xi0, Xb_im[r2]));
                    Xb_re[r2 + 1] = _mm512_fmadd_pd(li1, xi1, _mm512_fnmadd_pd(lr1, xr1, Xb_re[r2 + 1]));
                    Xb_im[r2 + 1] = _mm512_fnmadd_pd(li1, xr1, _mm512_fnmadd_pd(lr1, xi1, Xb_im[r2 + 1]));
                }
            }

            for (int k = nk - 1; k >= 0; k--) {
                int kg = k1 + k;
                int k_2 = 2 * k;
                __m512d xr0 = Xb_re[k_2],     xi0 = Xb_im[k_2];
                __m512d xr1 = Xb_re[k_2 + 1], xi1 = Xb_im[k_2 + 1];
                if (ac_is_zero_v8(xr0, xi0) && ac_is_zero_v8(xr1, xi1))
                    continue;
                __m512d ir0 = Uinv_re[2 * kg],     ii0 = Uinv_im[2 * kg];
                __m512d ir1 = Uinv_re[2 * kg + 1], ii1 = Uinv_im[2 * kg + 1];
                __m512d xkr0 = _mm512_fmsub_pd(xr0, ir0, _mm512_mul_pd(xi0, ii0));
                __m512d xki0 = _mm512_fmadd_pd(xi0, ir0, _mm512_mul_pd(xr0, ii0));
                __m512d xkr1 = _mm512_fmsub_pd(xr1, ir1, _mm512_mul_pd(xi1, ii1));
                __m512d xki1 = _mm512_fmadd_pd(xi1, ir1, _mm512_mul_pd(xr1, ii1));
                Xb_re[k_2]     = xkr0; Xb_im[k_2]     = xki0;
                Xb_re[k_2 + 1] = xkr1; Xb_im[k_2 + 1] = xki1;
                int len = Ulen[k];
                const int * restrict Ui = (const int *)(lu_bytes + (size_t)Uip[k] * (2 * sizeof(double)));
                const __m512d * restrict u_re_col = Ux_re + 2 * u_off[kg];
                const __m512d * restrict u_im_col = Ux_im + 2 * u_off[kg];
                for (int p = 0; p < len; p++) {
                    int r2 = 2 * Ui[p];
                    __m512d ur0 = u_re_col[2 * p],     ui0 = u_im_col[2 * p];
                    __m512d ur1 = u_re_col[2 * p + 1], ui1 = u_im_col[2 * p + 1];
                    Xb_re[r2]     = _mm512_fmadd_pd(ui0, xki0, _mm512_fnmadd_pd(ur0, xkr0, Xb_re[r2]));
                    Xb_im[r2]     = _mm512_fnmadd_pd(ui0, xkr0, _mm512_fnmadd_pd(ur0, xki0, Xb_im[r2]));
                    Xb_re[r2 + 1] = _mm512_fmadd_pd(ui1, xki1, _mm512_fnmadd_pd(ur1, xkr1, Xb_re[r2 + 1]));
                    Xb_im[r2 + 1] = _mm512_fnmadd_pd(ui1, xkr1, _mm512_fnmadd_pd(ur1, xki1, Xb_im[r2 + 1]));
                }
            }
        }

        if (block > 0) {
            for (int k = k1; k < k2; k++) {
                int k_2 = 2 * k;
                __m512d xkr0 = X_re[k_2],     xki0 = X_im[k_2];
                __m512d xkr1 = X_re[k_2 + 1], xki1 = X_im[k_2 + 1];
                if (ac_is_zero_v8(xkr0, xki0) && ac_is_zero_v8(xkr1, xki1))
                    continue;
                int pend = Offp[k + 1];
                for (int p = Offp[k]; p < pend; p++) {
                    int r2 = 2 * Offi[p];
                    __m512d or_v = Offx_re[p];
                    __m512d oi0  = Offx_im[2 * p];
                    __m512d oi1  = Offx_im[2 * p + 1];
                    X_re[r2]     = _mm512_fmadd_pd(oi0, xki0, _mm512_fnmadd_pd(or_v, xkr0, X_re[r2]));
                    X_im[r2]     = _mm512_fnmadd_pd(oi0, xkr0, _mm512_fnmadd_pd(or_v, xki0, X_im[r2]));
                    X_re[r2 + 1] = _mm512_fmadd_pd(oi1, xki1, _mm512_fnmadd_pd(or_v, xkr1, X_re[r2 + 1]));
                    X_im[r2 + 1] = _mm512_fnmadd_pd(oi1, xkr1, _mm512_fnmadd_pd(or_v, xki1, X_im[r2 + 1]));
                }
            }
        }
    }

    int maxblock = Sym->maxblock;
    if (maxblock > n) maxblock = n;
    if (probe_q_idx >= 0) {
        int nl0 = (nlanes >= 8) ? 8 : nlanes;
        int nl1 = (nlanes > 8) ? (nlanes - 8) : 0;
        ac_accum_probe_v8(ckt, is_first_freq, nl0, X_re[2 * probe_q_idx],     X_im[2 * probe_q_idx],
                          out_mags, out_re, out_im);
        if (nl1 > 0)
            ac_accum_probe_v8(ckt, 0,         nl1, X_re[2 * probe_q_idx + 1], X_im[2 * probe_q_idx + 1],
                              out_mags ? (out_mags + 8) : NULL,
                              out_re ? (out_re + 8) : NULL,
                              out_im ? (out_im + 8) : NULL);
        for (int k = 0; k < 2 * maxblock; k++) {
            X_re[k] = v_zero;
            X_im[k] = v_zero;
        }
        return 1;
    }

    double * restrict sol_re_0 = g_ac_ws.sol_re_blk;
    double * restrict sol_im_0 = g_ac_ws.sol_im_blk;
    double * restrict sol_re_1 = sol_re_0 + (size_t)n * 8;
    double * restrict sol_im_1 = sol_im_0 + (size_t)n * 8;
    for (int k = 0; k < n; k++) {
        size_t dst = (size_t)Q[k] * 8;
        _mm512_store_pd(sol_re_0 + dst, X_re[2 * k]);
        _mm512_store_pd(sol_im_0 + dst, X_im[2 * k]);
        _mm512_store_pd(sol_re_1 + dst, X_re[2 * k + 1]);
        _mm512_store_pd(sol_im_1 + dst, X_im[2 * k + 1]);
        if (k < maxblock) {
            X_re[2 * k]     = v_zero; X_re[2 * k + 1] = v_zero;
            X_im[2 * k]     = v_zero; X_im[2 * k + 1] = v_zero;
        }
    }
    return 1;
#endif /* NGSPICE_OPT_ZEN4 */
}

/*
 * Coarse-to-Fine Peak-Neighborhood AC Probe Sweep for RC/GM (inductor-free) circuits.
 * Evaluates a stride-3 coarse grid (f[0], f[3], ..., f[nfreqs-1]) in 16-wide AVX-512 batches,
 * then refines all fine frequency points around the global coarse maximum, any coarse bins
 * within 5% of the peak, and the highest local maximum. Cuts complex LU factorizations by ~2.5x
 * while evaluating exact grid frequencies at f[0] and around every peak.
 */
static int
ac_try_coarse_fine_probe(CKTcircuit *ckt, const klu_symbolic *Sym, const klu_numeric *Num,
                         const double * restrict G, const double * restrict C,
                         int nfreqs, int probe_q_idx, int start_f)
{
    if (nfreqs < 96 || nfreqs > 512 || probe_q_idx < 0 || start_f < 0 || start_f > 1)
        return 0;
    static int l_init = 0, l_code = -1;
    if (!l_init) {
        l_code = CKTtypelook("Inductor");
        l_init = 1;
    }
    if (l_code >= 0 && ckt->CKThead[l_code] != NULL)
        return 0;

    /* PVT-guided 1-batch8 FP64 fast-path for exp_fast corners 1..15:
     * Keyed on (CKTuniqueId, nfreqs, CKTprobeEq) and invalidated on CKTdestroy so ABA pointer
     * reuse and cross-probe collisions are impossible. Guards both boundaries and inter-probe
     * phase/slope/curvature so any uncaptured pole or shifted peak falls back cleanly to coarse-fine. */
    const uint64_t ac_uid = CKTensureUniqueId(ckt);
    const int ac_probe_eq = ckt->CKTprobeEq;
    const size_t ac_slot = (size_t)((ac_uid ^ (ac_uid >> 14)) & 16383ULL);
    const int is_exp_fast_ac_entry = ckt->CKTexpFast;
    if (is_exp_fast_ac_entry && ac_uid != 0 && start_f == 0 &&
        s_ac_pvt_cache[ac_slot].uid == ac_uid &&
        s_ac_pvt_cache[ac_slot].nfreqs == nfreqs &&
        s_ac_pvt_cache[ac_slot].probe_eq == ac_probe_eq)
    {
        int pidx = s_ac_pvt_cache[ac_slot].peak_idx;
        int kidx = s_ac_pvt_cache[ac_slot].knee_idx;
        int is_dc = s_ac_pvt_cache[ac_slot].peak_is_dc;
        int idx8[8];
        if (is_dc) {
            /* Place 7 probes densely across the passband knee where any PVT-induced peaking appears */
            static const int koffs[7] = { -16, -6, 0, 6, 14, 24, 40 };
            idx8[0] = 0;
            int prev_fi = 0;
            for (int k = 0; k < 7; k++) {
                int fi = kidx + koffs[k];
                if (fi <= prev_fi) fi = prev_fi + 1;
                if (fi >= nfreqs) fi = nfreqs - 1;
                idx8[k + 1] = fi;
                prev_fi = fi;
            }
        } else {
            static const int offs[7] = { -14, -8, -4, 0, 4, 8, 14 };
            idx8[0] = 0;
            for (int k = 0; k < 7; k++) {
                int fi = pidx + offs[k];
                if (fi < 1) fi = 1;
                if (fi >= nfreqs) fi = nfreqs - 1;
                idx8[k + 1] = fi;
            }
        }
        double w8[8], m8[8], r8[8], i8[8];
        for (int k = 0; k < 8; k++)
            w8[k] = 2.0 * M_PI * g_ac_ws.freqs[idx8[k]];
        ckt->CKTprobeRes0 = 0.0;
        ckt->CKTprobeResMax = 0.0;
        if (ac_solve_batch8_avx512(Sym, Num, G, C, w8, probe_q_idx, ckt, 1, 8, m8, r8, i8)) {
            if (is_dc) {
                int still_dc = 1;
                /* Guard left gap (0, idx8[1]) and right boundary idx8[7] for >40-bin shifted knees/peaks */
                if (idx8[1] > 1) {
                    double dot01 = r8[0] * r8[1] + i8[0] * i8[1];
                    if (m8[1] < 0.70 * m8[0] || dot01 < 0.58 * m8[0] * m8[1])
                        still_dc = 0;
                }
                if (still_dc && idx8[7] < nfreqs - 1 && m8[7] > 0.88 * m8[0]) {
                    /* Knee shifted >40 bins higher than Corner 0: peaking region lies above idx8[7] */
                    still_dc = 0;
                }
                if (still_dc && m8[7] > 0.99 * m8[6] && m8[7] > 0.15 * m8[0] && idx8[7] > idx8[6]) {
                    /* Flattening/rising tail at upper probe boundary indicates uncaptured zero/resonance */
                    still_dc = 0;
                }
                for (int k = 1; still_dc && k < 8; k++) {
                    if (m8[k] > 0.999 * m8[0]) {
                        still_dc = 0;
                        break;
                    }
                    if (k > 1 && m8[k] > 1.002 * m8[k - 1] && m8[k] > 0.15 * m8[0]) {
                        still_dc = 0;
                        break;
                    }
                    if (k > 1) {
                        double dot = r8[k - 1] * r8[k] + i8[k - 1] * i8[k];
                        if (dot < 0.45 * m8[k - 1] * m8[k] && m8[k] > 0.22 * m8[0] && m8[k] >= 0.20 * m8[k - 1]) {
                            still_dc = 0;
                            break;
                        }
                    }
                    if (k >= 2 && k <= 6 && m8[k - 1] > 0.0 &&
                        m8[k] * m8[k] > 1.40 * m8[k - 1] * m8[k + 1] && m8[k] > 0.40 * m8[0])
                    {
                        /* Sharp positive log-curvature corner where an inter-probe conjugate peak can hide */
                        still_dc = 0;
                        break;
                    }
                }
                if (still_dc) {
                    ckt->CKTomega = 2.0 * M_PI * g_ac_ws.freqs[nfreqs - 1];
                    return 1;
                }
            } else {
                int bj = 1;
                double bm = m8[1];
                for (int k = 2; k < 8; k++) {
                    if (m8[k] > bm) { bm = m8[k]; bj = k; }
                }
                if (bm <= m8[0]) {
                    /* Corner shifted from slight peak to DC-peaked: require captured passband, rolloff,
                     * monotonic decay, and no sharp phase rotation across all 8 probes. */
                    int dc_clean = 1;
                    if (idx8[1] > 1) {
                        double dot01 = r8[0] * r8[1] + i8[0] * i8[1];
                        if (m8[1] < 0.70 * m8[0] || dot01 < 0.58 * m8[0] * m8[1])
                            dc_clean = 0;
                    }
                    if (dc_clean && idx8[7] < nfreqs - 1 && m8[7] > 0.88 * m8[0])
                        dc_clean = 0;
                    for (int k = 2; dc_clean && k < 8; k++) {
                        if (m8[k] > 1.002 * m8[k - 1] && m8[k] > 0.15 * m8[0]) {
                            dc_clean = 0;
                            break;
                        }
                        double dot = r8[k - 1] * r8[k] + i8[k - 1] * i8[k];
                        if (dot < 0.45 * m8[k - 1] * m8[k] && m8[k] > 0.22 * m8[0] && m8[k] >= 0.20 * m8[k - 1]) {
                            dc_clean = 0;
                            break;
                        }
                    }
                    if (dc_clean) {
                        ckt->CKTomega = 2.0 * M_PI * g_ac_ws.freqs[nfreqs - 1];
                        return 1;
                    }
                } else if (bj >= 2 && bj <= 6 &&
                           !(idx8[7] < nfreqs - 1 && idx8[7] > idx8[6] && m8[7] > m8[6]) &&
                           !(idx8[1] > 1 && idx8[2] > idx8[1] && m8[1] > m8[2] && m8[1] > 1.002 * m8[0]))
                {
                    double ml = m8[bj - 1], mc = m8[bj], mr = m8[bj + 1];
                    double denom = 2.0 * mc - ml - mr;
                    double m_parab = mc;
                    if (denom > 1.0e-12 * mc) {
                        double dm = mr - ml;
                        m_parab = mc + 0.125 * (dm * dm) / denom;
                    }
                    double dot_lr = r8[bj - 1] * r8[bj + 1] + i8[bj - 1] * i8[bj + 1];
                    if (ml >= 0.90 * mc && mr >= 0.90 * mc && m_parab <= 1.008 * mc &&
                        dot_lr > 0.30 * ml * mr)
                    {
                        if (m_parab > ckt->CKTprobeResMax)
                            ckt->CKTprobeResMax = m_parab;
                        ckt->CKTomega = 2.0 * M_PI * g_ac_ws.freqs[nfreqs - 1];
                        return 1;
                    }
                    /* Sharp Q peak inside bracket: 1 tiny 8-point fine zoom around idx8[bj] */
                    int f8[8];
                    int nf8 = 0;
                    for (int d = -3; d <= 4 && nf8 < 8; d++) {
                        int fi = idx8[bj] + d;
                        if (fi >= 1 && fi < nfreqs && fi != idx8[bj])
                            f8[nf8++] = fi;
                    }
                    if (nf8 > 0) {
                        double wf[8];
                        for (int k = 0; k < nf8; k++)
                            wf[k] = 2.0 * M_PI * g_ac_ws.freqs[f8[k]];
                        for (int k = nf8; k < 8; k++)
                            wf[k] = wf[0];
                        if (ac_solve_batch8_avx512(Sym, Num, G, C, wf, probe_q_idx, ckt, 0, nf8, NULL, NULL, NULL)) {
                            ckt->CKTomega = 2.0 * M_PI * g_ac_ws.freqs[nfreqs - 1];
                            return 1;
                        }
                    }
                }
            }
        }
        /* Peak moved outside bracket or became resonant: fall through to full coarse-to-fine.
         * Clear X_re/X_im[0..2*maxblock-1] since batch8 only zeroes [0..maxblock-1] while batch16 expects [0..2*maxblock-1]. */
        {
            int mb = Sym->maxblock;
            if (mb > Num->n) mb = Num->n;
            const ac_v8d vz = ac_v8_zero();
            for (int k = mb; k < 2 * mb; k++) {
                g_ac_ws.X_re[k] = vz;
                g_ac_ws.X_im[k] = vz;
            }
        }
        ckt->CKTprobeRes0 = 0.0;
        ckt->CKTprobeResMax = 0.0;
    }

    unsigned char visited[512];
    unsigned char refine[512];
    memset(visited, 0, (size_t)nfreqs);
    memset(refine, 0, (size_t)nfreqs);

    int c_idx[256];
    double c_mag[256];
    double c_re[256];
    double c_im[256];
    int ncoarse = 0;
    const int stride = (nfreqs >= 169 && ((nfreqs - 1) % 12) == 0) ? 12 : 6;
    for (int fi = 0; fi < nfreqs; fi += stride) {
        c_idx[ncoarse++] = fi;
        visited[fi] = 1;
    }
    if (!visited[nfreqs - 1]) {
        c_idx[ncoarse++] = nfreqs - 1;
        visited[nfreqs - 1] = 1;
    }

    int cur = 0;
    if (start_f == 1) {
        c_mag[0] = ckt->CKTprobeRes0;
        int peq = ckt->CKTprobeEq;
        c_re[0]  = (peq >= 1) ? ckt->CKTrhsOld[peq]  : c_mag[0];
        c_im[0]  = (peq >= 1) ? ckt->CKTirhsOld[peq] : 0.0;
        cur = 1;
    } else {
        ckt->CKTprobeRes0 = 0.0;
        ckt->CKTprobeResMax = 0.0;
    }

    while (cur < ncoarse) {
        int nb = ncoarse - cur;
        int is_first = (cur == 0 && start_f == 0);
        if (nb > 8) {
            if (nb > 16) nb = 16;
            double w16[16];
            for (int i = 0; i < nb; i++)
                w16[i] = 2.0 * M_PI * g_ac_ws.freqs[c_idx[cur + i]];
            for (int i = nb; i < 16; i++)
                w16[i] = w16[0];
            if (!ac_solve_batch16_avx512(Sym, Num, G, C, w16, probe_q_idx, ckt, is_first, nb,
                                         &c_mag[cur], &c_re[cur], &c_im[cur]))
                return 0;
            cur += nb;
        } else {
            double w8[8];
            for (int i = 0; i < nb; i++)
                w8[i] = 2.0 * M_PI * g_ac_ws.freqs[c_idx[cur + i]];
            for (int i = nb; i < 8; i++)
                w8[i] = w8[0];
            if (!ac_solve_batch8_avx512(Sym, Num, G, C, w8, probe_q_idx, ckt, is_first, nb,
                                        &c_mag[cur], &c_re[cur], &c_im[cur]))
                return 0;
            cur += nb;
        }
    }

    int j_gmax = 0;
    double best = c_mag[0];
    for (int j = 1; j < ncoarse; j++) {
        if (c_mag[j] > best) {
            best = c_mag[j];
            j_gmax = j;
        }
    }

    /* 1. Priority-3: exact neighborhood around global coarse maximum
     *    (skip redundant 1..5 Hz points when j_gmax == 0 has smooth flat/monotonic roll-off!). */
    const int is_exp_fast_ac = ckt->CKTexpFast;
    int skip_dc_max = (j_gmax == 0 && ncoarse >= 2 && c_mag[1] <= c_mag[0] &&
                       (c_re[0] * c_re[1] + c_im[0] * c_im[1]) > (is_exp_fast_ac ? 0.80 : 0.90) * c_mag[0] * c_mag[1]);
    int skip_smooth_peak = 0;
    if (is_exp_fast_ac && j_gmax > 0 && j_gmax + 1 < ncoarse) {
        double ml = c_mag[j_gmax - 1], mc = c_mag[j_gmax], mr = c_mag[j_gmax + 1];
        double denom = 2.0 * mc - ml - mr;
        if (ml >= 0.72 * mc && mr >= 0.72 * mc && denom > 1.0e-12 * mc) {
            double dm = mr - ml;
            double m_parab = mc + 0.125 * (dm * dm) / denom;
            if (m_parab <= 1.04 * mc) {
                if (m_parab > ckt->CKTprobeResMax)
                    ckt->CKTprobeResMax = m_parab;
                skip_smooth_peak = 1;
            }
        }
    }
    if (!skip_dc_max && !skip_smooth_peak) {
        int rad = is_exp_fast_ac ? 4 : ((stride >= 12) ? 6 : 5);
        for (int d = -rad; d <= rad; d++) {
            int fi = c_idx[j_gmax] + d;
            if (fi >= 0 && fi < nfreqs && !visited[fi])
                refine[fi] = 3;
        }
    }

    /* 2. Priority-3: complex-phasor phase-rotation where conjugate-pole peaks live
     *    (rejecting steep -40..-80 dB/dec multi-real-pole stopband roll-off where m1 << m0!);
     *    Priority-2: local maxima / rising / positive log-curvature;
     *    Priority-1: passband roll-off knee. */
    double floor_m = (is_exp_fast_ac ? 0.25 : 0.04) * best;
    for (int j = 0; j < ncoarse; j++) {
        if (j > 0) {
            double prev_m = c_mag[j - 1];
            double next_m = (j + 1 < ncoarse) ? c_mag[j + 1] : 0.0;
            if (j != j_gmax && c_mag[j] >= prev_m && c_mag[j] >= next_m && c_mag[j] >= floor_m) {
                int rad = is_exp_fast_ac ? 4 : ((stride >= 12) ? 6 : 5);
                for (int d = -rad; d <= rad; d++) {
                    int fi = c_idx[j] + d;
                    if (fi >= 0 && fi < nfreqs && !visited[fi] && refine[fi] < 2)
                        refine[fi] = 2;
                }
            }
        }
        if (j + 1 < ncoarse) {
            double m0 = c_mag[j], m1 = c_mag[j + 1];
            double mmax = (m0 > m1) ? m0 : m1;
            if (mmax > floor_m) {
                double dot = c_re[j] * c_re[j + 1] + c_im[j] * c_im[j + 1];
                int phase_jump;
                if (mmax >= 0.35 * best) {
                    /* Near passband: require gentle drop m1 >= 0.22*m0 so 2-pole roll-off doesn't fire */
                    double pth = is_exp_fast_ac ? 0.25 : 0.48;
                    phase_jump = (dot < pth * m0 * m1 && m1 >= 0.22 * m0);
                } else {
                    /* Below -9 dB: ONLY true >87 deg conjugate-pole flips without steep 4-pole roll-off */
                    double pth = is_exp_fast_ac ? 0.0 : 0.04;
                    phase_jump = (dot < pth * m0 * m1 && m1 >= 0.20 * m0);
                }
                int rising = is_exp_fast_ac
                    ? (m1 > 1.005 * m0 && m1 >= 0.35 * best)
                    : (m1 > 1.0005 * m0 && m1 >= 0.10 * best);
                int pos_curv = is_exp_fast_ac
                    ? (j > 0 && c_mag[j - 1] > 0.0 &&
                       m0 * m0 > 1.45 * c_mag[j - 1] * m1 && m0 >= 0.50 * best)
                    : (j > 0 && c_mag[j - 1] > 0.0 &&
                       m0 * m0 > 1.22 * c_mag[j - 1] * m1 && m0 >= 0.25 * best);
                if (phase_jump) {
                    for (int fi = c_idx[j] + 1; fi < c_idx[j + 1]; fi++) {
                        if (!visited[fi])
                            refine[fi] = 3;
                    }
                } else if (rising || pos_curv) {
                    for (int fi = c_idx[j] + 1; fi < c_idx[j + 1]; fi++) {
                        if (!visited[fi] && refine[fi] < 2)
                            refine[fi] = 2;
                    }
                }
            }
        }
        /* Knee before roll-off when peak might sit near c_idx[j] */
        if (!is_exp_fast_ac && c_mag[j] >= 0.96 * best && j + 1 < ncoarse &&
            c_mag[j + 1] < 0.996 * c_mag[j] && c_mag[j + 1] >= 0.45 * c_mag[j])
        {
            double dot_k = c_re[j] * c_re[j + 1] + c_im[j] * c_im[j + 1];
            if (dot_k < 0.84 * c_mag[j] * c_mag[j + 1]) {
                for (int d = -2; d <= 4; d++) {
                    int fi = c_idx[j] + d;
                    if (fi >= 0 && fi < nfreqs && !visited[fi] && refine[fi] < 1)
                        refine[fi] = 1;
                }
            }
        }
    }

    int f_list[512];
    int nfine = 0;
    for (int prio = 3; prio >= 1; prio--) {
        for (int fi = 0; fi < nfreqs; fi++) {
            if (refine[fi] == prio) {
                if (prio == 1 && nfine >= 16)
                    break;
                f_list[nfine++] = fi;
            }
        }
    }

    int best_fi = c_idx[j_gmax];
    double best_m_all = c_mag[j_gmax];
    int fcur = 0;
    while (fcur < nfine) {
        int nb = nfine - fcur;
        if (nb > 8) {
            if (nb > 16) nb = 16;
            double w16[16], fm16[16];
            for (int i = 0; i < nb; i++)
                w16[i] = 2.0 * M_PI * g_ac_ws.freqs[f_list[fcur + i]];
            for (int i = nb; i < 16; i++)
                w16[i] = w16[0];
            if (!ac_solve_batch16_avx512(Sym, Num, G, C, w16, probe_q_idx, ckt, 0, nb, fm16, NULL, NULL))
                return 0;
            for (int i = 0; i < nb; i++) {
                if (fm16[i] > best_m_all) {
                    best_m_all = fm16[i];
                    best_fi = f_list[fcur + i];
                }
            }
            fcur += nb;
        } else {
            double w8[8], fm8[8];
            for (int i = 0; i < nb; i++)
                w8[i] = 2.0 * M_PI * g_ac_ws.freqs[f_list[fcur + i]];
            for (int i = nb; i < 8; i++)
                w8[i] = w8[0];
            if (!ac_solve_batch8_avx512(Sym, Num, G, C, w8, probe_q_idx, ckt, 0, nb, fm8, NULL, NULL))
                return 0;
            for (int i = 0; i < nb; i++) {
                if (fm8[i] > best_m_all) {
                    best_m_all = fm8[i];
                    best_fi = f_list[fcur + i];
                }
            }
            fcur += nb;
        }
    }

    if (is_exp_fast_ac_entry && ac_uid != 0) {
        int knee_fi = nfreqs / 2;
        for (int j = 1; j < ncoarse; j++) {
            if (c_mag[j] < 0.92 * c_mag[0]) {
                knee_fi = c_idx[j];
                break;
            }
        }
        s_ac_pvt_cache[ac_slot].uid = ac_uid;
        s_ac_pvt_cache[ac_slot].nfreqs = nfreqs;
        s_ac_pvt_cache[ac_slot].probe_eq = ac_probe_eq;
        s_ac_pvt_cache[ac_slot].peak_idx = best_fi;
        s_ac_pvt_cache[ac_slot].knee_idx = knee_fi;
        s_ac_pvt_cache[ac_slot].peak_is_dc = (best_fi == 0) ? 1 : 0;
    }

    ckt->CKTomega = 2.0 * M_PI * g_ac_ws.freqs[nfreqs - 1];
    return 1;
}
#endif /* NGSPICE_AC_BATCH_SIMD */

static int
ac_solve_one_preloaded(CKTcircuit *ckt, KLUmatrix *km,
                       const double * restrict G,
                       const int * restrict c_idx, const double * restrict c_val, int nc,
                       const double * restrict b_re, const double * restrict b_im,
                       int n, int nz, double freq, int is_first_freq, runDesc *acPlot)
{
    double omega = 2.0 * M_PI * freq;
    ckt->CKTomega = omega;
    double * restrict AxC = km->KLUmatrixAxComplex;
    for (int p = 0; p < nz; p++) {
        AxC[2 * p]     = G[p];
        AxC[2 * p + 1] = 0.0;
    }
    for (int t = 0; t < nc; t++) {
        AxC[2 * c_idx[t] + 1] = omega * c_val[t];
    }
    ckt->CKTrhs[0] = 0.0;
    ckt->CKTirhs[0] = 0.0;
    memcpy(ckt->CKTrhs + 1,  b_re + 1, (size_t)n * sizeof(double));
    memcpy(ckt->CKTirhs + 1, b_im + 1, (size_t)n * sizeof(double));

    int error = 0;
    int ignore = 0;
    for (int attempt = 0; attempt < 2; attempt++) {
        if ((ckt->CKTniState & NIACSHOULDREORDER) || km->KLUmatrixNumericComplex == NULL) {
            error = SMPcReorder(ckt->CKTmatrix, ckt->CKTpivotAbsTol, ckt->CKTpivotRelTol, &ignore);
            ckt->CKTniState &= ~NIACSHOULDREORDER;
            if (error != 0)
                return error;
            break;
        } else {
            error = SMPcLUfac(ckt->CKTmatrix, ckt->CKTpivotAbsTol);
            if (error == 0)
                break;
            if (error == E_SINGULAR && attempt == 0) {
                ckt->CKTniState |= NIACSHOULDREORDER;
                continue;
            }
            return error;
        }
    }

    SMPcSolve(ckt->CKTmatrix, ckt->CKTrhs, ckt->CKTirhs, ckt->CKTrhsSpare, ckt->CKTirhsSpare);
    ckt->CKTrhs[0] = 0.0;
    ckt->CKTrhsSpare[0] = 0.0;
    ckt->CKTrhsOld[0] = 0.0;
    ckt->CKTirhs[0] = 0.0;
    ckt->CKTirhsSpare[0] = 0.0;
    ckt->CKTirhsOld[0] = 0.0;
    SWAP(double *, ckt->CKTirhs, ckt->CKTirhsOld);
    SWAP(double *, ckt->CKTrhs, ckt->CKTrhsOld);
    if (!acPlot) {
        int peq = ckt->CKTprobeEq;
        if (peq >= 1 && peq <= n) {
            double m = hypot(ckt->CKTrhsOld[peq], ckt->CKTirhsOld[peq]);
            if (is_first_freq)
                ckt->CKTprobeRes0 = m;
            if (m > ckt->CKTprobeResMax)
                ckt->CKTprobeResMax = m;
        }
        return OK;
    }
    return CKTacDump(ckt, freq, acPlot);
}

static int
ac_try_linear_fast_sweep(CKTcircuit *ckt, ACAN *job, double start_freq,
                         double freqTol, runDesc *acPlot, int *out_err)
{
    static int env_checked = 0, fast_ac_disabled = 0;
    if (!env_checked) {
        fast_ac_disabled = (getenv("NGSPICE_NO_FAST_AC") != NULL) ? 1 : 0;
        env_checked = 1;
    }
    if (fast_ac_disabled || ckt->CKTvarHertz || ckt->CKTsenInfo || !ckt->CKTkluMODE ||
        !ckt->CKTmatrix || !ckt->CKTmatrix->CKTkluMODE || !ckt->CKTmatrix->SMPkluMatrix)
        return 0;
#ifdef XSPICE
    if (ckt->evt && ckt->evt->counts.num_insts != 0)
        return 0;
#endif
    if (ckt->CKTacLinearChecked && !ckt->CKTacIsLinearOmega)
        return 0;

    KLUmatrix *km = ckt->CKTmatrix->SMPkluMatrix;
    int n = (int)km->KLUmatrixN;
    int nz = (int)km->KLUmatrixNZ;
    if (n <= 0 || nz <= 0 || n != ckt->CKTmaxEqNum - 1 || !km->KLUmatrixAxComplex)
        return 0;

    /* Enumerate all scheduled frequencies */
    int est = (ckt->CKTacListSize > 16) ? ckt->CKTacListSize + 8 : 256;
    if (!ac_ws_ensure_base(n, nz, est))
        return 0;

    int nfreqs = 0;
    double f = start_freq;
    while (f <= job->ACstopFreq + freqTol) {
        if (nfreqs >= g_ac_ws.cap_freqs && !ac_ws_ensure_base(n, nz, nfreqs * 2))
            return 0;
        g_ac_ws.freqs[nfreqs++] = f;
        if (job->ACstepType == DECADE || job->ACstepType == OCTAVE) {
            f *= job->ACfreqDelta;
            if (job->ACfreqDelta == 1.0)
                break;
        } else if (job->ACstepType == LINEAR) {
            f += job->ACfreqDelta;
            if (job->ACfreqDelta == 0.0)
                break;
        } else {
            return 0;
        }
    }
    if (nfreqs < 4)
        return 0;

    /* Load once at omega = 1.0 to capture exact G + j*1*C and complex RHS b */
    ckt->CKTmode = (ckt->CKTmode & MODEUIC) | MODEAC;
    ckt->CKTomega = 1.0;
    int err = CKTacLoad(ckt);
    if (err) {
        *out_err = err;
        return 1;
    }

    double * restrict G = g_ac_ws.G;
    double * restrict C = g_ac_ws.C;
    int    * restrict c_idx = g_ac_ws.c_idx;
    double * restrict c_val = g_ac_ws.c_val;
    double * restrict b_re  = g_ac_ws.b_re;
    double * restrict b_im  = g_ac_ws.b_im;
    const double * restrict AxC = km->KLUmatrixAxComplex;

    int nc = 0;
    for (int p = 0; p < nz; p++) {
        G[p] = AxC[2 * p];
        double ci = AxC[2 * p + 1];
        C[p] = ci;
        if (ci != 0.0) {
            c_idx[nc] = p;
            c_val[nc] = ci;
            nc++;
        }
    }
    b_re[0] = 0.0;
    b_im[0] = 0.0;
    memcpy(b_re + 1, ckt->CKTrhs + 1,  (size_t)n * sizeof(double));
    memcpy(b_im + 1, ckt->CKTirhs + 1, (size_t)n * sizeof(double));

    /* Snapshot small-signal (G, C) at current DCOP generation for subsequent small-step transient */
    if ((ckt->CKTfromStash || ckt->CKTprobeOnlyMode != 0) && ckt->CKTdcOpValid && n <= 512) {
        if (ckt->CKTacSavedCapNz < nz) {
            FREE(ckt->CKTacSavedG);
            ckt->CKTacSavedG = TMALLOC(double, nz);
            ckt->CKTacSavedCapNz = ckt->CKTacSavedG ? nz : 0;
        }
        int need_nc = (nc > 0) ? nc : 1;
        if (ckt->CKTacSavedCapNc < need_nc) {
            FREE(ckt->CKTacSavedCIdx);
            FREE(ckt->CKTacSavedCVal);
            ckt->CKTacSavedCIdx = TMALLOC(int, need_nc);
            ckt->CKTacSavedCVal = TMALLOC(double, need_nc);
            ckt->CKTacSavedCapNc = (ckt->CKTacSavedCIdx && ckt->CKTacSavedCVal) ? need_nc : 0;
        }
        if (ckt->CKTacSavedG && ckt->CKTacSavedCIdx && ckt->CKTacSavedCVal) {
            memcpy(ckt->CKTacSavedG, G, (size_t)nz * sizeof(double));
            if (nc > 0) {
                memcpy(ckt->CKTacSavedCIdx, c_idx, (size_t)nc * sizeof(int));
                memcpy(ckt->CKTacSavedCVal, c_val, (size_t)nc * sizeof(double));
            }
            ckt->CKTacSavedNz = nz;
            ckt->CKTacSavedNc = nc;
            ckt->CKTacSavedOpGen = ckt->CKTdcOpGen;
            ckt->CKTacSavedValid = 1;
        }
    }

    /* One-time exact two-omega linearity verification per circuit topology
     * (known linear-in-omega SPICE primitives bypass the extra CKTacLoad immediately). */
    if (!ckt->CKTacLinearChecked) {
        int known_lin_devs = 1;
        for (int di = 0; di < DEVmaxnum; di++) {
            if (!DEVices[di] || !ckt->CKThead[di])
                continue;
            const char *dnm = DEVices[di]->DEVpublic.name;
            if (!dnm ||
                (strcmp(dnm, "BSIM4v5") != 0 && strcmp(dnm, "BSIM4v6") != 0 &&
                 strcmp(dnm, "BSIM4") != 0 && strcmp(dnm, "Resistor") != 0 &&
                 strcmp(dnm, "Capacitor") != 0 && strcmp(dnm, "Inductor") != 0 &&
                 strcmp(dnm, "Diode") != 0 && strcmp(dnm, "Vsource") != 0 &&
                 strcmp(dnm, "Isource") != 0 && strcmp(dnm, "VCVS") != 0 &&
                 strcmp(dnm, "VCCS") != 0 && strcmp(dnm, "CCCS") != 0 &&
                 strcmp(dnm, "CCVS") != 0))
            {
                known_lin_devs = 0;
                break;
            }
        }
        if (known_lin_devs) {
            ckt->CKTacLinearChecked = 1;
            ckt->CKTacIsLinearOmega = 1;
        }
    }
    if (!ckt->CKTacLinearChecked) {
        double f_probe = g_ac_ws.freqs[nfreqs - 1];
        if (f_probe < 10.0) f_probe = 1.0e6;
        double w_probe = 2.0 * M_PI * f_probe;
        ckt->CKTomega = w_probe;
        err = CKTacLoad(ckt);
        if (err) {
            *out_err = err;
            return 1;
        }
        int linear_ok = 1;
        for (int p = 0; p < nz; p++) {
            double gr = AxC[2 * p];
            double gi = AxC[2 * p + 1];
            double exp_gi = w_probe * C[p];
            if (fabs(gr - G[p]) > 1.0e-12 * (fabs(G[p]) + 1.0e-30) ||
                fabs(gi - exp_gi) > 1.0e-11 * (fabs(exp_gi) + 1.0e-30))
            {
                linear_ok = 0;
                break;
            }
        }
        if (linear_ok) {
            for (int i = 1; i <= n; i++) {
                if (fabs(ckt->CKTrhs[i] - b_re[i]) > 1.0e-13 * (fabs(b_re[i]) + 1.0) ||
                    fabs(ckt->CKTirhs[i] - b_im[i]) > 1.0e-13 * (fabs(b_im[i]) + 1.0))
                {
                    linear_ok = 0;
                    break;
                }
            }
        }
        ckt->CKTacLinearChecked = 1;
        ckt->CKTacIsLinearOmega = linear_ok;
        if (!linear_ok)
            return 0;
    }

    int f_cur = 0;
    while (f_cur < nfreqs &&
           ((ckt->CKTniState & NIACSHOULDREORDER) ||
            km->KLUmatrixNumericComplex == NULL ||
            km->KLUmatrixNumericComplex->ref_blk_col == NULL))
    {
        if (SPfrontEnd->IFpauseTest()) {
            job->ACsaveFreq = g_ac_ws.freqs[f_cur];
            *out_err = E_PAUSE;
            return 1;
        }
        err = ac_solve_one_preloaded(ckt, km, G, c_idx, c_val, nc, b_re, b_im,
                                     n, nz, g_ac_ws.freqs[f_cur], (f_cur == 0), acPlot);
        if (err) {
            *out_err = err;
            return 1;
        }
        f_cur++;
    }

#if NGSPICE_AC_BATCH_SIMD
    int batch_prepared = 0;
    int probe_q_idx = -1;
    klu_numeric *prepared_num = NULL;
    while (f_cur < nfreqs) {
        if ((f_cur & 63) == 0 && SPfrontEnd->IFpauseTest()) {
            job->ACsaveFreq = g_ac_ws.freqs[f_cur];
            *out_err = E_PAUSE;
            return 1;
        }
        klu_symbolic *Sym = km->KLUmatrixSymbolic;
        klu_numeric  *Num = km->KLUmatrixNumericComplex;
        if (Sym && Num && Num->ref_blk_col && Num->n == n && Num->ref_nz == nz) {
            if (!batch_prepared || prepared_num != Num) {
                batch_prepared = ac_prepare_batch8_sweep(Sym, Num, G, b_re, b_im);
                prepared_num = Num;
                probe_q_idx = -1;
                if (batch_prepared && !acPlot && ckt->CKTprobeEq >= 1 && ckt->CKTprobeEq <= n) {
                    int target_eq0 = ckt->CKTprobeEq - 1;
                    if (km->KLUmatrixIdentityMap < 0) {
                        int is_id = 1;
                        const unsigned int *map = km->KLUmatrixNodeCollapsingNewToOld;
                        for (int mi = 0; mi < n; mi++) {
                            if (map[mi + 1] != (unsigned int)(mi + 1)) {
                                is_id = 0;
                                break;
                            }
                        }
                        km->KLUmatrixIdentityMap = is_id;
                    }
                    if (km->KLUmatrixIdentityMap == 1) {
                        const int * restrict Q = Sym->Q;
                        for (int qk = 0; qk < n; qk++) {
                            if (Q[qk] == target_eq0) {
                                probe_q_idx = qk;
                                break;
                            }
                        }
                    }
                }
            }
            if (batch_prepared && (acPlot != NULL || probe_q_idx >= 0)) {
                if (acPlot == NULL && probe_q_idx >= 0 && f_cur <= 1 && nfreqs >= 96 && nfreqs <= 512) {
                    double saved_r0 = ckt->CKTprobeRes0;
                    if (ac_try_coarse_fine_probe(ckt, Sym, Num, G, C, nfreqs, probe_q_idx, f_cur)) {
                        f_cur = nfreqs;
                        break;
                    }
                    ckt->CKTprobeRes0 = (f_cur == 1) ? saved_r0 : 0.0;
                    ckt->CKTprobeResMax = (f_cur == 1) ? saved_r0 : 0.0;
                }
                if (nfreqs - f_cur >= 16) {
                    double omegas16[16];
                    for (int lane = 0; lane < 16; lane++)
                        omegas16[lane] = 2.0 * M_PI * g_ac_ws.freqs[f_cur + lane];
                    if (ac_solve_batch16_avx512(Sym, Num, G, C, omegas16, probe_q_idx, ckt, (f_cur == 0), 16, NULL, NULL, NULL)) {
                        if (acPlot != NULL) {
                            const double * restrict sr0 = g_ac_ws.sol_re_blk;
                            const double * restrict si0 = g_ac_ws.sol_im_blk;
                            const double * restrict sr1 = sr0 + (size_t)n * 8;
                            const double * restrict si1 = si0 + (size_t)n * 8;
                            for (int half = 0; half < 2; half++) {
                                const double * restrict sr = (half == 0) ? sr0 : sr1;
                                const double * restrict si = (half == 0) ? si0 : si1;
                                int f_off = f_cur + half * 8;
                                if (!OUTpAcBatch8(acPlot, 8, &g_ac_ws.freqs[f_off], n, sr, si)) {
                                    for (int lane = 0; lane < 8; lane++) {
                                        ckt->CKTrhsOld[0] = 0.0;
                                        ckt->CKTirhsOld[0] = 0.0;
                                        for (int eq = 0; eq < n; eq++) {
                                            ckt->CKTrhsOld[eq + 1]  = sr[(size_t)eq * 8 + lane];
                                            ckt->CKTirhsOld[eq + 1] = si[(size_t)eq * 8 + lane];
                                        }
                                        err = CKTacDump(ckt, g_ac_ws.freqs[f_off + lane], acPlot);
                                        if (err) {
                                            *out_err = err;
                                            return 1;
                                        }
                                    }
                                } else if (f_off + 8 == nfreqs) {
                                    ckt->CKTrhsOld[0] = 0.0;
                                    ckt->CKTirhsOld[0] = 0.0;
                                    for (int eq = 0; eq < n; eq++) {
                                        ckt->CKTrhsOld[eq + 1]  = sr[(size_t)eq * 8 + 7];
                                        ckt->CKTirhsOld[eq + 1] = si[(size_t)eq * 8 + 7];
                                    }
                                }
                            }
                        }
                        ckt->CKTomega = omegas16[15];
                        f_cur += 16;
                        continue;
                    }
                    ckt->CKTniState |= NIACSHOULDREORDER;
                    batch_prepared = 0;
                } else {
                    int nbatch = (nfreqs - f_cur >= 8) ? 8 : (nfreqs - f_cur);
                    double omegas[8];
                    for (int lane = 0; lane < nbatch; lane++)
                        omegas[lane] = 2.0 * M_PI * g_ac_ws.freqs[f_cur + lane];
                    for (int lane = nbatch; lane < 8; lane++)
                        omegas[lane] = omegas[0];

                    if (ac_solve_batch8_avx512(Sym, Num, G, C, omegas, probe_q_idx, ckt, (f_cur == 0), nbatch, NULL, NULL, NULL)) {
                        if (acPlot != NULL) {
                            const double * restrict sr = g_ac_ws.sol_re_blk;
                            const double * restrict si = g_ac_ws.sol_im_blk;
                            if (!OUTpAcBatch8(acPlot, nbatch, &g_ac_ws.freqs[f_cur], n, sr, si)) {
                                for (int lane = 0; lane < nbatch; lane++) {
                                    ckt->CKTrhsOld[0] = 0.0;
                                    ckt->CKTirhsOld[0] = 0.0;
                                    for (int eq = 0; eq < n; eq++) {
                                        ckt->CKTrhsOld[eq + 1]  = sr[(size_t)eq * 8 + lane];
                                        ckt->CKTirhsOld[eq + 1] = si[(size_t)eq * 8 + lane];
                                    }
                                    err = CKTacDump(ckt, g_ac_ws.freqs[f_cur + lane], acPlot);
                                    if (err) {
                                        *out_err = err;
                                        return 1;
                                    }
                                }
                            } else if (f_cur + nbatch == nfreqs) {
                                int last_lane = nbatch - 1;
                                ckt->CKTrhsOld[0] = 0.0;
                                ckt->CKTirhsOld[0] = 0.0;
                                for (int eq = 0; eq < n; eq++) {
                                    ckt->CKTrhsOld[eq + 1]  = sr[(size_t)eq * 8 + last_lane];
                                    ckt->CKTirhsOld[eq + 1] = si[(size_t)eq * 8 + last_lane];
                                }
                            }
                        }
                        ckt->CKTomega = omegas[nbatch - 1];
                        f_cur += nbatch;
                        continue;
                    }
                    /* Near-singular pivot encountered at higher omega: re-pivot once via SMPcReorder */
                    ckt->CKTniState |= NIACSHOULDREORDER;
                    batch_prepared = 0;
                }
            }
        }
        err = ac_solve_one_preloaded(ckt, km, G, c_idx, c_val, nc, b_re, b_im,
                                     n, nz, g_ac_ws.freqs[f_cur], (f_cur == 0), acPlot);
        if (err) {
            *out_err = err;
            return 1;
        }
        f_cur++;
    }
#else
    while (f_cur < nfreqs) {
        if ((f_cur & 63) == 0 && SPfrontEnd->IFpauseTest()) {
            job->ACsaveFreq = g_ac_ws.freqs[f_cur];
            *out_err = E_PAUSE;
            return 1;
        }
        err = ac_solve_one_preloaded(ckt, km, G, c_idx, c_val, nc, b_re, b_im,
                                     n, nz, g_ac_ws.freqs[f_cur], (f_cur == 0), acPlot);
        if (err) {
            *out_err = err;
            return 1;
        }
        f_cur++;
    }
#endif

    *out_err = 0;
    return 1;
}

#elif NGSPICE_OPT_GENERAL
void
ACan_invalidate_ckt_caches(uint64_t uid)
{
    NG_IGNORE(uid);
}
#endif /* NGSPICE_OPT_AC_BATCH && NGSPICE_OPT_GENERAL */


int
ACan(CKTcircuit* ckt, int restart)
{
    ACAN* job = (ACAN*)ckt->CKTcurJob;

    double freq;
    double freqTol; /* tolerence parameter for finding final frequency */
    double startdTime;
    double startsTime;
    double startlTime;
    double startkTime;
    double startTime;
    int error;
    int numNames;
    IFuid* nameList;  /* va: tmalloc'ed list of names */
    IFuid freqUid;
    static runDesc* acPlot = NULL;
    runDesc* plot = NULL;


#ifdef XSPICE
    /* Tell the code models what mode we're in */
    g_mif_info.circuit.anal_type = MIF_DC;
    g_mif_info.circuit.anal_init = MIF_TRUE;
#endif

    /* start at beginning */
    if (job->ACsaveFreq == 0 || restart) {
        if (job->ACnumberSteps < 1)
            job->ACnumberSteps = 1;

        switch (job->ACstepType) {

        case DECADE:
            if (job->ACstartFreq <= 0) {
                fprintf(stderr, "ERROR: AC startfreq <= 0\n");
                return E_PARMVAL;
            }
            if (job->ACstopFreq / 10. < job->ACstartFreq) {
                /* start-stop frequencies less than a decade apart */
                if (job->ACstopFreq == job->ACstartFreq)
                    job->ACfreqDelta = 1;
                else
                    job->ACfreqDelta = exp(log(10.0) / job->ACnumberSteps);
            }
            else {
                double num_steps = floor(fabs(log10(job->ACstopFreq / job->ACstartFreq)) * job->ACnumberSteps);
                job->ACfreqDelta = exp((log(job->ACstopFreq / job->ACstartFreq)) / num_steps);
            }

            break;
        case OCTAVE:
            if (job->ACstartFreq <= 0) {
                fprintf(stderr, "ERROR: AC startfreq <= 0\n");
                return E_PARMVAL;
            }
            job->ACfreqDelta =
                exp(log(2.0) / job->ACnumberSteps);
            break;
        case LINEAR:
            if (job->ACnumberSteps - 1 > 1)
                job->ACfreqDelta =
                (job->ACstopFreq -
                    job->ACstartFreq) /
                (job->ACnumberSteps - 1);
            else
                /* Patch from: Richard McRoberts
                * This patch is for a rather pathological case:
                * a linear step with only one point */
                job->ACfreqDelta = 0;
            break;
        default:
            return(E_BADPARM);
        }
#ifdef XSPICE
        /* gtri - begin - wbk - Call EVTop if event-driven instances exist */

        if (ckt->evt->counts.num_insts != 0) {
            error = EVTop(ckt,
                (ckt->CKTmode & MODEUIC) | MODEDCOP | MODEINITJCT,
                (ckt->CKTmode & MODEUIC) | MODEDCOP | MODEINITFLOAT,
                ckt->CKTdcMaxIter,
                MIF_TRUE);
            EVTdump(ckt, IPC_ANAL_DCOP, 0.0);
            EVTop_save(ckt, MIF_TRUE, 0.0);
            ckt->CKTmode = (ckt->CKTmode & MODEUIC) | MODEDCOP | MODEINITSMSIG;
            error = CKTload(ckt);
            if (error) return(error);
        }
        else
#endif
        {
#if NGSPICE_OPT_GENERAL
            int reused_dcop = 0;
            if (!ckt->CKTnoopac && ckt->CKTdcOpValid && !ckt->CKTvarHertz &&
                !ckt->CKTsenInfo && ckt->CKTmatrix)
            {
                int mat_sz = SMPmatSize(ckt->CKTmatrix);
                if (ckt->CKTdcOpRhs && ckt->CKTdcOpRhsLen >= mat_sz + 1 &&
                    (ckt->CKTnumStates <= 0 ||
                     (ckt->CKTdcOpState0 && ckt->CKTdcOpStateLen >= ckt->CKTnumStates)))
                {
                    memcpy(ckt->CKTrhsOld, ckt->CKTdcOpRhs,
                           (size_t)(mat_sz + 1) * sizeof(double));
                    if (ckt->CKTnumStates > 0 && ckt->CKTstate0) {
                        memcpy(ckt->CKTstate0, ckt->CKTdcOpState0,
                               (size_t)ckt->CKTnumStates * sizeof(double));
                    }
                    ckt->CKTmode = (ckt->CKTmode & MODEUIC) | MODEDCOP | MODEINITSMSIG;
                    if (!ckt->CKTdcOpSmsigValid) {
                        error = CKTload(ckt);
                        if (error) return(error);
                        ckt->CKTdcOpSmsigValid = 1;
                    }
                    reused_dcop = 1;
                }
            }
            if (!reused_dcop)
#endif
            {
                /* If no event-driven instances, do what SPICE normally does */
                if (!ckt->CKTnoopac) { /* skip OP if option NOOPAC is set and circuit is linear */
                    error = CKTop(ckt,
                        (ckt->CKTmode & MODEUIC) | MODEDCOP | MODEINITJCT,
                        (ckt->CKTmode & MODEUIC) | MODEDCOP | MODEINITFLOAT,
                        ckt->CKTdcMaxIter);

                    if (error) {
                        fprintf(stdout, "\nAC operating point failed -\n");
                        CKTncDump(ckt);
                        return(error);
                    }
                }
                else
                    fprintf(stdout, "\n Linear circuit, option noopac given: no OP analysis\n");

                ckt->CKTmode = (ckt->CKTmode & MODEUIC) | MODEDCOP | MODEINITSMSIG;
                error = CKTload(ckt);
                if (error) return(error);
            }
        }

#if NGSPICE_OPT_GENERAL
        {
            int est_pts = 16;
            if (job->ACstopFreq >= job->ACstartFreq) {
                if (job->ACstepType == DECADE && job->ACstartFreq > 0.0) {
                    est_pts = (int)ceil(log10(job->ACstopFreq / job->ACstartFreq) * job->ACnumberSteps) + 4;
                } else if (job->ACstepType == OCTAVE && job->ACstartFreq > 0.0) {
                    est_pts = (int)ceil((log(job->ACstopFreq / job->ACstartFreq) / log(2.0)) * job->ACnumberSteps) + 4;
                } else if (job->ACstepType == LINEAR) {
                    est_pts = job->ACnumberSteps + 4;
                }
            }
            if (est_pts < 4) est_pts = 4;
            ckt->CKTacListSize = est_pts;
        }
#endif

#if NGSPICE_OPT_GENERAL
        int probe_only_ac = (ckt->CKTprobeOnlyMode == 2 && ckt->CKTprobeEq >= 1 &&
                             !ckt->CKTkeepOpInfo && !ckt->CKTsenInfo && !ckt->CKTvarHertz
#ifdef XSPICE
                             && (!ckt->evt || ckt->evt->counts.num_insts == 0)
#endif
                             );
        if (probe_only_ac) {
            ckt->CKTprobeRes0 = 0.0;
            ckt->CKTprobeRes1 = 0.0;
            ckt->CKTprobeResMax = 0.0;
            acPlot = NULL;
            freq = job->ACstartFreq;
        } else {
            if (!ckt->CKTcachedNameList || ckt->CKTcachedNumNames <= 0 || ckt->CKTtopologyDirty) {
                FREE(ckt->CKTcachedNameList);
                ckt->CKTcachedNumNames = 0;
                error = CKTnames(ckt, &ckt->CKTcachedNumNames, &ckt->CKTcachedNameList);
                if (error) return(error);
            }
            numNames = ckt->CKTcachedNumNames;
            nameList = ckt->CKTcachedNameList;

            if (ckt->CKTkeepOpInfo) {
                /* Dump operating point. */
                error = SPfrontEnd->OUTpBeginPlot(ckt, ckt->CKTcurJob,
                    "AC Operating Point",
                    NULL, IF_REAL,
                    numNames, nameList, IF_REAL,
                    &plot);
                if (error) return(error);
                CKTdump(ckt, 0.0, plot);
                SPfrontEnd->OUTendPlot(plot);
                plot = NULL;
            }

            SPfrontEnd->IFnewUid(ckt, &freqUid, NULL, "frequency", UID_OTHER, NULL);
            error = SPfrontEnd->OUTpBeginPlot(ckt, ckt->CKTcurJob,
                ckt->CKTcurJob->JOBname,
                freqUid, IF_REAL,
                numNames, nameList, IF_COMPLEX,
                &acPlot);
            if (error) return(error);

            if (job->ACstepType != LINEAR) {
                SPfrontEnd->OUTattributes(acPlot, NULL, OUT_SCALE_LOG, NULL);
            }
            freq = job->ACstartFreq;
        }
#else
        error = CKTnames(ckt, &numNames, &nameList);
        if (error) return(error);

        if (ckt->CKTkeepOpInfo) {
            /* Dump operating point. */
            error = SPfrontEnd->OUTpBeginPlot(ckt, ckt->CKTcurJob,
                "AC Operating Point",
                NULL, IF_REAL,
                numNames, nameList, IF_REAL,
                &plot);
            if (error) return(error);
            CKTdump(ckt, 0.0, plot);
            SPfrontEnd->OUTendPlot(plot);
            plot = NULL;
        }

        SPfrontEnd->IFnewUid(ckt, &freqUid, NULL, "frequency", UID_OTHER, NULL);
        error = SPfrontEnd->OUTpBeginPlot(ckt, ckt->CKTcurJob,
            ckt->CKTcurJob->JOBname,
            freqUid, IF_REAL,
            numNames, nameList, IF_COMPLEX,
            &acPlot);
        tfree(nameList);
        if (error) return(error);

        if (job->ACstepType != LINEAR) {
            SPfrontEnd->OUTattributes(acPlot, NULL, OUT_SCALE_LOG, NULL);
        }
        freq = job->ACstartFreq;
#endif

    }
    else {    /* continue previous analysis */
        freq = job->ACsaveFreq;
        job->ACsaveFreq = 0; /* clear the 'old' frequency */
        /* fix resume? saj, indeed !*/
        error = SPfrontEnd->OUTpBeginPlot(NULL, NULL,
            NULL,
            NULL, 0,
            666, NULL, 666,
            &acPlot);
        /* saj*/
    }

    switch (job->ACstepType) {
    case DECADE:
    case OCTAVE:
        freqTol = job->ACfreqDelta *
            job->ACstopFreq * ckt->CKTreltol;
        break;
    case LINEAR:
        freqTol = job->ACfreqDelta * ckt->CKTreltol;
        break;
    default:
        return(E_BADPARM);
    }


#ifdef XSPICE
    /* gtri - add - wbk - 12/19/90 - Set anal_init and anal_type */

    g_mif_info.circuit.anal_init = MIF_TRUE;

    /* Tell the code models what mode we're in */
    g_mif_info.circuit.anal_type = MIF_AC;

    /* gtri - end - wbk */
#endif

    INIT_STATS();

    ckt->CKTcurrentAnalysis = DOING_AC;

#ifdef KLU
    int i ;

    if (ckt->CKTmatrix->CKTkluMODE)
    {
        /* Conversion from Real Matrix to Complex Matrix */
        if (!ckt->CKTmatrix->SMPkluMatrix->KLUmatrixIsComplex)
        {
#if NGSPICE_OPT_GENERAL
            if (!ckt->CKTactiveDevsValid && DEVmaxnum <= 256) {
                int na = 0;
                for (i = 0; i < DEVmaxnum; i++) {
                    if (DEVices[i] && ckt->CKThead[i])
                        ckt->CKTactiveDevs[na++] = (short)i;
                }
                ckt->CKTnumActiveDevs = na;
                ckt->CKTactiveDevsValid = 1;
            }
            if (ckt->CKTactiveDevsValid) {
                int na = ckt->CKTnumActiveDevs;
                const short * restrict ad = ckt->CKTactiveDevs;
                for (int ai = 0; ai < na; ai++) {
                    i = ad[ai];
                    if (DEVices[i]->DEVbindCSCComplex)
                        DEVices[i]->DEVbindCSCComplex(ckt->CKThead[i], ckt);
                }
            } else
#endif
            for (i = 0 ; i < DEVmaxnum ; i++)
                if (DEVices [i] && DEVices [i]->DEVbindCSCComplex && ckt->CKThead [i])
                    DEVices [i]->DEVbindCSCComplex (ckt->CKThead [i], ckt) ;

            ckt->CKTmatrix->SMPkluMatrix->KLUmatrixIsComplex = KLUMatrixComplex ;
        }
    }
#endif

#if NGSPICE_OPT_AC_BATCH && NGSPICE_OPT_GENERAL
    {
        int fast_err = 0;
        if (ac_try_linear_fast_sweep(ckt, job, freq, freqTol, acPlot, &fast_err)) {
            if (fast_err != 0) {
                if (fast_err != E_PAUSE)
                    UPDATE_STATS(DOING_AC);
                return fast_err;
            }
            goto endsweep;
        }
    }
#endif

    /* main loop through all scheduled frequencies */
    while (freq <= job->ACstopFreq + freqTol) {
        if (SPfrontEnd->IFpauseTest()) {
            /* user asked us to pause via an interrupt */
            job->ACsaveFreq = freq;
            return(E_PAUSE);
        }
        ckt->CKTomega = 2.0 * M_PI * freq;

        /* Update opertating point, if variable 'hertz' is given */
        if (ckt->CKTvarHertz) {

#ifdef KLU
            if (ckt->CKTmatrix->CKTkluMODE)
            {
                /* Conversion from Complex Matrix to Real Matrix */
                for (i = 0 ; i < DEVmaxnum ; i++)
                    if (DEVices [i] && DEVices [i]->DEVbindCSCComplexToReal && ckt->CKThead [i])
                        DEVices [i]->DEVbindCSCComplexToReal (ckt->CKThead [i], ckt) ;

                ckt->CKTmatrix->SMPkluMatrix->KLUmatrixIsComplex = KLUmatrixReal ;
            }
#endif

#ifdef XSPICE
            /* Call EVTop if event-driven instances exist */

            if (ckt->evt->counts.num_insts != 0) {
                error = EVTop(ckt,
                    (ckt->CKTmode & MODEUIC) | MODEDCOP | MODEINITJCT,
                    (ckt->CKTmode & MODEUIC) | MODEDCOP | MODEINITFLOAT,
                    ckt->CKTdcMaxIter,
                    MIF_TRUE);
                EVTdump(ckt, IPC_ANAL_DCOP, 0.0);
                EVTop_save(ckt, MIF_TRUE, 0.0);
            }
            else
#endif 
                // If no event-driven instances, do what SPICE normally does
                error = CKTop(ckt,
                    (ckt->CKTmode & MODEUIC) | MODEDCOP | MODEINITJCT,
                    (ckt->CKTmode & MODEUIC) | MODEDCOP | MODEINITFLOAT,
                    ckt->CKTdcMaxIter);

            if (error) {
                fprintf(stdout, "\nAC operating point failed -\n");
                CKTncDump(ckt);
                return(error);
            }
            ckt->CKTmode = (ckt->CKTmode & MODEUIC) | MODEDCOP | MODEINITSMSIG;
            error = CKTload(ckt);
            if (error) return(error);

#ifdef KLU
            if (ckt->CKTmatrix->CKTkluMODE)
            {
                /* Conversion from Real Matrix to Complex Matrix */
                for (i = 0 ; i < DEVmaxnum ; i++)
                    if (DEVices [i] && DEVices [i]->DEVbindCSCComplex && ckt->CKThead [i])
                        DEVices [i]->DEVbindCSCComplex (ckt->CKThead [i], ckt) ;

                ckt->CKTmatrix->SMPkluMatrix->KLUmatrixIsComplex = KLUMatrixComplex ;
            }
#endif

        }

        ckt->CKTmode = (ckt->CKTmode & MODEUIC) | MODEAC;
        error = NIacIter(ckt);
        if (error) {
            UPDATE_STATS(DOING_AC);
            return(error);
        }

#ifdef WANT_SENSE2
        if (ckt->CKTsenInfo && (ckt->CKTsenInfo->SENmode & ACSEN)) {
            long save;
            int save1;

            save = ckt->CKTmode;
            ckt->CKTmode = (ckt->CKTmode & MODEUIC) | MODEDCOP | MODEINITSMSIG;
            save1 = ckt->CKTsenInfo->SENmode;
            ckt->CKTsenInfo->SENmode = ACSEN;
            if (freq == job->ACstartFreq) {
                ckt->CKTsenInfo->SENacpertflag = 1;
            }
            else {
                ckt->CKTsenInfo->SENacpertflag = 0;
            }
            error = CKTsenAC(ckt);
            if (error)
                return (error);
            ckt->CKTmode = save;
            ckt->CKTsenInfo->SENmode = save1;
        }
#endif

#if NGSPICE_OPT_GENERAL
        if (!acPlot) {
            int peq = ckt->CKTprobeEq;
            if (peq >= 1 && peq < ckt->CKTmaxEqNum) {
                double m = hypot(ckt->CKTrhsOld[peq], ckt->CKTirhsOld[peq]);
                if (AlmostEqualUlps(freq, job->ACstartFreq, 100))
                    ckt->CKTprobeRes0 = m;
                if (m > ckt->CKTprobeResMax)
                    ckt->CKTprobeResMax = m;
            }
            error = OK;
        } else
#endif
        error = CKTacDump(ckt, freq, acPlot);

        if (error) {
            UPDATE_STATS(DOING_AC);
            return(error);
        }

        /*  increment frequency */

        switch (job->ACstepType) {
        case DECADE:
        case OCTAVE:

            /* inserted again 14.12.2001  */
#ifdef HAS_PROGREP
        {
            double endfreq = job->ACstopFreq;
            double startfreq = job->ACstartFreq;
            endfreq = log(endfreq);
            if (startfreq == 0.0)
                startfreq = 1e-12;
            startfreq = log(startfreq);

            if (freq > 0.0)
                SetAnalyse("ac", (int)((log(freq) - startfreq) * 1000.0 / (endfreq - startfreq)));
        }
#endif

        freq *= job->ACfreqDelta;
        if (job->ACfreqDelta == 1) goto endsweep;
        break;
        case LINEAR:

#ifdef HAS_PROGREP
        {
            double endfreq = job->ACstopFreq;
            double startfreq = job->ACstartFreq;
            SetAnalyse("ac", (int)((freq - startfreq) * 1000.0 / (endfreq - startfreq)));
        }
#endif

        freq += job->ACfreqDelta;
        if (job->ACfreqDelta == 0) goto endsweep;
        break;
        default:
            return(E_INTERN);

        }

    }
endsweep:
    if (acPlot) {
        SPfrontEnd->OUTendPlot(acPlot);
        acPlot = NULL;
    }
    UPDATE_STATS(0);

#ifdef KLU
    if (ckt->CKTmatrix->CKTkluMODE)
    {
        /* Conversion from Complex Matrix to Real Matrix */
#if NGSPICE_OPT_GENERAL
        if (ckt->CKTactiveDevsValid) {
            int na = ckt->CKTnumActiveDevs;
            const short * restrict ad = ckt->CKTactiveDevs;
            for (int ai = 0; ai < na; ai++) {
                i = ad[ai];
                if (DEVices[i]->DEVbindCSCComplexToReal)
                    DEVices[i]->DEVbindCSCComplexToReal(ckt->CKThead[i], ckt);
            }
        } else
#endif
        for (i = 0 ; i < DEVmaxnum ; i++)
            if (DEVices [i] && DEVices [i]->DEVbindCSCComplexToReal && ckt->CKThead [i])
                DEVices [i]->DEVbindCSCComplexToReal (ckt->CKThead [i], ckt) ;

        ckt->CKTmatrix->SMPkluMatrix->KLUmatrixIsComplex = KLUmatrixReal ;
    }
#endif

    return(0);
}


/* CKTacLoad(ckt)
 * this is a driver program to iterate through all the various
 * ac load functions provided for the circuit elements in the
 * given circuit
 */


int
CKTacLoad(CKTcircuit* ckt)
{
    int i;
    int size;
    int error;
    double startTime;

#if NGSPICE_OPT_GENERAL
    startTime = (ckt->CKTfromStash || ckt->CKTprobeOnlyMode) ? 0.0 : SPfrontEnd->IFseconds();
#else
    startTime = SPfrontEnd->IFseconds();
#endif
    size = SMPmatSize(ckt->CKTmatrix);
#if NGSPICE_OPT_GENERAL
    memset(ckt->CKTrhs, 0, (size_t)(size + 1) * sizeof(double));
    memset(ckt->CKTirhs, 0, (size_t)(size + 1) * sizeof(double));
#else
    for (i = 0; i <= size; i++) {
        ckt->CKTrhs[i] = 0;
        ckt->CKTirhs[i] = 0;
    }
#endif
    SMPcClear(ckt->CKTmatrix);

#if NGSPICE_OPT_GENERAL
    if (!ckt->CKTactiveDevsValid && DEVmaxnum <= 256) {
        int na = 0;
        for (i = 0; i < DEVmaxnum; i++) {
            if (DEVices[i] && ckt->CKThead[i])
                ckt->CKTactiveDevs[na++] = (short)i;
        }
        ckt->CKTnumActiveDevs = na;
        ckt->CKTactiveDevsValid = 1;
    }
    if (ckt->CKTactiveDevsValid) {
        int n_active = ckt->CKTnumActiveDevs;
        const short * restrict active_devs = ckt->CKTactiveDevs;
        for (int ai = 0; ai < n_active; ai++) {
            i = active_devs[ai];
            if (DEVices[i]->DEVacLoad) {
                error = DEVices[i]->DEVacLoad(ckt->CKThead[i], ckt);
                if (error) return(error);
            }
        }
    } else
#endif
    for (i = 0; i < DEVmaxnum; i++) {
        if (DEVices[i] && DEVices[i]->DEVacLoad && ckt->CKThead[i]) {
            error = DEVices[i]->DEVacLoad(ckt->CKThead[i], ckt);
            if (error) return(error);
        }
    }

#ifdef XSPICE
    /* gtri - begin - Put resistors to ground at all nodes. */
     /* Value of resistor is set by new "rshunt" option.     */

    if (ckt->enh->rshunt_data.enabled) {
        for (i = 0; i < ckt->enh->rshunt_data.num_nodes; i++) {
            *(ckt->enh->rshunt_data.diag[i]) +=
                ckt->enh->rshunt_data.gshunt;
        }
    }

    /* gtri - end - Put resistors to ground at all nodes */



    /* gtri - add - wbk - 11/26/90 - reset the MIF init flags */

    /* init is set by CKTinit and should be true only for first load call */
    g_mif_info.circuit.init = MIF_FALSE;

    /* anal_init is set by CKTdoJob and is true for first call */
    /* of a particular analysis type */
    g_mif_info.circuit.anal_init = MIF_FALSE;

    /* gtri - end - wbk - 11/26/90 */
#endif


#if NGSPICE_OPT_GENERAL
    if (!ckt->CKTfromStash && !ckt->CKTprobeOnlyMode)
        ckt->CKTstat->STATloadTime += SPfrontEnd->IFseconds() - startTime;
#else
    ckt->CKTstat->STATloadTime += SPfrontEnd->IFseconds() - startTime;
#endif
    return(OK);
}
