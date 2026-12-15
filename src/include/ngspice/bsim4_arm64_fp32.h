/*
 * 4-wide Single-Precision (ARM64 NEON float32x4_t, B4A_W=4) BSIM4v4.5/v4.6
 * Fast RHS-Only Evaluator for Modified-Newton (Chord) & exp_fast transient modes.
 *
 * Architecture:
 * - Terminal voltage differences (vds, vgs, vbs, vbd, vgd, vgb) and forward/reverse
 *   mode selection are computed in exact IEEE-754 fp64 before narrowing to float32x4_t.
 * - Core BSIM4v5/v6 DC I-V (values only, zero Jacobian partial derivatives) and
 *   capMod=2 C-V (terminal charges only, zero C_ij partial derivatives) evaluate
 *   4 MOSFETs simultaneously in single 128-bit NEON float32x4_t registers using:
 *     * Compact 64B-aligned FP32 parameter & junction structs (~50% L1/L2 footprint)
 *     * Fast full-24-bit NEON reciprocal/rsqrt NR + hardware vdivq_f32/vsqrtq_f32
 *     * Table-free <=1 ULP vf4_exp & vf4_log + cancellation-free vf4_expm1_clamped
 *       and vf4_log1p_pos + algebraically rationalized sqrt-difference formulas
 * - Device outputs (cdrain, diode currents, Isub, GIDL/GISL, charges, Vth, and
 *   optional convTest slope terms) widen back to exact fp64 BEFORE:
 *     * Exact fp64 gmin leakage addition (cbs/cbd)
 *     * Gear-3 / Gear-2 / Trap-2 / BE NIintegrate into CKTstate0 & l2->base_cq*
 *     * Exact -F_mos KCL residual assembly (out_rd, out_rg_pos, out_rb, out_rs)
 *     * Stationary cache re-anchoring (l2->mdc_rhs*, l2->q_lin_*) or convTest slope update.
 * - Compiled ONCE in b4v6ld.c (#ifdef B4_APPLE_DEFINE_KERNEL) and linked by b4v5ld.c.
 */
#ifndef NGSPICE_BSIM4_ARM64_FP32_H
#define NGSPICE_BSIM4_ARM64_FP32_H

#include "ngspice/bsim4_apple_core.h"

#if NGSPICE_OPT_BSIM4_FP32 && NGSPICE_OPT_SIMD && ARCH_HAS_NEON

/* fp32-safe BSIM4 physical/threshold constants (normal range [1.18e-38, 3.40e38]) */
#define B4F_MAX_EXP        5.8346174e14f
#define B4F_MIN_EXP        1.7139084e-15f
#define B4F_EXP_THRESHOLD  34.0f
#define B4F_SCE_EXP_TH     18.0f          /* exp(-18) = 1.52e-8 < 0.5 ULP of Vth; T4^2 <= 1.8e31 */
#define B4F_SCE_TH_HI      1.5229980e-08f /* 1 / (exp(18) - 2) */
#define B4F_LOG1P_MIN_EXP  1.7139084e-15f
#define B4F_EPSSI          1.03594e-10f
#define B4F_INV_EPSSI      9.6530687e+09f
#define B4F_POS_FLOOR      1.0e-30f
#define B4F_DELTA_1        0.02f
#define B4F_DELTA_3        0.02f
#define B4F_DELTA_4        0.02f

/* ========================================================================= */
/* 1. 4-wide ARM64 NEON FP32 Primitives (vf4 = float32x4_t, vm4 = uint32x4_t)*/
/* ========================================================================= */

typedef float32x4_t vf4;
typedef uint32x4_t  vm4;

_Static_assert(sizeof(vf4) == 16 && sizeof(vm4) == 16,
               "vf4/vm4 must be 128-bit 4x32-bit NEON vectors");

static inline vf4  vf4_set1(float x)              { return vdupq_n_f32(x); }
static inline vf4  vf4_load(const float *p)       { return vld1q_f32(p); }
static inline void vf4_store(float *p, vf4 v)     { vst1q_f32(p, v); }
static inline vf4  vf4_abs(vf4 x)                 { return vabsq_f32(x); }
static inline vf4  vf4_min(vf4 a, vf4 b)          { return vminnmq_f32(a, b); }
static inline vf4  vf4_max(vf4 a, vf4 b)          { return vmaxnmq_f32(a, b); }
static inline vm4  vf4_gt(vf4 a, vf4 b)           { return vcgtq_f32(a, b); }
static inline vm4  vf4_ge(vf4 a, vf4 b)           { return vcgeq_f32(a, b); }
static inline vm4  vf4_lt(vf4 a, vf4 b)           { return vcltq_f32(a, b); }
static inline vm4  vf4_le(vf4 a, vf4 b)           { return vcleq_f32(a, b); }
static inline vm4  vf4_eq(vf4 a, vf4 b)           { return vceqq_f32(a, b); }
static inline vf4  vf4_sel(vm4 m, vf4 t, vf4 f)   { return vbslq_f32(m, t, f); }
static inline int  vf4_any(vm4 m)                 { return vmaxvq_u32(m) != 0u; }
static inline int  vf4_all(vm4 m)                 { return vminvq_u32(m) != 0u; }

static inline vf4 vf4_from_d4(const double d[4]) {
    return vcombine_f32(vcvt_f32_f64(vld1q_f64(d)),
                        vcvt_f32_f64(vld1q_f64(d + 2)));
}

static inline void vf4_to_d4(vf4 v, double out[4]) {
    vst1q_f64(out,     vcvt_f64_f32(vget_low_f32(v)));
    vst1q_f64(out + 2, vcvt_f64_f32(vget_high_f32(v)));
}

/* Full 24-bit IEEE binary32 reciprocal via vrecpeq_f32 + 2 Newton steps */
static inline vf4 vf4_rcp(vf4 d) {
    vf4 r = vrecpeq_f32(d);
    r = vmulq_f32(r, vrecpsq_f32(d, r));
    r = vmulq_f32(r, vrecpsq_f32(d, r));
    return r;
}

static inline vf4 vf4_div(vf4 a, vf4 b) {
    return vdivq_f32(a, b);
}

static inline vf4 vf4_sqrt(vf4 x) {
    return vsqrtq_f32(x);
}

static inline vf4 vf4_sqrt_nonneg(vf4 x) {
    return vsqrtq_f32(vmaxnmq_f32(x, vdupq_n_f32(0.0f)));
}

/* Full 24-bit IEEE binary32 rsqrt via vrsqrteq_f32 + 2 Newton steps */
static inline vf4 vf4_rsqrt_pos(vf4 x) {
    vf4 y = vrsqrteq_f32(x);
    y = vmulq_f32(y, vrsqrtsq_f32(vmulq_f32(x, y), y));
    y = vmulq_f32(y, vrsqrtsq_f32(vmulq_f32(x, y), y));
    return y;
}

static inline void vf4_sqrt_rsqrt_pos(vf4 x, vf4 * restrict sq_out, vf4 * restrict rsq_out) {
    vf4 rsq = vf4_rsqrt_pos(x);
    *rsq_out = rsq;
    *sq_out  = vmulq_f32(x, rsq);
}

/*
 * Table-free 4-wide NEON fp32 exp(x), <= 1 ULP across [-87.0f, +88.0f].
 * Clamping to [-87.0f, +88.0f] keeps ki in [-126, +127], so (ki + 127) in [1, 254]:
 * zero overflow, zero underflow/subnormals across the entire valid range.
 * Uses exact 16-bit Cody-Waite ln2_hi + ln2_lo + degree-7 Estrin FMA polynomial.
 */
static inline vf4 vf4_exp(vf4 vx) {
    vf4 x = vminnmq_f32(vdupq_n_f32(88.0f),
                        vmaxnmq_f32(vdupq_n_f32(-87.0f), vx));
    const vf4 inv_ln2 = vdupq_n_f32(1.4426950408889634f);
    const vf4 ln2_hi  = vdupq_n_f32(0.693145751953125f);
    const vf4 ln2_lo  = vdupq_n_f32(1.4286067653301870e-06f);

    vf4 n  = vrndnq_f32(vmulq_f32(x, inv_ln2));
    vf4 r  = vfmsq_f32(x, n, ln2_hi);
    r      = vfmsq_f32(r, n, ln2_lo);
    vf4 r2 = vmulq_f32(r, r);

    vf4 p23  = vfmaq_f32(vdupq_n_f32(0.5f), r, vdupq_n_f32(1.0f / 6.0f));
    vf4 p45  = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), r, vdupq_n_f32(1.0f / 120.0f));
    vf4 p67  = vfmaq_f32(vdupq_n_f32(1.0f / 720.0f), r, vdupq_n_f32(1.0f / 5040.0f));
    vf4 q1   = vfmaq_f32(p45, r2, p67);
    vf4 qhi  = vfmaq_f32(p23, r2, q1);
    vf4 tail = vfmaq_f32(r, r2, qhi);
    vf4 poly = vaddq_f32(vdupq_n_f32(1.0f), tail);

    int32x4_t ki       = vcvtq_s32_f32(n);
    int32x4_t exp_bits = vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
    return vmulq_f32(poly, vreinterpretq_f32_s32(exp_bits));
}

static inline vf4 vf4_exp_clamped(vf4 x, float lo, float hi) {
    return vf4_exp(vminnmq_f32(vmaxnmq_f32(x, vdupq_n_f32(lo)), vdupq_n_f32(hi)));
}

/* Cancellation-free exp(clamp(x, lo, hi)) - 1 for diode/tunneling/junction currents */
static inline vf4 vf4_expm1_clamped(vf4 vx, float lo, float hi) {
    vf4 x = vminnmq_f32(vmaxnmq_f32(vx, vdupq_n_f32(lo)), vdupq_n_f32(hi));
    vm4 m_sm = vcltq_f32(vabsq_f32(x), vdupq_n_f32(0.15f));
    vf4 p = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), x, vdupq_n_f32(1.0f / 720.0f));
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), x, p);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), x, p);
    p = vfmaq_f32(vdupq_n_f32(0.5f), x, p);
    vf4 sm = vmulq_f32(x, vfmaq_f32(vdupq_n_f32(1.0f), x, p));
    if (vf4_all(m_sm))
        return sm;
    return vbslq_f32(m_sm, sm, vsubq_f32(vf4_exp(x), vdupq_n_f32(1.0f)));
}

/*
 * Table-free, division-free 4-wide NEON fp32 log(x), <= 1 ULP across [1e-37f, 3e38f].
 * Reduces x = 2^e * m with m in [2/3, 4/3) via integer bias 0x3F2AAAAB so
 * f = m - 1 in [-1/3, 1/3) is exact (Sterbenz), then evaluates f + f^2 * P_8(f)
 * with Estrin FMA + Cody-Waite e * (ln2_hi + ln2_lo).
 */
static inline vf4 vf4_log(vf4 vx) {
    const uint32x4_t off       = vdupq_n_u32(0x3F2AAAABu); /* 2/3 */
    const uint32x4_t mant_mask = vdupq_n_u32(0x007FFFFFu);

    uint32x4_t ux  = vreinterpretq_u32_f32(vx);
    uint32x4_t tmp = vsubq_u32(ux, off);
    int32x4_t  ki  = vshrq_n_s32(vreinterpretq_s32_u32(tmp), 23);
    vf4 e = vcvtq_f32_s32(ki);
    vf4 m = vreinterpretq_f32_u32(vaddq_u32(vandq_u32(tmp, mant_mask), off));

    vf4 f  = vsubq_f32(m, vdupq_n_f32(1.0f));
    vf4 f2 = vmulq_f32(f, f);
    vf4 f4 = vmulq_f32(f2, f2);

    vf4 p23 = vfmaq_f32(vdupq_n_f32(-5.000000000e-01f), f, vdupq_n_f32( 3.333327262e-01f));
    vf4 p45 = vfmaq_f32(vdupq_n_f32(-2.499994419e-01f), f, vdupq_n_f32( 2.000723398e-01f));
    vf4 p67 = vfmaq_f32(vdupq_n_f32(-1.667331626e-01f), f, vdupq_n_f32( 1.405581266e-01f));
    vf4 p89 = vfmaq_f32(vdupq_n_f32(-1.228872158e-01f), f, vdupq_n_f32( 1.374830912e-01f));
    vf4 p8A = vfmaq_f32(p89, f2, vdupq_n_f32(-1.242220071e-01f));

    vf4 q0   = vfmaq_f32(p23, f2, p45);
    vf4 q1   = vfmaq_f32(p67, f2, p8A);
    vf4 poly = vfmaq_f32(q0, f4, q1);

    const vf4 ln2_hi = vdupq_n_f32(0.693145751953125f);
    const vf4 ln2_lo = vdupq_n_f32(1.4286067653301870e-06f);
    vf4 ln_m = vfmaq_f32(f, f2, poly);
    vf4 t    = vfmaq_f32(ln_m, e, ln2_lo);
    return vfmaq_f32(t, e, ln2_hi);
}

static inline vf4 vf4_log_pos(vf4 x) {
    return vf4_log(vmaxnmq_f32(x, vdupq_n_f32(B4F_POS_FLOOR)));
}

/*
 * Cancellation-free log(1 + ex) for ex >= 0 in fp32:
 * preserves full 24-bit relative accuracy across subthreshold (1e-16 <= ex <= 4e-3)
 * and uses Kahan compensation ((u - 1) - ex) / u for ex >= 4e-3.
 */
static inline vf4 vf4_log1p_pos(vf4 ex) {
    vm4 m_sm = vcltq_f32(ex, vdupq_n_f32(4.0e-3f));
    vf4 p  = vfmsq_f32(vdupq_n_f32(0.5f), ex, vdupq_n_f32(1.0f / 3.0f));
    vf4 sm = vmulq_f32(ex, vfmsq_f32(vdupq_n_f32(1.0f), ex, p));
    if (vf4_all(m_sm))
        return sm;
    vf4 one = vdupq_n_f32(1.0f);
    vf4 u   = vaddq_f32(one, ex);
    vf4 lg  = vsubq_f32(vf4_log_pos(u), vdivq_f32(vsubq_f32(vsubq_f32(u, one), ex), u));
    return vbslq_f32(m_sm, sm, lg);
}

/* ========================================================================= */
/* 2. Compact 64B-Aligned FP32 Parameter & Junction Structs (~50% footprint) */
/* ========================================================================= */

static inline float b4f_clamp_d2f(double x) {
    if (x >  1.0e35) return  1.0e35f;
    if (x < -1.0e35) return -1.0e35f;
    return (float)x;
}

typedef struct __attribute__((aligned(64))) {
    /* Core / Vth / SCE / DIBL / n / Pocket */
    float vfb_plus_phi;
    float vfbzb;
    float vbsc;
    float phi;
    float phi_095;
    float sqrtPhi;
    float vtm;
    float inv_vtm;
    float invCoxe;
    float coxp;
    float toxe;
    float invToxe;
    float inv_tox_ctm;
    float inv_2e8_toxp;
    float link_ctm;
    float leff;
    float invLeff;
    float weff;
    float CoxWL_ov_coxe;
    float ados1p9;
    float bdos0p7;

    /* Diode */
    float invNvtms;
    float invNvtmd;

    /* Vth / SCE / DIBL / n / Pocket */
    float xdep0OverSqrtPhi;
    float inv_xdep0OverSqrtPhi;
    float factor1;
    float dvt0_V0;
    float dvt1_leff;
    float dvt2;
    float dvt0w_V0;
    float dvt1w_weff_leff;
    float dvt2w;
    float k1ox;
    float inv_k1ox;
    float k1ox_lpeb;
    float k2ox_m_k3b;
    float vth_const_T1;
    float vth_vb_coeff;
    float eta0;
    float etab;
    float theta0vb0;
    float nfactor_epssi;
    float cit;
    float cdsc;
    float cdscb;
    float cdscd;
    float dvtp0;
    float dvtp1;

    /* Poly depletion / Vgsteff */
    float invPolyT1;
    float mstar;
    float voffcbn;
    float coxe_ov_cdep0;

    /* Weff / Rds / Abulk */
    float dwg;
    float dwb;
    float prwg;
    float prwb;
    float rds0_half;
    float rdswmin;
    float xj;
    float a0;
    float b0_ov_wb1;
    float ags_a0;
    float keta;
    float abulkCVfactor;

    /* Mobility / Saturation / CLM / DIBL / DITS / SCBE / Isub */
    float ua;
    float ub;
    float uc;
    float ud;
    float u0temp;
    float inv_u0temp;
    float vsattemp;
    float vsattemp_coxe;
    float a1;
    float a2;
    float inv_a2;
    float delta;
    float lambda;
    float litl;
    float fprout_sqrtLeff;
    float pvag;
    float inv_pclm_litl;
    float inv_thetaRout;
    float pdiblb;
    float inv_pdits;
    float pditsd;
    float pditsl_term;
    float pscbe1_litl;
    float inv_pscbe2;
    float alpha_ov_leff;
    float beta0;
    float inv_vtl_tfactor;
    float vtfbphi2;

    /* GIDL / GISL */
    float inv_3toxe;
    float agidl_weffCJ;
    float bgidl;
    float cgidl;
    float egidl;
    float agisl_weffCJ;
    float bgisl;
    float cgisl;
    float egisl;

    /* C-V (capMod == 2) & Overlap */
    float noff;
    float voffcv;
    float acde;
    float ldeb;
    float T0_dp;
    float inv_Den_dp;
    float cgdo_tot;
    float cgso_tot;
    float cgbo;
    float weffCV_cgdl;
    float half_ckappad;
    float inv_ckappad;
    float weffCV_cgsl;
    float half_ckappas;
    float inv_ckappas;

    /* Junction C-V */
    float invPhiBS, invPhiBSWS, invPhiBSWGS;
    float invPhiBD, invPhiBSWD, invPhiBSWGD;
    float phi_inv1m_bs, phi_inv1m_bssw, phi_inv1m_bsswg;
    float phi_inv1m_bd, phi_inv1m_bdsw, phi_inv1m_bdswg;
    float MJS, MJSWS, MJSWGS;
    float MJD, MJSWD, MJSWGD;

    /* Multi-finger & Trap-Assisted Tunneling */
    float nf;
    float invNvtmrs_s, invNvtmrs_d;
    float invNvtmrssw_s, invNvtmrssw_d;
    float invNvtmrsswg_s, invNvtmrsswg_d;
    float vtss, vtsd, vtssws, vtsswd, vtsswgs, vtsswgd;

    /* Scalar feature flags (branch-free skipping for inactive BSIM4 features) */
    uint8_t f_ngate_valid;
    uint8_t f_dvt0w;
    uint8_t f_dvtp0;
    uint8_t f_fprout;
    uint8_t f_pclm;
    uint8_t f_thetaRout;
    uint8_t f_pdits;
    uint8_t f_pscbe;
    uint8_t f_isub;
    uint8_t f_vtl;
    uint8_t f_lambda;
    uint8_t f_gidl_en;
    uint8_t f_gisl_en;
    uint8_t f_mjs_half;
    uint8_t f_mjsws_half;
    uint8_t f_mjswgs_half;
    uint8_t f_mjd_half;
    uint8_t f_mjswd_half;
    uint8_t f_mjswgd_half;
    uint8_t f_k1ox_zero;
    uint8_t f_vfbzb_le0;
    uint8_t f_nf_ne1;
    uint8_t f_has_a1;
    uint8_t f_cdsc_bd;
    uint8_t f_pvag;
    uint8_t f_pdiblb;
    uint8_t f_pditsd;
    uint8_t is_v6;
    uint8_t has_ud;
    uint8_t xpart_mode;
    uint8_t has_trap_tunnel;
} BSIM4Arm64PParamF32;

/* Hot diode + junction cap fields packed into first 64B cache line;
 * rare high-forward-bias & trap-tunneling fields in second 64B cache line.
 * Total 128B = 1 Apple Silicon cache line (vs 192B = 2 lines for FP64). */
typedef struct __attribute__((aligned(64))) {
    float SourceSatCurrent;
    float DrainSatCurrent;
    float vjsmFwd;
    float vjdmFwd;
    float jctS_sum;
    float jctD_sum;
    float jctS_lin;
    float jctD_lin;
    float czbs;
    float czbssw;
    float czbsswg;
    float czbd;
    float czbdsw;
    float czbdswg;
    uint16_t flags;
    uint16_t _pad0;
    float IVjsmFwd;
    float IVjdmFwd;
    float SjctRevSat;
    float DjctRevSat;
    float SswRevSat;
    float DswRevSat;
    float SswgRevSat;
    float DswgRevSat;
} BSIM4Arm64JctF32;

static inline void
bsim4_arm64_pack_pp_f32(BSIM4Arm64PParamF32 *dst, const BSIM4ApplePParam *src)
{
    memset(dst, 0, sizeof(*dst));

    dst->vfb_plus_phi   = b4f_clamp_d2f(src->vfb_plus_phi);
    dst->vfbzb          = b4f_clamp_d2f(src->vfbzb);
    dst->vbsc           = b4f_clamp_d2f(src->vbsc);
    dst->phi            = b4f_clamp_d2f(src->phi);
    dst->phi_095        = b4f_clamp_d2f(src->phi_095);
    dst->sqrtPhi        = b4f_clamp_d2f(src->sqrtPhi);
    dst->vtm            = b4f_clamp_d2f(src->vtm);
    dst->inv_vtm        = b4f_clamp_d2f((src->vtm != 0.0) ? (1.0 / src->vtm) : 0.0);
    dst->invCoxe        = b4f_clamp_d2f(src->invCoxe);
    dst->coxp           = b4f_clamp_d2f(src->coxp);
    dst->toxe           = b4f_clamp_d2f(src->toxe);
    dst->invToxe        = b4f_clamp_d2f(src->invToxe);
    dst->inv_tox_ctm    = b4f_clamp_d2f(src->inv_tox_ctm);
    dst->inv_2e8_toxp   = b4f_clamp_d2f(src->inv_2e8_toxp);
    dst->link_ctm       = b4f_clamp_d2f(src->link_ctm);
    dst->leff           = b4f_clamp_d2f(src->leff);
    dst->invLeff        = b4f_clamp_d2f(src->invLeff);
    dst->weff           = b4f_clamp_d2f(src->weff);
    dst->CoxWL_ov_coxe  = b4f_clamp_d2f(src->CoxWL_ov_coxe);
    dst->ados1p9        = b4f_clamp_d2f(src->ados1p9);
    dst->bdos0p7        = b4f_clamp_d2f(src->bdos0p7);

    dst->invNvtms       = b4f_clamp_d2f(src->invNvtms);
    dst->invNvtmd       = b4f_clamp_d2f(src->invNvtmd);

    dst->xdep0OverSqrtPhi     = b4f_clamp_d2f(src->xdep0OverSqrtPhi);
    dst->inv_xdep0OverSqrtPhi = b4f_clamp_d2f((src->xdep0OverSqrtPhi != 0.0) ? (1.0 / src->xdep0OverSqrtPhi) : 0.0);
    dst->factor1              = b4f_clamp_d2f(src->factor1);
    dst->dvt0_V0              = b4f_clamp_d2f(src->dvt0 * src->V0);
    dst->dvt1_leff            = b4f_clamp_d2f(src->dvt1_leff);
    dst->dvt2                 = b4f_clamp_d2f(src->dvt2);
    dst->dvt0w_V0             = b4f_clamp_d2f(src->dvt0w * src->V0);
    dst->dvt1w_weff_leff      = b4f_clamp_d2f(src->dvt1w_weff_leff);
    dst->dvt2w                = b4f_clamp_d2f(src->dvt2w);
    dst->k1ox                 = b4f_clamp_d2f(src->k1ox);
    dst->inv_k1ox             = b4f_clamp_d2f(src->f_k1ox_zero ? 0.0 : (1.0 / src->k1ox));
    dst->k1ox_lpeb            = b4f_clamp_d2f(src->k1ox * src->lpebFactor);
    dst->k2ox_m_k3b           = b4f_clamp_d2f(src->k2ox - src->k3b * src->vthNarrowW);
    dst->vth_const_T1         = b4f_clamp_d2f(src->vth_const_T1);
    dst->vth_vb_coeff         = b4f_clamp_d2f(-src->k2ox + src->k3b * src->vthNarrowW + src->kt2_TempRatio);
    dst->eta0                 = b4f_clamp_d2f(src->eta0);
    dst->etab                 = b4f_clamp_d2f(src->etab);
    dst->theta0vb0            = b4f_clamp_d2f(src->theta0vb0);
    dst->nfactor_epssi        = b4f_clamp_d2f(src->nfactor * B4V_EPSSI);
    dst->cit                  = b4f_clamp_d2f(src->cit);
    dst->cdsc                 = b4f_clamp_d2f(src->cdsc);
    dst->cdscb                = b4f_clamp_d2f(src->cdscb);
    dst->cdscd                = b4f_clamp_d2f(src->cdscd);
    dst->dvtp0                = b4f_clamp_d2f(src->dvtp0);
    dst->dvtp1                = b4f_clamp_d2f(src->dvtp1);

    dst->invPolyT1      = b4f_clamp_d2f((src->f_ngate_valid && src->polyT1 != 0.0) ? (1.0 / src->polyT1) : 0.0);
    dst->mstar          = b4f_clamp_d2f(src->mstar);
    dst->voffcbn        = b4f_clamp_d2f(src->voffcbn);
    dst->coxe_ov_cdep0  = b4f_clamp_d2f(src->coxe_ov_cdep0);

    dst->dwg            = b4f_clamp_d2f(src->dwg);
    dst->dwb            = b4f_clamp_d2f(src->dwb);
    dst->prwg           = b4f_clamp_d2f(src->prwg);
    dst->prwb           = b4f_clamp_d2f(src->prwb);
    dst->rds0_half      = b4f_clamp_d2f(src->rds0_half);
    dst->rdswmin        = b4f_clamp_d2f(src->rdswmin);
    dst->xj             = b4f_clamp_d2f(src->xj);
    dst->a0             = b4f_clamp_d2f(src->a0);
    dst->b0_ov_wb1      = b4f_clamp_d2f(src->b0_ov_wb1);
    dst->ags_a0         = b4f_clamp_d2f(src->ags_a0);
    dst->keta           = b4f_clamp_d2f(src->keta);
    dst->abulkCVfactor  = b4f_clamp_d2f(src->abulkCVfactor);

    dst->ua             = b4f_clamp_d2f(src->ua);
    dst->ub             = b4f_clamp_d2f(src->ub);
    dst->uc             = b4f_clamp_d2f(src->uc);
    dst->ud             = b4f_clamp_d2f(src->ud);
    dst->u0temp         = b4f_clamp_d2f(src->u0temp);
    dst->inv_u0temp     = b4f_clamp_d2f((src->u0temp != 0.0) ? (1.0 / src->u0temp) : 0.0);
    dst->vsattemp       = b4f_clamp_d2f(src->vsattemp);
    dst->vsattemp_coxe  = b4f_clamp_d2f(src->vsattemp * src->coxe);
    dst->a1             = b4f_clamp_d2f(src->a1);
    dst->a2             = b4f_clamp_d2f(src->a2);
    dst->inv_a2         = b4f_clamp_d2f((src->a2 != 0.0) ? (1.0 / src->a2) : 1.0);
    dst->delta          = b4f_clamp_d2f(src->delta);
    dst->lambda         = b4f_clamp_d2f(src->lambda);
    dst->litl           = b4f_clamp_d2f(src->litl);
    dst->fprout_sqrtLeff= b4f_clamp_d2f(src->fprout * src->sqrtLeff);
    dst->pvag           = b4f_clamp_d2f(src->pvag);
    dst->inv_pclm_litl  = b4f_clamp_d2f(src->inv_pclm_litl);
    dst->inv_thetaRout  = b4f_clamp_d2f(src->inv_thetaRout);
    dst->pdiblb         = b4f_clamp_d2f(src->pdiblb);
    dst->inv_pdits      = b4f_clamp_d2f(src->inv_pdits);
    dst->pditsd         = b4f_clamp_d2f(src->pditsd);
    dst->pditsl_term    = b4f_clamp_d2f(src->pditsl_term);
    dst->pscbe1_litl    = b4f_clamp_d2f(src->pscbe1_litl);
    dst->inv_pscbe2     = b4f_clamp_d2f(src->inv_pscbe2);
    dst->alpha_ov_leff  = b4f_clamp_d2f(src->alpha_ov_leff);
    dst->beta0          = b4f_clamp_d2f(src->beta0);
    dst->inv_vtl_tfactor= b4f_clamp_d2f(src->inv_vtl_tfactor);
    dst->vtfbphi2       = b4f_clamp_d2f(src->vtfbphi2);

    dst->inv_3toxe      = b4f_clamp_d2f(src->inv_3toxe);
    dst->agidl_weffCJ   = b4f_clamp_d2f(src->agidl_weffCJ);
    dst->bgidl          = b4f_clamp_d2f(src->bgidl);
    dst->cgidl          = b4f_clamp_d2f(src->cgidl);
    dst->egidl          = b4f_clamp_d2f(src->egidl);
    dst->agisl_weffCJ   = b4f_clamp_d2f(src->agisl_weffCJ);
    dst->bgisl          = b4f_clamp_d2f(src->bgisl);
    dst->cgisl          = b4f_clamp_d2f(src->cgisl);
    dst->egisl          = b4f_clamp_d2f(src->egisl);

    dst->noff           = b4f_clamp_d2f(src->noff);
    dst->voffcv         = b4f_clamp_d2f(src->voffcv);
    dst->acde           = b4f_clamp_d2f(src->acde);
    dst->ldeb           = b4f_clamp_d2f(src->ldeb);
    {
        double den_dp = src->f_k1ox_le0
            ? (0.25 * src->moin * src->vtm)
            : (src->moin * src->vtm * src->k1ox * src->k1ox);
        double t0_dp = src->f_k1ox_le0
            ? (0.5 * src->sqrtPhi)
            : (src->k1ox * src->sqrtPhi);
        dst->T0_dp      = b4f_clamp_d2f(t0_dp);
        dst->inv_Den_dp = b4f_clamp_d2f((den_dp != 0.0) ? (1.0 / den_dp) : 0.0);
    }
    dst->cgdo_tot       = b4f_clamp_d2f(src->cgdo + src->weffCV_cgdl);
    dst->cgso_tot       = b4f_clamp_d2f(src->cgso + src->weffCV_cgsl);
    dst->cgbo           = b4f_clamp_d2f(src->cgbo);
    dst->weffCV_cgdl    = b4f_clamp_d2f(src->weffCV_cgdl);
    dst->half_ckappad   = b4f_clamp_d2f(0.5 * src->ckappad);
    dst->inv_ckappad    = b4f_clamp_d2f(src->inv_ckappad);
    dst->weffCV_cgsl    = b4f_clamp_d2f(src->weffCV_cgsl);
    dst->half_ckappas   = b4f_clamp_d2f(0.5 * src->ckappas);
    dst->inv_ckappas    = b4f_clamp_d2f(src->inv_ckappas);

    dst->invPhiBS        = b4f_clamp_d2f(src->invPhiBS);
    dst->invPhiBSWS      = b4f_clamp_d2f(src->invPhiBSWS);
    dst->invPhiBSWGS     = b4f_clamp_d2f(src->invPhiBSWGS);
    dst->invPhiBD        = b4f_clamp_d2f(src->invPhiBD);
    dst->invPhiBSWD      = b4f_clamp_d2f(src->invPhiBSWD);
    dst->invPhiBSWGD     = b4f_clamp_d2f(src->invPhiBSWGD);
    dst->phi_inv1m_bs    = b4f_clamp_d2f(src->PhiBS    * src->inv1mMJS);
    dst->phi_inv1m_bssw  = b4f_clamp_d2f(src->PhiBSWS  * src->inv1mMJSWS);
    dst->phi_inv1m_bsswg = b4f_clamp_d2f(src->PhiBSWGS * src->inv1mMJSWGS);
    dst->phi_inv1m_bd    = b4f_clamp_d2f(src->PhiBD    * src->inv1mMJD);
    dst->phi_inv1m_bdsw  = b4f_clamp_d2f(src->PhiBSWD  * src->inv1mMJSWD);
    dst->phi_inv1m_bdswg = b4f_clamp_d2f(src->PhiBSWGD * src->inv1mMJSWGD);
    dst->MJS             = b4f_clamp_d2f(src->MJS);
    dst->MJSWS           = b4f_clamp_d2f(src->MJSWS);
    dst->MJSWGS          = b4f_clamp_d2f(src->MJSWGS);
    dst->MJD             = b4f_clamp_d2f(src->MJD);
    dst->MJSWD           = b4f_clamp_d2f(src->MJSWD);
    dst->MJSWGD          = b4f_clamp_d2f(src->MJSWGD);

    dst->nf              = b4f_clamp_d2f(src->nf);
    dst->invNvtmrs_s     = b4f_clamp_d2f(src->invNvtmrs_s);
    dst->invNvtmrs_d     = b4f_clamp_d2f(src->invNvtmrs_d);
    dst->invNvtmrssw_s   = b4f_clamp_d2f(src->invNvtmrssw_s);
    dst->invNvtmrssw_d   = b4f_clamp_d2f(src->invNvtmrssw_d);
    dst->invNvtmrsswg_s  = b4f_clamp_d2f(src->invNvtmrsswg_s);
    dst->invNvtmrsswg_d  = b4f_clamp_d2f(src->invNvtmrsswg_d);
    dst->vtss            = b4f_clamp_d2f(src->vtss);
    dst->vtsd            = b4f_clamp_d2f(src->vtsd);
    dst->vtssws          = b4f_clamp_d2f(src->vtssws);
    dst->vtsswd          = b4f_clamp_d2f(src->vtsswd);
    dst->vtsswgs         = b4f_clamp_d2f(src->vtsswgs);
    dst->vtsswgd         = b4f_clamp_d2f(src->vtsswgd);

    dst->f_ngate_valid   = src->f_ngate_valid;
    dst->f_dvt0w         = src->f_dvt0w;
    dst->f_dvtp0         = src->f_dvtp0;
    dst->f_fprout        = src->f_fprout;
    dst->f_pclm          = src->f_pclm;
    dst->f_thetaRout     = src->f_thetaRout;
    dst->f_pdits         = src->f_pdits;
    dst->f_pscbe         = src->f_pscbe;
    dst->f_isub          = src->f_isub;
    dst->f_vtl           = src->f_vtl;
    dst->f_lambda        = src->f_lambda;
    dst->f_gidl_en       = src->f_gidl_en;
    dst->f_gisl_en       = src->f_gisl_en;
    dst->f_mjs_half      = src->f_mjs_half;
    dst->f_mjsws_half    = src->f_mjsws_half;
    dst->f_mjswgs_half   = src->f_mjswgs_half;
    dst->f_mjd_half      = src->f_mjd_half;
    dst->f_mjswd_half    = src->f_mjswd_half;
    dst->f_mjswgd_half   = src->f_mjswgd_half;
    dst->f_k1ox_zero     = src->f_k1ox_zero;
    dst->f_vfbzb_le0     = src->f_vfbzb_le0;
    dst->f_nf_ne1        = src->f_nf_ne1;
    dst->f_has_a1        = src->f_has_a1;
    dst->f_cdsc_bd       = (src->cdscb != 0.0 || src->cdscd != 0.0) ? 1 : 0;
    dst->f_pvag          = (src->pvag != 0.0) ? 1 : 0;
    dst->f_pdiblb        = (src->pdiblb != 0.0) ? 1 : 0;
    dst->f_pditsd        = (src->pditsd != 0.0) ? 1 : 0;
    dst->is_v6           = src->is_v6;
    dst->has_ud          = src->has_ud;
    dst->xpart_mode      = src->xpart_mode;
    dst->has_trap_tunnel = src->has_trap_tunnel;
}

static inline void
bsim4_arm64_pack_jct_f32(BSIM4Arm64JctF32 *dst, const BSIM4AppleJct *src)
{
    memset(dst, 0, sizeof(*dst));
    dst->SourceSatCurrent = b4f_clamp_d2f(src->SourceSatCurrent);
    dst->DrainSatCurrent  = b4f_clamp_d2f(src->DrainSatCurrent);
    dst->vjsmFwd          = b4f_clamp_d2f(src->vjsmFwd);
    dst->vjdmFwd          = b4f_clamp_d2f(src->vjdmFwd);
    dst->jctS_sum         = b4f_clamp_d2f(src->jctS_sum);
    dst->jctD_sum         = b4f_clamp_d2f(src->jctD_sum);
    dst->jctS_lin         = b4f_clamp_d2f(src->jctS_lin);
    dst->jctD_lin         = b4f_clamp_d2f(src->jctD_lin);
    dst->czbs             = b4f_clamp_d2f(src->czbs);
    dst->czbssw           = b4f_clamp_d2f(src->czbssw);
    dst->czbsswg          = b4f_clamp_d2f(src->czbsswg);
    dst->czbd             = b4f_clamp_d2f(src->czbd);
    dst->czbdsw           = b4f_clamp_d2f(src->czbdsw);
    dst->czbdswg          = b4f_clamp_d2f(src->czbdswg);
    dst->flags            = src->flags;
    dst->IVjsmFwd         = b4f_clamp_d2f(src->IVjsmFwd);
    dst->IVjdmFwd         = b4f_clamp_d2f(src->IVjdmFwd);
    dst->SjctRevSat       = b4f_clamp_d2f(src->SjctRevSat);
    dst->DjctRevSat       = b4f_clamp_d2f(src->DjctRevSat);
    dst->SswRevSat        = b4f_clamp_d2f(src->SswRevSat);
    dst->DswRevSat        = b4f_clamp_d2f(src->DswRevSat);
    dst->SswgRevSat       = b4f_clamp_d2f(src->SswgRevSat);
    dst->DswgRevSat       = b4f_clamp_d2f(src->DswgRevSat);
}

/* ========================================================================= */
/* 3. Shared Compiled 4-Wide ARM64 NEON FP32 RHS-Only Kernel                 */
/*    (compiled ONCE in b4v6ld.c with B4_APPLE_DEFINE_KERNEL, linked in v5)  */
/* ========================================================================= */

extern void bsim4_arm64_eval_batch_f32_rhs_only(
    const BSIM4Arm64PParamF32 * restrict pp,
    const BSIM4ApplePParam * restrict pp64,
    const BSIM4Arm64JctF32 * const jpts[4],
    BSIM4AppleCheck * const cpts[4],
    BSIM4AppleStamp * const spts[4],
    BSIM4AppleL2 * const l2pts[4],
    int nact,
    const double vds_in[4],
    const double vgs_in[4],
    const double vbs_in[4],
    double cur_gmin,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    unsigned int same_step_mask,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3,
    double out_rd[4],
    double out_rg_pos[4],
    double out_rb[4],
    double out_rs[4]);

/* Fissioned 6x128-bit (B=24 = 6 x float32x4_t) ARM64 NEON FP32 RHS-Only Kernel.
 * Tuned for NVIDIA N1X Cortex-X925: 128B-stride L1D SoA tile (BSIM4F32Soa24) avoids
 * 2x same-cache-line store hazards; 5 compact noinline SoA stages keep <= 24 NEON
 * regs with 0 stack spills and exact bit-level parity with the 4-wide kernel. */
extern void bsim4_arm64_eval_batch24_f32_rhs_only(
    const BSIM4Arm64PParamF32 * restrict pp,
    const BSIM4ApplePParam * restrict pp64,
    const BSIM4Arm64JctF32 * const jpts[24],
    BSIM4AppleCheck * const cpts[24],
    BSIM4AppleStamp * const spts[24],
    BSIM4AppleL2 * const l2pts[24],
    int nact,
    const double vds_in[24],
    const double vgs_in[24],
    const double vbs_in[24],
    double ckt_gmin,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    uint32_t same_step_mask,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3,
    double out_rd[24],
    double out_rg_pos[24],
    double out_rb[24],
    double out_rs[24]);

#ifdef B4_APPLE_DEFINE_KERNEL

#define B4F24_STRIDE 32 /* 32 floats = 128 B = 2x64B CLs (eliminates same-CL store hazard) */

typedef struct __attribute__((aligned(128))) {
    float    vds[B4F24_STRIDE];
    float    vgs[B4F24_STRIDE];
    float    vbs[B4F24_STRIDE];
    float    vbd[B4F24_STRIDE];
    float    vgd[B4F24_STRIDE];
    float    vgb[B4F24_STRIDE];
    uint32_t m_fwd[B4F24_STRIDE];
    float    Vds[B4F24_STRIDE];
    float    Vbs[B4F24_STRIDE];
    float    V_pri[B4F24_STRIDE];

    float    cbs_diode[B4F24_STRIDE];
    float    cbd_diode[B4F24_STRIDE];

    float    Vbseff[B4F24_STRIDE];
    float    sqrtPhis[B4F24_STRIDE];
    float    invSqrtPhis[B4F24_STRIDE];
    float    Xdep[B4F24_STRIDE];
    float    Vth[B4F24_STRIDE];
    float    n[B4F24_STRIDE];
    float    Vgs_eff[B4F24_STRIDE];
    float    Vgst[B4F24_STRIDE];
    float    Vgsteff[B4F24_STRIDE];

    float    Weff[B4F24_STRIDE];
    float    Rds[B4F24_STRIDE];
    float    Abulk0[B4F24_STRIDE];
    float    Abulk[B4F24_STRIDE];
    float    ueff[B4F24_STRIDE];
    float    WVCoxRds[B4F24_STRIDE];
    float    Esat[B4F24_STRIDE];
    float    EsatL[B4F24_STRIDE];
    float    invLam[B4F24_STRIDE];
    float    Vdsat[B4F24_STRIDE];
    float    Vdseff[B4F24_STRIDE];
    float    dvdseff_dvd[B4F24_STRIDE];
    float    diffVds[B4F24_STRIDE];

    float    cdrain[B4F24_STRIDE];
    float    Isub[B4F24_STRIDE];
    float    Igidl[B4F24_STRIDE];
    float    Igisl[B4F24_STRIDE];
    float    Ids[B4F24_STRIDE];
    float    Va[B4F24_STRIDE];

    float    qg_st[B4F24_STRIDE];
    float    qd_st[B4F24_STRIDE];
    float    qb_st[B4F24_STRIDE];

    double   vbd_d[24];
    double   vgd_d[24];
    double   vgb_d[24];
    uint32_t fwd_bits;
    uint16_t jct_any_flags;
} BSIM4F32Soa24;

static inline __attribute__((always_inline)) vf4
vf4_gather4_f32(const float *p0, const float *p1, const float *p2, const float *p3)
{
    vf4 v = vld1q_dup_f32(p0);
    v = vld1q_lane_f32(p1, v, 1);
    v = vld1q_lane_f32(p2, v, 2);
    v = vld1q_lane_f32(p3, v, 3);
    return v;
}

#define vf4_jct_gather_at(jpts, off, field) \
    vf4_gather4_f32(&(jpts)[(off) + 0]->field, &(jpts)[(off) + 1]->field, \
                    &(jpts)[(off) + 2]->field, &(jpts)[(off) + 3]->field)

static inline __attribute__((always_inline)) vm4
vf4_jct_mask_at(const BSIM4Arm64JctF32 * const *jpts, int off, uint16_t bit)
{
    uint32x4_t v = vdupq_n_u32((jpts[off + 0]->flags & bit) ? ~0u : 0u);
    v = vsetq_lane_u32((jpts[off + 1]->flags & bit) ? ~0u : 0u, v, 1);
    v = vsetq_lane_u32((jpts[off + 2]->flags & bit) ? ~0u : 0u, v, 2);
    v = vsetq_lane_u32((jpts[off + 3]->flags & bit) ? ~0u : 0u, v, 3);
    return v;
}

static __attribute__((noinline, cold)) void
vf4_trap_tunnel_cur_only(vm4 mask, vf4 vj, float vt_s, float invNvtm_s,
                         vf4 revSat, vf4 *c_io)
{
    const vf4 z0      = vf4_set1(0.0f);
    const vf4 one     = vf4_set1(1.0f);
    const vf4 vt      = vf4_set1(vt_s);
    const vf4 invNvtm = vf4_set1(invNvtm_s);
    const vf4 exp_th  = vf4_set1(B4F_EXP_THRESHOLD);
    const vf4 nexp_th = vf4_set1(-B4F_EXP_THRESHOLD);
    const vf4 max_exp = vf4_set1(B4F_MAX_EXP);
    const vf4 min_exp = vf4_set1(B4F_MIN_EXP);

    vf4 diff = vt - vj;
    vm4 m_small = vf4_lt(diff, vt * vf4_set1(1.0e-3f));
    vf4 T9_reg  = vf4_rcp(vf4_sel(m_small, one, diff));
    vf4 T0_sm   = -vj * invNvtm * vf4_set1(1.0e3f);
    vf4 T0_reg  = -vj * invNvtm * vt * T9_reg;
    vf4 T0      = vf4_sel(m_small, T0_sm, T0_reg);

    vm4 m_zero = vf4_eq(vj, z0);
    vm4 m_hi   = vf4_gt(T0, exp_th);
    vm4 m_lo   = vf4_lt(T0, nexp_th);
    vm4 m_exp  = (~m_hi) & (~m_lo) & mask & (~m_zero);

    vf4 Bm1 = vf4_sel(m_zero, z0,
                      vf4_sel(m_hi, max_exp * (one + T0 - exp_th) - one,
                              min_exp - one));
    if (vf4_any(m_exp)) {
        vf4 em1 = vf4_expm1_clamped(T0, -B4F_EXP_THRESHOLD, B4F_EXP_THRESHOLD);
        Bm1 = vf4_sel(m_exp, em1, Bm1);
    }

    *c_io = vf4_sel(mask, *c_io - revSat * Bm1, *c_io);
}

static inline __attribute__((always_inline)) vf4
vf4_poly_depletion_val(float phi_vfb_s, float invPolyT1_s, vf4 Vgs)
{
    const vf4 phi_vfb = vf4_set1(phi_vfb_s);
    vm4 m = vf4_gt(Vgs, phi_vfb);
    if (!vf4_any(m))
        return Vgs;

    const vf4 z0        = vf4_set1(0.0f);
    const vf4 one       = vf4_set1(1.0f);
    const vf4 half      = vf4_set1(0.5f);
    const vf4 invPolyT1 = vf4_set1(invPolyT1_s);

    vf4 two_T8 = vf4_set1(2.0f) * vf4_max(Vgs - phi_vfb, z0);
    vf4 T4 = vf4_sqrt(one + two_T8 * invPolyT1);
    vf4 T2 = vf4_div(two_T8, T4 + one);
    vf4 T3 = half * T2 * T2 * invPolyT1;
    vf4 T7 = vf4_set1(1.07f) - T3;
    vf4 T6 = vf4_sqrt(T7 * T7 + vf4_set1(0.224f));
    vm4 m_t7ge = vf4_ge(T7, z0);
    vf4 sum76 = T7 + T6;
    if (!vf4_all(m_t7ge))
        sum76 = vf4_sel(m_t7ge, sum76, vf4_div(vf4_set1(0.224f), T6 - T7));
    vf4 T5 = vf4_set1(1.12f) - half * sum76;
    return vf4_sel(m, Vgs - T5, Vgs);
}

static __attribute__((noinline, noclone)) void
b4f24_jct_q_pow_acc(
    const BSIM4Arm64JctF32 * const * restrict jpts_pad,
    const float * restrict vj_arr,
    float * restrict dst_arr,
    int off,
    uint16_t bit,
    float invPhi_s,
    float mj_s,
    float phi_inv1m_s,
    int is_src_kind)
{
    const vf4 z0 = vf4_set1(0.0f);
    vf4 vj = vf4_load(vj_arr + off);
    vm4 m = vf4_jct_mask_at(jpts_pad, off, bit) & vf4_lt(vj, z0);
    if (!vf4_any(m))
        return;
    vf4 cz;
    if (is_src_kind == 0)      cz = vf4_jct_gather_at(jpts_pad, off, czbs);
    else if (is_src_kind == 1) cz = vf4_jct_gather_at(jpts_pad, off, czbssw);
    else if (is_src_kind == 2) cz = vf4_jct_gather_at(jpts_pad, off, czbsswg);
    else if (is_src_kind == 3) cz = vf4_jct_gather_at(jpts_pad, off, czbd);
    else if (is_src_kind == 4) cz = vf4_jct_gather_at(jpts_pad, off, czbdsw);
    else                       cz = vf4_jct_gather_at(jpts_pad, off, czbdswg);
    vf4 u     = vf4_sel(m, -vj * vf4_set1(invPhi_s), z0);
    vf4 qcoef = cz * vf4_set1(phi_inv1m_s);
    vf4 ln_a  = vf4_log1p_pos(u);
    vf4 om_as = -vf4_expm1_clamped(vf4_set1(1.0f - mj_s) * ln_a, -80.0f, 80.0f);
    vf4 add   = vf4_sel(m, qcoef * om_as, z0);
    vf4_store(dst_arr + off, vf4_load(dst_arr + off) + add);
}

static inline __attribute__((always_inline)) void
b4f24_jct_q_acc_half(
    const BSIM4Arm64JctF32 * const * restrict jpts_pad,
    const float * restrict vj_arr,
    float * restrict dst_arr,
    int off,
    uint16_t bit,
    float invPhi_s,
    float phi_inv1m_s,
    vf4 cz)
{
    const vf4 z0  = vf4_set1(0.0f);
    const vf4 one = vf4_set1(1.0f);
    vf4 vj = vf4_load(vj_arr + off);
    vm4 m = vf4_jct_mask_at(jpts_pad, off, bit) & vf4_lt(vj, z0);
    if (!vf4_any(m))
        return;
    vf4 u     = vf4_sel(m, -vj * vf4_set1(invPhi_s), z0);
    vf4 qcoef = cz * vf4_set1(phi_inv1m_s);
    vf4 sq    = vf4_sqrt(one + u);
    vf4 add   = vf4_sel(m, -qcoef * vf4_div(u, one + sq), z0);
    vf4_store(dst_arr + off, vf4_load(dst_arr + off) + add);
}

/* ========================================================================= */
/* 4. Fissioned 6x128-bit (B=24 = 6 x float32x4_t) Noinline SoA Stages       */
/*    Shared by bsim4_arm64_eval_batch24_f32_rhs_only (nv=1..6, spec nv=6)   */
/*    and bsim4_arm64_eval_batch_f32_rhs_only (nv=1, 4-wide tail).           */
/* ========================================================================= */

/* Cold trap-assisted tunneling helper (separate from stage0 hot diode loop -> 0 Q-spills) */
static __attribute__((noinline, noclone, cold)) void
b4f24_stage0_trap_tunnel(
    const BSIM4Arm64PParamF32 * restrict pp,
    const BSIM4Arm64JctF32 * const * restrict jpts_pad,
    BSIM4F32Soa24 * restrict t,
    int nv)
{
    const uint16_t jct_any_flags = t->jct_any_flags;
    for (int k = 0; k < nv; k++) {
        const int off = k * 4;
        if (jct_any_flags & B4A_JF_TT_S) {
            vf4 c = vf4_load(t->cbs_diode + off);
            vf4_trap_tunnel_cur_only(vf4_jct_mask_at(jpts_pad, off, B4A_JF_TT_S), vf4_load(t->vbs + off),
                                     pp->vtss, pp->invNvtmrs_s,
                                     vf4_jct_gather_at(jpts_pad, off, SjctRevSat), &c);
            vf4_store(t->cbs_diode + off, c);
        }
        if (jct_any_flags & B4A_JF_TT_D) {
            vf4 c = vf4_load(t->cbd_diode + off);
            vf4_trap_tunnel_cur_only(vf4_jct_mask_at(jpts_pad, off, B4A_JF_TT_D), vf4_load(t->vbd + off),
                                     pp->vtsd, pp->invNvtmrs_d,
                                     vf4_jct_gather_at(jpts_pad, off, DjctRevSat), &c);
            vf4_store(t->cbd_diode + off, c);
        }
        if (jct_any_flags & B4A_JF_TT_SSW) {
            vf4 c = vf4_load(t->cbs_diode + off);
            vf4_trap_tunnel_cur_only(vf4_jct_mask_at(jpts_pad, off, B4A_JF_TT_SSW), vf4_load(t->vbs + off),
                                     pp->vtssws, pp->invNvtmrssw_s,
                                     vf4_jct_gather_at(jpts_pad, off, SswRevSat), &c);
            vf4_store(t->cbs_diode + off, c);
        }
        if (jct_any_flags & B4A_JF_TT_DSW) {
            vf4 c = vf4_load(t->cbd_diode + off);
            vf4_trap_tunnel_cur_only(vf4_jct_mask_at(jpts_pad, off, B4A_JF_TT_DSW), vf4_load(t->vbd + off),
                                     pp->vtsswd, pp->invNvtmrssw_d,
                                     vf4_jct_gather_at(jpts_pad, off, DswRevSat), &c);
            vf4_store(t->cbd_diode + off, c);
        }
        if (jct_any_flags & B4A_JF_TT_SSWG) {
            vf4 c = vf4_load(t->cbs_diode + off);
            vf4_trap_tunnel_cur_only(vf4_jct_mask_at(jpts_pad, off, B4A_JF_TT_SSWG), vf4_load(t->vbs + off),
                                     pp->vtsswgs, pp->invNvtmrsswg_s,
                                     vf4_jct_gather_at(jpts_pad, off, SswgRevSat), &c);
            vf4_store(t->cbs_diode + off, c);
        }
        if (jct_any_flags & B4A_JF_TT_DSWG) {
            vf4 c = vf4_load(t->cbd_diode + off);
            vf4_trap_tunnel_cur_only(vf4_jct_mask_at(jpts_pad, off, B4A_JF_TT_DSWG), vf4_load(t->vbd + off),
                                     pp->vtsswgd, pp->invNvtmrsswg_d,
                                     vf4_jct_gather_at(jpts_pad, off, DswgRevSat), &c);
            vf4_store(t->cbd_diode + off, c);
        }
    }
}

/* Stage 0: Exact fp64 voltage diffs, narrowing to fp32, mode swap, and junction diodes */
static __attribute__((noinline, noclone)) void
b4f24_stage0_setup_diodes(
    const BSIM4Arm64PParamF32 * restrict pp,
    const BSIM4Arm64JctF32 * const * restrict jpts_pad,
    BSIM4F32Soa24 * restrict t,
    int nact,
    int nv,
    const double * restrict vds_in,
    const double * restrict vgs_in,
    const double * restrict vbs_in)
{
    uint32_t fwd_bits = 0u;
    uint16_t jct_any_flags = 0u;

    for (int l = 0; l < nact; l++) {
        double vd = vds_in[l], vg = vgs_in[l], vb = vbs_in[l];
        t->vbd_d[l] = vb - vd;
        t->vgd_d[l] = vg - vd;
        t->vgb_d[l] = vg - vb;
        if (vd >= 0.0) {
            fwd_bits |= (1u << l);
            t->m_fwd[l] = ~0u;
        } else {
            t->m_fwd[l] = 0u;
        }
        jct_any_flags |= jpts_pad[l]->flags;
    }
    const int nvec_lanes = nv * 4;
    const int last = nact - 1;
    for (int l = nact; l < nvec_lanes; l++) {
        t->vbd_d[l] = t->vbd_d[last];
        t->vgd_d[l] = t->vgd_d[last];
        t->vgb_d[l] = t->vgb_d[last];
        t->m_fwd[l] = t->m_fwd[last];
    }
    t->fwd_bits      = fwd_bits;
    t->jct_any_flags = jct_any_flags;

    /* Narrow fp64 -> fp32 & compute Vds, Vbs, V_pri (zero stack arrays for inputs!) */
    for (int k = 0; k < nv; k++) {
        const int off = k * 4;
        vf4 vds, vgs, vbs;
        if (__builtin_expect(off + 4 <= nact, 1)) {
            vds = vf4_from_d4(vds_in + off);
            vgs = vf4_from_d4(vgs_in + off);
            vbs = vf4_from_d4(vbs_in + off);
        } else {
            double td[4], tg[4], tb[4];
            for (int r = 0; r < 4; r++) {
                int idx = (off + r < nact) ? (off + r) : (nact - 1);
                td[r] = vds_in[idx];
                tg[r] = vgs_in[idx];
                tb[r] = vbs_in[idx];
            }
            vds = vf4_from_d4(td);
            vgs = vf4_from_d4(tg);
            vbs = vf4_from_d4(tb);
        }
        vf4 vbd = vf4_from_d4(t->vbd_d + off);
        vf4 vgd = vf4_from_d4(t->vgd_d + off);
        vf4 vgb = vf4_from_d4(t->vgb_d + off);
        vm4 m_fwd = vld1q_u32(t->m_fwd + off);

        vf4_store(t->vds   + off, vds);
        vf4_store(t->vgs   + off, vgs);
        vf4_store(t->vbs   + off, vbs);
        vf4_store(t->vbd   + off, vbd);
        vf4_store(t->vgd   + off, vgd);
        vf4_store(t->vgb   + off, vgb);
        vf4_store(t->Vds   + off, vf4_sel(m_fwd, vds, -vds));
        vf4_store(t->Vbs   + off, vf4_sel(m_fwd, vbs, vbd));
        vf4_store(t->V_pri + off, vf4_sel(m_fwd, vgs, vgd));
    }

    /* Source/Drain Junction Diodes (diode currents ONLY; cur_gmin*v added in exact fp64!) */
    const vf4 z0      = vf4_set1(0.0f);
    const vf4 nexp_th = vf4_set1(-B4F_EXP_THRESHOLD);

    for (int k = 0; k < nv; k++) {
        const int off = k * 4;
        vf4 vbs = vf4_load(t->vbs + off);
        vf4 vbd = vf4_load(t->vbd + off);
        vf4 cbs_diode = z0, cbd_diode = z0;

        if (jct_any_flags & B4A_JF_SRC_SAT) {
            vm4 m_src_pos = vf4_jct_mask_at(jpts_pad, off, B4A_JF_SRC_SAT);
            vf4 invNvtms  = vf4_set1(pp->invNvtms);
            vf4 srcSat    = vf4_jct_gather_at(jpts_pad, off, SourceSatCurrent);
            vf4 vjsmFwd   = vf4_jct_gather_at(jpts_pad, off, vjsmFwd);
            vf4 T2        = vbs * invNvtms;
            vm4 m_low     = vf4_lt(T2, nexp_th);
            vm4 m_mid     = (~m_low) & vf4_le(vbs, vjsmFwd) & m_src_pos;
            vm4 m_exp     = m_mid & (~vf4_eq(vbs, z0));
            vf4 em1       = z0;
            if (vf4_any(m_exp))
                em1 = vf4_sel(m_exp, vf4_expm1_clamped(T2, -B4F_EXP_THRESHOLD, 80.0f), z0);
            vf4 c_low = srcSat * vf4_set1(B4F_MIN_EXP - 1.0f);
            vf4 c_mid = srcSat * em1;
            vm4 m_hi  = (~m_low) & (~m_mid) & m_src_pos;
            vf4 c_hi  = z0;
            if (__builtin_expect(vf4_any(m_hi), 0)) {
                vf4 IVjsmFwd = vf4_jct_gather_at(jpts_pad, off, IVjsmFwd);
                c_hi = IVjsmFwd - srcSat + (IVjsmFwd * invNvtms) * (vbs - vjsmFwd);
            }
            cbs_diode = vf4_sel(m_src_pos, vf4_sel(m_low, c_low, vf4_sel(m_mid, c_mid, c_hi)), z0);
        }
        if (jct_any_flags & B4A_JF_DRN_SAT) {
            vm4 m_drn_pos = vf4_jct_mask_at(jpts_pad, off, B4A_JF_DRN_SAT);
            vf4 invNvtmd  = vf4_set1(pp->invNvtmd);
            vf4 drnSat    = vf4_jct_gather_at(jpts_pad, off, DrainSatCurrent);
            vf4 vjdmFwd   = vf4_jct_gather_at(jpts_pad, off, vjdmFwd);
            vf4 T2        = vbd * invNvtmd;
            vm4 m_low     = vf4_lt(T2, nexp_th);
            vm4 m_mid     = (~m_low) & vf4_le(vbd, vjdmFwd) & m_drn_pos;
            vm4 m_exp     = m_mid & (~vf4_eq(vbd, z0));
            vf4 em1       = z0;
            if (vf4_any(m_exp))
                em1 = vf4_sel(m_exp, vf4_expm1_clamped(T2, -B4F_EXP_THRESHOLD, 80.0f), z0);
            vf4 c_low = drnSat * vf4_set1(B4F_MIN_EXP - 1.0f);
            vf4 c_mid = drnSat * em1;
            vm4 m_hi  = (~m_low) & (~m_mid) & m_drn_pos;
            vf4 c_hi  = z0;
            if (__builtin_expect(vf4_any(m_hi), 0)) {
                vf4 IVjdmFwd = vf4_jct_gather_at(jpts_pad, off, IVjdmFwd);
                c_hi = IVjdmFwd - drnSat + (IVjdmFwd * invNvtmd) * (vbd - vjdmFwd);
            }
            cbd_diode = vf4_sel(m_drn_pos, vf4_sel(m_low, c_low, vf4_sel(m_mid, c_mid, c_hi)), z0);
        }
        vf4_store(t->cbs_diode + off, cbs_diode);
        vf4_store(t->cbd_diode + off, cbd_diode);
    }

    if (__builtin_expect(pp->has_trap_tunnel, 0))
        b4f24_stage0_trap_tunnel(pp, jpts_pad, t, nv);
}

/* Stage 1: Vbseff, Phis, Xdep, Vth, n, Poly Depletion, Vgsteff
 * Split into 3 tight SoA sub-loops so live NEON regs stay <= 20 (0 Q-spills). */
static __attribute__((noinline, noclone)) void
b4f24_stage1_vth_vgsteff(
    const BSIM4Arm64PParamF32 * restrict pp,
    BSIM4F32Soa24 * restrict t,
    int nv)
{
    const vf4 z0      = vf4_set1(0.0f);
    const vf4 one     = vf4_set1(1.0f);
    const vf4 half    = vf4_set1(0.5f);
    const vf4 two     = vf4_set1(2.0f);
    const vf4 max_exp = vf4_set1(B4F_MAX_EXP);
    const vf4 min_exp = vf4_set1(B4F_MIN_EXP);
    const vf4 exp_th  = vf4_set1(B4F_EXP_THRESHOLD);
    const vf4 nexp_th = vf4_set1(-B4F_EXP_THRESHOLD);
    const vf4 pfloor  = vf4_set1(B4F_POS_FLOOR);

    /* Sub-pass 1a: Vbseff, Phis, sqrtPhis, invSqrtPhis, Xdep (2-way paired for nv==6 -> 0 spills) */
    if (__builtin_expect(nv == 6, 1)) {
        for (int b = 0; b < 6; b += 2) {
            int o0 = (b + 0) * 4, o1 = (b + 1) * 4;
            vf4 vbsc  = vf4_set1(pp->vbsc);
            vf4 c_001 = vf4_set1(0.001f);
            vf4 T0_0  = vf4_load(t->Vbs + o0) - vbsc - c_001;
            vf4 T0_1  = vf4_load(t->Vbs + o1) - vbsc - c_001;
            vf4 c_m004v = vf4_set1(-0.004f * pp->vbsc);
            vf4 T1_0  = vf4_sqrt(vf4_max(T0_0 * T0_0 + c_m004v, pfloor));
            vf4 T1_1  = vf4_sqrt(vf4_max(T0_1 * T0_1 + c_m004v, pfloor));
            vm4 m0 = vf4_ge(T0_0, z0), m1 = vf4_ge(T0_1, z0);
            vf4 Vb0 = vbsc + half * (T0_0 + T1_0);
            vf4 Vb1 = vbsc + half * (T0_1 + T1_1);
            if (__builtin_expect(!vf4_all(m0 & m1), 0)) {
                if (!vf4_all(m0)) Vb0 = vf4_sel(m0, Vb0, vbsc * (one + vf4_div(vf4_set1(-0.002f), T1_0 - T0_0)));
                if (!vf4_all(m1)) Vb1 = vf4_sel(m1, Vb1, vbsc * (one + vf4_div(vf4_set1(-0.002f), T1_1 - T0_1)));
            }

            vf4 T9 = vf4_set1(pp->phi_095);
            vf4 c_004t9 = vf4_set1(0.004f * pp->phi_095);
            T0_0 = T9 - Vb0 - c_001;
            T0_1 = T9 - Vb1 - c_001;
            T1_0 = vf4_sqrt(vf4_max(T0_0 * T0_0 + c_004t9, pfloor));
            T1_1 = vf4_sqrt(vf4_max(T0_1 * T0_1 + c_004t9, pfloor));
            m0 = vf4_ge(T0_0, z0); m1 = vf4_ge(T0_1, z0);
            vf4 s0v = T0_0 + T1_0, s1v = T0_1 + T1_1;
            if (__builtin_expect(!vf4_all(m0 & m1), 0)) {
                if (!vf4_all(m0)) s0v = vf4_sel(m0, s0v, vf4_div(c_004t9, T1_0 - T0_0));
                if (!vf4_all(m1)) s1v = vf4_sel(m1, s1v, vf4_div(c_004t9, T1_1 - T0_1));
            }
            Vb0 = T9 - half * s0v;
            Vb1 = T9 - half * s1v;
            vf4_store(t->Vbseff + o0, Vb0);
            vf4_store(t->Vbseff + o1, Vb1);

            vf4 b_phi = vf4_set1(pp->phi);
            vf4 sq0, rsq0, sq1, rsq1;
            vf4_sqrt_rsqrt_pos(vf4_max(b_phi - Vb0, pfloor), &sq0, &rsq0);
            vf4_sqrt_rsqrt_pos(vf4_max(b_phi - Vb1, pfloor), &sq1, &rsq1);
            vf4 b_xdep = vf4_set1(pp->xdep0OverSqrtPhi);
            vf4_store(t->sqrtPhis    + o0, sq0);
            vf4_store(t->sqrtPhis    + o1, sq1);
            vf4_store(t->invSqrtPhis + o0, rsq0);
            vf4_store(t->invSqrtPhis + o1, rsq1);
            vf4_store(t->Xdep        + o0, b_xdep * sq0);
            vf4_store(t->Xdep        + o1, b_xdep * sq1);
        }
    } else {
        for (int k = 0; k < nv; k++) {
            const int off = k * 4;
            vf4 Vbs  = vf4_load(t->Vbs + off);
            vf4 vbsc = vf4_set1(pp->vbsc);
            vf4 T0   = Vbs - vbsc - vf4_set1(0.001f);
            vf4 T1   = vf4_sqrt(vf4_max(T0 * T0 - vf4_set1(0.004f) * vbsc, pfloor));
            vm4 m_ge0 = vf4_ge(T0, z0);
            vf4 Vbseff = vbsc + half * (T0 + T1);
            if (__builtin_expect(!vf4_all(m_ge0), 0)) {
                vf4 T2 = vf4_div(vf4_set1(-0.002f), T1 - T0);
                Vbseff = vf4_sel(m_ge0, Vbseff, vbsc * (one + T2));
            }
            vf4 T9 = vf4_set1(pp->phi_095);
            T0 = T9 - Vbseff - vf4_set1(0.001f);
            T1 = vf4_sqrt(vf4_max(T0 * T0 + vf4_set1(0.004f) * T9, pfloor));
            vm4 m_ge9 = vf4_ge(T0, z0);
            vf4 sum9 = T0 + T1;
            if (__builtin_expect(!vf4_all(m_ge9), 0))
                sum9 = vf4_sel(m_ge9, sum9, vf4_div(vf4_set1(0.004f) * T9, T1 - T0));
            Vbseff = T9 - half * sum9;
            vf4 Phis = vf4_set1(pp->phi) - Vbseff;
            vf4 sqrtPhis, invSqrtPhis;
            vf4_sqrt_rsqrt_pos(vf4_max(Phis, pfloor), &sqrtPhis, &invSqrtPhis);
            vf4_store(t->Vbseff      + off, Vbseff);
            vf4_store(t->sqrtPhis    + off, sqrtPhis);
            vf4_store(t->invSqrtPhis + off, invSqrtPhis);
            vf4_store(t->Xdep        + off, vf4_set1(pp->xdep0OverSqrtPhi) * sqrtPhis);
        }
    }

    /* Sub-pass 1b: lt1, Theta0, dvt0w, DIBL, Vth, n, dvtp0 */
    for (int k = 0; k < nv; k++) {
        const int off = k * 4;
        vf4 Vbseff      = vf4_load(t->Vbseff + off);
        vf4 sqrtPhis    = vf4_load(t->sqrtPhis + off);
        vf4 invSqrtPhis = vf4_load(t->invSqrtPhis + off);
        vf4 Xdep        = vf4_load(t->Xdep + off);
        vf4 Vds         = vf4_load(t->Vds + off);

        vf4 sqrtXdep = vf4_sqrt(vf4_max(Xdep, pfloor));
        vf4 invXdep  = vf4_set1(pp->inv_xdep0OverSqrtPhi) * invSqrtPhis;

        vf4 lt1;
        {
            vf4 T0 = vf4_set1(pp->dvt2) * Vbseff;
            vm4 m_ge = vf4_ge(T0, vf4_set1(-0.5f));
            vf4 T1 = one + T0;
            if (__builtin_expect(!vf4_all(m_ge), 0))
                T1 = vf4_sel(m_ge, T1, vf4_div(one + vf4_set1(3.0f) * T0, vf4_set1(3.0f) + vf4_set1(8.0f) * T0));
            lt1 = vf4_set1(pp->factor1) * sqrtXdep * T1;
        }

        vf4 Theta0;
        {
            vf4 T0 = vf4_div(vf4_set1(pp->dvt1_leff), lt1);
            vm4 m_lt = vf4_lt(T0, vf4_set1(B4F_SCE_EXP_TH));
            vf4 th_hi = vf4_set1(B4F_SCE_TH_HI);
            if (vf4_any(m_lt)) {
                vf4 T1 = vf4_exp_clamped(T0, -80.0f, B4F_SCE_EXP_TH);
                vf4 T2 = T1 - one;
                vf4 T4 = T2 * T2 + two * T1 * min_exp;
                Theta0 = vf4_sel(m_lt, vf4_div(T1, T4), th_hi);
            } else {
                Theta0 = th_hi;
            }
        }
        vf4 Delt_vth = vf4_set1(pp->dvt0_V0) * Theta0;

        vf4 T2_dvt0w = z0;
        if (pp->f_dvt0w) {
            vf4 T0w = vf4_set1(pp->dvt2w) * Vbseff;
            vm4 m_ge = vf4_ge(T0w, vf4_set1(-0.5f));
            vf4 T1w = one + T0w;
            if (__builtin_expect(!vf4_all(m_ge), 0))
                T1w = vf4_sel(m_ge, T1w, vf4_div(one + vf4_set1(3.0f) * T0w, vf4_set1(3.0f) + vf4_set1(8.0f) * T0w));
            vf4 ltw = vf4_set1(pp->factor1) * sqrtXdep * T1w;
            vf4 T0  = vf4_div(vf4_set1(pp->dvt1w_weff_leff), ltw);
            vm4 m_lt = vf4_lt(T0, vf4_set1(B4F_SCE_EXP_TH));
            vf4 t5_hi = vf4_set1(B4F_SCE_TH_HI);
            vf4 T5 = t5_hi;
            if (vf4_any(m_lt)) {
                vf4 T1 = vf4_exp_clamped(T0, -80.0f, B4F_SCE_EXP_TH);
                vf4 T2 = T1 - one;
                vf4 T4 = T2 * T2 + two * T1 * min_exp;
                T5 = vf4_sel(m_lt, vf4_div(T1, T4), t5_hi);
            }
            T2_dvt0w = vf4_set1(pp->dvt0w_V0) * T5;
        }

        vf4 DIBL_Sft;
        {
            vf4 T3 = vf4_set1(pp->eta0) + vf4_set1(pp->etab) * Vbseff;
            vm4 m_lt = vf4_lt(T3, vf4_set1(1.0e-4f));
            if (__builtin_expect(vf4_any(m_lt), 0))
                T3 = vf4_sel(m_lt, vf4_div(vf4_set1(2.0e-4f) - T3, vf4_set1(3.0f) - vf4_set1(2.0e4f) * T3), T3);
            DIBL_Sft = T3 * vf4_set1(pp->theta0vb0) * Vds;
        }

        vf4 Vth = vf4_set1(pp->vth_const_T1) + vf4_set1(pp->k1ox_lpeb) * sqrtPhis
                + vf4_set1(pp->vth_vb_coeff) * Vbseff - Delt_vth - T2_dvt0w - DIBL_Sft;

        vf4 n;
        {
            vf4 tmp2 = vf4_set1(pp->nfactor_epssi) * invXdep;
            vf4 tmp3 = pp->f_cdsc_bd
                ? (vf4_set1(pp->cdsc) + vf4_set1(pp->cdscb) * Vbseff + vf4_set1(pp->cdscd) * Vds)
                : vf4_set1(pp->cdsc);
            vf4 tmp4 = (tmp2 + tmp3 * Theta0 + vf4_set1(pp->cit)) * vf4_set1(pp->invCoxe);
            vm4 m_ge = vf4_ge(tmp4, vf4_set1(-0.5f));
            n = one + tmp4;
            if (__builtin_expect(!vf4_all(m_ge), 0))
                n = vf4_sel(m_ge, n, vf4_div(one + vf4_set1(3.0f) * tmp4, vf4_set1(3.0f) + vf4_set1(8.0f) * tmp4));
        }

        if (pp->f_dvtp0) {
            vf4 T0 = vf4_set1(-pp->dvtp1) * Vds;
            vm4 m_ge = vf4_ge(T0, nexp_th);
            vf4 T2 = min_exp;
            if (vf4_any(m_ge))
                T2 = vf4_sel(m_ge, vf4_exp_clamped(T0, -B4F_EXP_THRESHOLD, 80.0f), min_exp);
            vf4 T4 = vf4_set1(-pp->vtm) * vf4_log1p_pos(vf4_set1(pp->dvtp0 * pp->invLeff) * (one + T2));
            Vth = Vth - n * T4;
        }

        vf4_store(t->Vth + off, Vth);
        vf4_store(t->n   + off, n);
    }

    /* Sub-pass 1c: Poly Depletion (separate so 0 live regs across cold poly call) & Vgsteff */
    for (int k = 0; k < nv; k++) {
        const int off = k * 4;
        vf4 V_pri = vf4_load(t->V_pri + off);
        vf4 Vgs_eff = pp->f_ngate_valid
            ? vf4_poly_depletion_val(pp->vfb_plus_phi, pp->invPolyT1, V_pri)
            : V_pri;
        vf4_store(t->Vgs_eff + off, Vgs_eff);
    }
    for (int k = 0; k < nv; k++) {
        const int off = k * 4;
        vf4 Vgs_eff  = vf4_load(t->Vgs_eff + off);
        vf4 Vth      = vf4_load(t->Vth + off);
        vf4 n        = vf4_load(t->n + off);
        vf4 Vgst     = Vgs_eff - Vth;
        vf4 inv_nvtm = vf4_rcp(n) * vf4_set1(pp->inv_vtm);

        vf4 b_mstar = vf4_set1(pp->mstar);
        vf4 b_vtm   = vf4_set1(pp->vtm);
        vf4 T1 = b_mstar * Vgst;
        vf4 T2 = T1 * inv_nvtm;
        vm4 m_hi  = vf4_gt(T2, exp_th);
        vm4 m_lo  = vf4_lt(T2, nexp_th);
        vm4 m_mid = (~m_hi) & (~m_lo);
        vf4 T10 = vf4_sel(m_hi, T1, vf4_set1(pp->vtm * B4F_LOG1P_MIN_EXP) * n);
        if (vf4_any(m_mid)) {
            vf4 ex = vf4_exp_clamped(T2, -B4F_EXP_THRESHOLD, B4F_EXP_THRESHOLD);
            T10 = vf4_sel(m_mid, n * b_vtm * vf4_log1p_pos(ex), T10);
        }

        vf4 T2b = (vf4_set1(pp->voffcbn) - vf4_set1(1.0f - pp->mstar) * Vgst) * inv_nvtm;
        vm4 m2_lo  = vf4_lt(T2b, nexp_th);
        vm4 m2_hi  = vf4_gt(T2b, exp_th);
        vm4 m2_mid = (~m2_lo) & (~m2_hi);
        vf4 b_coxe_cdep = vf4_set1(pp->coxe_ov_cdep0);
        vf4 T9 = b_mstar + b_coxe_cdep * vf4_sel(m2_lo, min_exp, max_exp) * n;
        if (vf4_any(m2_mid)) {
            vf4 ex = vf4_exp_clamped(T2b, -B4F_EXP_THRESHOLD, B4F_EXP_THRESHOLD);
            T9 = vf4_sel(m2_mid, b_mstar + n * b_coxe_cdep * ex, T9);
        }

        vf4_store(t->Vgst    + off, Vgst);
        vf4_store(t->Vgsteff + off, vf4_div(T10, T9));
    }
}

/* Stage 2: Weff, Rds, Abulk, Mobility, EsatL, Lambda, Vdsat, Vdseff, dvdseff_dvd, diffVds */
static __attribute__((noinline, noclone)) void
b4f24_stage2_mob_vdseff(
    const BSIM4Arm64PParamF32 * restrict pp,
    BSIM4F32Soa24 * restrict t,
    int nv)
{
    const vf4 z0     = vf4_set1(0.0f);
    const vf4 one    = vf4_set1(1.0f);
    const vf4 half   = vf4_set1(0.5f);
    const vf4 two    = vf4_set1(2.0f);
    const vf4 pfloor = vf4_set1(B4F_POS_FLOOR);

    /* Sub-pass 2a: Weff, Rds, Abulk0, Abulk (2-way paired for nv==6 -> stp q,q + 0 spills) */
    if (__builtin_expect(nv == 6, 1)) {
        /* Pass 2a1: Weff & Rds in 3x2-vector pairs (emits stp q,q, 0 spills) */
        for (int b = 0; b < 6; b += 2) {
            int o0 = (b + 0) * 4, o1 = (b + 1) * 4;
            vf4 Vge0 = vf4_load(t->Vgsteff + o0), Vge1 = vf4_load(t->Vgsteff + o1);
            vf4 T9_0 = vf4_load(t->sqrtPhis + o0) - vf4_set1(pp->sqrtPhi);
            vf4 T9_1 = vf4_load(t->sqrtPhis + o1) - vf4_set1(pp->sqrtPhi);

            vf4 W0 = vf4_set1(pp->weff) - two * (vf4_set1(pp->dwg) * Vge0 + vf4_set1(pp->dwb) * T9_0);
            vf4 W1 = vf4_set1(pp->weff) - two * (vf4_set1(pp->dwg) * Vge1 + vf4_set1(pp->dwb) * T9_1);
            vf4 c_2e8 = vf4_set1(2.0e-8f);
            vm4 mw0 = vf4_lt(W0, c_2e8), mw1 = vf4_lt(W1, c_2e8);
            if (__builtin_expect(vf4_any(mw0 | mw1), 0)) {
                if (vf4_any(mw0)) W0 = vf4_sel(mw0, vf4_div(c_2e8 * (vf4_set1(4.0e-8f) - W0), vf4_set1(6.0e-8f) - two * W0), W0);
                if (vf4_any(mw1)) W1 = vf4_sel(mw1, vf4_div(c_2e8 * (vf4_set1(4.0e-8f) - W1), vf4_set1(6.0e-8f) - two * W1), W1);
            }
            vf4_store(t->Weff + o0, W0);
            vf4_store(t->Weff + o1, W1);

            vf4 r2_0 = vf4_rcp(one + vf4_set1(pp->prwg) * Vge0) + vf4_set1(pp->prwb) * T9_0;
            vf4 r2_1 = vf4_rcp(one + vf4_set1(pp->prwg) * Vge1) + vf4_set1(pp->prwb) * T9_1;
            vf4 c_001 = vf4_set1(0.01f);
            vf4 sq0  = vf4_sqrt(r2_0 * r2_0 + c_001);
            vf4 sq1  = vf4_sqrt(r2_1 * r2_1 + c_001);
            vf4 r3_0 = r2_0 + sq0, r3_1 = r2_1 + sq1;
            vm4 mn0 = vf4_lt(r2_0, z0), mn1 = vf4_lt(r2_1, z0);
            if (__builtin_expect(vf4_any(mn0 | mn1), 0)) {
                if (vf4_any(mn0)) r3_0 = vf4_sel(mn0, vf4_div(c_001, sq0 - r2_0), r3_0);
                if (vf4_any(mn1)) r3_1 = vf4_sel(mn1, vf4_div(c_001, sq1 - r2_1), r3_1);
            }
            vf4_store(t->Rds + o0, vf4_set1(pp->rdswmin) + r3_0 * vf4_set1(pp->rds0_half));
            vf4_store(t->Rds + o1, vf4_set1(pp->rdswmin) + r3_1 * vf4_set1(pp->rds0_half));
        }

        /* Pass 2a2: Abulk0 & Abulk in 3x2-vector pairs (emits stp q,q, 0 spills) */
        for (int b = 0; b < 6; b += 2) {
            int o0 = (b + 0) * 4, o1 = (b + 1) * 4;
            vf4 b_leff = vf4_set1(pp->leff);
            vf4 T1_0 = vf4_set1(0.5f * pp->k1ox_lpeb) * vf4_load(t->invSqrtPhis + o0) + vf4_set1(pp->k2ox_m_k3b);
            vf4 T1_1 = vf4_set1(0.5f * pp->k1ox_lpeb) * vf4_load(t->invSqrtPhis + o1) + vf4_set1(pp->k2ox_m_k3b);
            vf4 T9_0 = vf4_sqrt_nonneg(vf4_set1(pp->xj) * vf4_load(t->Xdep + o0));
            vf4 T9_1 = vf4_sqrt_nonneg(vf4_set1(pp->xj) * vf4_load(t->Xdep + o1));
            vf4 T5_0 = vf4_div(b_leff, b_leff + two * T9_0);
            vf4 T5_1 = vf4_div(b_leff, b_leff + two * T9_1);

            vf4 Ab0_0 = one + T1_0 * (vf4_set1(pp->a0) * T5_0 + vf4_set1(pp->b0_ov_wb1));
            vf4 Ab0_1 = one + T1_1 * (vf4_set1(pp->a0) * T5_1 + vf4_set1(pp->b0_ov_wb1));
            vf4 Ab_0  = Ab0_0 - T1_0 * vf4_set1(pp->ags_a0) * (T5_0 * T5_0 * T5_0) * vf4_load(t->Vgsteff + o0);
            vf4 Ab_1  = Ab0_1 - T1_1 * vf4_set1(pp->ags_a0) * (T5_1 * T5_1 * T5_1) * vf4_load(t->Vgsteff + o1);

            vf4 c_01 = vf4_set1(0.1f);
            vm4 ma0 = vf4_lt(Ab0_0, c_01) | vf4_lt(Ab0_1, c_01);
            if (__builtin_expect(vf4_any(ma0), 0)) {
                vm4 m;
                m = vf4_lt(Ab0_0, c_01); if (vf4_any(m)) Ab0_0 = vf4_sel(m, vf4_div(vf4_set1(0.2f) - Ab0_0, vf4_set1(3.0f) - vf4_set1(20.0f) * Ab0_0), Ab0_0);
                m = vf4_lt(Ab0_1, c_01); if (vf4_any(m)) Ab0_1 = vf4_sel(m, vf4_div(vf4_set1(0.2f) - Ab0_1, vf4_set1(3.0f) - vf4_set1(20.0f) * Ab0_1), Ab0_1);
            }
            vm4 mab = vf4_lt(Ab_0, c_01) | vf4_lt(Ab_1, c_01);
            if (__builtin_expect(vf4_any(mab), 0)) {
                vm4 m;
                m = vf4_lt(Ab_0, c_01); if (vf4_any(m)) Ab_0 = vf4_sel(m, vf4_div(vf4_set1(0.2f) - Ab_0, vf4_set1(3.0f) - vf4_set1(20.0f) * Ab_0), Ab_0);
                m = vf4_lt(Ab_1, c_01); if (vf4_any(m)) Ab_1 = vf4_sel(m, vf4_div(vf4_set1(0.2f) - Ab_1, vf4_set1(3.0f) - vf4_set1(20.0f) * Ab_1), Ab_1);
            }

            vf4 Tk0 = vf4_set1(pp->keta) * vf4_load(t->Vbseff + o0);
            vf4 Tk1 = vf4_set1(pp->keta) * vf4_load(t->Vbseff + o1);
            vf4 c_m09 = vf4_set1(-0.9f);
            vm4 mk0 = vf4_ge(Tk0, c_m09), mk1 = vf4_ge(Tk1, c_m09);
            vf4 T0_0 = vf4_rcp(one + Tk0), T0_1 = vf4_rcp(one + Tk1);
            if (__builtin_expect(!vf4_all(mk0 & mk1), 0)) {
                if (!vf4_all(mk0)) T0_0 = vf4_sel(mk0, T0_0, vf4_div(vf4_set1(17.0f) + vf4_set1(20.0f) * Tk0, vf4_set1(0.8f) + Tk0));
                if (!vf4_all(mk1)) T0_1 = vf4_sel(mk1, T0_1, vf4_div(vf4_set1(17.0f) + vf4_set1(20.0f) * Tk1, vf4_set1(0.8f) + Tk1));
            }
            vf4_store(t->Abulk  + o0, Ab_0  * T0_0);
            vf4_store(t->Abulk  + o1, Ab_1  * T0_1);
            vf4_store(t->Abulk0 + o0, Ab0_0 * T0_0);
            vf4_store(t->Abulk0 + o1, Ab0_1 * T0_1);
        }
    } else {
        for (int k = 0; k < nv; k++) {
            const int off = k * 4;
            vf4 Vgsteff     = vf4_load(t->Vgsteff + off);
            vf4 sqrtPhis    = vf4_load(t->sqrtPhis + off);
            vf4 invSqrtPhis = vf4_load(t->invSqrtPhis + off);
            vf4 Xdep        = vf4_load(t->Xdep + off);
            vf4 Vbseff      = vf4_load(t->Vbseff + off);

            vf4 T9_phi = sqrtPhis - vf4_set1(pp->sqrtPhi);
            vf4 Weff = vf4_set1(pp->weff) - two * (vf4_set1(pp->dwg) * Vgsteff + vf4_set1(pp->dwb) * T9_phi);
            {
                vm4 m_w = vf4_lt(Weff, vf4_set1(2.0e-8f));
                if (__builtin_expect(vf4_any(m_w), 0))
                    Weff = vf4_sel(m_w, vf4_div(vf4_set1(2.0e-8f) * (vf4_set1(4.0e-8f) - Weff),
                                                vf4_set1(6.0e-8f) - two * Weff), Weff);
            }
            vf4 Rds;
            {
                vf4 T2 = vf4_rcp(one + vf4_set1(pp->prwg) * Vgsteff) + vf4_set1(pp->prwb) * T9_phi;
                vf4 sq_rds = vf4_sqrt(T2 * T2 + vf4_set1(0.01f));
                vf4 T3 = T2 + sq_rds;
                vm4 m_neg = vf4_lt(T2, z0);
                if (__builtin_expect(vf4_any(m_neg), 0))
                    T3 = vf4_sel(m_neg, vf4_div(vf4_set1(0.01f), sq_rds - T2), T3);
                Rds = vf4_set1(pp->rdswmin) + T3 * vf4_set1(pp->rds0_half);
            }
            vf4 Abulk0, Abulk;
            {
                vf4 T1  = half * vf4_set1(pp->k1ox_lpeb) * invSqrtPhis + vf4_set1(pp->k2ox_m_k3b);
                vf4 T9x = vf4_sqrt_nonneg(vf4_set1(pp->xj) * Xdep);
                vf4 b_leff = vf4_set1(pp->leff);
                vf4 T5 = vf4_div(b_leff, b_leff + two * T9x);
                vf4 T2 = vf4_set1(pp->a0) * T5 + vf4_set1(pp->b0_ov_wb1);
                Abulk0 = one + T1 * T2;
                Abulk  = Abulk0 - T1 * vf4_set1(pp->ags_a0) * (T5 * T5 * T5) * Vgsteff;

                vm4 m_a0 = vf4_lt(Abulk0, vf4_set1(0.1f));
                if (__builtin_expect(vf4_any(m_a0), 0))
                    Abulk0 = vf4_sel(m_a0, vf4_div(vf4_set1(0.2f) - Abulk0, vf4_set1(3.0f) - vf4_set1(20.0f) * Abulk0), Abulk0);
                vm4 m_ab = vf4_lt(Abulk, vf4_set1(0.1f));
                if (__builtin_expect(vf4_any(m_ab), 0))
                    Abulk = vf4_sel(m_ab, vf4_div(vf4_set1(0.2f) - Abulk, vf4_set1(3.0f) - vf4_set1(20.0f) * Abulk), Abulk);

                vf4 Tk = vf4_set1(pp->keta) * Vbseff;
                vm4 m_k = vf4_ge(Tk, vf4_set1(-0.9f));
                vf4 T0 = vf4_rcp(one + Tk);
                if (__builtin_expect(!vf4_all(m_k), 0))
                    T0 = vf4_sel(m_k, T0, vf4_div(vf4_set1(17.0f) + vf4_set1(20.0f) * Tk, vf4_set1(0.8f) + Tk));
                Abulk  = Abulk * T0;
                Abulk0 = Abulk0 * T0;
            }
            vf4_store(t->Weff   + off, Weff);
            vf4_store(t->Rds    + off, Rds);
            vf4_store(t->Abulk0 + off, Abulk0);
            vf4_store(t->Abulk  + off, Abulk);
        }
    }

    /* Sub-pass 2b1: Mobility, WVCoxRds, Esat, EsatL, Lambda, invLam (0 spills) */
    for (int k = 0; k < nv; k++) {
        const int off = k * 4;
        vf4 Vgsteff = vf4_load(t->Vgsteff + off);
        vf4 Vth     = vf4_load(t->Vth + off);
        vf4 Vbseff  = vf4_load(t->Vbseff + off);
        vf4 Weff    = vf4_load(t->Weff + off);
        vf4 Rds     = vf4_load(t->Rds + off);

        vf4 ueff, inv_ueff;
        {
            vf4 T0 = Vgsteff + Vth + Vth;
            vf4 T2 = vf4_set1(pp->ua) + vf4_set1(pp->uc) * Vbseff;
            vf4 T3 = T0 * vf4_set1(pp->invToxe);
            vf4 T5;
            if (!pp->has_ud) {
                T5 = T3 * (T2 + vf4_set1(pp->ub) * T3);
            } else if (!pp->is_v6) {
                vm4 m_t0z = vf4_eq(T0, z0);
                vf4 T0_safe = vf4_sel(m_t0z, one, T0);
                vf4 invT3 = vf4_rcp(T0_safe * vf4_set1(pp->invToxe));
                vf4 T6 = vf4_sel(m_t0z, z0, vf4_set1(pp->ud) * invT3 * invT3 * Vth * Vth);
                T5 = T3 * (T2 + vf4_set1(pp->ub) * T3) + T6;
            } else {
                vf4 T12 = vf4_sqrt(Vth * Vth + vf4_set1(0.0001f));
                vf4 T10 = vf4_div(vf4_set1(pp->toxe), Vgsteff + two * T12);
                T5 = T3 * (T2 + vf4_set1(pp->ub) * T3) + vf4_set1(pp->ud) * T10 * T10 * Vth * Vth;
            }
            vm4 m_den = vf4_ge(T5, vf4_set1(-0.8f));
            vf4 Denomi = one + T5;
            if (__builtin_expect(!vf4_all(m_den), 0))
                Denomi = vf4_sel(m_den, Denomi, vf4_div(vf4_set1(0.6f) + T5, vf4_set1(7.0f) + vf4_set1(10.0f) * T5));
            ueff     = vf4_div(vf4_set1(pp->u0temp), Denomi);
            inv_ueff = Denomi * vf4_set1(pp->inv_u0temp);
        }

        vf4 WVCoxRds = Weff * vf4_set1(pp->vsattemp_coxe) * Rds;
        vf4 Esat     = vf4_set1(2.0f * pp->vsattemp) * inv_ueff;
        vf4 EsatL    = Esat * vf4_set1(pp->leff);

        vf4 Lambda = vf4_set1(pp->a2), invLam = vf4_set1(pp->inv_a2);
        if (pp->f_has_a1) {
            if (pp->a1 > 0.0f) {
                vf4 T0 = vf4_set1(1.0f - pp->a2);
                vf4 T1 = T0 - vf4_set1(pp->a1) * Vgsteff - vf4_set1(0.0001f);
                vf4 T2 = vf4_sqrt(vf4_max(T1 * T1 + vf4_set1(0.0004f) * T0, pfloor));
                vm4 m_ge = vf4_ge(T1, z0);
                vf4 s12 = T1 + T2;
                if (!vf4_all(m_ge))
                    s12 = vf4_sel(m_ge, s12, vf4_div(vf4_set1(0.0004f) * T0, T2 - T1));
                Lambda = one - half * s12;
            } else {
                vf4 b_a2 = vf4_set1(pp->a2);
                vf4 T1 = b_a2 + vf4_set1(pp->a1) * Vgsteff - vf4_set1(0.0001f);
                vf4 T2 = vf4_sqrt(vf4_max(T1 * T1 + vf4_set1(0.0004f) * b_a2, pfloor));
                vm4 m_ge = vf4_ge(T1, z0);
                vf4 s12 = T1 + T2;
                if (!vf4_all(m_ge))
                    s12 = vf4_sel(m_ge, s12, vf4_div(vf4_set1(0.0004f) * b_a2, T2 - T1));
                Lambda = half * s12;
            }
            invLam = vf4_rcp(Lambda);
        }

        vf4_store(t->ueff     + off, ueff);
        vf4_store(t->WVCoxRds + off, WVCoxRds);
        vf4_store(t->Esat     + off, Esat);
        vf4_store(t->EsatL    + off, EsatL);
        vf4_store(t->invLam   + off, invLam);
        vf4_store(t->V_pri    + off, Lambda);    /* temp slot for 2b2 */
        if (pp->f_lambda)
            vf4_store(t->Vbs  + off, inv_ueff);  /* temp slot for 2b2 */
    }

    /* Sub-pass 2b2: Vdsat, Vdseff, dvdseff_dvd, diffVds, f_lambda EsatL update (0 spills) */
    for (int k = 0; k < nv; k++) {
        const int off = k * 4;
        vf4 Vgsteff  = vf4_load(t->Vgsteff + off);
        vf4 Rds      = vf4_load(t->Rds + off);
        vf4 Abulk    = vf4_load(t->Abulk + off);
        vf4 Vds      = vf4_load(t->Vds + off);
        vf4 WVCoxRds = vf4_load(t->WVCoxRds + off);
        vf4 EsatL    = vf4_load(t->EsatL + off);
        vf4 invLam   = vf4_load(t->invLam + off);
        vf4 Lambda   = vf4_load(t->V_pri + off);
        vf4 Vgst2Vtm = Vgsteff + vf4_set1(2.0f * pp->vtm);

        vf4 Vdsat;
        {
            vm4 m_simple = vf4_eq(Rds, z0) & vf4_eq(Lambda, one);
            if (vf4_all(m_simple)) {
                Vdsat = vf4_div(EsatL * Vgst2Vtm, Abulk * EsatL + Vgst2Vtm);
            } else {
                vf4 T9 = Abulk * WVCoxRds;
                vf4 T6 = Vgst2Vtm * WVCoxRds;
                vf4 T0 = two * Abulk * (T9 - one + invLam);
                vf4 T1 = Vgst2Vtm * (two * invLam - one) + Abulk * EsatL + vf4_set1(3.0f) * Vgst2Vtm * T9;
                vf4 T2 = Vgst2Vtm * (EsatL + two * T6);
                vf4 T3 = vf4_sqrt(vf4_max(T1 * T1 - two * T0 * T2, pfloor));
                Vdsat = vf4_div(two * T2, T1 + T3);
                if (vf4_any(m_simple))
                    Vdsat = vf4_sel(m_simple, vf4_div(EsatL * Vgst2Vtm, Abulk * EsatL + Vgst2Vtm), Vdsat);
            }
        }

        vf4 Vdseff, dvdseff_dvd;
        {
            vf4 b_delta = vf4_set1(pp->delta);
            vf4 T1 = Vdsat - Vds - b_delta;
            vf4 T2, invT2;
            vf4_sqrt_rsqrt_pos(vf4_max(T1 * T1 + vf4_set1(4.0f) * b_delta * Vdsat, pfloor), &T2, &invT2);
            vm4 m_ge = vf4_ge(T1, z0);
            Vdseff      = Vdsat - half * (T1 + T2);
            dvdseff_dvd = half * (one + T1 * invT2);
            if (!vf4_all(m_ge)) {
                vf4 inv_diff = vf4_rcp(T2 - T1);
                vf4 T4 = (two * b_delta) * inv_diff;
                Vdseff      = vf4_sel(m_ge, Vdseff, Vdsat * (one - T4));
                dvdseff_dvd = vf4_sel(m_ge, dvdseff_dvd, Vdsat * T4 * invT2);
            }
            Vdseff = vf4_min(vf4_sel(vf4_eq(Vds, z0), z0, Vdseff), Vds);
        }
        vf4 diffVds = Vds - Vdseff;

        if (pp->f_lambda) {
            vf4 Esat = vf4_load(t->Esat + off);
            vf4 T2   = vf4_set1(pp->lambda * pp->invLeff) * vf4_load(t->Vbs + off);
            vf4 T6   = one + vf4_div(diffVds, Esat * vf4_set1(pp->litl));
            vf4 T8   = one - vf4_div(two, T6 * T6 + one);
            vf4 T10  = one + T2 * T8;
            EsatL = EsatL * T10;
            vf4_store(t->EsatL + off, EsatL);
            if (pp->is_v6)
                vf4_store(t->Esat + off, EsatL * vf4_set1(pp->invLeff));
        }

        vf4_store(t->Vdsat       + off, Vdsat);
        vf4_store(t->Vdseff      + off, Vdseff);
        vf4_store(t->dvdseff_dvd + off, dvdseff_dvd);
        vf4_store(t->diffVds     + off, diffVds);
    }
}

/* Cold GIDL/GISL helper (separate from stage3 hot drain-current path -> 0 Q-spills) */
static __attribute__((noinline, noclone)) void
b4f24_stage3_gidl_gisl(
    const BSIM4Arm64PParamF32 * restrict pp,
    BSIM4F32Soa24 * restrict t,
    int nv)
{
    const vf4 z0     = vf4_set1(0.0f);
    const vf4 pfloor = vf4_set1(B4F_POS_FLOOR);
    if (pp->f_gidl_en) {
        for (int k = 0; k < nv; k++) {
            const int off = k * 4;
            vf4 vgs = vf4_load(t->vgs + off);
            vf4 Vgs_gidl = pp->f_ngate_valid
                ? vf4_sel(vld1q_u32(t->m_fwd + off), vf4_load(t->Vgs_eff + off),
                          vf4_poly_depletion_val(pp->vfb_plus_phi, pp->invPolyT1, vgs))
                : vgs;
            vf4 vds = vf4_load(t->vds + off);
            vf4 vbd = vf4_load(t->vbd + off);
            vf4 T1 = (vds - Vgs_gidl - vf4_set1(pp->egidl)) * vf4_set1(pp->inv_3toxe);
            vm4 m_act = vf4_gt(T1, z0) & vf4_le(vbd, z0);
            vf4 Igidl = z0;
            if (vf4_any(m_act)) {
                vf4 T1s = vf4_max(T1, pfloor);
                vf4 T2  = vf4_div(vf4_set1(pp->bgidl), T1s);
                vm4 m_e = m_act & vf4_lt(T2, vf4_set1(85.0f));
                vf4 ig  = z0;
                if (vf4_any(m_e))
                    ig = vf4_sel(m_e, vf4_set1(pp->agidl_weffCJ) * T1s *
                                      vf4_exp_clamped(-T2, -85.0f, 0.0f), z0);
                vf4 T5 = -vbd * vbd * vbd;
                Igidl = vf4_sel(m_act, vf4_div(ig * T5, vf4_set1(pp->cgidl) + T5), z0);
            }
            if (pp->f_nf_ne1) Igidl = Igidl * vf4_set1(pp->nf);
            vf4_store(t->Igidl + off, Igidl);
        }
    }
    if (pp->f_gisl_en) {
        for (int k = 0; k < nv; k++) {
            const int off = k * 4;
            vf4 vgd = vf4_load(t->vgd + off);
            vf4 Vgd_gisl = pp->f_ngate_valid
                ? vf4_sel(vld1q_u32(t->m_fwd + off),
                          vf4_poly_depletion_val(pp->vfb_plus_phi, pp->invPolyT1, vgd),
                          vf4_load(t->Vgs_eff + off))
                : vgd;
            vf4 vds = vf4_load(t->vds + off);
            vf4 vbs = vf4_load(t->vbs + off);
            vf4 T1 = (-vds - Vgd_gisl - vf4_set1(pp->egisl)) * vf4_set1(pp->inv_3toxe);
            vm4 m_act = vf4_gt(T1, z0) & vf4_le(vbs, z0);
            vf4 Igisl = z0;
            if (vf4_any(m_act)) {
                vf4 T1s = vf4_max(T1, pfloor);
                vf4 T2  = vf4_div(vf4_set1(pp->bgisl), T1s);
                vm4 m_e = m_act & vf4_lt(T2, vf4_set1(85.0f));
                vf4 ig  = z0;
                if (vf4_any(m_e))
                    ig = vf4_sel(m_e, vf4_set1(pp->agisl_weffCJ) * T1s *
                                      vf4_exp_clamped(-T2, -85.0f, 0.0f), z0);
                vf4 T5 = -vbs * vbs * vbs;
                Igisl = vf4_sel(m_act, vf4_div(ig * T5, vf4_set1(pp->cgisl) + T5), z0);
            }
            if (pp->f_nf_ne1) Igisl = Igisl * vf4_set1(pp->nf);
            vf4_store(t->Igisl + off, Igisl);
        }
    }
}

/* Stage 3: Vasat, Idl, CLM, DIBL, DITS, Isub, SCBE, cdrain, Fsevl, GIDL/GISL
 * Reuses dead Stage-1 slot t->Vbs for CoxeffWovL (zero local stack arrays, 0 Q-spills). */
static __attribute__((noinline, noclone)) void
b4f24_stage3_drain_gidl(
    const BSIM4Arm64PParamF32 * restrict pp,
    BSIM4F32Soa24 * restrict t,
    int nv)
{
    const vf4 z0      = vf4_set1(0.0f);
    const vf4 one     = vf4_set1(1.0f);
    const vf4 half    = vf4_set1(0.5f);
    const vf4 two     = vf4_set1(2.0f);
    const vf4 max_exp = vf4_set1(B4F_MAX_EXP);
    const vf4 exp_th  = vf4_set1(B4F_EXP_THRESHOLD);
    const vf4 epssi   = vf4_set1(B4F_EPSSI);
    const vf4 pfloor  = vf4_set1(B4F_POS_FLOOR);

    /* Sub-pass 3a1: Vasat, CoxeffWovL, Idl (stores Vasat->Va, Idl->Ids, CoxeffWovL->Vbs) */
    for (int k = 0; k < nv; k++) {
        const int off = k * 4;
        vf4 Vgsteff  = vf4_load(t->Vgsteff + off);
        vf4 Weff     = vf4_load(t->Weff + off);
        vf4 Rds      = vf4_load(t->Rds + off);
        vf4 Abulk    = vf4_load(t->Abulk + off);
        vf4 ueff     = vf4_load(t->ueff + off);
        vf4 WVCoxRds = vf4_load(t->WVCoxRds + off);
        vf4 EsatL    = vf4_load(t->EsatL + off);
        vf4 invLam   = vf4_load(t->invLam + off);
        vf4 Vdsat    = vf4_load(t->Vdsat + off);
        vf4 Vdseff   = vf4_load(t->Vdseff + off);

        vf4 invVgst2Vtm = vf4_rcp(Vgsteff + vf4_set1(2.0f * pp->vtm));
        vf4 invEsatL    = vf4_rcp(EsatL);

        vf4 Vasat;
        {
            vf4 tmp4 = one - half * Abulk * Vdsat * invVgst2Vtm;
            vf4 T0   = EsatL + Vdsat + two * WVCoxRds * Vgsteff * tmp4;
            vf4 T1   = two * invLam - one + WVCoxRds * Abulk;
            Vasat    = vf4_div(T0, T1);
        }

        vf4 CoxeffWovL, Idl;
        {
            vf4 T0     = (Vgsteff + vf4_set1(pp->vtfbphi2)) * vf4_set1(pp->inv_2e8_toxp);
            vf4 tmp3   = vf4_exp(vf4_set1(pp->bdos0p7) * vf4_log_pos(T0));
            vf4 Tcen   = vf4_div(vf4_set1(pp->ados1p9), one + tmp3);
            vf4 b_coxp = vf4_set1(pp->coxp);
            vf4 Coxeff = vf4_div(epssi * b_coxp, epssi + b_coxp * Tcen);
            CoxeffWovL = Coxeff * Weff * vf4_set1(pp->invLeff);
            vf4 beta   = ueff * CoxeffWovL;
            vf4 fgche1 = Vgsteff * (one - half * Vdseff * Abulk * invVgst2Vtm);
            vf4 fgche2 = one + Vdseff * invEsatL;
            vf4 gche   = vf4_div(beta * fgche1, fgche2);
            Idl        = vf4_div(gche, one + gche * Rds);
        }
        vf4_store(t->Va  + off, Vasat);
        vf4_store(t->Ids + off, Idl);
        if (pp->f_vtl)
            vf4_store(t->Vbs + off, CoxeffWovL);
    }

    /* Sub-pass 3a2: FP, Pvag, CLM, DIBL, DITS, Va, Idsa */
    for (int k = 0; k < nv; k++) {
        const int off = k * 4;
        vf4 Vgsteff  = vf4_load(t->Vgsteff + off);
        vf4 Vbseff   = vf4_load(t->Vbseff + off);
        vf4 Vds      = vf4_load(t->Vds + off);
        vf4 Rds      = vf4_load(t->Rds + off);
        vf4 Abulk    = vf4_load(t->Abulk + off);
        vf4 EsatL    = vf4_load(t->EsatL + off);
        vf4 Vdsat    = vf4_load(t->Vdsat + off);
        vf4 diffVds  = vf4_load(t->diffVds + off);
        vf4 Vasat    = vf4_load(t->Va + off);
        vf4 Idl      = vf4_load(t->Ids + off);

        vf4 Vgst2Vtm    = Vgsteff + vf4_set1(2.0f * pp->vtm);
        vf4 invVgst2Vtm = vf4_rcp(Vgst2Vtm);
        vf4 invEsatL    = vf4_rcp(EsatL);

        vf4 FP = pp->f_fprout
            ? vf4_rcp(one + vf4_set1(pp->fprout_sqrtLeff) * invVgst2Vtm)
            : one;

        vf4 PvagTerm = one;
        if (pp->f_pvag) {
            vf4 T9 = vf4_set1(pp->pvag) * invEsatL * Vgsteff;
            vm4 m_gt = vf4_gt(T9, vf4_set1(-0.9f));
            PvagTerm = one + T9;
            if (__builtin_expect(!vf4_all(m_gt), 0))
                PvagTerm = vf4_sel(m_gt, PvagTerm, vf4_div(vf4_set1(0.8f) + T9, vf4_set1(17.0f) + vf4_set1(20.0f) * T9));
        }

        vf4 Cclm = max_exp, VACLM = max_exp;
        if (pp->f_pclm) {
            vm4 m_clm = vf4_gt(diffVds, vf4_set1(1.0e-10f));
            if (vf4_any(m_clm)) {
                vf4 T0      = one + Rds * Idl;
                vf4 invEsat = (pp->f_lambda && !pp->is_v6)
                    ? vf4_rcp(vf4_load(t->Esat + off))
                    : (vf4_set1(pp->leff) * invEsatL);
                vf4 T1      = vf4_set1(pp->leff) + Vdsat * invEsat;
                vf4 cc      = FP * PvagTerm * T0 * T1 * vf4_set1(pp->inv_pclm_litl);
                Cclm        = vf4_sel(m_clm, cc, max_exp);
                VACLM       = vf4_sel(m_clm, cc * diffVds, max_exp);
            }
        }

        vf4 Idsa = Idl;
        if (pp->f_thetaRout) {
            vf4 T8 = Abulk * Vdsat;
            vf4 va = vf4_div(Vgst2Vtm * Vgst2Vtm, Vgst2Vtm + T8) * vf4_set1(pp->inv_thetaRout);
            if (pp->f_pdiblb) {
                vf4 T7 = vf4_set1(pp->pdiblb) * Vbseff;
                vm4 m_ge = vf4_ge(T7, vf4_set1(-0.9f));
                vf4 T3 = vf4_rcp(one + T7);
                if (__builtin_expect(!vf4_all(m_ge), 0))
                    T3 = vf4_sel(m_ge, T3, vf4_div(vf4_set1(17.0f) + vf4_set1(20.0f) * T7, vf4_set1(0.8f) + T7));
                va = va * T3;
            }
            if (pp->f_pvag)
                va = va * PvagTerm;
            Idsa = Idl * (one + vf4_div(diffVds, va));
        }

        vf4 Va = Vasat + VACLM;

        if (pp->f_pdits) {
            vf4 T1 = one;
            if (pp->f_pditsd) {
                vf4 T0 = vf4_set1(pp->pditsd) * Vds;
                vm4 m_le = vf4_le(T0, exp_th);
                T1 = max_exp;
                if (vf4_any(m_le))
                    T1 = vf4_sel(m_le, vf4_exp_clamped(T0, -80.0f, B4F_EXP_THRESHOLD), max_exp);
            }
            vf4 VADITS = (one + vf4_set1(pp->pditsl_term) * T1) * vf4_set1(pp->inv_pdits) * FP;
            Idsa = Idsa * (one + vf4_div(diffVds, VADITS));
        }

        Idsa = Idsa * (one + vf4_div(vf4_log1p_pos(vf4_div(VACLM, Vasat)), Cclm));

        vf4_store(t->Va  + off, Va);
        vf4_store(t->Ids + off, Idsa);
    }

    /* Sub-pass 3b: Isub, SCBE, cdrain, Fsevl, nf-scaling */
    for (int k = 0; k < nv; k++) {
        const int off = k * 4;
        vf4 Idsa    = vf4_load(t->Ids + off);
        vf4 Vdseff  = vf4_load(t->Vdseff + off);
        vf4 diffVds = vf4_load(t->diffVds + off);

        vf4 Isub = z0;
        if (pp->f_isub) {
            vf4 thr = vf4_set1(pp->beta0 * (1.0f / B4F_EXP_THRESHOLD));
            vm4 m_exp = vf4_gt(diffVds, thr);
            vf4 T1 = vf4_set1(pp->alpha_ov_leff * B4F_MIN_EXP) * diffVds;
            if (vf4_any(m_exp)) {
                vf4 diff_safe = vf4_max(diffVds, pfloor);
                vf4 T0 = vf4_div(vf4_set1(-pp->beta0), diff_safe);
                T1 = vf4_sel(m_exp, vf4_set1(pp->alpha_ov_leff) * diff_safe *
                                    vf4_exp_clamped(T0, -B4F_EXP_THRESHOLD, 0.0f), T1);
            }
            Isub = T1 * Idsa * Vdseff;
        }

        vf4 Ids = Idsa;
        if (pp->f_pscbe) {
            vf4 scbe_hi = vf4_set1(B4F_MAX_EXP * pp->leff * pp->inv_pscbe2);
            vf4 thr = vf4_set1(pp->pscbe1_litl * (1.0f / B4F_EXP_THRESHOLD));
            vm4 m_act = vf4_gt(diffVds, thr);
            vf4 VASCBE = scbe_hi;
            if (vf4_any(m_act)) {
                vf4 T0 = vf4_div(vf4_set1(pp->pscbe1_litl), vf4_max(diffVds, pfloor));
                VASCBE = vf4_sel(m_act, vf4_set1(pp->leff * pp->inv_pscbe2) *
                                        vf4_exp_clamped(T0, -80.0f, B4F_EXP_THRESHOLD), VASCBE);
            }
            Ids = Idsa * (one + vf4_div(diffVds, VASCBE));
        }
        vf4 cdrain = Ids * Vdseff;

        if (pp->f_vtl) {
            vf4 Vgsteff    = vf4_load(t->Vgsteff + off);
            vf4 CoxeffWovL = vf4_load(t->Vbs + off);
            vf4 invVgsteff = vf4_rcp(vf4_max(Vgsteff, vf4_set1(1.0e-33f)));
            vf4 vs = vf4_div(cdrain * vf4_set1(pp->invLeff), CoxeffWovL) * invVgsteff;
            vf4 T1 = vf4_min(vs * vf4_set1(pp->inv_vtl_tfactor), vf4_set1(1.0e5f));
            vm4 m_act = vf4_gt(T1, z0);
            if (vf4_any(m_act)) {
                vf4 t2_vtl = T1 * T1;
                vf4 t6_vtl = t2_vtl * t2_vtl * t2_vtl;
                vf4 Fsevl  = vf4_exp(vf4_set1(-1.0f / 6.0f) * vf4_log1p_pos(t6_vtl));
                cdrain = vf4_sel(m_act, cdrain * Fsevl, cdrain);
            }
        }

        if (pp->f_nf_ne1) {
            vf4 b_nf = vf4_set1(pp->nf);
            cdrain = cdrain * b_nf;
            if (pp->f_isub) Isub = Isub * b_nf;
        }

        vf4_store(t->Ids    + off, Ids);
        vf4_store(t->cdrain + off, cdrain);
        if (pp->f_isub) vf4_store(t->Isub + off, Isub);
    }

    if (pp->f_gidl_en || pp->f_gisl_en)
        b4f24_stage3_gidl_gisl(pp, t, nv);
}

/* Stage 4a: Intrinsic C-V Charges (capMod==2). Reuses dead slots t->Vbs, t->V_pri, t->Xdep -> 0 stack arrays, 0 Q-spills. */
static __attribute__((noinline, noclone)) void
b4f24_stage4a_cv(
    const BSIM4Arm64PParamF32 * restrict pp,
    BSIM4F32Soa24 * restrict t,
    int nv)
{
    const vf4 z0      = vf4_set1(0.0f);
    const vf4 one     = vf4_set1(1.0f);
    const vf4 half    = vf4_set1(0.5f);
    const vf4 max_exp = vf4_set1(B4F_MAX_EXP);
    const vf4 min_exp = vf4_set1(B4F_MIN_EXP);
    const vf4 exp_th  = vf4_set1(B4F_EXP_THRESHOLD);
    const vf4 nexp_th = vf4_set1(-B4F_EXP_THRESHOLD);
    const vf4 epssi   = vf4_set1(B4F_EPSSI);
    const vf4 pfloor  = vf4_set1(B4F_POS_FLOOR);

    /* Sub-pass 4a0: VgsteffCV (-> t->Vbs) (0 spills) */
    for (int k = 0; k < nv; k++) {
        const int off = k * 4;
        vf4 n       = vf4_load(t->n + off);
        vf4 Vgst    = vf4_load(t->Vgst + off);
        vf4 noff    = n * vf4_set1(pp->noff);
        vf4 T0      = vf4_set1(pp->vtm) * noff;
        vf4 dVg_off = Vgst - vf4_set1(pp->voffcv);
        vf4 VgstNVt = vf4_div(dVg_off, T0);
        vm4 m_hi    = vf4_gt(VgstNVt, exp_th);
        vm4 m_lo    = vf4_lt(VgstNVt, nexp_th);
        vm4 m_mid   = (~m_hi) & (~m_lo);
        vf4 VgsteffCV = vf4_sel(m_hi, dVg_off, T0 * vf4_set1(B4F_LOG1P_MIN_EXP));
        if (vf4_any(m_mid)) {
            vf4 ex = vf4_exp_clamped(VgstNVt, -B4F_EXP_THRESHOLD, B4F_EXP_THRESHOLD);
            VgsteffCV = vf4_sel(m_mid, T0 * vf4_log1p_pos(ex), VgsteffCV);
        }
        vf4_store(t->Vbs + off, VgsteffCV);
    }

    /* Sub-pass 4a1: Vfbeff, Accumulation Tcen, Qac0 + Qsub0 (-> t->Xdep) (0 spills) */
    for (int k = 0; k < nv; k++) {
        const int off = k * 4;
        vf4 Vgs_eff  = vf4_load(t->Vgs_eff + off);
        vf4 VbseffCV = vf4_load(t->Vbseff + off);
        vf4 VgsteffCV = vf4_load(t->Vbs + off);

        vf4 b_vfbzb = vf4_set1(pp->vfbzb);
        vf4 V3      = b_vfbzb - Vgs_eff + VbseffCV - vf4_set1(B4F_DELTA_3);
        vf4 f4_vfb  = vf4_set1((pp->f_vfbzb_le0 ? (-4.0f * B4F_DELTA_3) : (4.0f * B4F_DELTA_3)) * pp->vfbzb);
        vf4 T0_fb   = vf4_sqrt(vf4_max(V3 * V3 + f4_vfb, pfloor));
        vm4 m_v3ge  = vf4_ge(V3, z0);
        vf4 sum_fb  = V3 + T0_fb;
        if (!vf4_all(m_v3ge))
            sum_fb = vf4_sel(m_v3ge, sum_fb, vf4_div(f4_vfb, T0_fb - V3));
        vf4 Vfbeff_m_vfbzb = -half * sum_fb;
        vf4 Vfbeff         = b_vfbzb + Vfbeff_m_vfbzb;

        vf4 tmp_ac   = (Vgs_eff - VbseffCV - b_vfbzb) * vf4_set1(pp->inv_tox_ctm * pp->acde);
        vm4 m_ac_lo  = vf4_le(tmp_ac, nexp_th);
        vm4 m_ac_hi  = vf4_ge(tmp_ac, exp_th);
        vm4 m_ac_mid = (~m_ac_lo) & (~m_ac_hi);
        vf4 b_ldeb   = vf4_set1(pp->ldeb);
        vf4 Tcen     = b_ldeb * vf4_sel(m_ac_lo, min_exp, max_exp);
        if (vf4_any(m_ac_mid))
            Tcen = vf4_sel(m_ac_mid, b_ldeb * vf4_exp_clamped(tmp_ac, -B4F_EXP_THRESHOLD, B4F_EXP_THRESHOLD), Tcen);

        vf4 V3l   = b_ldeb - Tcen - vf4_set1(pp->link_ctm);
        vf4 f4_l  = vf4_set1(4.0f * pp->link_ctm * pp->ldeb);
        vf4 V4l   = vf4_sqrt(vf4_max(V3l * V3l + f4_l, pfloor));
        vm4 m_v3l = vf4_ge(V3l, z0);
        vf4 sum_l = V3l + V4l;
        if (!vf4_all(m_v3l))
            sum_l = vf4_sel(m_v3l, sum_l, vf4_div(f4_l, V4l - V3l));
        Tcen = b_ldeb - half * sum_l;

        vf4 b_coxp   = vf4_set1(pp->coxp);
        vf4 Coxeff   = vf4_div(epssi * b_coxp, epssi + b_coxp * Tcen);
        vf4 CoxWLcen = vf4_set1(pp->CoxWL_ov_coxe) * Coxeff;
        vf4 Qac0     = CoxWLcen * Vfbeff_m_vfbzb;

        vf4 Qsub0 = z0;
        if (!pp->f_k1ox_zero) {
            vf4 b_k1ox   = vf4_set1(pp->k1ox);
            vf4 T0s      = half * b_k1ox;
            vf4 T3s      = Vgs_eff - Vfbeff - VbseffCV - VgsteffCV;
            vm4 m_t3neg  = vf4_lt(T3s, z0);
            vf4 T1_pos   = vf4_sqrt(vf4_max(T0s * T0s + T3s, pfloor));
            vf4 diff_T1s = vf4_sel(m_t3neg, T3s * vf4_set1(pp->inv_k1ox), vf4_div(T3s, T1_pos + T0s));
            Qsub0 = CoxWLcen * b_k1ox * diff_T1s;
        }
        vf4_store(t->Xdep + off, Qac0 + Qsub0);
    }

    /* Sub-pass 4a2: DeltaPhi, VgDP (-> t->V_pri), Inversion CoxWLcen_i (-> t->Weff) (0 spills) */
    for (int k = 0; k < nv; k++) {
        const int off = k * 4;
        vf4 VgsteffCV = vf4_load(t->Vbs + off);

        vf4 prod_dp  = (vf4_set1(2.0f * pp->T0_dp) + VgsteffCV) * VgsteffCV;
        vf4 DeltaPhi = vf4_set1(pp->vtm) * vf4_log1p_pos(prod_dp * vf4_set1(pp->inv_Den_dp));
        vf4 T0_vg    = VgsteffCV - DeltaPhi - vf4_set1(0.001f);
        vf4 f4_vg    = VgsteffCV * vf4_set1(0.004f);
        vf4 T1_vg    = vf4_sqrt(vf4_max(T0_vg * T0_vg + f4_vg, pfloor));
        vm4 m_vgge   = vf4_ge(T0_vg, z0);
        vf4 sum_vg   = T0_vg + T1_vg;
        if (!vf4_all(m_vgge))
            sum_vg = vf4_sel(m_vgge, sum_vg, vf4_div(f4_vg, T1_vg - T0_vg));
        vf4_store(t->V_pri + off, half * sum_vg);

        vf4 b_coxp     = vf4_set1(pp->coxp);
        vf4 T0_i       = (VgsteffCV + vf4_set1(pp->vtfbphi2)) * vf4_set1(pp->inv_2e8_toxp);
        vf4 tmp_i      = vf4_exp(vf4_set1(pp->bdos0p7) * vf4_log_pos(T0_i));
        vf4 Tcen_i     = vf4_div(vf4_set1(pp->ados1p9), one + tmp_i);
        vf4 Coxeff_i   = vf4_div(epssi * b_coxp, epssi + b_coxp * Tcen_i);
        vf4_store(t->Weff + off, vf4_set1(pp->CoxWL_ov_coxe) * Coxeff_i);
    }

    /* Sub-pass 4a3: VdsatCV, VdseffCV, Channel qgate/qbulk/qdrn (0 spills) */
    for (int k = 0; k < nv; k++) {
        const int off = k * 4;
        vf4 VgDP       = vf4_load(t->V_pri + off);
        vf4 CoxWLcen_i = vf4_load(t->Weff + off);
        vf4 QacSub     = vf4_load(t->Xdep + off);
        vf4 Abulk0     = vf4_load(t->Abulk0 + off);
        vf4 Vds        = vf4_load(t->Vds + off);

        vf4 AbulkCV = Abulk0 * vf4_set1(pp->abulkCVfactor);
        vf4 VdsatCV = vf4_div(VgDP, AbulkCV);
        vf4 T0_v    = VdsatCV - Vds - vf4_set1(B4F_DELTA_4);
        vf4 T1_v    = vf4_sqrt(vf4_max(T0_v * T0_v + vf4_set1(4.0f * B4F_DELTA_4) * VdsatCV, pfloor));
        vm4 m_ge    = vf4_ge(T0_v, z0);
        vf4 VdseffCV = VdsatCV - half * (T0_v + T1_v);
        if (!vf4_all(m_ge))
            VdseffCV = vf4_sel(m_ge, VdseffCV, VdsatCV * (one - vf4_div(vf4_set1(2.0f * B4F_DELTA_4), T1_v - T0_v)));
        VdseffCV = vf4_sel(vf4_eq(Vds, z0), z0, VdseffCV);

        vf4 T0_q    = AbulkCV * VdseffCV;
        vf4 T1_q    = VgDP;
        vf4 T2p     = T1_q - half * T0_q + vf4_set1(1.0e-12f);
        vf4 invT2p  = vf4_rcp(T2p);
        vf4 invT2_q = invT2p * vf4_set1(1.0f / 12.0f);
        vf4 T3_q    = T0_q * invT2_q;

        vf4 qgate = CoxWLcen_i * (T1_q - T0_q * (half - T3_q));
        vf4 qbulk = CoxWLcen_i * (one - AbulkCV) * (half * VdseffCV - T0_q * VdseffCV * invT2_q);

        vf4 qsrc;
        if (pp->xpart_mode == 0) {
            vf4 T3p = half * CoxWLcen_i * (invT2p * invT2p);
            vf4 T4p = T1_q * (vf4_set1(2.0f / 3.0f) * T0_q * T0_q + T1_q * (T1_q - vf4_set1(4.0f / 3.0f) * T0_q))
                    - vf4_set1(2.0f / 15.0f) * T0_q * T0_q * T0_q;
            qsrc = -T3p * T4p;
        } else if (pp->xpart_mode == 2) {
            qsrc = -half * qgate;
        } else {
            qsrc = -CoxWLcen_i * (half * T1_q + vf4_set1(0.25f) * T0_q - half * T0_q * T0_q * invT2_q);
        }

        qgate = qgate + QacSub - qbulk;
        qbulk = qbulk - QacSub;
        vf4 qdrn = -(qgate + qbulk + qsrc);

        vf4_store(t->qg_st + off, qgate);
        vf4_store(t->qb_st + off, qbulk);
        vf4_store(t->qd_st + off, qdrn);
    }
}

/* Stage 4b: Junction Depletion Q + Overlap Q + Total Terminal Q Assembly (0 Q-spills) */
static __attribute__((noinline, noclone)) void
b4f24_stage4b_jct_ovlp(
    const BSIM4Arm64PParamF32 * restrict pp,
    const BSIM4Arm64JctF32 * const * restrict jpts_pad,
    BSIM4F32Soa24 * restrict t,
    int nv)
{
    const vf4 z0     = vf4_set1(0.0f);
    const vf4 one    = vf4_set1(1.0f);
    const vf4 half   = vf4_set1(0.5f);
    const vf4 pfloor = vf4_set1(B4F_POS_FLOOR);
    const uint16_t jct_any_flags = t->jct_any_flags;

    /* Sub-pass 4b1: Junction Depletion Q (stores qbs->t->Vbs, qbd->t->V_pri; 0 live regs across pow calls!) */
    for (int k = 0; k < nv; k++) {
        const int off = k * 4;
        vf4 vbs = vf4_load(t->vbs + off);
        vm4 m_neg = vf4_lt(vbs, z0);
        vf4 q_pos = vbs * (vf4_jct_gather_at(jpts_pad, off, jctS_sum) + half * vbs * vf4_jct_gather_at(jpts_pad, off, jctS_lin));
        if (!vf4_any(m_neg)) {
            vf4_store(t->Vbs + off, q_pos);
        } else {
            vf4_store(t->Vbs + off, vf4_sel(m_neg, z0, q_pos));
            if (jct_any_flags & B4A_JF_CZBS) {
                if (pp->f_mjs_half)
                    b4f24_jct_q_acc_half(jpts_pad, t->vbs, t->Vbs, off, B4A_JF_CZBS, pp->invPhiBS, pp->phi_inv1m_bs, vf4_jct_gather_at(jpts_pad, off, czbs));
                else
                    b4f24_jct_q_pow_acc(jpts_pad, t->vbs, t->Vbs, off, B4A_JF_CZBS, pp->invPhiBS, pp->MJS, pp->phi_inv1m_bs, 0);
            }
            if (jct_any_flags & B4A_JF_CZBSSW) {
                if (pp->f_mjsws_half)
                    b4f24_jct_q_acc_half(jpts_pad, t->vbs, t->Vbs, off, B4A_JF_CZBSSW, pp->invPhiBSWS, pp->phi_inv1m_bssw, vf4_jct_gather_at(jpts_pad, off, czbssw));
                else
                    b4f24_jct_q_pow_acc(jpts_pad, t->vbs, t->Vbs, off, B4A_JF_CZBSSW, pp->invPhiBSWS, pp->MJSWS, pp->phi_inv1m_bssw, 1);
            }
            if (jct_any_flags & B4A_JF_CZBSSWG) {
                if (pp->f_mjswgs_half)
                    b4f24_jct_q_acc_half(jpts_pad, t->vbs, t->Vbs, off, B4A_JF_CZBSSWG, pp->invPhiBSWGS, pp->phi_inv1m_bsswg, vf4_jct_gather_at(jpts_pad, off, czbsswg));
                else
                    b4f24_jct_q_pow_acc(jpts_pad, t->vbs, t->Vbs, off, B4A_JF_CZBSSWG, pp->invPhiBSWGS, pp->MJSWGS, pp->phi_inv1m_bsswg, 2);
            }
        }
    }
    for (int k = 0; k < nv; k++) {
        const int off = k * 4;
        vf4 vbd = vf4_load(t->vbd + off);
        vm4 m_neg = vf4_lt(vbd, z0);
        vf4 q_pos = vbd * (vf4_jct_gather_at(jpts_pad, off, jctD_sum) + half * vbd * vf4_jct_gather_at(jpts_pad, off, jctD_lin));
        if (!vf4_any(m_neg)) {
            vf4_store(t->V_pri + off, q_pos);
        } else {
            vf4_store(t->V_pri + off, vf4_sel(m_neg, z0, q_pos));
            if (jct_any_flags & B4A_JF_CZBD) {
                if (pp->f_mjd_half)
                    b4f24_jct_q_acc_half(jpts_pad, t->vbd, t->V_pri, off, B4A_JF_CZBD, pp->invPhiBD, pp->phi_inv1m_bd, vf4_jct_gather_at(jpts_pad, off, czbd));
                else
                    b4f24_jct_q_pow_acc(jpts_pad, t->vbd, t->V_pri, off, B4A_JF_CZBD, pp->invPhiBD, pp->MJD, pp->phi_inv1m_bd, 3);
            }
            if (jct_any_flags & B4A_JF_CZBDSW) {
                if (pp->f_mjswd_half)
                    b4f24_jct_q_acc_half(jpts_pad, t->vbd, t->V_pri, off, B4A_JF_CZBDSW, pp->invPhiBSWD, pp->phi_inv1m_bdsw, vf4_jct_gather_at(jpts_pad, off, czbdsw));
                else
                    b4f24_jct_q_pow_acc(jpts_pad, t->vbd, t->V_pri, off, B4A_JF_CZBDSW, pp->invPhiBSWD, pp->MJSWD, pp->phi_inv1m_bdsw, 4);
            }
            if (jct_any_flags & B4A_JF_CZBDSWG) {
                if (pp->f_mjswgd_half)
                    b4f24_jct_q_acc_half(jpts_pad, t->vbd, t->V_pri, off, B4A_JF_CZBDSWG, pp->invPhiBSWGD, pp->phi_inv1m_bdswg, vf4_jct_gather_at(jpts_pad, off, czbdswg));
                else
                    b4f24_jct_q_pow_acc(jpts_pad, t->vbd, t->V_pri, off, B4A_JF_CZBDSWG, pp->invPhiBSWGD, pp->MJSWGD, pp->phi_inv1m_bdswg, 5);
            }
        }
    }

    /* Sub-pass 4b2: Overlap Q + Final Total Terminal Q Assembly (2-way paired for nv==6 -> 0 spills) */
    if (__builtin_expect(nv == 6, 1)) {
        for (int b = 0; b < 6; b += 2) {
            int o0 = (b + 0) * 4, o1 = (b + 1) * 4;
            vf4 c_d1  = vf4_set1(B4F_DELTA_1);
            vf4 c_4d1 = vf4_set1(4.0f * B4F_DELTA_1);
            vf4 c_m2d = vf4_set1(-2.0f * B4F_DELTA_1);

            vf4 vgd0 = vf4_load(t->vgd + o0), vgd1 = vf4_load(t->vgd + o1);
            vf4 T0_0 = vgd0 + c_d1, T0_1 = vgd1 + c_d1;
            vf4 T1_0 = vf4_sqrt(T0_0 * T0_0 + c_4d1);
            vf4 T1_1 = vf4_sqrt(T0_1 * T0_1 + c_4d1);
            vf4 T2_0 = vf4_sel(vf4_gt(T0_0, z0), vf4_div(c_m2d, T0_0 + T1_0), half * (T0_0 - T1_0));
            vf4 T2_1 = vf4_sel(vf4_gt(T0_1, z0), vf4_div(c_m2d, T0_1 + T1_1), half * (T0_1 - T1_1));
            vf4 c_m4kd = vf4_set1(-4.0f * pp->inv_ckappad);
            vf4 ud0 = c_m4kd * T2_0, ud1 = c_m4kd * T2_1;
            vf4 T4_0 = vf4_sqrt(vf4_max(one + ud0, pfloor));
            vf4 T4_1 = vf4_sqrt(vf4_max(one + ud1, pfloor));
            vf4 qgdo0 = vf4_set1(pp->cgdo_tot) * vgd0 - vf4_set1(pp->weffCV_cgdl) * (T2_0 + vf4_set1(pp->half_ckappad) * vf4_div(ud0, T4_0 + one));
            vf4 qgdo1 = vf4_set1(pp->cgdo_tot) * vgd1 - vf4_set1(pp->weffCV_cgdl) * (T2_1 + vf4_set1(pp->half_ckappad) * vf4_div(ud1, T4_1 + one));

            vf4 vgs0 = vf4_load(t->vgs + o0), vgs1 = vf4_load(t->vgs + o1);
            T0_0 = vgs0 + c_d1; T0_1 = vgs1 + c_d1;
            T1_0 = vf4_sqrt(T0_0 * T0_0 + c_4d1);
            T1_1 = vf4_sqrt(T0_1 * T0_1 + c_4d1);
            T2_0 = vf4_sel(vf4_gt(T0_0, z0), vf4_div(c_m2d, T0_0 + T1_0), half * (T0_0 - T1_0));
            T2_1 = vf4_sel(vf4_gt(T0_1, z0), vf4_div(c_m2d, T0_1 + T1_1), half * (T0_1 - T1_1));
            vf4 c_m4ks = vf4_set1(-4.0f * pp->inv_ckappas);
            vf4 us0 = c_m4ks * T2_0, us1 = c_m4ks * T2_1;
            T4_0 = vf4_sqrt(vf4_max(one + us0, pfloor));
            T4_1 = vf4_sqrt(vf4_max(one + us1, pfloor));
            vf4 qgso0 = vf4_set1(pp->cgso_tot) * vgs0 - vf4_set1(pp->weffCV_cgsl) * (T2_0 + vf4_set1(pp->half_ckappas) * vf4_div(us0, T4_0 + one));
            vf4 qgso1 = vf4_set1(pp->cgso_tot) * vgs1 - vf4_set1(pp->weffCV_cgsl) * (T2_1 + vf4_set1(pp->half_ckappas) * vf4_div(us1, T4_1 + one));

            if (pp->f_nf_ne1) {
                vf4 b_nf = vf4_set1(pp->nf);
                qgdo0 = qgdo0 * b_nf; qgdo1 = qgdo1 * b_nf;
                qgso0 = qgso0 * b_nf; qgso1 = qgso1 * b_nf;
            }

            vf4 qgb0 = vf4_set1(pp->cgbo) * vf4_load(t->vgb + o0);
            vf4 qgb1 = vf4_set1(pp->cgbo) * vf4_load(t->vgb + o1);
            vf4 qgt0 = vf4_load(t->qg_st + o0) + qgdo0 + qgso0 + qgb0;
            vf4 qgt1 = vf4_load(t->qg_st + o1) + qgdo1 + qgso1 + qgb1;
            vf4 qbt0 = vf4_load(t->qb_st + o0) - qgb0;
            vf4 qbt1 = vf4_load(t->qb_st + o1) - qgb1;
            vf4 qdr0 = vf4_load(t->qd_st + o0);
            vf4 qdr1 = vf4_load(t->qd_st + o1);
            vf4 qdt0 = vf4_sel(vld1q_u32(t->m_fwd + o0), qdr0 - qgdo0, -(qgt0 + qbt0 + (qdr0 - qgso0)));
            vf4 qdt1 = vf4_sel(vld1q_u32(t->m_fwd + o1), qdr1 - qgdo1, -(qgt1 + qbt1 + (qdr1 - qgso1)));
            vf4 qbd0 = vf4_load(t->V_pri + o0), qbd1 = vf4_load(t->V_pri + o1);

            vf4_store(t->qg_st + o0, qgt0);
            vf4_store(t->qg_st + o1, qgt1);
            vf4_store(t->qd_st + o0, qdt0 - qbd0);
            vf4_store(t->qd_st + o1, qdt1 - qbd1);
            vf4_store(t->qb_st + o0, qbt0 + qbd0 + vf4_load(t->Vbs + o0));
            vf4_store(t->qb_st + o1, qbt1 + qbd1 + vf4_load(t->Vbs + o1));
        }
    } else {
        for (int k = 0; k < nv; k++) {
            const int off = k * 4;
            vf4 vgd   = vf4_load(t->vgd + off);
            vf4 vgs   = vf4_load(t->vgs + off);
            vf4 vgb   = vf4_load(t->vgb + off);
            vm4 m_fwd = vld1q_u32(t->m_fwd + off);

            vf4 T0   = vgd + vf4_set1(B4F_DELTA_1);
            vf4 T1   = vf4_sqrt(T0 * T0 + vf4_set1(4.0f * B4F_DELTA_1));
            vf4 T2   = vf4_sel(vf4_gt(T0, z0), vf4_div(vf4_set1(-2.0f * B4F_DELTA_1), T0 + T1), half * (T0 - T1));
            vf4 u_d  = vf4_set1(-4.0f * pp->inv_ckappad) * T2;
            vf4 T4   = vf4_sqrt(vf4_max(one + u_d, pfloor));
            vf4 T4m1 = vf4_div(u_d, T4 + one);
            vf4 qgdo = vf4_set1(pp->cgdo_tot) * vgd - vf4_set1(pp->weffCV_cgdl) * (T2 + vf4_set1(pp->half_ckappad) * T4m1);

            vf4 T0s   = vgs + vf4_set1(B4F_DELTA_1);
            vf4 T1s   = vf4_sqrt(T0s * T0s + vf4_set1(4.0f * B4F_DELTA_1));
            vf4 T2s   = vf4_sel(vf4_gt(T0s, z0), vf4_div(vf4_set1(-2.0f * B4F_DELTA_1), T0s + T1s), half * (T0s - T1s));
            vf4 u_s   = vf4_set1(-4.0f * pp->inv_ckappas) * T2s;
            vf4 T4s   = vf4_sqrt(vf4_max(one + u_s, pfloor));
            vf4 T4sm1 = vf4_div(u_s, T4s + one);
            vf4 qgso  = vf4_set1(pp->cgso_tot) * vgs - vf4_set1(pp->weffCV_cgsl) * (T2s + vf4_set1(pp->half_ckappas) * T4sm1);

            if (pp->f_nf_ne1) {
                vf4 b_nf = vf4_set1(pp->nf);
                qgdo = qgdo * b_nf;
                qgso = qgso * b_nf;
            }

            vf4 qbs       = vf4_load(t->Vbs   + off);
            vf4 qbd       = vf4_load(t->V_pri + off);
            vf4 qgate     = vf4_load(t->qg_st + off);
            vf4 qbulk     = vf4_load(t->qb_st + off);
            vf4 qdrn      = vf4_load(t->qd_st + off);
            vf4 qgb       = vf4_set1(pp->cgbo) * vgb;
            vf4 qgate_tot = qgate + qgdo + qgso + qgb;
            vf4 qbulk_tot = qbulk - qgb;
            vf4 qdrn_fwd  = qdrn - qgdo;
            vf4 qsrc_rev  = qdrn - qgso;
            vf4 qdrn_rev  = -(qgate_tot + qbulk_tot + qsrc_rev);
            vf4 qdrn_tot  = vf4_sel(m_fwd, qdrn_fwd, qdrn_rev);

            vf4_store(t->qg_st + off, qgate_tot);
            vf4_store(t->qd_st + off, qdrn_tot - qbd);
            vf4_store(t->qb_st + off, qbulk_tot + qbd + qbs);
        }
    }
}

/* Stage 5: Exact FP64 Widening, gmin Leakage, NIintegrate, -F_mos Assembly & Anchor/Slopes */
static __attribute__((noinline, noclone)) void
b4f24_stage5_finalize(
    const BSIM4Arm64PParamF32 * restrict pp,
    const BSIM4ApplePParam * restrict pp64,
    const BSIM4F32Soa24 * restrict t,
    BSIM4AppleCheck * const * restrict cpts,
    BSIM4AppleStamp * const * restrict spts,
    BSIM4AppleL2 * const * restrict l2pts,
    int nact,
    const double * restrict vds_in,
    const double * restrict vgs_in,
    const double * restrict vbs_in,
    double ckt_gmin,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    uint32_t same_step_mask,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3,
    double * restrict out_rd,
    double * restrict out_rg_pos,
    double * restrict out_rb,
    double * restrict out_rs)
{
    const uint32_t fwd_bits = t->fwd_bits;

    for (int l = 0; l < nact; l++) {
        BSIM4AppleCheck * restrict c  = cpts[l];
        BSIM4AppleStamp * restrict sp = spts[l];
        BSIM4AppleL2    * restrict l2 = l2pts[l];
        const int st = c->stateBase;

        const double vd    = vds_in[l];
        const double vg    = vgs_in[l];
        const double vb    = vbs_in[l];
        const double vbd_l = t->vbd_d[l];
        const double vgb_l = t->vgb_d[l];
        const int is_fwd   = (int)((fwd_bits >> l) & 1u);

        sp->von     = (double)t->Vth[l];
        c->last_vds = vd;
        c->last_vgs = vg;
        c->last_vbs = vb;

        /* NIintegrate into CKTstate0 & update l2->base_cq* / q*_st / a_v* */
        const double qb = (double)t->qb_st[l];
        const double qg = (double)t->qg_st[l];
        const double qd = (double)t->qd_st[l];
        double cqb, cqg, cqd;
        if (same_step_mask & (1u << l)) {
            cqb = l2->base_cqb + ag0 * (qb - l2->qb_st);
            cqg = l2->base_cqg + ag0 * (qg - l2->qg_st);
            cqd = l2->base_cqd + ag0 * (qd - l2->qd_st);
        } else if (is_gear3) {
            cqb = ag3 * s3[st + 11] + ag2 * s2[st + 11] + ag1 * s1[st + 11] + ag0 * qb;
            cqg = ag3 * s3[st + 13] + ag2 * s2[st + 13] + ag1 * s1[st + 13] + ag0 * qg;
            cqd = ag3 * s3[st + 15] + ag2 * s2[st + 15] + ag1 * s1[st + 15] + ag0 * qd;
        } else if (is_gear2) {
            cqb = ag2 * s2[st + 11] + ag1 * s1[st + 11] + ag0 * qb;
            cqg = ag2 * s2[st + 13] + ag1 * s1[st + 13] + ag0 * qg;
            cqd = ag2 * s2[st + 15] + ag1 * s1[st + 15] + ag0 * qd;
        } else if (is_trap2) {
            cqb = -s1[st + 12] * ag1 + ag0 * (qb - s1[st + 11]);
            cqg = -s1[st + 14] * ag1 + ag0 * (qg - s1[st + 13]);
            cqd = -s1[st + 16] * ag1 + ag0 * (qd - s1[st + 15]);
        } else {
            cqb = ag0 * qb + ag1 * s1[st + 11];
            cqg = ag0 * qg + ag1 * s1[st + 13];
            cqd = ag0 * qd + ag1 * s1[st + 15];
        }

        l2->base_cqb = cqb;
        l2->base_cqg = cqg;
        l2->base_cqd = cqd;
        l2->qb_st    = qb;
        l2->qg_st    = qg;
        l2->qd_st    = qd;
        l2->a_vds    = vd;
        l2->a_vgs    = vg;
        l2->a_vbs    = vb;
        l2->a_vbd    = vbd_l;

        s0[st + 0]  = vbd_l;
        s0[st + 1]  = vb;
        s0[st + 2]  = vg;
        s0[st + 3]  = vd;
        s0[st + 11] = qb;
        s0[st + 12] = cqb;
        s0[st + 13] = qg;
        s0[st + 14] = cqg;
        s0[st + 15] = qd;
        s0[st + 16] = cqd;

        /* Exact fp64 diode gmin leakage + terminal current & -F_mos assembly */
        const double cbs_d    = (double)t->cbs_diode[l];
        const double cbd_d    = (double)t->cbd_diode[l];
        const double cbs      = cbs_d + ckt_gmin * vb;
        const double cbd      = cbd_d + ckt_gmin * vbd_l;
        const double cdrain_d = (double)t->cdrain[l];
        const double isub_d   = pp->f_isub    ? (double)t->Isub[l]  : 0.0;
        const double igidl_d  = pp->f_gidl_en ? (double)t->Igidl[l] : 0.0;
        const double igisl_d  = pp->f_gisl_en ? (double)t->Igisl[l] : 0.0;

        const double id_f   = cdrain_d + isub_d - cbd + igidl_d;
        const double id_r   = cdrain_d + cbd - igidl_d;
        const double id_tot = is_fwd ? id_f : id_r;
        const double ib_tot = cbs + cbd - igidl_d - igisl_d - isub_d;

        c->Idtot = id_tot;
        c->Ibtot = ib_tot;
        l2->base_Idtot = id_tot;
        l2->base_Ibtot = ib_tot;

        const double id_dc_leave = is_fwd ? id_f : -id_r;
        const double mtype       = l2->mtype;
        const double r_g_pos     = cqg * mtype;
        const double r_d         = -(id_dc_leave + cqd) * mtype;
        const double r_b         = -(ib_tot + cqb) * mtype;
        const double r_s         = r_g_pos - (r_d + r_b);

        out_rd[l]     = r_d;
        out_rg_pos[l] = r_g_pos;
        out_rb[l]     = r_b;
        out_rs[l]     = r_s;

        if (c->phys_valid) {
            /* Re-anchor cached DC & charge intercepts at (vd, vg, vb) so stationary cache stays valid! */
            const double g44   = l2->mdc44 - (c->has_dint ? sp->mgd : 0.0);
            const double vds_u = vd * pp64->type;
            const double vgs_u = vg * pp64->type;
            const double vbs_u = vb * pp64->type;
            l2->mdc_rhsd = (-id_dc_leave * mtype) + (g44 * vds_u + l2->mdc46 * vgs_u - l2->mdc48 * vbs_u);
            l2->mdc_rhsb = (-ib_tot      * mtype) + (l2->mdc58 * vds_u + l2->mdc59 * vgs_u + l2->mdc61 * vbs_u);
            l2->mdc_rhss = -(l2->mdc_rhsd + l2->mdc_rhsb);
            l2->q_lin_g  = -l2->Cggb * vgb_l + l2->Cgdb * vbd_l + l2->Cgsb * vb;
            l2->q_lin_d  = -l2->Cdgb * vgb_l + l2->Cddb * vbd_l + l2->Cdsb * vb;
            l2->q_lin_b  = -l2->Cbgb * vgb_l + l2->Cbdb * vbd_l + l2->Cbsb * vb;
        } else {
            /* Update convTest slopes at the new operating region so turned-off MOSFETs
             * never retain stale millisiemens conductances from a prior ON state! */
            const double n_d     = (double)t->n[l];
            const double vge_d   = (double)t->Vgsteff[l];
            const double vge_den = (vge_d > n_d * pp64->vtm) ? vge_d : (n_d * pp64->vtm);
            const double inv_vge = 1.0 / vge_den;
            const double gm_est  = cdrain_d * inv_vge;
            const double gmb_est = ((n_d > 1.0) ? (n_d - 1.0) : 0.0) * gm_est;
            const double ids_nf  = pp64->f_nf_ne1 ? ((double)t->Ids[l] * pp64->nf) : (double)t->Ids[l];
            const double gds_est = ids_nf * (double)t->dvdseff_dvd[l] + cdrain_d / (double)t->Va[l] + ckt_gmin;
            const double gbs_est = fabs(cbs_d) * pp64->invNvtms + ckt_gmin;
            const double gbd_est = fabs(cbd_d) * pp64->invNvtmd + ckt_gmin;
            const double gsub_g  = isub_d * inv_vge;

            c->cd_g = gm_est + (is_fwd ? gsub_g : 0.0);
            c->cd_b = is_fwd ? (gmb_est - gbd_est) : (gmb_est + gbd_est);
            c->cd_d = is_fwd ? (gds_est + gbd_est) : -(gds_est + gm_est + gmb_est + gbd_est);
            c->cb_g = -gsub_g;
            c->cb_b = gbd_est + gbs_est;
            c->cb_d = -gbd_est;
        }
    }
}

void
bsim4_arm64_eval_batch24_f32_rhs_only(
    const BSIM4Arm64PParamF32 * restrict pp,
    const BSIM4ApplePParam * restrict pp64,
    const BSIM4Arm64JctF32 * const jpts[24],
    BSIM4AppleCheck * const cpts[24],
    BSIM4AppleStamp * const spts[24],
    BSIM4AppleL2 * const l2pts[24],
    int nact,
    const double vds_in[24],
    const double vgs_in[24],
    const double vbs_in[24],
    double ckt_gmin,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    uint32_t same_step_mask,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3,
    double out_rd[24],
    double out_rg_pos[24],
    double out_rb[24],
    double out_rs[24])
{
    if (nact <= 0)
        return;
    if (nact > 24)
        nact = 24;

    const int nv = (nact + 3) >> 2;
    const BSIM4Arm64JctF32 *jpts_pad[24];
    for (int l = 0; l < nact; l++)
        jpts_pad[l] = jpts[l];
    for (int l = nact; l < nv * 4; l++)
        jpts_pad[l] = jpts[nact - 1];

    BSIM4F32Soa24 tile;
    b4f24_stage0_setup_diodes(pp, jpts_pad, &tile, nact, nv, vds_in, vgs_in, vbs_in);
    b4f24_stage1_vth_vgsteff(pp, &tile, nv);
    b4f24_stage2_mob_vdseff(pp, &tile, nv);
    b4f24_stage3_drain_gidl(pp, &tile, nv);
    b4f24_stage4a_cv(pp, &tile, nv);
    b4f24_stage4b_jct_ovlp(pp, jpts_pad, &tile, nv);
    b4f24_stage5_finalize(pp, pp64, &tile, cpts, spts, l2pts, nact,
                          vds_in, vgs_in, vbs_in, ckt_gmin,
                          ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2,
                          same_step_mask, s0, s1, s2, s3,
                          out_rd, out_rg_pos, out_rb, out_rs);
}

void
bsim4_arm64_eval_batch_f32_rhs_only(
    const BSIM4Arm64PParamF32 * restrict pp,
    const BSIM4ApplePParam * restrict pp64,
    const BSIM4Arm64JctF32 * const jpts[4],
    BSIM4AppleCheck * const cpts[4],
    BSIM4AppleStamp * const spts[4],
    BSIM4AppleL2 * const l2pts[4],
    int nact,
    const double vds_in[4],
    const double vgs_in[4],
    const double vbs_in[4],
    double cur_gmin,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    unsigned int same_step_mask,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3,
    double out_rd[4],
    double out_rg_pos[4],
    double out_rb[4],
    double out_rs[4])
{
    if (nact <= 0)
        return;
    if (nact > 4)
        nact = 4;

    const BSIM4Arm64JctF32 *jpts_pad[4];
    for (int l = 0; l < nact; l++)
        jpts_pad[l] = jpts[l];
    for (int l = nact; l < 4; l++)
        jpts_pad[l] = jpts[nact - 1];

    BSIM4F32Soa24 tile;
    b4f24_stage0_setup_diodes(pp, jpts_pad, &tile, nact, 1, vds_in, vgs_in, vbs_in);
    b4f24_stage1_vth_vgsteff(pp, &tile, 1);
    b4f24_stage2_mob_vdseff(pp, &tile, 1);
    b4f24_stage3_drain_gidl(pp, &tile, 1);
    b4f24_stage4a_cv(pp, &tile, 1);
    b4f24_stage4b_jct_ovlp(pp, jpts_pad, &tile, 1);
    b4f24_stage5_finalize(pp, pp64, &tile, cpts, spts, l2pts, nact,
                          vds_in, vgs_in, vbs_in, cur_gmin,
                          ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2,
                          (uint32_t)same_step_mask, s0, s1, s2, s3,
                          out_rd, out_rg_pos, out_rb, out_rs);
}

#undef vf4_jct_gather_at

#endif /* B4_APPLE_DEFINE_KERNEL */

#endif /* NGSPICE_OPT_BSIM4_FP32 && NGSPICE_OPT_SIMD && ARCH_HAS_NEON */
#endif /* NGSPICE_BSIM4_ARM64_FP32_H */
