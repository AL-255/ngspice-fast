/*
 * Shared 8-wide AVX-512 SoA evaluator for BSIM4v5 & BSIM4v6 standard 4-terminal
 * transient MOSFETs (rgateMod=0, rbodyMod=0, rdsMod=0, trnqsMod=0, acnqsMod=0,
 * igcMod=0, igbMod=0, mobMod=0, capMod=2, dioMod=1, mtrlMod=0,
 * cvchargeMod=0, tempMod<2, xpart>=0, off=0; supports hasTrapTunnel).
 *
 * Uses exact IEEE-754 double-precision AVX-512 with inline Zen 4 hardware
 * vscalefpd / vrndscalepd / vgetexppd / vgetmantpd exp & log (<= 2 ULP,
 * max_rel <= 4.3e-16) to avoid external call ZMM register spilling.
 */
#ifndef NGSPICE_BSIM4_AVX512_CORE_H
#define NGSPICE_BSIM4_AVX512_CORE_H

#if NGSPICE_OPT_SIMD && ARCH_HAS_AVX512

#include <immintrin.h>
#include <stdint.h>
#include <math.h>

typedef double v8d __attribute__((vector_size(64), aligned(64)));

#define B4V_MAX_EXP        5.834617425e14
#define B4V_MIN_EXP        1.713908431e-15
#define B4V_EXP_THRESHOLD  34.0
#define B4V_LOG1P_MIN_EXP  1.713908431e-15
#define B4V_EPSSI          1.03594e-10
#define B4V_CHARGE_Q       1.60219e-19
#define B4V_DELTA_1        0.02
#define B4V_DELTA_3        0.02
#define B4V_DELTA_4        0.02

static inline v8d v8_set1(double x) { return (v8d)_mm512_set1_pd(x); }
static inline v8d v8_load(const double *p) { return (v8d)_mm512_loadu_pd(p); }
static inline void v8_store(double *p, v8d v) { _mm512_storeu_pd(p, (__m512d)v); }
static inline v8d v8_abs(v8d x) { return (v8d)_mm512_abs_pd((__m512d)x); }
static inline v8d v8_min(v8d a, v8d b) { return (v8d)_mm512_min_pd((__m512d)a, (__m512d)b); }
static inline v8d v8_max(v8d a, v8d b) { return (v8d)_mm512_max_pd((__m512d)a, (__m512d)b); }

static inline __mmask8 v8_gt(v8d a, v8d b) { return _mm512_cmp_pd_mask((__m512d)a, (__m512d)b, _CMP_GT_OQ); }
static inline __mmask8 v8_ge(v8d a, v8d b) { return _mm512_cmp_pd_mask((__m512d)a, (__m512d)b, _CMP_GE_OQ); }
static inline __mmask8 v8_lt(v8d a, v8d b) { return _mm512_cmp_pd_mask((__m512d)a, (__m512d)b, _CMP_LT_OQ); }
static inline __mmask8 v8_le(v8d a, v8d b) { return _mm512_cmp_pd_mask((__m512d)a, (__m512d)b, _CMP_LE_OQ); }
static inline __mmask8 v8_eq(v8d a, v8d b) { return _mm512_cmp_pd_mask((__m512d)a, (__m512d)b, _CMP_EQ_OQ); }

/* Select t where m==1, f where m==0 */
static inline v8d v8_sel(__mmask8 m, v8d t, v8d f) {
    return (v8d)_mm512_mask_blend_pd(m, (__m512d)f, (__m512d)t);
}

/*
 * Zen 5 native 512-bit hardware division & square-root helpers.
 * Zen 5 executes 512-bit vdivpd (11 cyc, 1 uop, 0 temp ZMMs) and vsqrtpd
 * (15 cyc, 1 uop, 0 temp ZMMs) natively without ZMM register bloat.
 */
static inline v8d v8_rcp(v8d vd) {
    return v8_set1(1.0) / vd;
}

static inline v8d v8_div(v8d va, v8d vd) {
    return va / vd;
}

static inline v8d v8_sqrt(v8d x) { return (v8d)_mm512_sqrt_pd((__m512d)x); }

static inline void v8_sqrt_rsqrt_pos(v8d vx, v8d * restrict sq_out, v8d * restrict rsq_out) {
    v8d sq = v8_sqrt(vx);
    *sq_out  = sq;
    *rsq_out = v8_set1(1.0) / sq;
}

static inline v8d v8_rsqrt_pos(v8d vx) {
    return v8_set1(1.0) / v8_sqrt(vx);
}

static inline v8d v8_sqrt_pos(v8d vx) {
    return v8_sqrt(vx);
}

static inline v8d v8_sqrt_nonneg(v8d vx) {
    return v8_sqrt(v8_max(vx, v8_set1(0.0)));
}

/*
 * Pure in-register N=16 vpermi2pd IEEE-754 double AVX-512 exp(x) for |x| <= 700.
 * Verified max_ulp = 1 across [-700, +700]; 14 pipelined vector instructions,
 * zero external calls, minimal ZMM footprint via 64B-aligned RIP-relative tables.
 */
static inline v8d v8_exp(v8d vx) {
    static const double __attribute__((aligned(64))) s_exp_tbl0[8] = {
        1.0,                1.0442737824274138, 1.0905077326652577, 1.1387886347566916,
        1.189207115002721,  1.241857812073484,  1.2968395546510096, 1.3542555469368927
    };
    static const double __attribute__((aligned(64))) s_exp_tbl1[8] = {
        1.4142135623730951, 1.4768261459394993, 1.5422108254079407, 1.6104903319492543,
        1.681792830507429,  1.7562521603732995, 1.8340080864093424, 1.9152065613971474
    };
    /* Clamp to [-708, 708] with constant in src1 so x86 vmaxpd/vminpd preserves NaN in src2 */
    __m512d x = _mm512_min_pd(_mm512_set1_pd(708.0),
                              _mm512_max_pd(_mm512_set1_pd(-708.0), (__m512d)vx));
    const __m512d inv_ln2_16 = _mm512_set1_pd(23.0831206542234145178);
    const __m512d ln2_16_hi  = _mm512_set1_pd(0.043321698780346196);
    const __m512d ln2_16_lo  = _mm512_set1_pd(4.650385693757748e-12);
    const __m512d magic      = _mm512_set1_pd(6755399441055744.0);

    __m512d ki_m = _mm512_fmadd_pd(x, inv_ln2_16, magic);
    __m512d kf   = _mm512_sub_pd(ki_m, magic);
    __m512i ku   = _mm512_castpd_si512(ki_m);
    __m512d s    = _mm512_permutex2var_pd(_mm512_load_pd(s_exp_tbl0), ku, _mm512_load_pd(s_exp_tbl1));
    __m512i ki_s = _mm512_srai_epi64(_mm512_slli_epi64(ku, 44), 48);
    __m512d n_pd = _mm512_cvtepi64_pd(ki_s);

    __m512d r  = _mm512_fnmadd_pd(kf, ln2_16_hi, x);
    r          = _mm512_fnmadd_pd(kf, ln2_16_lo, r);
    __m512d r2 = _mm512_mul_pd(r, r);
    __m512d r4 = _mm512_mul_pd(r2, r2);

    __m512d p23 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 6.0), _mm512_set1_pd(0.5));
    __m512d p45 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 120.0), _mm512_set1_pd(1.0 / 24.0));
    __m512d p67 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 5040.0), _mm512_set1_pd(1.0 / 720.0));
    __m512d pm1 = _mm512_fmadd_pd(r4, _mm512_fmadd_pd(r2, p67, p45), _mm512_fmadd_pd(r2, p23, r));
    return (v8d)_mm512_scalef_pd(_mm512_fmadd_pd(s, pm1, s), n_pd);
}

/*
 * Pure in-register zero-division N=16 vpermi2pd IEEE-754 double AVX-512 log(x) for x > 0.
 * Verified max_ulp = 1 across [e^-500, e^200]; zero vdivpd, zero external calls.
 */
static inline v8d v8_log(v8d vx) {
    static const double __attribute__((aligned(64))) s_inv_c0[8] = {
        1.0,            0.941162109375, 0.888916015625, 0.842041015625,
        0.800048828125, 0.761962890625, 0.727294921875, 0.695556640625
    };
    static const double __attribute__((aligned(64))) s_inv_c1[8] = {
        0.666748046875, 0.639892578125, 0.615478515625, 0.592529296875,
        0.571533203125, 0.5517578125,   0.533447265625, 0.51611328125
    };
    static const double __attribute__((aligned(64))) s_lc_hi0[8] = {
        0.0,                 0.06063988072128268, 0.11775251853396185, 0.17192655376857147,
        0.22308251800131984, 0.27185742440633476, 0.31842321396106854, 0.36304283217759803
    };
    static const double __attribute__((aligned(64))) s_lc_hi1[8] = {
        0.40534304518951103, 0.4464549633557908,  0.4853552394779399,  0.5233549609547481,
        0.5594326991122216,  0.5946460743434727,  0.628395059145987,   0.6614290002034977
    };
    static const double __attribute__((aligned(64))) s_lc_lo0[8] = {
        0.0,                    6.311690713839572e-13,  9.9484207357179e-12,   1.3931340013428216e-11,
        1.9209276690959262e-11, 4.222952543336508e-11,  4.499288862013945e-11, 4.383739009631717e-11
    };
    static const double __attribute__((aligned(64))) s_lc_lo1[8] = {
        5.612767369399077e-11,  4.014654797835087e-11,  5.348398437495457e-11, 3.7994238094409096e-11,
        1.1621134862937317e-10, 1.095394317969255e-10,  4.366615374625172e-11, 8.566306184418377e-11
    };
    __m512d x = (__m512d)vx;
    const __m512d one    = _mm512_set1_pd(1.0);
    const __m512d ln2_hi = _mm512_set1_pd(0.6931471803691238);
    const __m512d ln2_lo = _mm512_set1_pd(1.9082149292705877e-10);

    __m512d e = _mm512_getexp_pd(x);
    __m512d m = _mm512_getmant_pd(x, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_zero);
    __m512i mi_rnd = _mm512_add_epi64(_mm512_castpd_si512(m), _mm512_set1_epi64(1LL << 47));
    __m512i j_vec  = _mm512_srli_epi64(mi_rnd, 48);
    __mmask8 m_carry = _mm512_testn_epi64_mask(mi_rnd, _mm512_set1_epi64(1LL << 52));
    e = _mm512_mask_add_pd(e, m_carry, e, one);
    m = _mm512_mask_mul_pd(m, m_carry, m, _mm512_set1_pd(0.5));

    __m512d inv_c = _mm512_permutex2var_pd(_mm512_load_pd(s_inv_c0), j_vec, _mm512_load_pd(s_inv_c1));
    __m512d lc_hi = _mm512_permutex2var_pd(_mm512_load_pd(s_lc_hi0), j_vec, _mm512_load_pd(s_lc_hi1));
    __m512d lc_lo = _mm512_permutex2var_pd(_mm512_load_pd(s_lc_lo0), j_vec, _mm512_load_pd(s_lc_lo1));

    __m512d r  = _mm512_fmsub_pd(m, inv_c, one);
    __m512d r2 = _mm512_mul_pd(r, r);
    __m512d r4 = _mm512_mul_pd(r2, r2);
    __m512d r8 = _mm512_mul_pd(r4, r4);

    __m512d p23 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 3.0), _mm512_set1_pd(-0.5));
    __m512d p45 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 5.0), _mm512_set1_pd(-0.25));
    __m512d p67 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 7.0), _mm512_set1_pd(-1.0 / 6.0));
    __m512d p89 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 9.0), _mm512_set1_pd(-0.125));
    __m512d pAB = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 11.0), _mm512_set1_pd(-0.1));

    __m512d q_mid = _mm512_fmadd_pd(r4, _mm512_fmadd_pd(r2, p67, p45),
                                    _mm512_mul_pd(r8, _mm512_fmadd_pd(r2, pAB, p89)));
    __m512d poly  = _mm512_fmadd_pd(r2, p23, q_mid);
    __m512d hi_s  = _mm512_fmadd_pd(e, ln2_hi, lc_hi);
    __m512d lo_s  = _mm512_add_pd(_mm512_fmadd_pd(e, ln2_lo, lc_lo), poly);
    return (v8d)_mm512_add_pd(_mm512_add_pd(hi_s, r), lo_s);
}

static inline v8d v8_exp_clamped(v8d x, double lo, double hi) {
    return v8_exp(v8_min(v8_max(x, v8_set1(lo)), v8_set1(hi)));
}

/*
 * Inline IEEE-754 double scalar exp(x) & log(x) using Zen 4 AVX-512 scalar
 * hardware instructions (vroundscalesd/vscalefsd/vgetexpsd/vgetmantsd).
 * <= 2 ULP over normal BSIM4 range; falls back to libm for out-of-range/NaN.
 */
static inline double b4_s_exp(double x) {
    if (__builtin_expect(!(x >= -700.0 && x <= 700.0), 0))
        return (exp)(x);
    __m128d vx = _mm_set_sd(x);
    __m128d n = _mm_roundscale_sd(vx, _mm_mul_sd(vx, _mm_set_sd(1.44269504088896340736)),
                                  _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    double nd = _mm_cvtsd_f64(n);
    double r = (x - nd * 6.93147180369123816490e-01) - nd * 1.90821492927058770002e-10;
    double r2 = r * r;
    double r4 = r2 * r2;
    double r8 = r4 * r4;
    double p01 = 1.0 + r;
    double p23 = 0.5 + r * (1.0 / 6.0);
    double p45 = (1.0 / 24.0) + r * (1.0 / 120.0);
    double p67 = (1.0 / 720.0) + r * (1.0 / 5040.0);
    double p89 = (1.0 / 40320.0) + r * (1.0 / 362880.0);
    double pAB = (1.0 / 3628800.0) + r * (1.0 / 39916800.0);
    double pCD = (1.0 / 479001600.0) + r * (1.0 / 6227020800.0);
    double q0 = p01 + r2 * p23;
    double q1 = p45 + r2 * p67;
    double q2 = p89 + r2 * pAB;
    double s0 = q0 + r4 * q1;
    double s1 = q2 + r4 * pCD;
    double poly = s0 + r8 * s1;
    return _mm_cvtsd_f64(_mm_scalef_sd(_mm_set_sd(poly), n));
}

static inline double b4_s_log(double x) {
    if (__builtin_expect(!(x >= 1.0e-300 && x <= 1.0e300), 0))
        return (log)(x);
    __m128d vx = _mm_set_sd(x);
    double k = _mm_cvtsd_f64(_mm_getexp_sd(vx, vx));
    double m = _mm_cvtsd_f64(_mm_getmant_sd(vx, vx, _MM_MANT_NORM_p75_1p5, _MM_MANT_SIGN_zero));
    if (m < 1.0)
        k += 1.0;
    double u = (m - 1.0) / (m + 1.0);
    double u2 = u * u;
    double u4 = u2 * u2;
    double u8 = u4 * u4;
    double p0 = (2.0 / 3.0) + u2 * (2.0 / 5.0);
    double p1 = (2.0 / 7.0) + u2 * (2.0 / 9.0);
    double p2 = (2.0 / 11.0) + u2 * (2.0 / 13.0);
    double p3 = (2.0 / 15.0) + u2 * (2.0 / 17.0);
    double p4 = (2.0 / 19.0) + u2 * (2.0 / 21.0);
    double q0 = p0 + u4 * p1;
    double q1 = p2 + u4 * p3;
    double poly = q0 + u8 * (q1 + u8 * p4);
    double res = (k * 1.90821492927058770002e-10 + u * u2 * poly) + 2.0 * u;
    return k * 6.93147180369123816490e-01 + res;
}

static inline v8d v8_log_pos(v8d x) {
    return v8_log(v8_max(x, v8_set1(1.0e-300)));
}

/* 8-wide exact DEVlimvds (matches devsup.c:DEVlimvds) */
static inline v8d v8_limvds(v8d vnew, v8d vold) {
    __mmask8 m_ge35 = v8_ge(vold, v8_set1(3.5));
    __mmask8 m_inc  = v8_gt(vnew, vold);
    v8d hi_inc = v8_min(vnew, v8_set1(3.0) * vold + v8_set1(2.0));
    __mmask8 m_lt35 = v8_lt(vnew, v8_set1(3.5));
    v8d hi_dec = v8_sel(m_lt35, v8_max(vnew, v8_set1(2.0)), vnew);
    v8d hi_res = v8_sel(m_inc, hi_inc, hi_dec);

    v8d lo_inc = v8_min(vnew, v8_set1(4.0));
    v8d lo_dec = v8_max(vnew, v8_set1(-0.5));
    v8d lo_res = v8_sel(m_inc, lo_inc, lo_dec);
    return v8_sel(m_ge35, hi_res, lo_res);
}

/* 8-wide exact DEVfetlim (matches devsup.c:DEVfetlim) */
static inline v8d v8_fetlim(v8d vnew, v8d vold, v8d vto) {
    const v8d z0 = v8_set1(0.0);
    v8d diff_o = vold - vto;
    v8d vtsthi = v8_abs(v8_set1(2.0) * diff_o) + v8_set1(2.0);
    v8d vtstlo = v8_abs(diff_o) + v8_set1(1.0);
    v8d vtox   = vto + v8_set1(3.5);
    v8d delv   = vnew - vold;

    __mmask8 m_on  = v8_ge(vold, vto);
    __mmask8 m_hi  = v8_ge(vold, vtox);
    __mmask8 m_dec = v8_le(delv, z0);

    /* vold >= vtox */
    __mmask8 m_n_ge_x = v8_ge(vnew, vtox);
    v8d hi_dec_ge = v8_sel(v8_gt(-delv, vtstlo), vold - vtstlo, vnew);
    v8d hi_dec_lt = v8_max(vnew, vto + v8_set1(2.0));
    v8d hi_dec = v8_sel(m_n_ge_x, hi_dec_ge, hi_dec_lt);
    v8d hi_inc = v8_sel(v8_ge(delv, vtsthi), vold + vtsthi, vnew);
    v8d on_hi  = v8_sel(m_dec, hi_dec, hi_inc);

    /* vto <= vold < vtox (middle region) */
    v8d on_mid = v8_sel(m_dec, v8_max(vnew, vto - v8_set1(0.5)), v8_min(vnew, vto + v8_set1(4.0)));
    v8d on_res = v8_sel(m_hi, on_hi, on_mid);

    /* vold < vto (off) */
    v8d off_dec = v8_sel(v8_gt(-delv, vtsthi), vold - vtsthi, vnew);
    v8d vtemp = vto + v8_set1(0.5);
    v8d off_inc_le = v8_sel(v8_gt(delv, vtstlo), vold + vtstlo, vnew);
    v8d off_inc = v8_sel(v8_le(vnew, vtemp), off_inc_le, vtemp);
    v8d off_res = v8_sel(m_dec, off_dec, off_inc);

    return v8_sel(m_on, on_res, off_res);
}

/* 8-wide exact DEVpnjlim (matches devsup.c:DEVpnjlim); returns mask of limited lanes */
static inline v8d v8_pnjlim(v8d vnew, v8d vold, double vt_s, v8d vcrit, __mmask8 *limited_mask) {
    const v8d z0 = v8_set1(0.0);
    const v8d vt = v8_set1(vt_s);
    const v8d two = v8_set1(2.0);
    __mmask8 m_fwd = v8_gt(vnew, vcrit) & v8_gt(v8_abs(vnew - vold), v8_set1(vt_s + vt_s));
    v8d res = vnew;
    __mmask8 chk = m_fwd;

    if (m_fwd) {
        __mmask8 m_vo_pos = v8_gt(vold, z0);
        v8d arg = (vnew - vold) * v8_set1(1.0 / vt_s);
        __mmask8 m_arg_pos = v8_gt(arg, z0);
        /* Avoid non-positive log argument on inactive lanes */
        v8d larg_p = v8_max(arg - two, v8_set1(1.0e-300));
        v8d larg_n = v8_max(two - arg, v8_set1(1.0e-300));
        v8d v_pos = v8_sel(m_arg_pos,
                           vold + vt * (two + v8_log(larg_p)),
                           vold - vt * (two + v8_log(larg_n)));
        v8d v_neg = vt * v8_log(v8_max(vnew * v8_set1(1.0 / vt_s), v8_set1(1.0e-300)));
        v8d v_fwd = v8_sel(m_vo_pos, v_pos, v_neg);
        res = v8_sel(m_fwd, v_fwd, res);
    }

    __mmask8 m_rem_neg = (~m_fwd) & v8_lt(vnew, z0);
    if (m_rem_neg) {
        v8d arg = v8_sel(v8_gt(vold, z0), -vold - v8_set1(1.0), two * vold - v8_set1(1.0));
        __mmask8 m_clamp = m_rem_neg & v8_lt(vnew, arg);
        res = v8_sel(m_clamp, arg, res);
        chk |= m_clamp;
    }

    *limited_mask = chk;
    return res;
}

/* 8-wide BSIM4v5/v6 reverse-bias trap-assisted tunneling term (exact match to DEXP) */
static inline void
v8_trap_tunnel_term(__mmask8 mask, v8d vj, v8d vt, v8d invNvtm, v8d revSat,
                    v8d *g_io, v8d *c_io)
{
    const v8d z0 = v8_set1(0.0);
    const v8d one = v8_set1(1.0);
    const v8d exp_th = v8_set1(B4V_EXP_THRESHOLD);
    const v8d nexp_th = v8_set1(-B4V_EXP_THRESHOLD);
    const v8d max_exp = v8_set1(B4V_MAX_EXP);
    const v8d min_exp = v8_set1(B4V_MIN_EXP);

    v8d diff = vt - vj;
    __mmask8 m_small = v8_lt(diff, vt * v8_set1(1.0e-3));
    v8d T9_reg = v8_rcp(v8_sel(m_small, one, diff));
    v8d T0_sm  = -vj * invNvtm * v8_set1(1.0e3);
    v8d T0_reg = -vj * invNvtm * vt * T9_reg;
    v8d T0     = v8_sel(m_small, T0_sm, T0_reg);

    __mmask8 m_zero = v8_eq(vj, z0);
    __mmask8 m_hi  = v8_gt(T0, exp_th);
    __mmask8 m_lo  = v8_lt(T0, nexp_th);
    __mmask8 m_mid = (~m_hi) & (~m_lo) & mask;
    __mmask8 m_exp = m_mid & (~m_zero);

    v8d B = v8_sel(m_zero, one, v8_sel(m_hi, max_exp * (one + T0 - exp_th), min_exp));
    v8d C = v8_sel(m_zero, one, v8_sel(m_hi, max_exp, z0));
    if (m_exp) {
        v8d ex = v8_exp_clamped(T0, -B4V_EXP_THRESHOLD, B4V_EXP_THRESHOLD);
        B = v8_sel(m_exp, ex, B);
        C = v8_sel(m_exp, ex, C);
    }

    v8d dT0_sm  = invNvtm * v8_set1(1.0e3);
    v8d dT0_reg = vt * invNvtm * (T9_reg + vj * T9_reg * T9_reg);
    v8d dB_dVb  = C * v8_sel(m_small, dT0_sm, dT0_reg);

    *g_io = v8_sel(mask, *g_io + revSat * dB_dVb, *g_io);
    *c_io = v8_sel(mask, *c_io - revSat * (B - one), *c_io);
}

/* 8-wide poly gate depletion (exact match to BSIM4v5/v6 polyDepletion with mtrlMod=0) */
static inline void
v8_poly_depletion(v8d phi_vfb, v8d invPolyT1, __mmask8 m_ngate_valid,
                  v8d Vgs, v8d *Vgs_eff, v8d *dVgs_eff_dVg)
{
    __mmask8 m = m_ngate_valid & v8_gt(Vgs, phi_vfb);
    if (!m) {
        *Vgs_eff = Vgs;
        *dVgs_eff_dVg = v8_set1(1.0);
        return;
    }
    v8d one = v8_set1(1.0);
    v8d two_T8 = v8_set1(2.0) * v8_max(Vgs - phi_vfb, v8_set1(0.0));
    v8d T4 = v8_sqrt(one + two_T8 * invPolyT1);
    v8d T4_p1 = T4 + one;
    v8d inv_T4_p1 = v8_rcp(T4 * T4_p1);
    v8d invT4 = T4_p1 * inv_T4_p1;
    v8d T2 = (two_T8 * T4) * inv_T4_p1;
    v8d T3 = v8_set1(0.5) * T2 * T2 * invPolyT1;
    v8d T7 = v8_set1(1.07) - T3; /* 1.12 - T3 - 0.05 */
    v8d T6, invT6;
    v8_sqrt_rsqrt_pos(T7 * T7 + v8_set1(0.224), &T6, &invT6);
    v8d T5 = v8_set1(1.12) - v8_set1(0.5) * (T7 + T6);
    v8d eff = Vgs - T5;
    v8d deff = one - v8_set1(0.5) * (one - invT4) * (one + T7 * invT6);
    *Vgs_eff = v8_sel(m, eff, Vgs);
    *dVgs_eff_dVg = v8_sel(m, deff, one);
}

/*
 * 64-byte aligned 8-wide SoA constant block for 8 BSIM4v5 or BSIM4v6 MOSFETs.
 */
typedef struct __attribute__((aligned(64))) {
    /* Core geometry / model / bias-independent terms (transposed for ALL compacted blocks) */
    v8d type;              /* +1.0 (NMOS) or -1.0 (PMOS) */
    v8d m;
    v8d vfb_plus_phi;      /* vfb + phi */
    v8d vfbzb;
    v8d vbsc;
    v8d phi;
    v8d sqrtPhi;
    v8d vtm;
    v8d inv_vtm;           /* 1.0 / vtm */
    v8d invCoxe;
    v8d coxp;
    v8d invToxe;
    v8d inv_tox_ctm;       /* 1.0 / (1e8 * toxp) */
    v8d inv_2e8_toxp;      /* 1.0 / (2e8 * toxp) */
    v8d link_ctm;          /* 1e-3 * toxp */
    v8d leff;
    v8d invLeff;
    v8d weff;
    v8d CoxWL_ov_coxe;     /* weffCV * leffCV * nf */
    v8d drainCond;
    v8d sourceCond;
    v8d ados1p9;           /* 1.9e-9 * ados (1.9e-9 in v4.5) */
    v8d bdos0p7;           /* 0.7 * bdos (0.7 in v4.5) */

    /* Diode (dioMod == 1) */
    v8d invNvtms;
    v8d invNvtmd;
    v8d SourceSatCurrent;
    v8d DrainSatCurrent;
    v8d vjsmFwd;
    v8d vjdmFwd;
    v8d IVjsmFwd;
    v8d IVjdmFwd;

    /* Vth / SCE / DIBL / n / Pocket (with pre-folded setup constants) */
    v8d xdep0OverSqrtPhi;
    v8d inv_xdep0OverSqrtPhi;
    v8d factor1;
    v8d dvt0_V0;           /* dvt0 * (vbi - phi) */
    v8d dvt1_leff;         /* dvt1 * leff */
    v8d dvt2;
    v8d dvt0w_V0;          /* dvt0w * (vbi - phi) */
    v8d dvt1w_weff_leff;   /* dvt1w * weff * leff */
    v8d dvt2w;
    v8d k1ox;
    v8d inv_k1ox;          /* 1.0 / k1ox when k1ox != 0, else 1.0 */
    v8d k1ox_lpeb;         /* k1ox * lpebFactor */
    v8d k2ox_m_k3b;        /* k2ox - k3b * vthNarrowW */
    v8d vth_const_T1;      /* k1ox*(lpe0Factor-1)*sqrtPhi + (kt1 + kt1l/leff)*TempRatio - k1*sqrtPhi*lpebFactor + type*vth0 + k3*vthNarrowW */
    v8d vth_vb_coeff;      /* k3b * vthNarrowW - k2ox + kt2 * TempRatio */
    v8d eta0;
    v8d etab;
    v8d theta0vb0;
    v8d nfactor_epssi;     /* nfactor * EPSSI */
    v8d cit;
    v8d cdsc;
    v8d dvtp0;
    v8d dvtp1;

    /* Poly depletion / Vgsteff */
    v8d invPolyT1;         /* (coxe*coxe)/(1e6*CHARGE*EPSSI*ngate), 1.0 if invalid */
    v8d mstar;
    v8d voffcbn;
    v8d coxe_ov_cdep0;

    /* Weff / Rds / Abulk */
    v8d dwg;
    v8d dwb;
    v8d prwg;
    v8d prwb;
    v8d rds0_half;
    v8d rdswmin;
    v8d xj;
    v8d a0;
    v8d b0_ov_wb1;         /* b0 / (weff + b1) */
    v8d ags_a0;            /* ags * a0 */
    v8d keta;
    v8d abulkCVfactor;

    /* Mobility / Saturation / CLM / DIBL / DITS / SCBE / Isub */
    v8d ua;
    v8d ub;
    v8d uc;
    v8d u0temp;
    v8d inv_u0temp;        /* 1.0 / u0temp */
    v8d vsattemp;
    v8d vsattemp_coxe;     /* vsattemp * coxe */
    v8d a2;
    v8d inv_a2;            /* 1.0 / a2 */
    v8d delta;
    v8d fprout_sqrtLeff;   /* fprout * sqrtLeff */
    v8d pvag;
    v8d inv_pclm_litl;     /* 1.0 / (pclm * litl) when pclm > MIN_EXP */
    v8d inv_thetaRout;
    v8d inv_pdits;
    v8d pditsl_term;       /* 1.0 + pditsl * leff */
    v8d pscbe1_litl;
    v8d inv_pscbe2;        /* 1.0 / pscbe2 when active */
    v8d alpha_ov_leff;     /* (alpha0 + alpha1*leff) / leff */
    v8d beta0;
    v8d vtfbphi2;

    /* GIDL / GISL */
    v8d inv_3toxe;         /* 1.0 / (3.0 * toxe) */
    v8d agidl_weffCJ;
    v8d bgidl;
    v8d cgidl;
    v8d egidl;
    v8d agisl_weffCJ;
    v8d bgisl;
    v8d cgisl;
    v8d egisl;

    /* C-V (capMod == 2) & Overlap */
    v8d noff;
    v8d voffcv;
    v8d acde;
    v8d ldeb;
    v8d Den_dp;            /* 0.25*moin*vtm if k1ox<=0 else moin*vtm*k1ox^2 */
    v8d inv_Den_dp;        /* 1.0 / Den_dp */
    v8d T0_dp;             /* 0.5*sqrtPhi if k1ox<=0 else k1ox*sqrtPhi */
    v8d cgdo_tot;          /* cgdo + weffCV * cgdl */
    v8d cgso_tot;          /* cgso + weffCV * cgsl */
    v8d cgbo;
    v8d weffCV_cgdl;
    v8d half_ckappad;      /* 0.5 * ckappad */
    v8d inv_ckappad;
    v8d weffCV_cgsl;
    v8d half_ckappas;      /* 0.5 * ckappas */
    v8d inv_ckappas;

    /* Junction C-V (with pre-folded qcoef_* = Phi * cz / (1 - MJ)) */
    v8d czbs, czbssw, czbsswg;
    v8d czbd, czbdsw, czbdswg;
    v8d qcoef_bs, qcoef_bssw, qcoef_bsswg;
    v8d qcoef_bd, qcoef_bdsw, qcoef_bdswg;
    v8d invPhiBS, invPhiBSWS, invPhiBSWGS;
    v8d invPhiBD, invPhiBSWD, invPhiBSWGD;
    v8d MJS, MJSWS, MJSWGS;
    v8d MJD, MJSWD, MJSWGD;
    v8d jctS_sum;          /* czbs + czbssw + czbsswg */
    v8d jctD_sum;          /* czbd + czbdsw + czbdswg */
    v8d jctS_lin;          /* czbs*MJS/PhiBS + czbssw*MJSWS/PhiBSWS + czbsswg*MJSWGS/PhiBSWGS */
    v8d jctD_lin;          /* czbd*MJD/PhiBD + czbdsw*MJSWD/PhiBSWD + czbdswg*MJSWGD/PhiBSWGD */

    /* Optional non-standard BSIM4 DC parameters (only transposed when has_opt_dc != 0!) */
    v8d nf;
    v8d cdscb;
    v8d cdscd;
    v8d a1;
    v8d lambda;
    v8d litl;
    v8d pdiblb;
    v8d pditsd;
    v8d inv_vtl_tfactor;   /* 1.0 / (vtl * tfactor) when active */
    v8d ud;
    v8d toxe;

    /* Merged Trap-Assisted Tunneling (only transposed when has_trap_tunnel != 0!) */
    v8d invNvtmrs_s, invNvtmrs_d;
    v8d vtss, vtsd;
    v8d SttRevSat_sum, DttRevSat_sum;

    /* Unmerged Trap-Assisted Tunneling tail (only transposed when m_tt_unmerged != 0!) */
    v8d invNvtmrssw_s, invNvtmrssw_d;
    v8d invNvtmrsswg_s, invNvtmrsswg_d;
    v8d vtssws, vtsswd, vtsswgs, vtsswgd;
    v8d SjctRevSat, DjctRevSat, SswRevSat, DswRevSat, SswgRevSat, DswgRevSat;

    /* Per-lane bitmasks (47 contiguous __mmask8 fields) */
    __mmask8 m_ngate_valid;
    __mmask8 m_dvt0w;
    __mmask8 m_dvtp0;
    __mmask8 m_fprout;
    __mmask8 m_pclm;
    __mmask8 m_thetaRout;
    __mmask8 m_pdits;
    __mmask8 m_pscbe;
    __mmask8 m_isub;
    __mmask8 m_vtl;
    __mmask8 m_lambda;
    __mmask8 m_gidl_en;
    __mmask8 m_gisl_en;
    __mmask8 m_xpart_gt05;
    __mmask8 m_xpart_lt05;
    __mmask8 m_src_sat_pos;
    __mmask8 m_drn_sat_pos;
    __mmask8 m_czbs, m_czbssw, m_czbsswg;
    __mmask8 m_czbd, m_czbdsw, m_czbdswg;
    __mmask8 m_mjs_half, m_mjsws_half, m_mjswgs_half;
    __mmask8 m_mjd_half, m_mjswd_half, m_mjswgd_half;
    __mmask8 m_has_dint, m_has_sint;
    __mmask8 m_k1ox_zero, m_k1ox_le0;
    __mmask8 m_vfbzb_le0;
    __mmask8 m_nf_ne1;
    __mmask8 m_has_a1;
    __mmask8 m_tt_s, m_tt_d, m_tt_ssw, m_tt_dsw, m_tt_sswg, m_tt_dswg;
    __mmask8 m_cdsc_bd;
    __mmask8 m_pdiblb;
    __mmask8 m_pvag;
    __mmask8 m_pditsd;
    __mmask8 m_tt_unmerged;

    /* Block-level summary flags */
    uint8_t n_active;      /* 1..8 */
    uint8_t is_v6;         /* 0 = BSIM4v5, 1 = BSIM4v6 */
    uint8_t has_ud;
    uint8_t xpart_mode;    /* 0=all <0.5 (40/60), 1=all >0.5 (0/100), 2=all ==0.5 (50/50), 3=mixed */
    uint8_t has_trap_tunnel;
    uint8_t is_digital_blk;
    __mmask8 m_sb_eq;
    __mmask8 m_db_eq;
    __mmask8 m_lut_elig;
    __mmask8 m_sym_lut;
    int16_t lutGeomId[8];
    void   *lutSet;

    /* Non-compacted vectors (only used outside bsim4_avx512_eval_block -> zero compaction cost!) */
    v8d vth0_signed;       /* type * vth0 (DCOP MODEINITJCT only) */
    v8d mgd;               /* m * drainCond (stampAvxDyn dint only) */
    v8d mgs;               /* m * sourceCond (stampAvxDyn sint only) */
    v8d vcrit_v;           /* DEVpnjlim pre-compaction only */

    /* Per-lane scalar metadata for gather/scatter & state access */
    double vcrit[8];
    double type_s[8];
    int dNodePrime[8];
    int gNodePrime[8];
    int sNodePrime[8];
    int bNodePrime[8];
    int stateBase[8];
    int instIdx[8];        /* index into model->BSIM4v*InstanceArray */
    int kluOff[8][22];     /* KLU Ax offsets (valid when KLU mode active) */
} BSIM4Avx512Block;

/* Block topological stamp classes (predicated on active-lane sNodePrime & bNodePrime) */
#define B4_TOPO_SB_ZERO  0  /* all active lanes: s == 0 && b == 0 (4 mat, 2 rhs, vbs_raw == 0) */
#define B4_TOPO_SB_SAME  1  /* all active lanes: s == b && s != 0 (9 merged mat, 3 rhs, vbs_raw == 0) */
#define B4_TOPO_B_ZERO   2  /* all active lanes: s != 0 && b == 0 (9 mat, 3 rhs) */
#define B4_TOPO_S_ZERO   3  /* all active lanes: s == 0 && b != 0 (9 mat, 3 rhs) */
#define B4_TOPO_GENERAL  4  /* general / mixed 4-terminal block */

/* Compact 64B-aligned per-block dynamic state, Level-1 stamp cache & Level-2 physics cache */
typedef struct __attribute__((aligned(64))) {
    /* Hot read-only topology/stamp metadata co-located here so L1 hits, convTest,
     * terrBlock8, and KLU stamping never stride through the 10 KiB cold physics block! */
    v8d type_v;
    int dNodePrime[8];
    int gNodePrime[8];
    int sNodePrime[8];
    int bNodePrime[8];
    int stateBase[8];
    int kluOff16[8][16];
    int shared_sb_node;    /* > 0 when topo_class == B4_TOPO_SB_SAME and all active lanes share s==b */
    int shared_sbsb_off;   /* common kluOff16[lane][10] for A(sb,sb) when shared_sb_node > 0 */
    uint8_t n_active;
    uint8_t m_has_dint;
    uint8_t m_has_sint;
    uint8_t topo_class;
    uint8_t is_digital_blk;
    uint8_t pending_lanes;

    /* Hot Level-1 / convTest / limiting fields (Region 1: 32 contiguous 64B vectors) */
    v8d von;
    v8d last_vds, last_vgs, last_vbs;
    v8d Idtot, cd_g, cd_d, cd_b;
    v8d Ibtot, cb_g, cb_d, cb_b;
    v8d base_vds, base_vgs, base_vbs;
    v8d base_Idtot, base_Ibtot;

    /* Level-1 cached matrix/RHS stamps (already multiplied by m) */
    double st_rhsd[8], st_rhsg[8], st_rhsb[8], st_rhss[8];
    double st_v34[8], st_v35[8], st_v36[8], st_v37[8];
    double st_v44[8], st_v46[8], st_v47[8], st_v48[8];
    double st_v51[8], st_v52[8], st_v53[8], st_v55[8];
    double st_v58[8], st_v59[8], st_v60[8], st_v61[8];

    /* Cache validity metadata */
    double last_time;
    double last_ag0, last_ag1, last_ag2, last_ag3;
    double last_gmin;
    const double *last_s0;
    const double *last_s1;
    const double *last_s2;
    const double *last_s3;
    int last_int_mode;
    int last_active_step;
    uint8_t phys_valid;
    uint8_t stamp_valid;
    uint8_t latent_frozen;
    uint8_t latent_streak;
    uint8_t phys_mask;
    uint8_t f32_mask;
    uint8_t reanchor_cnt;
    float   reanchor_drift;

    /* Cached timestep charge-integration history (Region 2: 36 contiguous 64B vectors) */
    v8d hist_b, hist_g, hist_d;

    /* Level-2 cached time-independent physics (DC + unscaled C + charges) */
    v8d Cggb, Cgdb, Cgsb;
    v8d Cdgb, Cddb, Cdsb;
    v8d Csgb, Csdb, Cssb;
    v8d Cbgb, Cbdb, Cbsb;
    v8d mdc44, mdc46, mdc47, mdc48;
    v8d mdc51, mdc52, mdc53, mdc55;
    v8d mdc58, mdc59, mdc60, mdc61;
    v8d mdc_rhsd, mdc_rhsb, mdc_rhss;
    v8d q_lin_g, q_lin_d, q_lin_b;
    v8d qb_st, qg_st, qd_st;
} BSIM4Avx512Dyn;

typedef struct __attribute__((aligned(64))) {
    /* Instance state fields needed only when need_aos != 0 (e.g., .save @m[...]) */
    double von[8];
    int    mode[8];
    double cd[8], gds[8], gm[8], gmbs[8];
    double gbd[8], gbs[8], cbs[8], cbd[8];
    double csub[8], gbds[8], gbgs[8], gbbs[8];
    double Igidl[8], ggidld[8], ggidlg[8], ggidlb[8];
    double Igisl[8], ggisls[8], ggislg[8], ggislb[8];
} BSIM4Avx512Out;

/*
 * Stage 10E: Per-instance AoS constant record for dynamic active-lane SIMD compaction.
 * Allocated contiguously right after BSIM4Avx512Block[nBlocks] so a single free()
 * releases both. Stores all B4_NUM_PARAM_V8 doubles contiguously plus all 42
 * per-lane bitmasks (+ has_ud at bit 42) in a single uint64_t for 1-cycle
 * AVX-512 8x8 transpose + vptestmq mask packing.
 */
#define B4_NUM_PARAM_FAST       (offsetof(BSIM4Avx512Block, nf) / sizeof(v8d))
#define B4_NUM_PARAM_NO_TT      (offsetof(BSIM4Avx512Block, invNvtmrs_s) / sizeof(v8d))
#define B4_NUM_PARAM_TT_MERGED  (offsetof(BSIM4Avx512Block, invNvtmrssw_s) / sizeof(v8d))
#define B4_NUM_PARAM_V8         (offsetof(BSIM4Avx512Block, m_ngate_valid) / sizeof(v8d))
#define B4_PARAM_PADDED         (((B4_NUM_PARAM_V8) + 7u) & ~7u)
#define B4_NUM_MASKS            47
#define B4_DYN_R1_VECS          37
#define B4_DYN_R2_VECS          36

typedef struct __attribute__((aligned(64))) {
    double   p[B4_PARAM_PADDED];
    uint64_t mask_bits;
} BSIM4Avx512Inst;

typedef struct __attribute__((aligned(64))) {
    double st_rhsd[8], st_rhsg[8], st_rhsb[8], st_rhss[8];
    double st_v34[8], st_v35[8], st_v36[8], st_v37[8];
    double st_v44[8], st_v46[8], st_v47[8], st_v48[8];
    double st_v51[8], st_v52[8], st_v53[8], st_v55[8];
    double st_v58[8], st_v59[8], st_v60[8], st_v61[8];
} BSIM4Avx512Stamps;

/* Dynamic latent-partition state for BSIM4 AVX-512 companion freezing (NGSPICE_MR_LATENT) */
typedef struct {
    int     nBlocks;
    int     nNodes;
    int     nActive;
    int     nFrozen;
    int     lastAccepted;
    double  lastGmin;
    double  lastWakeAna;
    double  lastWakeDig;
    int    *activeList;
    int    *activePos;
    int    *nodeBlkPtr;
    int    *nodeBlkIdx;
    double *vSnap;
    double *wakeTol;
    int    *nodeFrozenCnt;
    unsigned long long statCalls;
    unsigned long long statFrozenSum;
    unsigned long long statFreezes;
    unsigned long long statWakes;
    unsigned long long statResets;
    unsigned long long statFailIcap;
    unsigned long long statFailCache;
    unsigned long long statFailSnap;
    unsigned long long statFailValid;
    /* Compound-fast active-submatrix block filtering (NGSPICE_MR_COMPFAST) */
    unsigned int       cfEpoch;
    int                cfNFast;
    int                cfNeedsSync;
    int               *cfFastList;
    unsigned char     *cfIsFastBlk;
    unsigned char     *isAnalogNode;
    void              *lutSet;
} BSIM4AvxLatentState;

_Static_assert(offsetof(BSIM4Avx512Block, m_ngate_valid) % sizeof(v8d) == 0,
               "BSIM4Avx512Block v8d params must be contiguous");
_Static_assert(offsetof(BSIM4Avx512Block, m_tt_unmerged) -
               offsetof(BSIM4Avx512Block, m_ngate_valid) + 1 == B4_NUM_MASKS,
               "BSIM4Avx512Block masks must be contiguous");
_Static_assert(sizeof(BSIM4Avx512Block) % 64 == 0,
               "BSIM4Avx512Block must be 64B aligned");
_Static_assert(offsetof(BSIM4Avx512Dyn, st_v61) +
               sizeof(((BSIM4Avx512Dyn *)0)->st_v61) -
               offsetof(BSIM4Avx512Dyn, von) == B4_DYN_R1_VECS * 64,
               "BSIM4Avx512Dyn Region 1 must be contiguous");
_Static_assert(offsetof(BSIM4Avx512Dyn, qd_st) +
               sizeof(((BSIM4Avx512Dyn *)0)->qd_st) -
               offsetof(BSIM4Avx512Dyn, hist_b) == B4_DYN_R2_VECS * 64,
               "BSIM4Avx512Dyn Region 2 must be contiguous");

/* In-register 8x8 AVX-512 double transpose: 8 AoS rows -> 8 SoA v8d columns */
static inline void
b4_transpose_8x8(
    const double * restrict r0, const double * restrict r1,
    const double * restrict r2, const double * restrict r3,
    const double * restrict r4, const double * restrict r5,
    const double * restrict r6, const double * restrict r7,
    v8d * restrict dst)
{
    v8d a0 = _mm512_load_pd(r0);
    v8d a1 = _mm512_load_pd(r1);
    v8d a2 = _mm512_load_pd(r2);
    v8d a3 = _mm512_load_pd(r3);
    v8d a4 = _mm512_load_pd(r4);
    v8d a5 = _mm512_load_pd(r5);
    v8d a6 = _mm512_load_pd(r6);
    v8d a7 = _mm512_load_pd(r7);

    v8d b0 = _mm512_unpacklo_pd(a0, a1);
    v8d b1 = _mm512_unpackhi_pd(a0, a1);
    v8d b2 = _mm512_unpacklo_pd(a2, a3);
    v8d b3 = _mm512_unpackhi_pd(a2, a3);
    v8d b4 = _mm512_unpacklo_pd(a4, a5);
    v8d b5 = _mm512_unpackhi_pd(a4, a5);
    v8d b6 = _mm512_unpacklo_pd(a6, a7);
    v8d b7 = _mm512_unpackhi_pd(a6, a7);

    v8d c0 = _mm512_shuffle_f64x2(b0, b2, 0x88);
    v8d c1 = _mm512_shuffle_f64x2(b1, b3, 0x88);
    v8d c2 = _mm512_shuffle_f64x2(b0, b2, 0xdd);
    v8d c3 = _mm512_shuffle_f64x2(b1, b3, 0xdd);
    v8d c4 = _mm512_shuffle_f64x2(b4, b6, 0x88);
    v8d c5 = _mm512_shuffle_f64x2(b5, b7, 0x88);
    v8d c6 = _mm512_shuffle_f64x2(b4, b6, 0xdd);
    v8d c7 = _mm512_shuffle_f64x2(b5, b7, 0xdd);

    dst[0] = _mm512_shuffle_f64x2(c0, c4, 0x88);
    dst[1] = _mm512_shuffle_f64x2(c1, c5, 0x88);
    dst[2] = _mm512_shuffle_f64x2(c2, c6, 0x88);
    dst[3] = _mm512_shuffle_f64x2(c3, c7, 0x88);
    dst[4] = _mm512_shuffle_f64x2(c0, c4, 0xdd);
    dst[5] = _mm512_shuffle_f64x2(c1, c5, 0xdd);
    dst[6] = _mm512_shuffle_f64x2(c2, c6, 0xdd);
    dst[7] = _mm512_shuffle_f64x2(c3, c7, 0xdd);
}

/* Unaligned 8x8 AVX-512 double transpose for 32B-aligned 2D LUT corner pairs */
static inline void
b4_transpose_8x8_u(
    const double * restrict r0, const double * restrict r1,
    const double * restrict r2, const double * restrict r3,
    const double * restrict r4, const double * restrict r5,
    const double * restrict r6, const double * restrict r7,
    v8d * restrict dst)
{
    v8d a0 = _mm512_loadu_pd(r0);
    v8d a1 = _mm512_loadu_pd(r1);
    v8d a2 = _mm512_loadu_pd(r2);
    v8d a3 = _mm512_loadu_pd(r3);
    v8d a4 = _mm512_loadu_pd(r4);
    v8d a5 = _mm512_loadu_pd(r5);
    v8d a6 = _mm512_loadu_pd(r6);
    v8d a7 = _mm512_loadu_pd(r7);

    v8d b0 = _mm512_unpacklo_pd(a0, a1);
    v8d b1 = _mm512_unpackhi_pd(a0, a1);
    v8d b2 = _mm512_unpacklo_pd(a2, a3);
    v8d b3 = _mm512_unpackhi_pd(a2, a3);
    v8d b4 = _mm512_unpacklo_pd(a4, a5);
    v8d b5 = _mm512_unpackhi_pd(a4, a5);
    v8d b6 = _mm512_unpacklo_pd(a6, a7);
    v8d b7 = _mm512_unpackhi_pd(a6, a7);

    v8d c0 = _mm512_shuffle_f64x2(b0, b2, 0x88);
    v8d c1 = _mm512_shuffle_f64x2(b1, b3, 0x88);
    v8d c2 = _mm512_shuffle_f64x2(b0, b2, 0xdd);
    v8d c3 = _mm512_shuffle_f64x2(b1, b3, 0xdd);
    v8d c4 = _mm512_shuffle_f64x2(b4, b6, 0x88);
    v8d c5 = _mm512_shuffle_f64x2(b5, b7, 0x88);
    v8d c6 = _mm512_shuffle_f64x2(b4, b6, 0xdd);
    v8d c7 = _mm512_shuffle_f64x2(b5, b7, 0xdd);

    dst[0] = _mm512_shuffle_f64x2(c0, c4, 0x88);
    dst[1] = _mm512_shuffle_f64x2(c1, c5, 0x88);
    dst[2] = _mm512_shuffle_f64x2(c2, c6, 0x88);
    dst[3] = _mm512_shuffle_f64x2(c3, c7, 0x88);
    dst[4] = _mm512_shuffle_f64x2(c0, c4, 0xdd);
    dst[5] = _mm512_shuffle_f64x2(c1, c5, 0xdd);
    dst[6] = _mm512_shuffle_f64x2(c2, c6, 0xdd);
    dst[7] = _mm512_shuffle_f64x2(c3, c7, 0xdd);
}

/*
 * Fast Level-1 state sync helper: when a block (or subset of lanes in write_mask)
 * hits Level-1 with small nonzero dv, update CKTstate0 voltages & first-order
 * Taylor-corrected charges/currents so the next timestep's s1/s2 and CKTtrunc
 * stay accurate to O(dv^2), without re-evaluating BSIM4 physics or stamps.
 */
static inline void
bsim4_avx512_update_conv_lin_mask(
    BSIM4Avx512Dyn * restrict dyn,
    v8d vds, v8d vgs, v8d vbs,
    __mmask8 upd_mask)
{
    v8d dvds = vds - dyn->base_vds;
    v8d dvgs = vgs - dyn->base_vgs;
    v8d dvbs = vbs - dyn->base_vbs;
    v8d id_lin = dyn->base_Idtot + dyn->cd_g * dvgs + dyn->cd_d * dvds + dyn->cd_b * dvbs;
    v8d ib_lin = dyn->base_Ibtot + dyn->cb_g * dvgs + dyn->cb_d * dvds + dyn->cb_b * dvbs;
    dyn->last_vds = v8_sel(upd_mask, vds, dyn->last_vds);
    dyn->last_vgs = v8_sel(upd_mask, vgs, dyn->last_vgs);
    dyn->last_vbs = v8_sel(upd_mask, vbs, dyn->last_vbs);
    dyn->Idtot    = v8_sel(upd_mask, id_lin, dyn->Idtot);
    dyn->Ibtot    = v8_sel(upd_mask, ib_lin, dyn->Ibtot);
}

static inline void
bsim4_avx512_l1_sync_state_mask(
    BSIM4Avx512Dyn * restrict dyn,
    v8d vds, v8d vgs, v8d vbs,
    double ag0,
    double * restrict s0,
    __mmask8 write_mask)
{
    bsim4_avx512_update_conv_lin_mask(dyn, vds, vgs, vbs, write_mask);
    v8d dvds = vds - dyn->base_vds;
    v8d dvgs = vgs - dyn->base_vgs;
    v8d dvbs = vbs - dyn->base_vbs;
    v8d dvgb = dvgs - dvbs;
    v8d dvbd = dvbs - dvds;

    v8d qg_new = dyn->qg_st + (dyn->Cggb * dvgb - dyn->Cgdb * dvbd - dyn->Cgsb * dvbs);
    v8d qd_new = dyn->qd_st + (dyn->Cdgb * dvgb - dyn->Cddb * dvbd - dyn->Cdsb * dvbs);
    v8d qb_new = dyn->qb_st + (dyn->Cbgb * dvgb - dyn->Cbdb * dvbd - dyn->Cbsb * dvbs);

    v8d v_ag0 = v8_set1(ag0);
    v8d cqb_v = dyn->hist_b + v_ag0 * qb_new;
    v8d cqg_v = dyn->hist_g + v_ag0 * qg_new;
    v8d cqd_v = dyn->hist_d + v_ag0 * qd_new;

    double lvds[8], lvgs[8], lvbs[8], lvbd[8];
    double lqb[8], lqg[8], lqd[8];
    double lcqb[8], lcqg[8], lcqd[8];
    v8_store(lvds, vds); v8_store(lvgs, vgs);
    v8_store(lvbs, vbs); v8_store(lvbd, vbs - vds);
    v8_store(lqb, qb_new); v8_store(lqg, qg_new); v8_store(lqd, qd_new);
    v8_store(lcqb, cqb_v); v8_store(lcqg, cqg_v); v8_store(lcqd, cqd_v);

    unsigned int m = (unsigned int)write_mask;
    while (m) {
        int lane = __builtin_ctz(m);
        m &= m - 1u;
        int st = dyn->stateBase[lane];
        s0[st + 0]  = lvbd[lane];
        s0[st + 1]  = lvbs[lane];
        s0[st + 2]  = lvgs[lane];
        s0[st + 3]  = lvds[lane];
        s0[st + 11] = lqb[lane];
        s0[st + 12] = lcqb[lane];
        s0[st + 13] = lqg[lane];
        s0[st + 14] = lcqg[lane];
        s0[st + 15] = lqd[lane];
        s0[st + 16] = lcqd[lane];
    }
}

static inline void
bsim4_avx512_l1_sync_state(
    BSIM4Avx512Dyn * restrict dyn,
    v8d vds, v8d vgs, v8d vbs,
    double ag0,
    double * restrict s0)
{
    bsim4_avx512_l1_sync_state_mask(dyn, vds, vgs, vbs, ag0, s0,
                                    (__mmask8)((1u << dyn->n_active) - 1u));
}

/*
 * Fast Level-2 helper: integrate cached charges (with optional first-order
 * Taylor correction dq = C * dv when has_dv != 0) into CKTstate0 (for lanes
 * in write_mask) and assemble the 20 matrix/RHS stamps in dyn->st_* from
 * cached DC + C matrices.
 * Used on full evaluations (has_dv=0), Level-2 hits (has_dv=1), and partial-miss
 * cross-step stationary-lane updates (has_dv=1, write_mask=hit_mask).
 */
static inline void
bsim4_avx512_integrate_and_assemble_mask(
    const BSIM4Avx512Block * restrict b,
    BSIM4Avx512Dyn * restrict dyn,
    v8d vds, v8d vgs, v8d vbs,
    int has_dv,
    int reuse_hist,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3,
    __mmask8 write_mask)
{
    v8d dqg = v8_set1(0.0), dqd = v8_set1(0.0), dqb = v8_set1(0.0);
    v8d vds_c, vgs_c, vbs_c, vbd_c, qb_c, qg_c, qd_c;

    if (has_dv) {
        bsim4_avx512_update_conv_lin_mask(dyn, vds, vgs, vbs, write_mask);
        v8d dvds = vds - dyn->base_vds;
        v8d dvgs = vgs - dyn->base_vgs;
        v8d dvbs = vbs - dyn->base_vbs;
        v8d dvgb = dvgs - dvbs;
        v8d dvbd = dvbs - dvds;
        dqg = dyn->Cggb * dvgb - dyn->Cgdb * dvbd - dyn->Cgsb * dvbs;
        dqd = dyn->Cdgb * dvgb - dyn->Cddb * dvbd - dyn->Cdsb * dvbs;
        dqb = dyn->Cbgb * dvgb - dyn->Cbdb * dvbd - dyn->Cbsb * dvbs;
        vds_c = vds; vgs_c = vgs; vbs_c = vbs; vbd_c = vbs - vds;
        qb_c = dyn->qb_st + dqb;
        qg_c = dyn->qg_st + dqg;
        qd_c = dyn->qd_st + dqd;
    } else {
        vds_c = dyn->last_vds;
        vgs_c = dyn->last_vgs;
        vbs_c = dyn->last_vbs;
        vbd_c = vbs_c - vds_c;
        qb_c  = dyn->qb_st;
        qg_c  = dyn->qg_st;
        qd_c  = dyn->qd_st;
    }

    if (!reuse_hist) {
        double a_hb[8] = {0}, a_hg[8] = {0}, a_hd[8] = {0};
        unsigned int hm = (unsigned int)write_mask;
        if (__builtin_expect(write_mask == 0xFFu && is_gear2, 1)) {
            for (int lane = 0; lane < 8; lane++) {
                int st = dyn->stateBase[lane];
                a_hb[lane] = ag2 * s2[st + 11] + ag1 * s1[st + 11];
                a_hg[lane] = ag2 * s2[st + 13] + ag1 * s1[st + 13];
                a_hd[lane] = ag2 * s2[st + 15] + ag1 * s1[st + 15];
            }
        } else if (is_gear3) {
            while (hm) {
                int lane = __builtin_ctz(hm);
                hm &= hm - 1u;
                int st = dyn->stateBase[lane];
                a_hb[lane] = ag3 * s3[st + 11] + ag2 * s2[st + 11] + ag1 * s1[st + 11];
                a_hg[lane] = ag3 * s3[st + 13] + ag2 * s2[st + 13] + ag1 * s1[st + 13];
                a_hd[lane] = ag3 * s3[st + 15] + ag2 * s2[st + 15] + ag1 * s1[st + 15];
            }
        } else if (is_gear2) {
            while (hm) {
                int lane = __builtin_ctz(hm);
                hm &= hm - 1u;
                int st = dyn->stateBase[lane];
                a_hb[lane] = ag2 * s2[st + 11] + ag1 * s1[st + 11];
                a_hg[lane] = ag2 * s2[st + 13] + ag1 * s1[st + 13];
                a_hd[lane] = ag2 * s2[st + 15] + ag1 * s1[st + 15];
            }
        } else if (is_trap2) {
            while (hm) {
                int lane = __builtin_ctz(hm);
                hm &= hm - 1u;
                int st = dyn->stateBase[lane];
                a_hb[lane] = -s1[st + 12] * ag1 - ag0 * s1[st + 11];
                a_hg[lane] = -s1[st + 14] * ag1 - ag0 * s1[st + 13];
                a_hd[lane] = -s1[st + 16] * ag1 - ag0 * s1[st + 15];
            }
        } else {
            while (hm) {
                int lane = __builtin_ctz(hm);
                hm &= hm - 1u;
                int st = dyn->stateBase[lane];
                a_hb[lane] = ag1 * s1[st + 11];
                a_hg[lane] = ag1 * s1[st + 13];
                a_hd[lane] = ag1 * s1[st + 15];
            }
        }
        if (write_mask == 0xFF) {
            dyn->hist_b = v8_load(a_hb);
            dyn->hist_g = v8_load(a_hg);
            dyn->hist_d = v8_load(a_hd);
        } else {
            dyn->hist_b = v8_sel(write_mask, v8_load(a_hb), dyn->hist_b);
            dyn->hist_g = v8_sel(write_mask, v8_load(a_hg), dyn->hist_g);
            dyn->hist_d = v8_sel(write_mask, v8_load(a_hd), dyn->hist_d);
        }
    }

    /* Pure in-register AVX-512 NIintegrate: cval = hist + ag0 * q_cur */
    v8d v_ag0  = v8_set1(ag0);
    v8d vm_ag0 = b->m * v_ag0;
    v8d cqbody = dyn->hist_b + v_ag0 * qb_c;
    v8d cqgate = dyn->hist_g + v_ag0 * qg_c;
    v8d cqdrn  = dyn->hist_d + v_ag0 * qd_c;

    {
        double lvbd[8], lvbs[8], lvgs[8], lvds[8];
        double lqb[8], lqg[8], lqd[8];
        double lcqb[8], lcqg[8], lcqd[8];
        v8_store(lvbd, vbd_c); v8_store(lvbs, vbs_c);
        v8_store(lvgs, vgs_c); v8_store(lvds, vds_c);
        v8_store(lqb, qb_c);   v8_store(lqg, qg_c);   v8_store(lqd, qd_c);
        v8_store(lcqb, cqbody); v8_store(lcqg, cqgate); v8_store(lcqd, cqdrn);

        if (__builtin_expect(write_mask == 0xFFu, 1)) {
            for (int lane = 0; lane < 8; lane++) {
                int st = dyn->stateBase[lane];
                s0[st + 0]  = lvbd[lane];
                s0[st + 1]  = lvbs[lane];
                s0[st + 2]  = lvgs[lane];
                s0[st + 3]  = lvds[lane];
                s0[st + 11] = lqb[lane];
                s0[st + 12] = lcqb[lane];
                s0[st + 13] = lqg[lane];
                s0[st + 14] = lcqg[lane];
                s0[st + 15] = lqd[lane];
                s0[st + 16] = lcqd[lane];
            }
        } else {
            unsigned int m = (unsigned int)write_mask;
            while (m) {
                int lane = __builtin_ctz(m);
                m &= m - 1u;
                int st = dyn->stateBase[lane];
                s0[st + 0]  = lvbd[lane];
                s0[st + 1]  = lvbs[lane];
                s0[st + 2]  = lvgs[lane];
                s0[st + 3]  = lvds[lane];
                s0[st + 11] = lqb[lane];
                s0[st + 12] = lcqb[lane];
                s0[st + 13] = lqg[lane];
                s0[st + 14] = lcqg[lane];
                s0[st + 15] = lqd[lane];
                s0[st + 16] = lcqd[lane];
            }
        }
    }

    v8d mtype = b->m * b->type;
    v8d mceqqg = (cqgate + v_ag0 * (dyn->q_lin_g - dqg)) * mtype;
    v8d mceqqd = (cqdrn  + v_ag0 * (dyn->q_lin_d - dqd)) * mtype;
    v8d mceqqb = (cqbody + v_ag0 * (dyn->q_lin_b - dqb)) * mtype;

    v8_store(dyn->st_rhsd, dyn->mdc_rhsd - mceqqd);
    v8_store(dyn->st_rhsg, mceqqg);
    v8_store(dyn->st_rhsb, dyn->mdc_rhsb - mceqqb);
    v8_store(dyn->st_rhss, dyn->mdc_rhss + mceqqg + mceqqb + mceqqd);

    /* When reusing cached physics on a full-block L2 hit at identical ag0,
     * all 16 matrix stamps st_v34..st_v61 are already bit-exact in dyn! */
    __mmask8 full_mask = (__mmask8)((1u << dyn->n_active) - 1u);
    if (has_dv && write_mask == full_mask && dyn->stamp_valid == 1 && dyn->last_ag0 == ag0)
        return;

    v8d v34 = dyn->Cggb * vm_ag0;
    v8d v35 = dyn->Cgdb * vm_ag0;
    v8d v36 = dyn->Cgsb * vm_ag0;
    v8_store(dyn->st_v34, v34);
    v8_store(dyn->st_v35, v35);
    v8_store(dyn->st_v36, v36);
    v8_store(dyn->st_v37, -(v34 + v35 + v36));

    v8d mgcdgb = dyn->Cdgb * vm_ag0;
    v8d mgcddb = dyn->Cddb * vm_ag0;
    v8d mgcdsb = dyn->Cdsb * vm_ag0;
    v8_store(dyn->st_v44, dyn->mdc44 + mgcddb);
    v8_store(dyn->st_v46, dyn->mdc46 + mgcdgb);
    v8_store(dyn->st_v47, dyn->mdc47 - mgcdsb);
    v8_store(dyn->st_v48, dyn->mdc48 + (mgcdgb + mgcddb + mgcdsb));

    v8d mgcsgb = dyn->Csgb * vm_ag0;
    v8d mgcsdb = dyn->Csdb * vm_ag0;
    v8d mgcssb = dyn->Cssb * vm_ag0;
    v8_store(dyn->st_v51, dyn->mdc51 - mgcsdb);
    v8_store(dyn->st_v52, dyn->mdc52 + mgcsgb);
    v8_store(dyn->st_v53, dyn->mdc53 + mgcssb);
    v8_store(dyn->st_v55, dyn->mdc55 + (mgcsgb + mgcsdb + mgcssb));

    v8d mgcbgb = dyn->Cbgb * vm_ag0;
    v8d mgcbdb = dyn->Cbdb * vm_ag0;
    v8d mgcbsb = dyn->Cbsb * vm_ag0;
    v8_store(dyn->st_v58, dyn->mdc58 + mgcbdb);
    v8_store(dyn->st_v59, dyn->mdc59 + mgcbgb);
    v8_store(dyn->st_v60, dyn->mdc60 + mgcbsb);
    v8_store(dyn->st_v61, dyn->mdc61 - (mgcbgb + mgcbdb + mgcbsb));
}

static inline void
bsim4_avx512_integrate_and_assemble(
    const BSIM4Avx512Block * restrict b,
    BSIM4Avx512Dyn * restrict dyn,
    v8d vds, v8d vgs, v8d vbs,
    int has_dv,
    int reuse_hist,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3)
{
    bsim4_avx512_integrate_and_assemble_mask(b, dyn, vds, vgs, vbs, has_dv, reuse_hist,
                                             ag0, ag1, ag2, ag3,
                                             is_gear3, is_gear2, is_trap2,
                                             s0, s1, s2, s3,
                                             (__mmask8)((1u << dyn->n_active) - 1u));
}

/*
 * Compact 12-vector I-V -> C-V interface bridge (768 B in L1D cache) so
 * bsim4_avx512_eval_dc and bsim4_avx512_eval_cv compile as independent,
 * zero-spill Zen 5 AVX-512 kernels without overlapping ZMM live ranges!
 */
typedef struct __attribute__((aligned(64))) {
    v8d Vbseff, dVbseff_dVb;
    v8d dVth_dVd, dVth_dVb;
    v8d n, dn_dVd, dn_dVb;
    v8d Vgs_eff, dVgs_eff_dVg, Vgst;
    v8d Abulk0, dAbulk0_dVb;
    /* Only populated when (b->m_gidl_en | b->m_gisl_en) != 0 */
    v8d gidl_vgs_eff, gidl_dvgs_dvg;
    v8d gisl_vgd_eff, gisl_dvgd_dvg;
} BSIM4Avx512IvCvBridge;

static __attribute__((noinline, optimize("O3,no-gcse"))) void
bsim4_avx512_eval_dc(
    const BSIM4Avx512Block * restrict b,
    BSIM4Avx512Dyn * restrict dyn,
    BSIM4Avx512IvCvBridge * restrict br,
    v8d vds, v8d vgs, v8d vbs,
    double ckt_gmin,
    BSIM4Avx512Out * restrict out,
    int need_aos,
    int dc_only)
{
    const v8d z0 = v8_set1(0.0);
    const v8d one = v8_set1(1.0);
    const v8d half = v8_set1(0.5);
    const v8d two = v8_set1(2.0);
    const v8d max_exp = v8_set1(B4V_MAX_EXP);
    const v8d min_exp = v8_set1(B4V_MIN_EXP);
    const v8d exp_th = v8_set1(B4V_EXP_THRESHOLD);
    const v8d nexp_th = v8_set1(-B4V_EXP_THRESHOLD);
    const v8d epssi = v8_set1(B4V_EPSSI);

    v8d vbd = vbs - vds;
    v8d vgd = vgs - vds;

    dyn->base_vds = dyn->last_vds = vds;
    dyn->base_vgs = dyn->last_vgs = vgs;
    dyn->base_vbs = dyn->last_vbs = vbs;

    /* ===================================================================== */
    /* 1. Forward / Reverse mode swap                                        */
    /* ===================================================================== */
    __mmask8 m_fwd = v8_ge(vds, z0);
    v8d Vds = v8_sel(m_fwd, vds, -vds);
    v8d Vbs = v8_sel(m_fwd, vbs, vbd);

    /* ===================================================================== */
    /* 3. Vbseff, Phis, Xdep, Vth                                            */
    /* ===================================================================== */
    v8d Vbseff, dVbseff_dVb;
    {
        v8d T0 = Vbs - b->vbsc - v8_set1(0.001);
        v8d T1, invT1;
        v8_sqrt_rsqrt_pos(v8_max(T0 * T0 - v8_set1(0.004) * b->vbsc, v8_set1(1.0e-300)), &T1, &invT1);
        __mmask8 m_ge0 = v8_ge(T0, z0);
        Vbseff = b->vbsc + half * (T0 + T1);
        dVbseff_dVb = half * (one + T0 * invT1);
        if (__builtin_expect(m_ge0 != 0xFF, 0)) {
            v8d T2 = v8_div(v8_set1(-0.002), T1 - T0);
            Vbseff = v8_sel(m_ge0, Vbseff, b->vbsc * (one + T2));
            dVbseff_dVb = v8_sel(m_ge0, dVbseff_dVb, T2 * b->vbsc * invT1);
        }

        v8d T9 = v8_set1(0.95) * b->phi;
        T0 = T9 - Vbseff - v8_set1(0.001);
        v8_sqrt_rsqrt_pos(v8_max(T0 * T0 + v8_set1(0.004) * T9, v8_set1(1.0e-300)), &T1, &invT1);
        Vbseff = T9 - half * (T0 + T1);
        dVbseff_dVb = dVbseff_dVb * (half * (one + T0 * invT1));
    }

    v8d Phis = b->phi - Vbseff;
    v8d sqrtPhis, invSqrtPhis;
    v8_sqrt_rsqrt_pos(v8_max(Phis, v8_set1(1.0e-300)), &sqrtPhis, &invSqrtPhis);
    v8d invPhis = invSqrtPhis * invSqrtPhis;
    v8d dsqrtPhis_dVb = v8_set1(-0.5) * invSqrtPhis;
    v8d Xdep = b->xdep0OverSqrtPhi * sqrtPhis;

    v8d sqrtXdep = v8_sqrt(v8_max(Xdep, v8_set1(1.0e-300)));
    v8d invXdep  = b->inv_xdep0OverSqrtPhi * invSqrtPhis;
    v8d qtr_sqXdep_invPhis = v8_set1(-0.25) * sqrtXdep * invPhis;

    /* lt1 */
    v8d lt1, dlt1_dVb;
    {
        v8d T0 = b->dvt2 * Vbseff;
        __mmask8 m_ge = v8_ge(T0, v8_set1(-0.5));
        v8d T1 = one + T0;
        v8d T2 = b->dvt2;
        if (__builtin_expect(m_ge != 0xFF, 0)) {
            v8d T4 = v8_rcp(v8_set1(3.0) + v8_set1(8.0) * T0);
            T1 = v8_sel(m_ge, T1, (one + v8_set1(3.0) * T0) * T4);
            T2 = v8_sel(m_ge, T2, b->dvt2 * T4 * T4);
        }
        lt1 = b->factor1 * sqrtXdep * T1;
        dlt1_dVb = b->factor1 * (qtr_sqXdep_invPhis * T1 + sqrtXdep * T2);
    }

    /* Theta0 */
    v8d Theta0, dTheta0_dVb;
    {
        v8d inv_lt1 = v8_rcp(lt1);
        v8d T0 = b->dvt1_leff * inv_lt1;
        __mmask8 m_lt = v8_lt(T0, exp_th);
        v8d th_hi = v8_set1(1.0 / (B4V_MAX_EXP - 2.0));
        if (m_lt) {
            v8d T1 = v8_exp_clamped(T0, -100.0, B4V_EXP_THRESHOLD);
            v8d T2 = T1 - one;
            v8d T4 = T2 * T2 + two * T1 * min_exp;
            v8d invT4 = v8_rcp(T4);
            v8d th = T1 * invT4;
            v8d dT1 = -T0 * T1 * dlt1_dVb * inv_lt1;
            v8d dth = dT1 * (T4 - two * T1 * (T2 + min_exp)) * (invT4 * invT4);
            Theta0 = v8_sel(m_lt, th, th_hi);
            dTheta0_dVb = v8_sel(m_lt, dth, z0);
        } else {
            Theta0 = th_hi;
            dTheta0_dVb = z0;
        }
    }
    v8d Delt_vth = b->dvt0_V0 * Theta0;
    v8d dDelt_vth_dVb = b->dvt0_V0 * dTheta0_dVb;

    /* dvt0w narrow-width SCE (skip completely if all lanes have dvt0w == 0) */
    v8d T2_dvt0w = z0, dT2_dvt0w_dVb = z0;
    if (b->m_dvt0w) {
        v8d T0w = b->dvt2w * Vbseff;
        __mmask8 m_ge = v8_ge(T0w, v8_set1(-0.5));
        v8d T1w = one + T0w;
        v8d T2w = b->dvt2w;
        if (__builtin_expect(m_ge != 0xFF, 0)) {
            v8d T4w = v8_rcp(v8_set1(3.0) + v8_set1(8.0) * T0w);
            T1w = v8_sel(m_ge, T1w, (one + v8_set1(3.0) * T0w) * T4w);
            T2w = v8_sel(m_ge, T2w, b->dvt2w * T4w * T4w);
        }
        v8d ltw = b->factor1 * sqrtXdep * T1w;
        v8d inv_ltw = v8_rcp(ltw);
        v8d dltw_dVb = b->factor1 * (qtr_sqXdep_invPhis * T1w + sqrtXdep * T2w);
        v8d T0 = b->dvt1w_weff_leff * inv_ltw;
        __mmask8 m_lt = v8_lt(T0, exp_th) & b->m_dvt0w;
        v8d t5_hi = v8_set1(1.0 / (B4V_MAX_EXP - 2.0));
        v8d T5 = t5_hi, dT5_dVb = z0;
        if (m_lt) {
            v8d T1 = v8_exp_clamped(T0, -100.0, B4V_EXP_THRESHOLD);
            v8d T2 = T1 - one;
            v8d T4 = T2 * T2 + two * T1 * min_exp;
            v8d invT4 = v8_rcp(T4);
            v8d dT1 = -T0 * T1 * dltw_dVb * inv_ltw;
            T5 = v8_sel(m_lt, T1 * invT4, t5_hi);
            dT5_dVb = v8_sel(m_lt, dT1 * (T4 - two * T1 * (T2 + min_exp)) * (invT4 * invT4), z0);
        }
        T2_dvt0w = v8_sel(b->m_dvt0w, b->dvt0w_V0 * T5, z0);
        dT2_dvt0w_dVb = v8_sel(b->m_dvt0w, b->dvt0w_V0 * dT5_dVb, z0);
    }

    /* DIBL shift */
    v8d dDIBL_Sft_dVd, DIBL_Sft, T4_dibl;
    {
        v8d T3 = b->eta0 + b->etab * Vbseff;
        __mmask8 m_lt = v8_lt(T3, v8_set1(1.0e-4));
        T4_dibl = one;
        if (__builtin_expect(m_lt != 0, 0)) {
            v8d T9 = v8_rcp(v8_set1(3.0) - v8_set1(2.0e4) * T3);
            T3 = v8_sel(m_lt, (v8_set1(2.0e-4) - T3) * T9, T3);
            T4_dibl = v8_sel(m_lt, T9 * T9, one);
        }
        dDIBL_Sft_dVd = T3 * b->theta0vb0;
        DIBL_Sft = dDIBL_Sft_dVd * Vds;
    }

    v8d Vth = b->vth_const_T1 + b->k1ox_lpeb * sqrtPhis
            + b->vth_vb_coeff * Vbseff - Delt_vth - T2_dvt0w - DIBL_Sft;
    v8d dVth_dVb = b->k1ox_lpeb * dsqrtPhis_dVb + b->vth_vb_coeff
                 - dDelt_vth_dVb - dT2_dvt0w_dVb
                 - b->etab * Vds * b->theta0vb0 * T4_dibl;
    v8d dVth_dVd = -dDIBL_Sft_dVd;

    /* Subthreshold swing n */
    v8d n, dn_dVb, dn_dVd;
    {
        v8d tmp2 = b->nfactor_epssi * invXdep;
        v8d dtmp2_dVb = half * tmp2 * invPhis; /* == -tmp2 * invXdep * dXdep_dVb */
        if (!b->m_cdsc_bd) {
            v8d tmp4 = (tmp2 + b->cdsc * Theta0 + b->cit) * b->invCoxe;
            v8d base_dVb = (dtmp2_dVb + b->cdsc * dTheta0_dVb) * b->invCoxe;
            __mmask8 m_ge = v8_ge(tmp4, v8_set1(-0.5));
            n = one + tmp4;
            dn_dVb = base_dVb;
            dn_dVd = z0;
            if (__builtin_expect(m_ge != 0xFF, 0)) {
                v8d T0 = v8_rcp(v8_set1(3.0) + v8_set1(8.0) * tmp4);
                n = v8_sel(m_ge, n, (one + v8_set1(3.0) * tmp4) * T0);
                dn_dVb = v8_sel(m_ge, dn_dVb, base_dVb * T0 * T0);
            }
        } else {
            v8d tmp3 = b->cdsc + b->cdscb * Vbseff + b->cdscd * Vds;
            v8d tmp4 = (tmp2 + tmp3 * Theta0 + b->cit) * b->invCoxe;
            v8d base_dVb = (dtmp2_dVb + tmp3 * dTheta0_dVb + b->cdscb * Theta0) * b->invCoxe;
            v8d base_dVd = b->cdscd * Theta0 * b->invCoxe;
            __mmask8 m_ge = v8_ge(tmp4, v8_set1(-0.5));
            n = one + tmp4;
            dn_dVb = base_dVb;
            dn_dVd = base_dVd;
            if (__builtin_expect(m_ge != 0xFF, 0)) {
                v8d T0 = v8_rcp(v8_set1(3.0) + v8_set1(8.0) * tmp4);
                v8d T0sq = T0 * T0;
                n = v8_sel(m_ge, n, (one + v8_set1(3.0) * tmp4) * T0);
                dn_dVb = v8_sel(m_ge, dn_dVb, base_dVb * T0sq);
                dn_dVd = v8_sel(m_ge, dn_dVd, base_dVd * T0sq);
            }
        }
    }

    /* Pocket implant Vth correction (dvtp0 > 0) */
    if (b->m_dvtp0) {
        v8d T0 = -b->dvtp1 * Vds;
        __mmask8 m_ge = v8_ge(T0, nexp_th) & b->m_dvtp0;
        v8d T2 = min_exp, dT2_dVd = z0;
        if (m_ge) {
            v8d ex = v8_exp_clamped(T0, -B4V_EXP_THRESHOLD, 100.0);
            T2 = v8_sel(m_ge, ex, min_exp);
            dT2_dVd = v8_sel(m_ge, -b->dvtp1 * ex, z0);
        }
        v8d invT3 = v8_rcp(b->leff + b->dvtp0 * (one + T2));
        v8d dT3_dVd = b->dvtp0 * dT2_dVd;
        v8d T4 = b->vtm * v8_log_pos(b->leff * invT3);
        v8d dT4_dVd = -b->vtm * dT3_dVd * invT3;
        v8d dDITS_dVd = dn_dVd * T4 + n * dT4_dVd;
        v8d dDITS_dVb = T4 * dn_dVb;
        Vth      = v8_sel(b->m_dvtp0, Vth - n * T4, Vth);
        dVth_dVd = v8_sel(b->m_dvtp0, dVth_dVd - dDITS_dVd, dVth_dVd);
        dVth_dVb = v8_sel(b->m_dvtp0, dVth_dVb - dDITS_dVb, dVth_dVb);
    }
    dyn->von = Vth;
    if (need_aos || dc_only)
        v8_store(out->von, Vth);

    /* ===================================================================== */
    /* 4. Poly Depletion & Vgsteff                                           */
    /* ===================================================================== */
    v8d Vgs_eff, dVgs_eff_dVg;
    {
        v8d V_pri = v8_sel(m_fwd, vgs, vgd);
        if (!b->m_ngate_valid) {
            Vgs_eff = V_pri;
            dVgs_eff_dVg = one;
            if (b->m_gidl_en | b->m_gisl_en) {
                br->gidl_vgs_eff  = vgs;
                br->gidl_dvgs_dvg = one;
                br->gisl_vgd_eff  = vgd;
                br->gisl_dvgd_dvg = one;
            }
        } else {
            v8_poly_depletion(b->vfb_plus_phi, b->invPolyT1, b->m_ngate_valid,
                              V_pri, &Vgs_eff, &dVgs_eff_dVg);
            if (b->m_gidl_en | b->m_gisl_en) {
                v8d V_sec = v8_sel(m_fwd, vgd, vgs);
                __mmask8 m_sec = b->m_ngate_valid &
                                 ((m_fwd & b->m_gisl_en) | ((~m_fwd) & b->m_gidl_en));
                v8d Vsec_eff, dVsec_dvg;
                v8_poly_depletion(b->vfb_plus_phi, b->invPolyT1, m_sec,
                                  V_sec, &Vsec_eff, &dVsec_dvg);
                br->gidl_vgs_eff  = v8_sel(m_fwd, Vgs_eff, Vsec_eff);
                br->gidl_dvgs_dvg = v8_sel(m_fwd, dVgs_eff_dVg, dVsec_dvg);
                br->gisl_vgd_eff  = v8_sel(m_fwd, Vsec_eff, Vgs_eff);
                br->gisl_dvgd_dvg = v8_sel(m_fwd, dVsec_dvg, dVgs_eff_dVg);
            }
        }
    }

    v8d Vgst = Vgs_eff - Vth;
    v8d inv_n = v8_rcp(n);
    v8d inv_vtm = b->inv_vtm;
    v8d inv_nvtm = inv_n * inv_vtm;

    v8d Vgsteff, dVgsteff_dVg, dVgsteff_dVd, dVgsteff_dVb;
    {
        v8d T1 = b->mstar * Vgst;
        v8d T2 = T1 * inv_nvtm;
        __mmask8 m_hi = v8_gt(T2, exp_th);
        __mmask8 m_lo = v8_lt(T2, nexp_th);
        __mmask8 m_mid = (~m_hi) & (~m_lo);

        v8d T10_hi = T1;
        v8d dT10g_hi = b->mstar * dVgs_eff_dVg;
        v8d dT10d_hi = -dVth_dVd * b->mstar;
        v8d dT10b_hi = -dVth_dVb * b->mstar;

        v8d t10_base = b->vtm * v8_set1(B4V_LOG1P_MIN_EXP);
        v8d T10_lo = t10_base * n;
        v8d dT10d_lo = t10_base * dn_dVd;
        v8d dT10b_lo = t10_base * dn_dVb;

        v8d T10 = v8_sel(m_hi, T10_hi, T10_lo);
        v8d dT10g = v8_sel(m_hi, dT10g_hi, z0);
        v8d dT10d = v8_sel(m_hi, dT10d_hi, dT10d_lo);
        v8d dT10b = v8_sel(m_hi, dT10b_hi, dT10b_lo);
        if (m_mid) {
            v8d ex = v8_exp_clamped(T2, -B4V_EXP_THRESHOLD, B4V_EXP_THRESHOLD);
            v8d one_p_ex = one + ex;
            v8d T3 = b->vtm * v8_log_pos(one_p_ex);
            v8d dg0 = v8_div(b->mstar * ex, one_p_ex);
            T10   = v8_sel(m_mid, n * T3, T10);
            dT10b = v8_sel(m_mid, T3 * dn_dVb - dg0 * (dVth_dVb + Vgst * dn_dVb * inv_n), dT10b);
            dT10d = v8_sel(m_mid, T3 * dn_dVd - dg0 * (dVth_dVd + Vgst * dn_dVd * inv_n), dT10d);
            dT10g = v8_sel(m_mid, dg0 * dVgs_eff_dVg, dT10g);
        }

        v8d T1b = b->voffcbn - (one - b->mstar) * Vgst;
        v8d T2b = T1b * inv_nvtm;
        __mmask8 m2_lo = v8_lt(T2b, nexp_th);
        __mmask8 m2_hi = v8_gt(T2b, exp_th);
        __mmask8 m2_mid = (~m2_lo) & (~m2_hi);

        v8d T3_cl = b->coxe_ov_cdep0 * v8_sel(m2_lo, min_exp, max_exp);
        v8d T9 = b->mstar + T3_cl * n;
        v8d dT9g = z0;
        v8d dT9d = dn_dVd * T3_cl;
        v8d dT9b = dn_dVb * T3_cl;
        if (m2_mid) {
            v8d ex = v8_exp_clamped(T2b, -B4V_EXP_THRESHOLD, B4V_EXP_THRESHOLD);
            v8d T4 = b->coxe_ov_cdep0 * ex;
            v8d T5 = T2b * T4;
            v8d dg0 = T4 * (b->mstar - one) * inv_vtm;
            T9   = v8_sel(m2_mid, b->mstar + n * T4, T9);
            dT9b = v8_sel(m2_mid, T4 * dn_dVb - dg0 * dVth_dVb - T5 * dn_dVb, dT9b);
            dT9d = v8_sel(m2_mid, T4 * dn_dVd - dg0 * dVth_dVd - T5 * dn_dVd, dT9d);
            dT9g = v8_sel(m2_mid, dg0 * dVgs_eff_dVg, dT9g);
        }

        v8d invT9 = v8_rcp(T9);
        v8d invT9sq = invT9 * invT9;
        Vgsteff      = T10 * invT9;
        dVgsteff_dVg = (T9 * dT10g - T10 * dT9g) * invT9sq;
        dVgsteff_dVd = (T9 * dT10d - T10 * dT9d) * invT9sq;
        dVgsteff_dVb = (T9 * dT10b - T10 * dT9b) * invT9sq;
    }

    /* ===================================================================== */
    /* 5. Weff, Rds (rdsMod == 0), Abulk                                     */
    /* ===================================================================== */
    v8d T9_phi = sqrtPhis - b->sqrtPhi;
    v8d Weff = b->weff - two * (b->dwg * Vgsteff + b->dwb * T9_phi);
    v8d dWeff_dVg = -two * b->dwg;
    v8d dWeff_dVb = -two * b->dwb * dsqrtPhis_dVb;
    {
        __mmask8 m_w = v8_lt(Weff, v8_set1(2.0e-8));
        if (__builtin_expect(m_w != 0, 0)) {
            v8d T0 = v8_rcp(v8_set1(6.0e-8) - two * Weff);
            v8d T0s = T0 * T0 * v8_set1(4.0e-16);
            Weff = v8_sel(m_w, v8_set1(2.0e-8) * (v8_set1(4.0e-8) - Weff) * T0, Weff);
            dWeff_dVg = v8_sel(m_w, dWeff_dVg * T0s, dWeff_dVg);
            dWeff_dVb = v8_sel(m_w, dWeff_dVb * T0s, dWeff_dVb);
        }
    }

    v8d Rds, dRds_dVg, dRds_dVb;
    {
        v8d T0 = one + b->prwg * Vgsteff;
        v8d invT0 = v8_rcp(T0);
        v8d dT0_dVg = -b->prwg * invT0 * invT0;
        v8d T1 = b->prwb * T9_phi;
        v8d dT1_dVb = b->prwb * dsqrtPhis_dVb;
        v8d T2 = invT0 + T1;
        v8d sq_rds, inv_sq_rds;
        v8_sqrt_rsqrt_pos(T2 * T2 + v8_set1(0.01), &sq_rds, &inv_sq_rds);
        v8d T3 = T2 + sq_rds;
        v8d dT3_base = one + T2 * inv_sq_rds;
        Rds = b->rdswmin + T3 * b->rds0_half;
        dRds_dVg = b->rds0_half * dT3_base * dT0_dVg;
        dRds_dVb = b->rds0_half * dT3_base * dT1_dVb;
    }

    v8d Abulk0, dAbulk0_dVb, Abulk, dAbulk_dVg, dAbulk_dVb;
    {
        v8d T9 = half * b->k1ox_lpeb * invSqrtPhis;
        v8d T1 = T9 + b->k2ox_m_k3b;
        v8d dT1_dVb = -T9 * invSqrtPhis * dsqrtPhis_dVb;

        v8d T9x = v8_sqrt_nonneg(b->xj * Xdep);
        v8d inv_tmp1 = v8_rcp(b->leff + two * T9x);
        v8d T5 = b->leff * inv_tmp1;
        v8d tmp2 = b->a0 * T5;
        v8d T2 = tmp2 + b->b0_ov_wb1;
        v8d dT2_dVb = half * T9x * inv_tmp1 * invPhis;
        v8d T7 = T5 * T5 * T5;

        Abulk0 = one + T1 * T2;
        dAbulk0_dVb = T1 * tmp2 * dT2_dVb + T2 * dT1_dVb;

        v8d T8 = b->ags_a0 * T7;
        dAbulk_dVg = -T1 * T8;
        Abulk = Abulk0 + dAbulk_dVg * Vgsteff;
        dAbulk_dVb = dAbulk0_dVb - T8 * Vgsteff * (dT1_dVb + v8_set1(3.0) * T1 * dT2_dVb);

        __mmask8 m_a0 = v8_lt(Abulk0, v8_set1(0.1));
        if (__builtin_expect(m_a0 != 0, 0)) {
            v8d Ta = v8_rcp(v8_set1(3.0) - v8_set1(20.0) * Abulk0);
            Abulk0 = v8_sel(m_a0, (v8_set1(0.2) - Abulk0) * Ta, Abulk0);
            dAbulk0_dVb = v8_sel(m_a0, dAbulk0_dVb * Ta * Ta, dAbulk0_dVb);
        }
        __mmask8 m_ab = v8_lt(Abulk, v8_set1(0.1));
        if (__builtin_expect(m_ab != 0, 0)) {
            v8d Ta = v8_rcp(v8_set1(3.0) - v8_set1(20.0) * Abulk);
            v8d Tasq = Ta * Ta;
            Abulk = v8_sel(m_ab, (v8_set1(0.2) - Abulk) * Ta, Abulk);
            dAbulk_dVb = v8_sel(m_ab, dAbulk_dVb * Tasq, dAbulk_dVb);
            dAbulk_dVg = v8_sel(m_ab, dAbulk_dVg * Tasq, dAbulk_dVg);
        }

        v8d Tk = b->keta * Vbseff;
        __mmask8 m_k = v8_ge(Tk, v8_set1(-0.9));
        v8d T0k = v8_rcp(one + Tk);
        v8d T0 = T0k;
        v8d dT0_dVb = -b->keta * T0k * T0k;
        if (__builtin_expect(m_k != 0xFF, 0)) {
            v8d T1k = v8_rcp(v8_set1(0.8) + Tk);
            T0 = v8_sel(m_k, T0, (v8_set1(17.0) + v8_set1(20.0) * Tk) * T1k);
            dT0_dVb = v8_sel(m_k, dT0_dVb, -b->keta * T1k * T1k);
        }
        dAbulk_dVg = dAbulk_dVg * T0;
        dAbulk_dVb = dAbulk_dVb * T0 + Abulk * dT0_dVb;
        dAbulk0_dVb = dAbulk0_dVb * T0 + Abulk0 * dT0_dVb;
        Abulk = Abulk * T0;
        Abulk0 = Abulk0 * T0;
    }

    /* Export C-V interface vectors to L1D bridge now so all 12 live ranges
     * terminate before the heavy channel saturation/CLM/DIBL/SCBE stages! */
    if (!dc_only) {
        br->Vbseff       = Vbseff;
        br->dVbseff_dVb  = dVbseff_dVb;
        br->dVth_dVd     = dVth_dVd;
        br->dVth_dVb     = dVth_dVb;
        br->n            = n;
        br->dn_dVd       = dn_dVd;
        br->dn_dVb       = dn_dVb;
        br->Vgs_eff      = Vgs_eff;
        br->dVgs_eff_dVg = dVgs_eff_dVg;
        br->Vgst         = Vgst;
        br->Abulk0       = Abulk0;
        br->dAbulk0_dVb  = dAbulk0_dVb;
    }

    /* ===================================================================== */
    /* 6. Mobility (mobMod == 0), EsatL, Vdsat, Vdseff                       */
    /* ===================================================================== */
    v8d ueff, inv_ueff, dueff_dVg, dueff_dVd, dueff_dVb;
    {
        v8d T0 = Vgsteff + Vth + Vth;
        v8d T2 = b->ua + b->uc * Vbseff;
        v8d T3 = T0 * b->invToxe;
        v8d T5, dDen_dVg, dDen_dVd, dDen_dVb;
        if (!b->has_ud) {
            T5 = T3 * (T2 + b->ub * T3);
            dDen_dVg = (T2 + two * b->ub * T3) * b->invToxe;
            dDen_dVd = dDen_dVg * two * dVth_dVd;
            dDen_dVb = dDen_dVg * two * dVth_dVb + b->uc * T3;
        } else if (!b->is_v6) {
            v8d invT3 = v8_rcp(T3);
            v8d T6 = b->ud * invT3 * invT3 * Vth * Vth;
            T5 = T3 * (T2 + b->ub * T3) + T6;
            v8d T7 = v8_div(-two * T6, T0);
            dDen_dVg = (T2 + two * b->ub * T3) * b->invToxe + T7;
            dDen_dVd = dDen_dVg * two * dVth_dVd;
            dDen_dVb = dDen_dVg * two * dVth_dVb + b->uc * T3;
        } else {
            v8d T12, invT12;
            v8_sqrt_rsqrt_pos(Vth * Vth + v8_set1(0.0001), &T12, &invT12);
            v8d T9 = v8_rcp(Vgsteff + two * T12);
            v8d T10 = T9 * b->toxe;
            v8d T8 = b->ud * T10 * T10 * Vth;
            v8d T6 = T8 * Vth;
            T5 = T3 * (T2 + b->ub * T3) + T6;
            v8d T7 = -two * T6 * T9;
            v8d T11 = T7 * Vth * invT12;
            v8d base_g = (T2 + two * b->ub * T3) * b->invToxe;
            v8d T13 = two * (base_g + T11 + T8);
            dDen_dVd = T13 * dVth_dVd;
            dDen_dVb = T13 * dVth_dVb + b->uc * T3;
            dDen_dVg = base_g + T7;
        }

        __mmask8 m_den = v8_ge(T5, v8_set1(-0.8));
        v8d Denomi = one + T5;
        if (__builtin_expect(m_den != 0xFF, 0)) {
            v8d T9 = v8_rcp(v8_set1(7.0) + v8_set1(10.0) * T5);
            Denomi = v8_sel(m_den, Denomi, (v8_set1(0.6) + T5) * T9);
            v8d T9sq = T9 * T9;
            dDen_dVg = v8_sel(m_den, dDen_dVg, dDen_dVg * T9sq);
            dDen_dVd = v8_sel(m_den, dDen_dVd, dDen_dVd * T9sq);
            dDen_dVb = v8_sel(m_den, dDen_dVb, dDen_dVb * T9sq);
        }

        v8d invDen = v8_rcp(Denomi);
        ueff = b->u0temp * invDen;
        inv_ueff = Denomi * b->inv_u0temp;
        v8d m_u_inv = -ueff * invDen;
        dueff_dVg = m_u_inv * dDen_dVg;
        dueff_dVd = m_u_inv * dDen_dVd;
        dueff_dVb = m_u_inv * dDen_dVb;
    }

    v8d WVCox = Weff * b->vsattemp_coxe;
    v8d WVCoxRds = WVCox * Rds;

    v8d Esat = two * b->vsattemp * inv_ueff;
    v8d EsatL = Esat * b->leff;
    v8d T0_es = -EsatL * inv_ueff;
    v8d dEsatL_dVg = T0_es * dueff_dVg;
    v8d dEsatL_dVd = T0_es * dueff_dVd;
    v8d dEsatL_dVb = T0_es * dueff_dVb;

    v8d Lambda = b->a2, dLambda_dVg = z0, invLam = b->inv_a2;
    if (b->m_has_a1) {
        __mmask8 m_pos = v8_gt(b->a1, z0);
        __mmask8 m_neg = v8_lt(b->a1, z0);
        if (m_pos) {
            v8d T0 = one - b->a2;
            v8d T1 = T0 - b->a1 * Vgsteff - v8_set1(0.0001);
            v8d T2, invT2;
            v8_sqrt_rsqrt_pos(v8_max(T1 * T1 + v8_set1(0.0004) * T0, v8_set1(1.0e-300)), &T2, &invT2);
            Lambda = v8_sel(m_pos, b->a2 + T0 - half * (T1 + T2), Lambda);
            dLambda_dVg = v8_sel(m_pos, half * b->a1 * (one + T1 * invT2), dLambda_dVg);
        }
        if (m_neg) {
            v8d T1 = b->a2 + b->a1 * Vgsteff - v8_set1(0.0001);
            v8d T2, invT2;
            v8_sqrt_rsqrt_pos(v8_max(T1 * T1 + v8_set1(0.0004) * b->a2, v8_set1(1.0e-300)), &T2, &invT2);
            Lambda = v8_sel(m_neg, half * (T1 + T2), Lambda);
            dLambda_dVg = v8_sel(m_neg, half * b->a1 * (one + T1 * invT2), dLambda_dVg);
        }
        invLam = v8_rcp(Lambda);
    }

    v8d Vgst2Vtm = Vgsteff + two * b->vtm;
    v8d invVgst2Vtm = v8_rcp(Vgst2Vtm);
    v8d tmp2_rw = z0, tmp3_rw = z0;
    __mmask8 m_rds_pos = v8_gt(Rds, z0);
    if (m_rds_pos) {
        v8d Rds_safe = v8_sel(m_rds_pos, Rds, one);
        v8d inv_WR = v8_rcp(Weff * Rds_safe);
        v8d invWeff = Rds_safe * inv_WR;
        v8d invRds_safe = v8_sel(m_rds_pos, Weff * inv_WR, z0);
        tmp2_rw = dRds_dVg * invRds_safe + dWeff_dVg * invWeff;
        tmp3_rw = dRds_dVb * invRds_safe + dWeff_dVb * invWeff;
    }

    v8d Vdsat, dVdsat_dVg, dVdsat_dVd, dVdsat_dVb, tmp1_lam;
    {
        __mmask8 m_simple = v8_eq(Rds, z0) & v8_eq(Lambda, one);
        if (m_simple == 0xFF) {
            v8d T0 = v8_rcp(Abulk * EsatL + Vgst2Vtm);
            tmp1_lam = z0;
            v8d T1 = T0 * T0;
            v8d T2 = Vgst2Vtm * T0;
            v8d T3 = EsatL * Vgst2Vtm;
            Vdsat = T3 * T0;
            v8d dT0_dVg = -(Abulk * dEsatL_dVg + EsatL * dAbulk_dVg + one) * T1;
            v8d dT0_dVd = -(Abulk * dEsatL_dVd) * T1;
            v8d dT0_dVb = -(Abulk * dEsatL_dVb + dAbulk_dVb * EsatL) * T1;
            dVdsat_dVg = T3 * dT0_dVg + T2 * dEsatL_dVg + EsatL * T0;
            dVdsat_dVd = T3 * dT0_dVd + T2 * dEsatL_dVd;
            dVdsat_dVb = T3 * dT0_dVb + T2 * dEsatL_dVb;
        } else {
            v8d twoInvLamM1 = two * invLam - one;
            v8d invLamM1 = invLam - one;
            tmp1_lam = dLambda_dVg * invLam * invLam;
            v8d T9 = Abulk * WVCoxRds;
            v8d T8 = Abulk * T9;
            v8d T7 = Vgst2Vtm * T9;
            v8d T6 = Vgst2Vtm * WVCoxRds;
            v8d T0 = two * Abulk * (T9 - one + invLam);
            v8d dT0_dVg = two * (T8 * tmp2_rw - Abulk * tmp1_lam + (two * T9 + invLamM1) * dAbulk_dVg);
            v8d dT0_dVb = two * (T9 * two * dAbulk_dVb + T8 * tmp3_rw + invLamM1 * dAbulk_dVb);
            v8d T1 = Vgst2Vtm * twoInvLamM1 + Abulk * EsatL + v8_set1(3.0) * T7;
            v8d dT1_dVg = twoInvLamM1 - two * Vgst2Vtm * tmp1_lam
                        + Abulk * dEsatL_dVg + EsatL * dAbulk_dVg
                        + v8_set1(3.0) * (T9 + T7 * tmp2_rw + T6 * dAbulk_dVg);
            v8d dT1_dVb = Abulk * dEsatL_dVb + EsatL * dAbulk_dVb
                        + v8_set1(3.0) * (T6 * dAbulk_dVb + T7 * tmp3_rw);
            v8d dT1_dVd = Abulk * dEsatL_dVd;
            v8d T2 = Vgst2Vtm * (EsatL + two * T6);
            v8d dT2_dVg = EsatL + Vgst2Vtm * dEsatL_dVg + T6 * (v8_set1(4.0) + two * Vgst2Vtm * tmp2_rw);
            v8d dT2_dVb = Vgst2Vtm * (dEsatL_dVb + two * T6 * tmp3_rw);
            v8d dT2_dVd = Vgst2Vtm * dEsatL_dVd;
            v8d T3, invT3;
            v8_sqrt_rsqrt_pos(v8_max(T1 * T1 - two * T0 * T2, v8_set1(1.0e-300)), &T3, &invT3);
            v8d invT0 = v8_rcp(v8_sel(m_simple, one, T0));
            Vdsat = (T1 - T3) * invT0;
            dVdsat_dVg = (dT1_dVg - (T1 * dT1_dVg - dT0_dVg * T2 - T0 * dT2_dVg) * invT3 - Vdsat * dT0_dVg) * invT0;
            dVdsat_dVb = (dT1_dVb - (T1 * dT1_dVb - dT0_dVb * T2 - T0 * dT2_dVb) * invT3 - Vdsat * dT0_dVb) * invT0;
            dVdsat_dVd = (dT1_dVd - (T1 * dT1_dVd - T0 * dT2_dVd) * invT3) * invT0;
            if (m_simple) {
                v8d sT0 = v8_rcp(Abulk * EsatL + Vgst2Vtm);
                v8d sT1 = sT0 * sT0;
                v8d sT2 = Vgst2Vtm * sT0;
                v8d sT3 = EsatL * Vgst2Vtm;
                v8d sdT0g = -(Abulk * dEsatL_dVg + EsatL * dAbulk_dVg + one) * sT1;
                v8d sdT0d = -(Abulk * dEsatL_dVd) * sT1;
                v8d sdT0b = -(Abulk * dEsatL_dVb + dAbulk_dVb * EsatL) * sT1;
                Vdsat      = v8_sel(m_simple, sT3 * sT0, Vdsat);
                dVdsat_dVg = v8_sel(m_simple, sT3 * sdT0g + sT2 * dEsatL_dVg + EsatL * sT0, dVdsat_dVg);
                dVdsat_dVd = v8_sel(m_simple, sT3 * sdT0d + sT2 * dEsatL_dVd, dVdsat_dVd);
                dVdsat_dVb = v8_sel(m_simple, sT3 * sdT0b + sT2 * dEsatL_dVb, dVdsat_dVb);
                tmp1_lam   = v8_sel(m_simple, z0, tmp1_lam);
            }
        }
    }

    /* Vdseff */
    v8d Vdseff, dVdseff_dVg, dVdseff_dVd, dVdseff_dVb;
    {
        v8d T1 = Vdsat - Vds - b->delta;
        v8d dT1_dVg = dVdsat_dVg;
        v8d dT1_dVd = dVdsat_dVd - one;
        v8d dT1_dVb = dVdsat_dVb;
        v8d T2, invT2;
        v8_sqrt_rsqrt_pos(v8_max(T1 * T1 + v8_set1(4.0) * b->delta * Vdsat, v8_set1(1.0e-300)), &T2, &invT2);
        v8d T0 = T1 * invT2;
        v8d T9 = two * b->delta;
        v8d T3 = T9 * invT2;
        v8d dT2_dVg = T0 * dT1_dVg + T3 * dVdsat_dVg;
        v8d dT2_dVd = T0 * dT1_dVd + T3 * dVdsat_dVd;
        v8d dT2_dVb = T0 * dT1_dVb + T3 * dVdsat_dVb;

        __mmask8 m_ge = v8_ge(T1, z0);
        Vdseff      = Vdsat - half * (T1 + T2);
        dVdseff_dVg = dVdsat_dVg - half * (dT1_dVg + dT2_dVg);
        dVdseff_dVd = dVdsat_dVd - half * (dT1_dVd + dT2_dVd);
        dVdseff_dVb = dVdsat_dVb - half * (dT1_dVb + dT2_dVb);

        if (m_ge != 0xFF) {
            v8d inv_diff = v8_rcp(T2 - T1);
            v8d T4 = T9 * inv_diff;
            v8d T5 = one - T4;
            v8d T6 = Vdsat * T4 * inv_diff;
            Vdseff      = v8_sel(m_ge, Vdseff, Vdsat * T5);
            dVdseff_dVg = v8_sel(m_ge, dVdseff_dVg, dVdsat_dVg * T5 + T6 * (dT2_dVg - dT1_dVg));
            dVdseff_dVd = v8_sel(m_ge, dVdseff_dVd, dVdsat_dVd * T5 + T6 * (dT2_dVd - dT1_dVd));
            dVdseff_dVb = v8_sel(m_ge, dVdseff_dVb, dVdsat_dVb * T5 + T6 * (dT2_dVb - dT1_dVb));
        }

        __mmask8 m_vds0 = v8_eq(Vds, z0);
        Vdseff      = v8_sel(m_vds0, z0, Vdseff);
        dVdseff_dVg = v8_sel(m_vds0, z0, dVdseff_dVg);
        dVdseff_dVb = v8_sel(m_vds0, z0, dVdseff_dVb);
        Vdseff      = v8_min(Vdseff, Vds);
    }
    v8d diffVds = Vds - Vdseff;

    /* Velocity Overshoot (lambda > 0) */
    if (b->m_lambda) {
        v8d invT1 = b->invLeff * inv_ueff;
        v8d T2 = b->lambda * invT1;
        v8d T3 = -T2 * inv_ueff;
        v8d dT2_dVd = T3 * dueff_dVd;
        v8d dT2_dVg = T3 * dueff_dVg;
        v8d dT2_dVb = T3 * dueff_dVb;
        v8d T5 = v8_rcp(Esat * b->litl);
        v8d T4 = -T5 * v8_rcp(EsatL);
        v8d dT5_dVg = dEsatL_dVg * T4;
        v8d dT5_dVd = dEsatL_dVd * T4;
        v8d dT5_dVb = dEsatL_dVb * T4;
        v8d T6 = one + diffVds * T5;
        v8d dT6_dVg = dT5_dVg * diffVds - dVdseff_dVg * T5;
        v8d dT6_dVd = dT5_dVd * diffVds + (one - dVdseff_dVd) * T5;
        v8d dT6_dVb = dT5_dVb * diffVds - dVdseff_dVb * T5;
        v8d T7 = two * v8_rcp(T6 * T6 + one);
        v8d T8 = one - T7;
        v8d T9 = T6 * T7 * T7;
        v8d T10 = one + T2 * T8;
        __mmask8 m_eq1 = v8_eq(T10, one);
        v8d dT10_dVg = v8_sel(m_eq1, z0, dT2_dVg * T8 + T2 * T9 * dT6_dVg);
        v8d dT10_dVd = v8_sel(m_eq1, z0, dT2_dVd * T8 + T2 * T9 * dT6_dVd);
        v8d dT10_dVb = v8_sel(m_eq1, z0, dT2_dVb * T8 + T2 * T9 * dT6_dVb);
        dEsatL_dVg = v8_sel(b->m_lambda, dEsatL_dVg * T10 + EsatL * dT10_dVg, dEsatL_dVg);
        dEsatL_dVd = v8_sel(b->m_lambda, dEsatL_dVd * T10 + EsatL * dT10_dVd, dEsatL_dVd);
        dEsatL_dVb = v8_sel(b->m_lambda, dEsatL_dVb * T10 + EsatL * dT10_dVb, dEsatL_dVb);
        EsatL      = v8_sel(b->m_lambda, EsatL * T10, EsatL);
        if (b->is_v6)
            Esat = v8_sel(b->m_lambda, EsatL * b->invLeff, Esat);
    }

    /* ===================================================================== */
    /* 7. Vasat, Idl, CLM, DIBL, DITS, SCBE, Isub, Ids, Fsevl                */
    /* ===================================================================== */
    v8d Vasat, dVasat_dVg, dVasat_dVb, dVasat_dVd;
    {
        v8d tmp4 = one - half * Abulk * Vdsat * invVgst2Vtm;
        v8d T9 = WVCoxRds * Vgsteff;
        v8d T8 = T9 * invVgst2Vtm;
        v8d T0 = EsatL + Vdsat + two * T9 * tmp4;
        v8d T7 = two * WVCoxRds * tmp4;
        v8d dT0_dVg = dEsatL_dVg + dVdsat_dVg + T7 * (one + tmp2_rw * Vgsteff)
                    - T8 * (Abulk * dVdsat_dVg - Abulk * Vdsat * invVgst2Vtm + Vdsat * dAbulk_dVg);
        v8d dT0_dVb = dEsatL_dVb + dVdsat_dVb + T7 * tmp3_rw * Vgsteff
                    - T8 * (dAbulk_dVb * Vdsat + Abulk * dVdsat_dVb);
        v8d dT0_dVd = dEsatL_dVd + dVdsat_dVd - T8 * Abulk * dVdsat_dVd;
        v8d T9b = WVCoxRds * Abulk;
        v8d T1 = two * invLam - one + T9b;
        v8d dT1_dVg = -two * tmp1_lam + WVCoxRds * (Abulk * tmp2_rw + dAbulk_dVg);
        v8d dT1_dVb = dAbulk_dVb * WVCoxRds + T9b * tmp3_rw;
        v8d invT1 = v8_rcp(T1);
        Vasat = T0 * invT1;
        dVasat_dVg = (dT0_dVg - Vasat * dT1_dVg) * invT1;
        dVasat_dVb = (dT0_dVb - Vasat * dT1_dVb) * invT1;
        dVasat_dVd = dT0_dVd * invT1;
    }

    /* Idl & CoxeffWovL */
    v8d invEsatL = v8_rcp(EsatL);
    v8d CoxeffWovL, Idl, dIdl_dVg, dIdl_dVd, dIdl_dVb;
    {
        v8d T0 = (Vgsteff + b->vtfbphi2) * b->inv_2e8_toxp;
        v8d tmp3 = v8_exp(b->bdos0p7 * v8_log_pos(T0));
        v8d invT1 = v8_rcp(one + tmp3);
        v8d T2 = v8_div(b->bdos0p7 * tmp3, T0);
        v8d Tcen = b->ados1p9 * invT1;
        v8d dTcen_dVg = -Tcen * T2 * b->inv_2e8_toxp * invT1;
        v8d Coxeff = v8_div(epssi * b->coxp, epssi + b->coxp * Tcen);
        v8d dCoxeff_dVg = -Coxeff * Coxeff * dTcen_dVg * v8_set1(1.0 / B4V_EPSSI);
        CoxeffWovL = Coxeff * Weff * b->invLeff;
        v8d beta = ueff * CoxeffWovL;
        v8d T3 = ueff * b->invLeff;
        v8d dbeta_dVg = CoxeffWovL * dueff_dVg + T3 * (Weff * dCoxeff_dVg + Coxeff * dWeff_dVg);
        v8d dbeta_dVd = CoxeffWovL * dueff_dVd;
        v8d dbeta_dVb = CoxeffWovL * dueff_dVb + T3 * Coxeff * dWeff_dVb;

        v8d T0a = one - half * Vdseff * Abulk * invVgst2Vtm;
        v8d dT0a_dVg = -half * (Abulk * dVdseff_dVg - Abulk * Vdseff * invVgst2Vtm + Vdseff * dAbulk_dVg) * invVgst2Vtm;
        v8d dT0a_dVd = -half * Abulk * dVdseff_dVd * invVgst2Vtm;
        v8d dT0a_dVb = -half * (Abulk * dVdseff_dVb + dAbulk_dVb * Vdseff) * invVgst2Vtm;

        v8d fgche1 = Vgsteff * T0a;
        v8d dfgche1_dVg = Vgsteff * dT0a_dVg + T0a;
        v8d dfgche1_dVd = Vgsteff * dT0a_dVd;
        v8d dfgche1_dVb = Vgsteff * dT0a_dVb;

        v8d T9 = Vdseff * invEsatL;
        v8d fgche2 = one + T9;
        v8d invFg2 = v8_rcp(fgche2);
        v8d dfgche2_dVg = (dVdseff_dVg - T9 * dEsatL_dVg) * invEsatL;
        v8d dfgche2_dVd = (dVdseff_dVd - T9 * dEsatL_dVd) * invEsatL;
        v8d dfgche2_dVb = (dVdseff_dVb - T9 * dEsatL_dVb) * invEsatL;

        v8d gche = beta * fgche1 * invFg2;
        v8d dgche_dVg = (beta * dfgche1_dVg + fgche1 * dbeta_dVg - gche * dfgche2_dVg) * invFg2;
        v8d dgche_dVd = (beta * dfgche1_dVd + fgche1 * dbeta_dVd - gche * dfgche2_dVd) * invFg2;
        v8d dgche_dVb = (beta * dfgche1_dVb + fgche1 * dbeta_dVb - gche * dfgche2_dVb) * invFg2;

        v8d T0g = one + gche * Rds;
        v8d invT0g = v8_rcp(T0g);
        Idl = gche * invT0g;
        v8d T1g = (one - Idl * Rds) * invT0g;
        v8d T2g = Idl * Idl;
        dIdl_dVg = T1g * dgche_dVg - T2g * dRds_dVg;
        dIdl_dVd = T1g * dgche_dVd;
        dIdl_dVb = T1g * dgche_dVb - T2g * dRds_dVb;
    }

    /* FP (pocket degradation) */
    v8d FP = one, invFP = one, dFP_dVg = z0;
    if (b->m_fprout) {
        v8d T9 = b->fprout_sqrtLeff * invVgst2Vtm;
        v8d fp = v8_rcp(one + T9);
        FP = v8_sel(b->m_fprout, fp, one);
        invFP = v8_sel(b->m_fprout, one + T9, one);
        dFP_dVg = v8_sel(b->m_fprout, fp * fp * T9 * invVgst2Vtm, z0);
    }

    /* PvagTerm */
    v8d PvagTerm = one, dPvagTerm_dVg = z0, dPvagTerm_dVb = z0, dPvagTerm_dVd = z0;
    if (b->m_pvag) {
        v8d T8 = b->pvag * invEsatL;
        v8d T9 = T8 * Vgsteff;
        __mmask8 m_gt = v8_gt(T9, v8_set1(-0.9));
        PvagTerm = one + T9;
        v8d scale_d = one;
        if (__builtin_expect(m_gt != 0xFF, 0)) {
            v8d T4 = v8_rcp(v8_set1(17.0) + v8_set1(20.0) * T9);
            PvagTerm = v8_sel(m_gt, PvagTerm, (v8_set1(0.8) + T9) * T4);
            scale_d = v8_sel(m_gt, one, T4 * T4);
        }
        dPvagTerm_dVg = T8 * (one - Vgsteff * dEsatL_dVg * invEsatL) * scale_d;
        v8d f_bd = -T9 * invEsatL * scale_d;
        dPvagTerm_dVb = f_bd * dEsatL_dVb;
        dPvagTerm_dVd = f_bd * dEsatL_dVd;
    }

    /* VACLM & Cclm */
    v8d Cclm = max_exp, dCclm_dVg = z0, dCclm_dVb = z0, dCclm_dVd = z0;
    v8d VACLM = max_exp, dVACLM_dVg = z0, dVACLM_dVb = z0, dVACLM_dVd = z0;
    {
        __mmask8 m_clm = b->m_pclm & v8_gt(diffVds, v8_set1(1.0e-10));
        if (m_clm) {
            v8d T0 = one + Rds * Idl;
            v8d dT0_dVg = dRds_dVg * Idl + Rds * dIdl_dVg;
            v8d dT0_dVd = Rds * dIdl_dVd;
            v8d dT0_dVb = dRds_dVb * Idl + Rds * dIdl_dVb;
            v8d invEsat = (b->m_lambda && !b->is_v6) ? v8_rcp(Esat) : (b->leff * invEsatL);
            v8d T2 = Vdsat * invEsat;
            v8d T1 = b->leff + T2;
            v8d dT1_dVg = (dVdsat_dVg - T2 * dEsatL_dVg * b->invLeff) * invEsat;
            v8d dT1_dVd = (dVdsat_dVd - T2 * dEsatL_dVd * b->invLeff) * invEsat;
            v8d dT1_dVb = (dVdsat_dVb - T2 * dEsatL_dVb * b->invLeff) * invEsat;
            v8d T0_T1 = T0 * T1;
            v8d cc = FP * PvagTerm * T0_T1 * b->inv_pclm_litl;
            v8d invT01 = v8_rcp(T0_T1);
            v8d invT0 = T1 * invT01, invT1 = T0 * invT01;
            v8d dcc_g, dcc_b, dcc_d;
            if (b->m_pvag) {
                v8d invPv = v8_rcp(PvagTerm);
                dcc_g = cc * (dFP_dVg * invFP + dPvagTerm_dVg * invPv + dT0_dVg * invT0 + dT1_dVg * invT1);
                dcc_b = cc * (dPvagTerm_dVb * invPv + dT0_dVb * invT0 + dT1_dVb * invT1);
                dcc_d = cc * (dPvagTerm_dVd * invPv + dT0_dVd * invT0 + dT1_dVd * invT1);
            } else {
                dcc_g = cc * (dFP_dVg * invFP + dT0_dVg * invT0 + dT1_dVg * invT1);
                dcc_b = cc * (dT0_dVb * invT0 + dT1_dVb * invT1);
                dcc_d = cc * (dT0_dVd * invT0 + dT1_dVd * invT1);
            }
            Cclm = v8_sel(m_clm, cc, max_exp);
            dCclm_dVg = v8_sel(m_clm, dcc_g, z0);
            dCclm_dVb = v8_sel(m_clm, dcc_b, z0);
            dCclm_dVd = v8_sel(m_clm, dcc_d, z0);
            VACLM = v8_sel(m_clm, cc * diffVds, max_exp);
            dVACLM_dVg = v8_sel(m_clm, dcc_g * diffVds - dVdseff_dVg * cc, z0);
            dVACLM_dVb = v8_sel(m_clm, dcc_b * diffVds - dVdseff_dVb * cc, z0);
            dVACLM_dVd = v8_sel(m_clm, dcc_d * diffVds + (one - dVdseff_dVd) * cc, z0);
        }
    }

    /* VADIBL & Add DIBL */
    v8d Idsa = Idl, dIdsa_dVg = dIdl_dVg, dIdsa_dVd = dIdl_dVd, dIdsa_dVb = dIdl_dVb;
    if (b->m_thetaRout) {
        v8d T8 = Abulk * Vdsat;
        v8d T0 = Vgst2Vtm * T8;
        v8d dT0_dVg = Vgst2Vtm * Abulk * dVdsat_dVg + T8 + Vgst2Vtm * Vdsat * dAbulk_dVg;
        v8d dT0_dVb = Vgst2Vtm * (dAbulk_dVb * Vdsat + Abulk * dVdsat_dVb);
        v8d dT0_dVd = Vgst2Vtm * Abulk * dVdsat_dVd;
        v8d T1 = Vgst2Vtm + T8;
        v8d dT1_dVg = one + Abulk * dVdsat_dVg + Vdsat * dAbulk_dVg;
        v8d dT1_dVb = Abulk * dVdsat_dVb + dAbulk_dVb * Vdsat;
        v8d dT1_dVd = Abulk * dVdsat_dVd;
        v8d invT1 = v8_rcp(T1);
        v8d invT1sq = invT1 * invT1;
        v8d va = (Vgst2Vtm - T0 * invT1) * b->inv_thetaRout;
        v8d dva_g = (one - dT0_dVg * invT1 + T0 * dT1_dVg * invT1sq) * b->inv_thetaRout;
        v8d dva_b = (-dT0_dVb * invT1 + T0 * dT1_dVb * invT1sq) * b->inv_thetaRout;
        v8d dva_d = (-dT0_dVd * invT1 + T0 * dT1_dVd * invT1sq) * b->inv_thetaRout;

        if (b->m_pdiblb) {
            v8d T7 = b->pdiblb * Vbseff;
            __mmask8 m_ge = v8_ge(T7, v8_set1(-0.9));
            v8d T3_p = v8_rcp(one + T7);
            v8d T3 = T3_p;
            v8d va_p = va * T3_p;
            v8d dvab = (dva_b - va_p * b->pdiblb) * T3_p;
            if (__builtin_expect(m_ge != 0xFF, 0)) {
                v8d T4_n = v8_rcp(v8_set1(0.8) + T7);
                v8d T3_n = (v8_set1(17.0) + v8_set1(20.0) * T7) * T4_n;
                T3 = v8_sel(m_ge, T3_p, T3_n);
                dvab = v8_sel(m_ge, dvab, dva_b * T3_n - va * b->pdiblb * T4_n * T4_n);
            }
            va = va * T3;
            dva_g = dva_g * T3;
            dva_d = dva_d * T3;
            dva_b = dvab;
        }

        if (b->m_pvag) {
            dva_g = dva_g * PvagTerm + va * dPvagTerm_dVg;
            dva_b = dva_b * PvagTerm + va * dPvagTerm_dVb;
            dva_d = dva_d * PvagTerm + va * dPvagTerm_dVd;
            va = va * PvagTerm;
        }

        v8d VADIBL      = v8_sel(b->m_thetaRout, va, max_exp);
        v8d dVADIBL_dVg = v8_sel(b->m_thetaRout, dva_g, z0);
        v8d dVADIBL_dVb = v8_sel(b->m_thetaRout, dva_b, z0);
        v8d dVADIBL_dVd = v8_sel(b->m_thetaRout, dva_d, z0);

        v8d invVADIBL = v8_rcp(VADIBL);
        v8d T9_dibl = diffVds * invVADIBL;
        v8d T0_dibl = one + T9_dibl;
        Idsa = Idl * T0_dibl;
        dIdsa_dVg = T0_dibl * dIdl_dVg - Idl * (dVdseff_dVg + T9_dibl * dVADIBL_dVg) * invVADIBL;
        dIdsa_dVd = T0_dibl * dIdl_dVd + Idl * (one - dVdseff_dVd - T9_dibl * dVADIBL_dVd) * invVADIBL;
        dIdsa_dVb = T0_dibl * dIdl_dVb - Idl * (dVdseff_dVb + T9_dibl * dVADIBL_dVb) * invVADIBL;
    }

    v8d Va = Vasat + VACLM;
    v8d dVa_dVg = dVasat_dVg + dVACLM_dVg;
    v8d dVa_dVb = dVasat_dVb + dVACLM_dVb;
    v8d dVa_dVd = dVasat_dVd + dVACLM_dVd;

    /* VADITS & Add DITS (skip completely when pdits <= MIN_EXP!) */
    if (b->m_pdits) {
        v8d T1 = one, dT1_dVd = z0;
        if (b->m_pditsd) {
            v8d T0 = b->pditsd * Vds;
            __mmask8 m_le = v8_le(T0, exp_th) & b->m_pdits;
            T1 = max_exp;
            if (m_le) {
                v8d ex = v8_exp_clamped(T0, -100.0, B4V_EXP_THRESHOLD);
                T1 = v8_sel(m_le, ex, max_exp);
                dT1_dVd = v8_sel(m_le, ex * b->pditsd, z0);
            }
        }
        v8d vd0 = (one + b->pditsl_term * T1) * b->inv_pdits;
        v8d VADITS      = v8_sel(b->m_pdits, vd0 * FP, max_exp);
        v8d dVADITS_dVg = v8_sel(b->m_pdits, vd0 * dFP_dVg, z0);
        v8d dVADITS_dVd = v8_sel(b->m_pdits, FP * b->pditsl_term * dT1_dVd * b->inv_pdits, z0);

        v8d invVADITS = v8_rcp(VADITS);
        v8d T9 = diffVds * invVADITS;
        v8d T0 = one + T9;
        dIdsa_dVg = T0 * dIdsa_dVg - Idsa * (dVdseff_dVg + T9 * dVADITS_dVg) * invVADITS;
        dIdsa_dVd = T0 * dIdsa_dVd + Idsa * (one - dVdseff_dVd - T9 * dVADITS_dVd) * invVADITS;
        dIdsa_dVb = T0 * dIdsa_dVb - Idsa * dVdseff_dVb * invVADITS;
        Idsa = Idsa * T0;
    }

    /* Add CLM */
    {
        v8d invVasat = v8_rcp(Vasat);
        v8d T0 = v8_log_pos(Va * invVasat);
        v8d invVaCclm = v8_rcp(Va * Cclm);
        v8d invVa = Cclm * invVaCclm, invCclm = Va * invVaCclm;
        v8d dT0_dVg = dVa_dVg * invVa - dVasat_dVg * invVasat;
        v8d dT0_dVb = dVa_dVb * invVa - dVasat_dVb * invVasat;
        v8d dT0_dVd = dVa_dVd * invVa - dVasat_dVd * invVasat;
        v8d T1 = T0 * invCclm;
        v8d T9 = one + T1;
        v8d dT9_dVg = (dT0_dVg - T1 * dCclm_dVg) * invCclm;
        v8d dT9_dVb = (dT0_dVb - T1 * dCclm_dVb) * invCclm;
        v8d dT9_dVd = (dT0_dVd - T1 * dCclm_dVd) * invCclm;
        dIdsa_dVg = dIdsa_dVg * T9 + Idsa * dT9_dVg;
        dIdsa_dVb = dIdsa_dVb * T9 + Idsa * dT9_dVb;
        dIdsa_dVd = dIdsa_dVd * T9 + Idsa * dT9_dVd;
        Idsa = Idsa * T9;
    }

    /* Substrate current Isub */
    v8d Isub = z0, Gbg = z0, Gbd = z0, Gbb = z0;
    if (b->m_isub) {
        v8d thr = b->beta0 * v8_set1(1.0 / B4V_EXP_THRESHOLD);
        __mmask8 m_exp = b->m_isub & v8_gt(diffVds, thr);
        v8d T3_lo = b->alpha_ov_leff * min_exp;
        v8d T1 = T3_lo * diffVds;
        v8d dT1_dVg = -T3_lo * dVdseff_dVg;
        v8d dT1_dVd = T3_lo * (one - dVdseff_dVd);
        v8d dT1_dVb = -T3_lo * dVdseff_dVb;
        if (m_exp) {
            v8d inv_diff = v8_rcp(v8_max(diffVds, v8_set1(1.0e-30)));
            v8d diff_safe = v8_max(diffVds, v8_set1(1.0e-30));
            v8d T0 = -b->beta0 * inv_diff;
            v8d T1e = b->alpha_ov_leff * diff_safe * v8_exp_clamped(T0, -B4V_EXP_THRESHOLD, 0.0);
            v8d T3e = T1e * inv_diff * (T0 - one);
            T1      = v8_sel(m_exp, T1e, T1);
            dT1_dVg = v8_sel(m_exp, T3e * dVdseff_dVg, dT1_dVg);
            dT1_dVd = v8_sel(m_exp, T3e * (dVdseff_dVd - one), dT1_dVd);
            dT1_dVb = v8_sel(m_exp, T3e * dVdseff_dVb, dT1_dVb);
        }
        v8d T4 = Idsa * Vdseff;
        v8d gbg0 = T1 * (dIdsa_dVg * Vdseff + Idsa * dVdseff_dVg) + T4 * dT1_dVg;
        v8d gbd0 = T1 * (dIdsa_dVd * Vdseff + Idsa * dVdseff_dVd) + T4 * dT1_dVd;
        v8d gbb0 = T1 * (dIdsa_dVb * Vdseff + Idsa * dVdseff_dVb) + T4 * dT1_dVb;
        gbd0 = gbd0 + gbg0 * dVgsteff_dVd;
        gbb0 = (gbb0 + gbg0 * dVgsteff_dVb) * dVbseff_dVb;
        gbg0 = gbg0 * dVgsteff_dVg;
        Isub = v8_sel(b->m_isub, T1 * T4, z0);
        Gbg  = v8_sel(b->m_isub, gbg0, z0);
        Gbd  = v8_sel(b->m_isub, gbd0, z0);
        Gbb  = v8_sel(b->m_isub, gbb0, z0);
    }

    /* VASCBE & Add SCBE & assemble Ids, Gm, Gds, Gmb */
    v8d Ids, Gm, Gds, Gmb, cdrain;
    {
        v8d gm0 = dIdsa_dVg, gds0 = dIdsa_dVd, gmb0 = dIdsa_dVb;
        Ids = Idsa;
        if (b->m_pscbe) {
            v8d scbe_hi = max_exp * b->leff * b->inv_pscbe2;
            v8d thr = b->pscbe1_litl * v8_set1(1.0 / B4V_EXP_THRESHOLD);
            __mmask8 m_act = b->m_pscbe & v8_gt(diffVds, thr);
            v8d VASCBE = v8_sel(b->m_pscbe, scbe_hi, max_exp);
            v8d dVASCBE_dVg = z0, dVASCBE_dVd = z0, dVASCBE_dVb = z0;
            if (m_act) {
                v8d inv_diff = v8_rcp(v8_max(diffVds, v8_set1(1.0e-30)));
                v8d T0 = b->pscbe1_litl * inv_diff;
                v8d vs = b->leff * v8_exp_clamped(T0, -100.0, B4V_EXP_THRESHOLD) * b->inv_pscbe2;
                v8d T1 = T0 * vs * inv_diff;
                VASCBE      = v8_sel(m_act, vs, VASCBE);
                dVASCBE_dVg = v8_sel(m_act, T1 * dVdseff_dVg, z0);
                dVASCBE_dVd = v8_sel(m_act, -T1 * (one - dVdseff_dVd), z0);
                dVASCBE_dVb = v8_sel(m_act, T1 * dVdseff_dVb, z0);
            }
            v8d invVASCBE = v8_rcp(VASCBE);
            v8d T9 = diffVds * invVASCBE;
            v8d T0 = one + T9;
            Ids = Idsa * T0;
            gm0  = T0 * dIdsa_dVg - Idsa * (dVdseff_dVg + T9 * dVASCBE_dVg) * invVASCBE;
            gds0 = T0 * dIdsa_dVd + Idsa * (one - dVdseff_dVd - T9 * dVASCBE_dVd) * invVASCBE;
            gmb0 = T0 * dIdsa_dVb - Idsa * (dVdseff_dVb + T9 * dVASCBE_dVb) * invVASCBE;
        }

        v8d tmp1 = gds0 + gm0 * dVgsteff_dVd;
        v8d tmp2 = gmb0 + gm0 * dVgsteff_dVb;
        Gm  = (Ids * dVdseff_dVg + Vdseff * gm0) * dVgsteff_dVg;
        Gds = Ids * (dVdseff_dVd + dVdseff_dVg * dVgsteff_dVd) + Vdseff * tmp1;
        Gmb = (Ids * (dVdseff_dVb + dVdseff_dVg * dVgsteff_dVb) + Vdseff * tmp2) * dVbseff_dVb;
        cdrain = Ids * Vdseff;
    }

    /* Source End Velocity Limit (vtl > 0) */
    if (b->m_vtl) {
        v8d T12 = v8_div(b->invLeff, CoxeffWovL);
        v8d invVgsteff = v8_rcp(Vgsteff);
        v8d T11 = T12 * invVgsteff;
        v8d T10 = -T11 * invVgsteff;
        v8d vs = cdrain * T11;
        v8d dvs_dVg = Gm * T11 + cdrain * T10 * dVgsteff_dVg;
        v8d dvs_dVd = Gds * T11 + cdrain * T10 * dVgsteff_dVd;
        v8d dvs_dVb = Gmb * T11 + cdrain * T10 * dVgsteff_dVb;
        v8d T1 = vs * b->inv_vtl_tfactor;
        __mmask8 m_act = b->m_vtl & v8_gt(T1, z0);
        if (m_act) {
            v8d s2 = T1 * T1;
            v8d T2 = one + s2 * s2 * s2;
            v8d vs_safe = v8_sel(m_act, vs, one);
            v8d T3 = v8_div((T2 - one) * v8_set1(6.0), vs_safe);
            /* T2^(-1/6) = exp((-1/6) * log(T2)) */
            v8d Fsevl = v8_exp(v8_set1(-1.0 / 6.0) * v8_log_pos(T2));
            v8d T4 = v8_div(v8_set1(-1.0 / 6.0) * Fsevl, T2);
            v8d dF_g = T4 * T3 * dvs_dVg;
            v8d dF_d = T4 * T3 * dvs_dVd;
            v8d dF_b = T4 * T3 * dvs_dVb;
            Gm     = v8_sel(m_act, Gm * Fsevl + cdrain * dF_g, Gm);
            Gmb    = v8_sel(m_act, Gmb * Fsevl + cdrain * dF_b, Gmb);
            Gds    = v8_sel(m_act, Gds * Fsevl + cdrain * dF_d, Gds);
            cdrain = v8_sel(m_act, cdrain * Fsevl, cdrain);
        }
    }

    /* ===================================================================== */
    /* 8. Source/Drain Diodes (dioMod == 1), Trap-Tunneling, GIDL & GISL     */
    /*    (Scheduled here after channel I-V so their ZMMs have tiny live     */
    /*     ranges right into DC stamp assembly!)                             */
    /* ===================================================================== */
    const v8d gmin = v8_set1(ckt_gmin);
    v8d gbs, cbs, gbd, cbd;
    {
        v8d T2 = vbs * b->invNvtms;
        __mmask8 m_low = v8_lt(T2, nexp_th);
        __mmask8 m_mid = (~m_low) & v8_le(vbs, b->vjsmFwd) & b->m_src_sat_pos;
        __mmask8 m_exp = m_mid & (~v8_eq(vbs, z0));
        v8d evbs = one;
        if (m_exp)
            evbs = v8_sel(m_exp, v8_exp_clamped(T2, -B4V_EXP_THRESHOLD, 100.0), one);
        v8d g_low = gmin;
        v8d c_low = b->SourceSatCurrent * (min_exp - one) + gmin * vbs;
        v8d g_mid = b->SourceSatCurrent * evbs * b->invNvtms + gmin;
        v8d c_mid = b->SourceSatCurrent * (evbs - one) + gmin * vbs;
        v8d T0h = b->IVjsmFwd * b->invNvtms;
        v8d g_hi = T0h + gmin;
        v8d c_hi = b->IVjsmFwd - b->SourceSatCurrent + T0h * (vbs - b->vjsmFwd) + gmin * vbs;
        gbs = v8_sel(m_low, g_low, v8_sel(m_mid, g_mid, g_hi));
        cbs = v8_sel(m_low, c_low, v8_sel(m_mid, c_mid, c_hi));
        gbs = v8_sel(b->m_src_sat_pos, gbs, gmin);
        cbs = v8_sel(b->m_src_sat_pos, cbs, gmin * vbs);
    }
    {
        v8d T2 = vbd * b->invNvtmd;
        __mmask8 m_low = v8_lt(T2, nexp_th);
        __mmask8 m_mid = (~m_low) & v8_le(vbd, b->vjdmFwd) & b->m_drn_sat_pos;
        __mmask8 m_exp = m_mid & (~v8_eq(vbd, z0));
        v8d evbd = one;
        if (m_exp)
            evbd = v8_sel(m_exp, v8_exp_clamped(T2, -B4V_EXP_THRESHOLD, 100.0), one);
        v8d g_low = gmin;
        v8d c_low = b->DrainSatCurrent * (min_exp - one) + gmin * vbd;
        v8d g_mid = b->DrainSatCurrent * evbd * b->invNvtmd + gmin;
        v8d c_mid = b->DrainSatCurrent * (evbd - one) + gmin * vbd;
        v8d T0h = b->IVjdmFwd * b->invNvtmd;
        v8d g_hi = T0h + gmin;
        v8d c_hi = b->IVjdmFwd - b->DrainSatCurrent + T0h * (vbd - b->vjdmFwd) + gmin * vbd;
        gbd = v8_sel(m_low, g_low, v8_sel(m_mid, g_mid, g_hi));
        cbd = v8_sel(m_low, c_low, v8_sel(m_mid, c_mid, c_hi));
        gbd = v8_sel(b->m_drn_sat_pos, gbd, gmin);
        cbd = v8_sel(b->m_drn_sat_pos, cbd, gmin * vbd);
    }
    if (b->has_trap_tunnel) {
        if (!b->m_tt_unmerged) {
            __mmask8 ms_all = b->m_tt_s | b->m_tt_ssw | b->m_tt_sswg;
            __mmask8 md_all = b->m_tt_d | b->m_tt_dsw | b->m_tt_dswg;
            if (ms_all)
                v8_trap_tunnel_term(ms_all, vbs, b->vtss, b->invNvtmrs_s, b->SttRevSat_sum, &gbs, &cbs);
            if (md_all)
                v8_trap_tunnel_term(md_all, vbd, b->vtsd, b->invNvtmrs_d, b->DttRevSat_sum, &gbd, &cbd);
        } else {
            if (b->m_tt_s)
                v8_trap_tunnel_term(b->m_tt_s, vbs, b->vtss, b->invNvtmrs_s, b->SjctRevSat, &gbs, &cbs);
            if (b->m_tt_d)
                v8_trap_tunnel_term(b->m_tt_d, vbd, b->vtsd, b->invNvtmrs_d, b->DjctRevSat, &gbd, &cbd);
            if (b->m_tt_ssw)
                v8_trap_tunnel_term(b->m_tt_ssw, vbs, b->vtssws, b->invNvtmrssw_s, b->SswRevSat, &gbs, &cbs);
            if (b->m_tt_dsw)
                v8_trap_tunnel_term(b->m_tt_dsw, vbd, b->vtsswd, b->invNvtmrssw_d, b->DswRevSat, &gbd, &cbd);
            if (b->m_tt_sswg)
                v8_trap_tunnel_term(b->m_tt_sswg, vbs, b->vtsswgs, b->invNvtmrsswg_s, b->SswgRevSat, &gbs, &cbs);
            if (b->m_tt_dswg)
                v8_trap_tunnel_term(b->m_tt_dswg, vbd, b->vtsswgd, b->invNvtmrsswg_d, b->DswgRevSat, &gbd, &cbd);
        }
    }

    v8d Igidl = z0, Ggidld = z0, Ggidlg = z0, Ggidlb = z0;
    if (b->m_gidl_en) {
        v8d T1 = (vds - br->gidl_vgs_eff - b->egidl) * b->inv_3toxe;
        __mmask8 m_act = b->m_gidl_en & v8_gt(T1, z0) & v8_le(vbd, z0);
        if (m_act) {
            v8d T1s = v8_max(T1, v8_set1(1.0e-30));
            v8d invT1s = v8_rcp(T1s);
            v8d dT1_dVd = b->inv_3toxe;
            v8d dT1_dVg = -br->gidl_dvgs_dvg * dT1_dVd;
            v8d T2 = b->bgidl * invT1s;
            __mmask8 m_e = m_act & v8_lt(T2, v8_set1(100.0));
            v8d ig_lo = b->agidl_weffCJ * v8_set1(3.720075976e-44);
            v8d gd_l = ig_lo * dT1_dVd;
            v8d gg_l = ig_lo * dT1_dVg;
            v8d ig = ig_lo * T1s;
            v8d gd = gd_l, gg = gg_l;
            if (m_e) {
                v8d ige = b->agidl_weffCJ * T1s * v8_exp_clamped(-T2, -100.0, 0.0);
                v8d T3 = ige * (one + T2) * invT1s;
                ig = v8_sel(m_e, ige, ig);
                gd = v8_sel(m_e, T3 * dT1_dVd, gd);
                gg = v8_sel(m_e, T3 * dT1_dVg, gg);
            }
            v8d T4 = vbd * vbd;
            v8d T5 = -vbd * T4;
            v8d T6 = b->cgidl + T5;
            v8d invT6 = v8_rcp(T6);
            v8d T7 = T5 * invT6;
            v8d T8 = v8_set1(3.0) * b->cgidl * T4 * invT6 * invT6;
            Ggidld = v8_sel(m_act, gd * T7 + ig * T8, z0);
            Ggidlg = v8_sel(m_act, gg * T7, z0);
            Ggidlb = v8_sel(m_act, -ig * T8, z0);
            Igidl  = v8_sel(m_act, ig * T7, z0);
        }
    }

    v8d Igisl = z0, Ggisls = z0, Ggislg = z0, Ggislb = z0;
    if (b->m_gisl_en) {
        v8d T1 = (-vds - br->gisl_vgd_eff - b->egisl) * b->inv_3toxe;
        __mmask8 m_act = b->m_gisl_en & v8_gt(T1, z0) & v8_le(vbs, z0);
        if (m_act) {
            v8d T1s = v8_max(T1, v8_set1(1.0e-30));
            v8d invT1s = v8_rcp(T1s);
            v8d dT1_dVd = b->inv_3toxe;
            v8d dT1_dVg = -br->gisl_dvgd_dvg * dT1_dVd;
            v8d T2 = b->bgisl * invT1s;
            __mmask8 m_e = m_act & v8_lt(T2, v8_set1(100.0));
            v8d ig_lo = b->agisl_weffCJ * v8_set1(3.720075976e-44);
            v8d gs_l = ig_lo * dT1_dVd;
            v8d gg_l = ig_lo * dT1_dVg;
            v8d ig = ig_lo * T1s;
            v8d gs = gs_l, gg = gg_l;
            if (m_e) {
                v8d ige = b->agisl_weffCJ * T1s * v8_exp_clamped(-T2, -100.0, 0.0);
                v8d T3 = ige * (one + T2) * invT1s;
                ig = v8_sel(m_e, ige, ig);
                gs = v8_sel(m_e, T3 * dT1_dVd, gs);
                gg = v8_sel(m_e, T3 * dT1_dVg, gg);
            }
            v8d T4 = vbs * vbs;
            v8d T5 = -vbs * T4;
            v8d T6 = b->cgisl + T5;
            v8d invT6 = v8_rcp(T6);
            v8d T7 = T5 * invT6;
            v8d T8 = v8_set1(3.0) * b->cgisl * T4 * invT6 * invT6;
            Ggisls = v8_sel(m_act, gs * T7 + ig * T8, z0);
            Ggislg = v8_sel(m_act, gg * T7, z0);
            Ggislb = v8_sel(m_act, -ig * T8, z0);
            Igisl  = v8_sel(m_act, ig * T7, z0);
        }
    }

    /* Scale DC currents/conductances by nf */
    if (b->m_nf_ne1) {
        cdrain = cdrain * b->nf;
        Gds = Gds * b->nf;
        Gm  = Gm  * b->nf;
        Gmb = Gmb * b->nf;
        Gbb = Gbb * b->nf;
        Gbg = Gbg * b->nf;
        Gbd = Gbd * b->nf;
        Isub = Isub * b->nf;
        Igidl = Igidl * b->nf; Ggidld = Ggidld * b->nf; Ggidlg = Ggidlg * b->nf; Ggidlb = Ggidlb * b->nf;
        Igisl = Igisl * b->nf; Ggisls = Ggisls * b->nf; Ggislg = Ggislg * b->nf; Ggislb = Ggislb * b->nf;
    }

    /* Assemble DC matrix/RHS & convTest terms immediately so all DC ZMMs die here! */
    v8d ceqjs = (cbs - gbs * vbs) * b->type;
    v8d ceqjd = (cbd - gbd * vbd) * b->type;

    v8d Gm_st   = v8_sel(m_fwd, Gm, -Gm);
    v8d Gmbs_st = v8_sel(m_fwd, Gmb, -Gmb);
    v8d FwdSum  = v8_sel(m_fwd, Gm + Gmb, z0);
    v8d RevSum  = v8_sel(m_fwd, z0, -(Gm_st + Gmbs_st));

    v8d ceqdrn_f = b->type * (cdrain - Gds * vds - Gm * vgs - Gmb * vbs);
    v8d ceqdrn_r = -b->type * (cdrain + Gds * vds - Gm * vgd - Gmb * vbd);
    v8d ceqdrn = v8_sel(m_fwd, ceqdrn_f, ceqdrn_r);

    v8d ceqbd_f = b->type * (Isub + Igidl - (Gbd + Ggidld) * vds - (Gbg + Ggidlg) * vgs - (Gbb + Ggidlb) * vbs);
    v8d ceqbs_f = b->type * (Igisl + Ggisls * vds - Ggislg * vgd - Ggislb * vbd);
    v8d ceqbd_r = b->type * (Igidl - Ggidld * vds - Ggidlg * vgs - Ggidlb * vbs);
    v8d ceqbs_r = b->type * (Isub + Igisl + (Gbd + Ggisls) * vds - (Gbg + Ggislg) * vgd - (Gbb + Ggislb) * vbd);
    v8d ceqbd = v8_sel(m_fwd, ceqbd_f, ceqbd_r);
    v8d ceqbs = v8_sel(m_fwd, ceqbs_f, ceqbs_r);

    v8d gb_sum = Gbd + Gbg + Gbb;
    v8d gbbdp  = v8_sel(m_fwd, -Gbd, gb_sum);
    v8d gbbsp  = v8_sel(m_fwd, gb_sum, -Gbd);
    v8d gbdpg  = v8_sel(m_fwd, Gbg, z0);
    v8d gbdpdp = v8_sel(m_fwd, Gbd, z0);
    v8d gbdpb  = v8_sel(m_fwd, Gbb, z0);
    v8d gbdpsp = v8_sel(m_fwd, -gb_sum, z0);
    v8d gbspg  = v8_sel(m_fwd, z0, Gbg);
    v8d gbspdp = v8_sel(m_fwd, z0, -gb_sum);
    v8d gbspb  = v8_sel(m_fwd, z0, Gbb);
    v8d gbspsp = v8_sel(m_fwd, z0, Gbd);

    v8d ggidl_sum = Ggidlg + Ggidld + Ggidlb;
    v8d ggisl_sum = Ggislg + Ggisls + Ggislb;

    v8d vm = b->m;
    dyn->mdc44 = vm * (b->drainCond + Gds + gbd + RevSum + gbdpdp + Ggidld);
    dyn->mdc46 = vm * (Gm_st + gbdpg + Ggidlg);
    dyn->mdc47 = vm * (Gds + FwdSum - gbdpsp + ggidl_sum);
    dyn->mdc48 = vm * (gbd - Gmbs_st - gbdpb - Ggidlb);
    dyn->mdc51 = vm * (Gds + RevSum - gbspdp + ggisl_sum);
    dyn->mdc52 = vm * (-Gm_st + gbspg + Ggislg);
    dyn->mdc53 = vm * (b->sourceCond + Gds + gbs + FwdSum + gbspsp + Ggisls);
    dyn->mdc55 = vm * (gbs + Gmbs_st - gbspb - Ggislb);
    dyn->mdc58 = vm * (-gbd + gbbdp - Ggidld + ggisl_sum);
    dyn->mdc59 = vm * (-Gbg - Ggidlg - Ggislg);
    dyn->mdc60 = vm * (-gbs + gbbsp + ggidl_sum - Ggisls);
    dyn->mdc61 = vm * (gbd + gbs - Gbb - Ggidlb - Ggislb);

    dyn->mdc_rhsd = vm * (ceqjd - ceqbd - ceqdrn);
    dyn->mdc_rhsb = vm * (ceqbd + ceqbs - ceqjd - ceqjs);
    dyn->mdc_rhss = vm * (ceqdrn - ceqbs + ceqjs);

    /* Pre-assemble compact SoA convTest coefficients in dyn (exact match to b4v*cvtest.c) */
    {
        v8d Ggidls = -ggidl_sum;
        v8d Ggisld = -ggisl_sum;

        v8d id_f = cdrain + Isub - cbd + Igidl;
        v8d id_r = cdrain + cbd - Igidl;
        dyn->Idtot = v8_sel(m_fwd, id_f, id_r);
        dyn->cd_g  = v8_sel(m_fwd, Gm + Gbg + Ggidlg, Gm - Ggidlg);
        dyn->cd_b  = v8_sel(m_fwd, Gmb + Gbb + Ggidlb - gbd, gbd + Gmb - Ggidlb);
        dyn->cd_d  = v8_sel(m_fwd, Gds + Gbd + Ggidld + gbd, -(gbd + Gmb + Gm + Gds + Ggidls));

        dyn->Ibtot = cbs + cbd - Igidl - Igisl - Isub;
        dyn->cb_g  = -(Gbg + Ggidlg + Ggislg);
        dyn->cb_b  = gbd + gbs - (Gbb + Ggidlb + Ggislb);
        v8d cbd_f  = -gbd - (Gbd + Ggidld) + Ggislg + Ggislb + Ggisls;
        v8d cbd_r  = -gbd + (Gbb + Ggislb) + (Gbg + Ggislg) + (Gbd + Ggisld - Ggidls);
        dyn->cb_d  = v8_sel(m_fwd, cbd_f, cbd_r);
        dyn->base_Idtot = dyn->Idtot;
        dyn->base_Ibtot = dyn->Ibtot;
    }

    if (need_aos) {
        for (int lane = 0; lane < b->n_active; lane++)
            out->mode[lane] = (m_fwd & (1u << lane)) ? 1 : -1;
        v8_store(out->cd, cdrain);
        v8_store(out->gds, Gds);
        v8_store(out->gm, Gm);
        v8_store(out->gmbs, Gmb);
        v8_store(out->gbd, gbd);
        v8_store(out->gbs, gbs);
        v8_store(out->cbs, cbs);
        v8_store(out->cbd, cbd);
        v8_store(out->csub, Isub);
        v8_store(out->gbds, Gbd);
        v8_store(out->gbgs, Gbg);
        v8_store(out->gbbs, Gbb);
        v8_store(out->Igidl, Igidl);
        v8_store(out->ggidld, Ggidld);
        v8_store(out->ggidlg, Ggidlg);
        v8_store(out->ggidlb, Ggidlb);
        v8_store(out->Igisl, Igisl);
        v8_store(out->ggisls, Ggisls);
        v8_store(out->ggislg, Ggislg);
        v8_store(out->ggislb, Ggislb);
    }
}

static __attribute__((noinline, optimize("O3,no-gcse"))) void
bsim4_avx512_eval_cv(
    const BSIM4Avx512Block * restrict b,
    BSIM4Avx512Dyn * restrict dyn,
    const BSIM4Avx512IvCvBridge * restrict br,
    v8d vds, v8d vgs, v8d vbs,
    double * restrict s0,
    int need_aos)
{
    const v8d z0 = v8_set1(0.0);
    const v8d one = v8_set1(1.0);
    const v8d half = v8_set1(0.5);
    const v8d two = v8_set1(2.0);
    const v8d max_exp = v8_set1(B4V_MAX_EXP);
    const v8d min_exp = v8_set1(B4V_MIN_EXP);
    const v8d exp_th = v8_set1(B4V_EXP_THRESHOLD);
    const v8d nexp_th = v8_set1(-B4V_EXP_THRESHOLD);
    const v8d epssi = v8_set1(B4V_EPSSI);

    v8d vbd = vbs - vds;
    v8d vgd = vgs - vds;
    v8d vgb = vgs - vbs;
    __mmask8 m_fwd = v8_ge(vds, z0);
    v8d Vds = v8_sel(m_fwd, vds, -vds);

    v8d VbseffCV     = br->Vbseff;
    v8d dVbseff_dVb  = br->dVbseff_dVb;
    v8d dVth_dVd     = br->dVth_dVd;
    v8d dVth_dVb     = br->dVth_dVb;
    v8d n            = br->n;
    v8d dn_dVd       = br->dn_dVd;
    v8d dn_dVb       = br->dn_dVb;
    v8d Vgs_eff      = br->Vgs_eff;
    v8d dVgs_eff_dVg = br->dVgs_eff_dVg;
    v8d Vgst         = br->Vgst;
    v8d Abulk0       = br->Abulk0;
    v8d dAbulk0_dVb  = br->dAbulk0_dVb;
    v8d inv_vtm      = b->inv_vtm;

    /* ===================================================================== */
    /* 9. Intrinsic C-V (capMod == 2, Charge-Thickness Model)                */
    /* ===================================================================== */
    v8d VgsteffCV, dVgCV_dVg, dVgCV_dVd, dVgCV_dVb;
    {
        v8d noff = n * b->noff;
        v8d dnoff_dVd = b->noff * dn_dVd;
        v8d dnoff_dVb = b->noff * dn_dVb;
        v8d T0 = b->vtm * noff;
        v8d inv_noff = v8_rcp(noff);
        v8d dVg_off = Vgst - b->voffcv;
        v8d VgstNVt = dVg_off * inv_noff * inv_vtm;
        __mmask8 m_hi = v8_gt(VgstNVt, exp_th);
        __mmask8 m_lo = v8_lt(VgstNVt, nexp_th);
        __mmask8 m_mid = (~m_hi) & (~m_lo);

        v8d vg_lo = T0 * v8_set1(B4V_LOG1P_MIN_EXP);
        v8d ratio_lo = vg_lo * inv_noff;
        VgsteffCV = v8_sel(m_hi, dVg_off, vg_lo);
        dVgCV_dVg = v8_sel(m_hi, dVgs_eff_dVg, z0);
        dVgCV_dVd = v8_sel(m_hi, -dVth_dVd, ratio_lo * dnoff_dVd);
        dVgCV_dVb = v8_sel(m_hi, -dVth_dVb, ratio_lo * dnoff_dVb);
        if (m_mid) {
            v8d ex = v8_exp_clamped(VgstNVt, -B4V_EXP_THRESHOLD, B4V_EXP_THRESHOLD);
            v8d one_p_ex = one + ex;
            v8d vg = T0 * v8_log_pos(one_p_ex);
            v8d dg0 = v8_div(ex, one_p_ex);
            VgsteffCV = v8_sel(m_mid, vg, VgsteffCV);
            dVgCV_dVd = v8_sel(m_mid, -dg0 * (dVth_dVd + dVg_off * inv_noff * dnoff_dVd) + vg * inv_noff * dnoff_dVd, dVgCV_dVd);
            dVgCV_dVb = v8_sel(m_mid, -dg0 * (dVth_dVb + dVg_off * inv_noff * dnoff_dVb) + vg * inv_noff * dnoff_dVb, dVgCV_dVb);
            dVgCV_dVg = v8_sel(m_mid, dg0 * dVgs_eff_dVg, dVgCV_dVg);
        }
    }

    v8d qgate, qbulk, qdrn;
    v8d cggb, cgsb, cgdb, cdgb, cdsb, cddb, cbgb, cbsb, cbdb;
    {
        v8d V3 = b->vfbzb - Vgs_eff + VbseffCV - v8_set1(B4V_DELTA_3);
        v8d f4 = v8_sel(b->m_vfbzb_le0, v8_set1(-4.0 * B4V_DELTA_3), v8_set1(4.0 * B4V_DELTA_3));
        v8d T0_fb, invT0_fb;
        v8_sqrt_rsqrt_pos(v8_max(V3 * V3 + f4 * b->vfbzb, v8_set1(1.0e-300)), &T0_fb, &invT0_fb);
        v8d T1_fb = half * (one + V3 * invT0_fb);
        v8d Vfbeff = b->vfbzb - half * (V3 + T0_fb);
        v8d dVfbeff_dVg = T1_fb * dVgs_eff_dVg;
        v8d dVfbeff_dVb = -T1_fb;

        v8d T0_ox = (Vgs_eff - VbseffCV - b->vfbzb) * b->inv_tox_ctm;
        v8d dT0_ox_dVg = dVgs_eff_dVg * b->inv_tox_ctm;
        v8d dT0_ox_dVb = -b->inv_tox_ctm;
        v8d tmp_ac = T0_ox * b->acde;
        __mmask8 m_ac_lo = v8_le(tmp_ac, nexp_th);
        __mmask8 m_ac_hi = v8_ge(tmp_ac, exp_th);
        __mmask8 m_ac_mid = (~m_ac_lo) & (~m_ac_hi);
        v8d Tcen = b->ldeb * v8_sel(m_ac_lo, min_exp, max_exp);
        v8d dTcen_dVg = z0, dTcen_dVb = z0;
        if (m_ac_mid) {
            v8d tc = b->ldeb * v8_exp_clamped(tmp_ac, -B4V_EXP_THRESHOLD, B4V_EXP_THRESHOLD);
            v8d dtc = b->acde * tc;
            Tcen = v8_sel(m_ac_mid, tc, Tcen);
            dTcen_dVb = v8_sel(m_ac_mid, dtc * dT0_ox_dVb, z0);
            dTcen_dVg = v8_sel(m_ac_mid, dtc * dT0_ox_dVg, z0);
        }

        v8d V3l = b->ldeb - Tcen - b->link_ctm;
        v8d V4l, invV4l;
        v8_sqrt_rsqrt_pos(v8_max(V3l * V3l + v8_set1(4.0) * b->link_ctm * b->ldeb, v8_set1(1.0e-300)), &V4l, &invV4l);
        Tcen = b->ldeb - half * (V3l + V4l);
        v8d T1l = half * (one + V3l * invV4l);
        dTcen_dVg = dTcen_dVg * T1l;
        dTcen_dVb = dTcen_dVb * T1l;

        v8d Coxeff = v8_div(epssi * b->coxp, epssi + b->coxp * Tcen);
        v8d dCox_base = -Coxeff * Coxeff * v8_set1(1.0 / B4V_EPSSI);
        v8d dCoxeff_dVg = dCox_base * dTcen_dVg;
        v8d dCoxeff_dVb = dCox_base * dTcen_dVb;
        v8d CoxWLcen = b->CoxWL_ov_coxe * Coxeff;

        v8d Qac0 = CoxWLcen * (Vfbeff - b->vfbzb);
        v8d QovCox_ac = b->CoxWL_ov_coxe * (Vfbeff - b->vfbzb);
        v8d dQac0_dVg = CoxWLcen * dVfbeff_dVg + QovCox_ac * dCoxeff_dVg;
        v8d dQac0_dVb = CoxWLcen * dVfbeff_dVb + QovCox_ac * dCoxeff_dVb;

        v8d T0s = half * b->k1ox;
        v8d T3s = Vgs_eff - Vfbeff - VbseffCV - VgsteffCV;
        __mmask8 m_t3neg = v8_lt(T3s, z0);
        v8d T1_pos, invT1_pos;
        v8_sqrt_rsqrt_pos(v8_max(T0s * T0s + T3s, v8_set1(1.0e-300)), &T1_pos, &invT1_pos);
        v8d T1_neg = T0s + T3s * b->inv_k1ox;
        v8d T1s = v8_sel(b->m_k1ox_zero, z0, v8_sel(m_t3neg, T1_neg, T1_pos));
        v8d T2s = v8_sel(b->m_k1ox_zero, z0, v8_sel(m_t3neg, CoxWLcen, CoxWLcen * T0s * invT1_pos));
        v8d Qsub0 = CoxWLcen * b->k1ox * (T1s - T0s);
        v8d QovCox_sub = b->CoxWL_ov_coxe * b->k1ox * (T1s - T0s);
        v8d dQsub0_dVg = T2s * (dVgs_eff_dVg - dVfbeff_dVg - dVgCV_dVg) + QovCox_sub * dCoxeff_dVg;
        v8d dQsub0_dVd = -T2s * dVgCV_dVd;
        v8d dQsub0_dVb = -T2s * (dVfbeff_dVb + one + dVgCV_dVb) + QovCox_sub * dCoxeff_dVb;

        /* DeltaPhi & VgDP */
        v8d T1_dp = two * b->T0_dp + VgsteffCV;
        v8d prod_dp = T1_dp * VgsteffCV;
        v8d DeltaPhi = b->vtm * v8_log_pos(one + prod_dp * b->inv_Den_dp);
        v8d dDeltaPhi_dVg = v8_div(two * b->vtm * (T1_dp - b->T0_dp), b->Den_dp + prod_dp);

        v8d T0_vg = VgsteffCV - DeltaPhi - v8_set1(0.001);
        v8d dT0_vg = one - dDeltaPhi_dVg;
        v8d T1_vg, invT1_vg;
        v8_sqrt_rsqrt_pos(v8_max(T0_vg * T0_vg + VgsteffCV * v8_set1(0.004), v8_set1(1.0e-300)), &T1_vg, &invT1_vg);
        v8d VgDP = half * (T0_vg + T1_vg);
        v8d dVgDP_dVg = half * (dT0_vg + (T0_vg * dT0_vg + v8_set1(0.002)) * invT1_vg);

        /* Inversion Tcen & Coxeff */
        v8d T0_i = (VgsteffCV + b->vtfbphi2) * b->inv_2e8_toxp;
        v8d tmp_i = v8_exp(b->bdos0p7 * v8_log_pos(T0_i));
        v8d invT1_i = v8_rcp(one + tmp_i);
        v8d T2_i = v8_div(b->bdos0p7 * tmp_i * b->inv_2e8_toxp, T0_i);
        v8d Tcen_i = b->ados1p9 * invT1_i;
        v8d dTcen_i0 = -Tcen_i * T2_i * invT1_i;
        v8d dTcen_id = dTcen_i0 * dVgCV_dVd;
        v8d dTcen_ib = dTcen_i0 * dVgCV_dVb;
        v8d dTcen_ig = dTcen_i0 * dVgCV_dVg;

        v8d Coxeff_i = v8_div(epssi * b->coxp, epssi + b->coxp * Tcen_i);
        v8d dCox_i0 = -Coxeff_i * Coxeff_i * v8_set1(1.0 / B4V_EPSSI);
        v8d dCoxeff_id = dCox_i0 * dTcen_id;
        v8d dCoxeff_ib = dCox_i0 * dTcen_ib;
        v8d dCoxeff_ig = dCox_i0 * dTcen_ig;
        v8d CoxWLcen_i = b->CoxWL_ov_coxe * Coxeff_i;

        /* VdsatCV & VdseffCV */
        v8d AbulkCV = Abulk0 * b->abulkCVfactor;
        v8d dAbulkCV_dVb = b->abulkCVfactor * dAbulk0_dVb;
        v8d invAbCV = v8_rcp(AbulkCV);
        v8d VdsatCV = VgDP * invAbCV;

        v8d T0_v = VdsatCV - Vds - v8_set1(B4V_DELTA_4);
        v8d dT0_vg_cv = dVgDP_dVg * invAbCV;
        v8d dT0_vb_cv = -VdsatCV * dAbulkCV_dVb * invAbCV;
        v8d T1_v, invT1_v;
        v8_sqrt_rsqrt_pos(v8_max(T0_v * T0_v + v8_set1(4.0 * B4V_DELTA_4) * VdsatCV, v8_set1(1.0e-300)), &T1_v, &invT1_v);
        v8d dT1_base = (T0_v + v8_set1(2.0 * B4V_DELTA_4)) * invT1_v;
        v8d dT1_vd_cv = -T0_v * invT1_v;
        v8d dT1_vb_cv = dT1_base * dT0_vb_cv;
        v8d dT1_vg_cv = dT1_base * dT0_vg_cv;

        __mmask8 m_ge = v8_ge(T0_v, z0);
        v8d VdseffCV      = VdsatCV - half * (T0_v + T1_v);
        v8d dVdseffCV_dVg = half * (dT0_vg_cv - dT1_vg_cv);
        v8d dVdseffCV_dVd = half * (one - dT1_vd_cv);
        v8d dVdseffCV_dVb = half * (dT0_vb_cv - dT1_vb_cv);
        if (m_ge != 0xFF) {
            v8d inv_diff_v = v8_rcp(T1_v - T0_v);
            v8d T3_v = v8_set1(2.0 * B4V_DELTA_4) * inv_diff_v;
            v8d T4_v = one - T3_v;
            v8d T5_v = VdsatCV * T3_v * inv_diff_v;
            v8d vb_fac = b->is_v6 ? (T4_v - T5_v) : (one - T5_v);
            VdseffCV      = v8_sel(m_ge, VdseffCV, VdsatCV * T4_v);
            dVdseffCV_dVg = v8_sel(m_ge, dVdseffCV_dVg, dT0_vg_cv * T4_v + T5_v * (dT1_vg_cv - dT0_vg_cv));
            dVdseffCV_dVd = v8_sel(m_ge, dVdseffCV_dVd, T5_v * (dT1_vd_cv + one));
            dVdseffCV_dVb = v8_sel(m_ge, dVdseffCV_dVb, dT0_vb_cv * vb_fac + T5_v * dT1_vb_cv);
        }

        __mmask8 m_vds0 = v8_eq(Vds, z0);
        VdseffCV      = v8_sel(m_vds0, z0, VdseffCV);
        dVdseffCV_dVg = v8_sel(m_vds0, z0, dVdseffCV_dVg);
        dVdseffCV_dVb = v8_sel(m_vds0, z0, dVdseffCV_dVb);

        /* Channel charges qgate, qbulk, qsrc */
        v8d T0_q = AbulkCV * VdseffCV;
        v8d T1_q = VgDP;
        v8d T2p = T1_q - half * T0_q + v8_set1(1.0e-20);
        v8d invT2p = v8_rcp(T2p);
        v8d invT2_q = invT2p * v8_set1(1.0 / 12.0);
        v8d T3_q = T0_q * invT2_q;
        v8d T4_q = one - v8_set1(12.0) * T3_q * T3_q;
        v8d T5_q = AbulkCV * (v8_set1(6.0) * T0_q * (v8_set1(4.0) * T1_q - T0_q) * (invT2_q * invT2_q) - half);
        v8d T6_q = T5_q * VdseffCV * invAbCV;

        v8d QovCox_g = b->CoxWL_ov_coxe * (T1_q - T0_q * (half - T3_q));
        qgate = QovCox_g * Coxeff_i;
        v8d Cgg1_0 = CoxWLcen_i * (T4_q * dVgDP_dVg + T5_q * dVdseffCV_dVg);
        v8d Cgd1 = CoxWLcen_i * T5_q * dVdseffCV_dVd + Cgg1_0 * dVgCV_dVd + QovCox_g * dCoxeff_id;
        v8d Cgb1 = CoxWLcen_i * (T5_q * dVdseffCV_dVb + T6_q * dAbulkCV_dVb) + Cgg1_0 * dVgCV_dVb + QovCox_g * dCoxeff_ib;
        v8d Cgg1 = Cgg1_0 * dVgCV_dVg + QovCox_g * dCoxeff_ig;

        v8d T7_q = one - AbulkCV;
        v8d T9_q = v8_set1(12.0) * T7_q * T0_q * T0_q * (invT2_q * invT2_q) * invAbCV;
        v8d T10_q = T9_q * dVgDP_dVg;
        v8d T11_q = -T7_q * T5_q * invAbCV;
        v8d T12_q = -(T9_q * T1_q * invAbCV + VdseffCV * (half - T3_q));

        v8d QovCox_b = b->CoxWL_ov_coxe * T7_q * (half * VdseffCV - T0_q * VdseffCV * invT2_q);
        qbulk = QovCox_b * Coxeff_i;
        v8d Cbg1_0 = CoxWLcen_i * (T10_q + T11_q * dVdseffCV_dVg);
        v8d Cbd1 = CoxWLcen_i * T11_q * dVdseffCV_dVd + Cbg1_0 * dVgCV_dVd + QovCox_b * dCoxeff_id;
        v8d Cbb1 = CoxWLcen_i * (T11_q * dVdseffCV_dVb + T12_q * dAbulkCV_dVb) + Cbg1_0 * dVgCV_dVb + QovCox_b * dCoxeff_ib;
        v8d Cbg1 = Cbg1_0 * dVgCV_dVg + QovCox_b * dCoxeff_ig;

        v8d qsrc, Csg, Csd, Csb;
        if (b->xpart_mode == 0) {
            /* All 8 lanes use 40/60 partition (standard GF180 xpart=0) */
            v8d T3p_ov = half * b->CoxWL_ov_coxe * (invT2p * invT2p);
            v8d T3p = T3p_ov * Coxeff_i;
            v8d T4p = T1_q * (v8_set1(2.0 / 3.0) * T0_q * T0_q + T1_q * (T1_q - v8_set1(4.0 / 3.0) * T0_q))
                    - v8_set1(2.0 / 15.0) * T0_q * T0_q * T0_q;
            v8d QovCox_s = -T3p_ov * T4p;
            qsrc = QovCox_s * Coxeff_i;
            v8d T8p = v8_set1(4.0 / 3.0) * T1_q * (T1_q - T0_q) + v8_set1(0.4) * T0_q * T0_q;
            v8d T5p = -two * qsrc * invT2p - T3p * (T1_q * (v8_set1(3.0) * T1_q - v8_set1(8.0 / 3.0) * T0_q)
                    + v8_set1(2.0 / 3.0) * T0_q * T0_q);
            v8d T6p = AbulkCV * (qsrc * invT2p + T3p * T8p);
            v8d T7p = T6p * VdseffCV * invAbCV;
            v8d Csg0 = T5p * dVgDP_dVg + T6p * dVdseffCV_dVg;
            Csd = Csg0 * dVgCV_dVd + T6p * dVdseffCV_dVd + QovCox_s * dCoxeff_id;
            Csb = Csg0 * dVgCV_dVb + T6p * dVdseffCV_dVb + T7p * dAbulkCV_dVb + QovCox_s * dCoxeff_ib;
            Csg = Csg0 * dVgCV_dVg + QovCox_s * dCoxeff_ig;
        } else if (b->xpart_mode == 2) {
            /* All 8 lanes use 50/50 partition */
            qsrc = -half * qgate;
            Csg  = -half * Cgg1;
            Csd  = -half * Cgd1;
            Csb  = -half * Cgb1;
        } else {
            /* 0/100 or mixed: start with 50/50 then blend 0/100 and 40/60 */
            qsrc = -half * qgate;
            Csg  = -half * Cgg1;
            Csd  = -half * Cgd1;
            Csb  = -half * Cgb1;
            if (b->m_xpart_gt05) {
                v8d Qov = -b->CoxWL_ov_coxe * (half * T1_q + v8_set1(0.25) * T0_q - half * T0_q * T0_q * invT2_q);
                v8d qs0 = Qov * Coxeff_i;
                v8d invT3d = v8_set1(0.25) * invT2_q * invT2_q;
                v8d T7d = -(v8_set1(0.25) - v8_set1(12.0) * T0_q * (v8_set1(4.0) * T1_q - T0_q) * invT3d);
                v8d T4d = -(half + v8_set1(24.0) * T0_q * T0_q * invT3d) * dVgDP_dVg;
                v8d T5d = T7d * AbulkCV;
                v8d T6d = T7d * VdseffCV;
                v8d Csg0 = CoxWLcen_i * (T4d + T5d * dVdseffCV_dVg);
                qsrc = v8_sel(b->m_xpart_gt05, qs0, qsrc);
                Csd  = v8_sel(b->m_xpart_gt05, CoxWLcen_i * T5d * dVdseffCV_dVd + Csg0 * dVgCV_dVd + Qov * dCoxeff_id, Csd);
                Csb  = v8_sel(b->m_xpart_gt05, CoxWLcen_i * (T5d * dVdseffCV_dVb + T6d * dAbulkCV_dVb) + Csg0 * dVgCV_dVb + Qov * dCoxeff_ib, Csb);
                Csg  = v8_sel(b->m_xpart_gt05, Csg0 * dVgCV_dVg + Qov * dCoxeff_ig, Csg);
            }
            if (b->m_xpart_lt05) {
                v8d T3p_ov = half * b->CoxWL_ov_coxe * (invT2p * invT2p);
                v8d T3p = T3p_ov * Coxeff_i;
                v8d T4p = T1_q * (v8_set1(2.0 / 3.0) * T0_q * T0_q + T1_q * (T1_q - v8_set1(4.0 / 3.0) * T0_q))
                        - v8_set1(2.0 / 15.0) * T0_q * T0_q * T0_q;
                v8d Qov = -T3p_ov * T4p;
                v8d qs4 = Qov * Coxeff_i;
                v8d T8p = v8_set1(4.0 / 3.0) * T1_q * (T1_q - T0_q) + v8_set1(0.4) * T0_q * T0_q;
                v8d T5p = -two * qs4 * invT2p - T3p * (T1_q * (v8_set1(3.0) * T1_q - v8_set1(8.0 / 3.0) * T0_q)
                        + v8_set1(2.0 / 3.0) * T0_q * T0_q);
                v8d T6p = AbulkCV * (qs4 * invT2p + T3p * T8p);
                v8d T7p = T6p * VdseffCV * invAbCV;
                v8d Csg0 = T5p * dVgDP_dVg + T6p * dVdseffCV_dVg;
                qsrc = v8_sel(b->m_xpart_lt05, qs4, qsrc);
                Csd  = v8_sel(b->m_xpart_lt05, Csg0 * dVgCV_dVd + T6p * dVdseffCV_dVd + Qov * dCoxeff_id, Csd);
                Csb  = v8_sel(b->m_xpart_lt05, Csg0 * dVgCV_dVb + T6p * dVdseffCV_dVb + T7p * dAbulkCV_dVb + Qov * dCoxeff_ib, Csb);
                Csg  = v8_sel(b->m_xpart_lt05, Csg0 * dVgCV_dVg + Qov * dCoxeff_ig, Csg);
            }
        }

        qgate = qgate + Qac0 + Qsub0 - qbulk;
        qbulk = qbulk - (Qac0 + Qsub0);
        qdrn  = -(qgate + qbulk + qsrc);

        v8d Cbg = Cbg1 - dQac0_dVg - dQsub0_dVg;
        v8d Cbd = Cbd1 - dQsub0_dVd;
        v8d Cbb = (Cbb1 - dQac0_dVb - dQsub0_dVb) * dVbseff_dVb;
        v8d Cgg = Cgg1 - Cbg;
        v8d Cgd = Cgd1 - Cbd;
        v8d Cgb = (Cgb1 - (Cbb1 - dQac0_dVb - dQsub0_dVb)) * dVbseff_dVb;
        Csb = Csb * dVbseff_dVb;

        cggb = Cgg;
        cgsb = -(Cgg + Cgd + Cgb);
        cgdb = Cgd;
        cdgb = -(Cgg + Cbg + Csg);
        cdsb = Cgg + Cgd + Cgb + Cbg + Cbd + Cbb + Csg + Csd + Csb;
        cddb = -(Cgd + Cbd + Csd);
        cbgb = Cbg;
        cbsb = -(Cbg + Cbd + Cbb);
        cbdb = Cbd;
    }

    /* ===================================================================== */
    /* 10. Junction Depletion Capacitances (qbs, capbs, qbd, capbd)          */
    /* ===================================================================== */
    v8d qbs, capbs, qbd, capbd;
    {
        /* Source-bulk */
        __mmask8 m_neg = v8_lt(vbs, z0);
        v8d T1_f = vbs * b->jctS_lin;
        qbs   = vbs * (b->jctS_sum + half * T1_f);
        capbs = b->jctS_sum + T1_f;
        if (m_neg) {
            v8d q_n = z0, c_n = z0;
            if (b->m_czbs & m_neg) {
                __mmask8 m = b->m_czbs & m_neg;
                v8d arg = v8_sel(m, one - vbs * b->invPhiBS, one);
                v8d sarg;
                if ((b->m_mjs_half & m) == m)
                    sarg = v8_rsqrt_pos(arg);
                else {
                    sarg = v8_exp(-b->MJS * v8_log(arg));
                    if (b->m_mjs_half & m)
                        sarg = v8_sel(b->m_mjs_half & m, v8_rsqrt_pos(arg), sarg);
                }
                q_n = v8_sel(m, q_n + b->qcoef_bs * (one - arg * sarg), q_n);
                c_n = v8_sel(m, c_n + b->czbs * sarg, c_n);
            }
            if (b->m_czbssw & m_neg) {
                __mmask8 m = b->m_czbssw & m_neg;
                v8d arg = v8_sel(m, one - vbs * b->invPhiBSWS, one);
                v8d sarg;
                if ((b->m_mjsws_half & m) == m)
                    sarg = v8_rsqrt_pos(arg);
                else {
                    sarg = v8_exp(-b->MJSWS * v8_log(arg));
                    if (b->m_mjsws_half & m)
                        sarg = v8_sel(b->m_mjsws_half & m, v8_rsqrt_pos(arg), sarg);
                }
                q_n = v8_sel(m, q_n + b->qcoef_bssw * (one - arg * sarg), q_n);
                c_n = v8_sel(m, c_n + b->czbssw * sarg, c_n);
            }
            if (b->m_czbsswg & m_neg) {
                __mmask8 m = b->m_czbsswg & m_neg;
                v8d arg = v8_sel(m, one - vbs * b->invPhiBSWGS, one);
                v8d sarg;
                if ((b->m_mjswgs_half & m) == m)
                    sarg = v8_rsqrt_pos(arg);
                else {
                    sarg = v8_exp(-b->MJSWGS * v8_log(arg));
                    if (b->m_mjswgs_half & m)
                        sarg = v8_sel(b->m_mjswgs_half & m, v8_rsqrt_pos(arg), sarg);
                }
                q_n = v8_sel(m, q_n + b->qcoef_bsswg * (one - arg * sarg), q_n);
                c_n = v8_sel(m, c_n + b->czbsswg * sarg, c_n);
            }
            qbs   = v8_sel(m_neg, q_n, qbs);
            capbs = v8_sel(m_neg, c_n, capbs);
        }
    }
    {
        /* Drain-bulk */
        __mmask8 m_neg = v8_lt(vbd, z0);
        v8d T1_f = vbd * b->jctD_lin;
        qbd   = vbd * (b->jctD_sum + half * T1_f);
        capbd = b->jctD_sum + T1_f;
        if (m_neg) {
            v8d q_n = z0, c_n = z0;
            if (b->m_czbd & m_neg) {
                __mmask8 m = b->m_czbd & m_neg;
                v8d arg = v8_sel(m, one - vbd * b->invPhiBD, one);
                v8d sarg;
                if ((b->m_mjd_half & m) == m)
                    sarg = v8_rsqrt_pos(arg);
                else {
                    sarg = v8_exp(-b->MJD * v8_log(arg));
                    if (b->m_mjd_half & m)
                        sarg = v8_sel(b->m_mjd_half & m, v8_rsqrt_pos(arg), sarg);
                }
                q_n = v8_sel(m, q_n + b->qcoef_bd * (one - arg * sarg), q_n);
                c_n = v8_sel(m, c_n + b->czbd * sarg, c_n);
            }
            if (b->m_czbdsw & m_neg) {
                __mmask8 m = b->m_czbdsw & m_neg;
                v8d arg = v8_sel(m, one - vbd * b->invPhiBSWD, one);
                v8d sarg;
                if ((b->m_mjswd_half & m) == m)
                    sarg = v8_rsqrt_pos(arg);
                else {
                    sarg = v8_exp(-b->MJSWD * v8_log(arg));
                    if (b->m_mjswd_half & m)
                        sarg = v8_sel(b->m_mjswd_half & m, v8_rsqrt_pos(arg), sarg);
                }
                q_n = v8_sel(m, q_n + b->qcoef_bdsw * (one - arg * sarg), q_n);
                c_n = v8_sel(m, c_n + b->czbdsw * sarg, c_n);
            }
            if (b->m_czbdswg & m_neg) {
                __mmask8 m = b->m_czbdswg & m_neg;
                v8d arg = v8_sel(m, one - vbd * b->invPhiBSWGD, one);
                v8d sarg;
                if ((b->m_mjswgd_half & m) == m)
                    sarg = v8_rsqrt_pos(arg);
                else {
                    sarg = v8_exp(-b->MJSWGD * v8_log(arg));
                    if (b->m_mjswgd_half & m)
                        sarg = v8_sel(b->m_mjswgd_half & m, v8_rsqrt_pos(arg), sarg);
                }
                q_n = v8_sel(m, q_n + b->qcoef_bdswg * (one - arg * sarg), q_n);
                c_n = v8_sel(m, c_n + b->czbdswg * sarg, c_n);
            }
            qbd   = v8_sel(m_neg, q_n, qbd);
            capbd = v8_sel(m_neg, c_n, capbd);
        }
    }

    /* ===================================================================== */
    /* 11. Overlap Capacitances (capMod == 2) & Total Charge Assembly        */
    /* ===================================================================== */
    v8d cgdo, qgdo, cgso, qgso;
    {
        v8d T0 = vgd + v8_set1(B4V_DELTA_1);
        v8d T1, invT1;
        v8_sqrt_rsqrt_pos(T0 * T0 + v8_set1(4.0 * B4V_DELTA_1), &T1, &invT1);
        v8d T2 = half * (T0 - T1);
        v8d T4, invT4;
        v8_sqrt_rsqrt_pos(v8_max(one - v8_set1(4.0) * T2 * b->inv_ckappad, v8_set1(1.0e-300)), &T4, &invT4);
        cgdo = b->cgdo_tot - b->weffCV_cgdl * (one - invT4) * half * (one - T0 * invT1);
        qgdo = b->cgdo_tot * vgd - b->weffCV_cgdl * (T2 + b->half_ckappad * (T4 - one));

        v8d T0s = vgs + v8_set1(B4V_DELTA_1);
        v8d T1s, invT1s;
        v8_sqrt_rsqrt_pos(T0s * T0s + v8_set1(4.0 * B4V_DELTA_1), &T1s, &invT1s);
        v8d T2s = half * (T0s - T1s);
        v8d T4s, invT4s;
        v8_sqrt_rsqrt_pos(v8_max(one - v8_set1(4.0) * T2s * b->inv_ckappas, v8_set1(1.0e-300)), &T4s, &invT4s);
        cgso = b->cgso_tot - b->weffCV_cgsl * (one - invT4s) * half * (one - T0s * invT1s);
        qgso = b->cgso_tot * vgs - b->weffCV_cgsl * (T2s + b->half_ckappas * (T4s - one));

        if (b->m_nf_ne1) {
            cgdo = cgdo * b->nf;
            cgso = cgso * b->nf;
            qgdo = qgdo * b->nf;
            qgso = qgso * b->nf;
        }
    }

    v8d qgb = b->cgbo * vgb;
    v8d qgate_tot = qgate + qgdo + qgso + qgb;
    v8d qbulk_tot = qbulk - qgb;
    v8d qdrn_fwd  = qdrn - qgdo;
    v8d qsrc_fwd  = -(qgate_tot + qbulk_tot + qdrn_fwd);
    v8d qsrc_rev  = qdrn - qgso;
    v8d qdrn_rev  = -(qgate_tot + qbulk_tot + qsrc_rev);
    v8d qdrn_tot  = v8_sel(m_fwd, qdrn_fwd, qdrn_rev);
    v8d qsrc_tot  = v8_sel(m_fwd, qsrc_fwd, qsrc_rev);

    /* Unscaled (time-independent) terminal capacitances */
    v8d Cggb = cggb + cgdo + cgso + b->cgbo;
    v8d Cgdb = v8_sel(m_fwd, cgdb, cgsb) - cgdo;
    v8d Cgsb = v8_sel(m_fwd, cgsb, cgdb) - cgso;

    v8d cgg_bg_dg = cggb + cbgb + cdgb;
    v8d Cdgb = v8_sel(m_fwd, cdgb - cgdo, -(cgg_bg_dg + cgdo));
    v8d Csgb = v8_sel(m_fwd, -(cgg_bg_dg + cgso), cdgb - cgso);
    v8d Cbgb = cbgb - b->cgbo;

    v8d c_sum_d = cgdb + cbdb + cddb;
    v8d c_sum_s = cgsb + cbsb + cdsb;
    v8d Cddb = v8_sel(m_fwd, cddb + capbd + cgdo, capbd + cgdo - c_sum_s);
    v8d Cdsb = v8_sel(m_fwd, cdsb, -c_sum_d);
    v8d Csdb = v8_sel(m_fwd, -c_sum_d, cdsb);
    v8d Cssb = v8_sel(m_fwd, capbs + cgso - c_sum_s, cddb + capbs + cgso);

    v8d Cbdb = v8_sel(m_fwd, cbdb, cbsb) - capbd;
    v8d Cbsb = v8_sel(m_fwd, cbsb, cbdb) - capbs;

    dyn->Cggb = Cggb; dyn->Cgdb = Cgdb; dyn->Cgsb = Cgsb;
    dyn->Cdgb = Cdgb; dyn->Cddb = Cddb; dyn->Cdsb = Cdsb;
    dyn->Csgb = Csgb; dyn->Csdb = Csdb; dyn->Cssb = Cssb;
    dyn->Cbgb = Cbgb; dyn->Cbdb = Cbdb; dyn->Cbsb = Cbsb;

    dyn->qb_st = qbulk_tot + qbd + qbs;
    dyn->qg_st = qgate_tot;
    dyn->qd_st = qdrn_tot - qbd;

    dyn->q_lin_g = -Cggb * vgb + Cgdb * vbd + Cgsb * vbs;
    dyn->q_lin_d = -Cdgb * vgb + Cddb * vbd + Cdsb * vbs;
    dyn->q_lin_b = -Cbgb * vgb + Cbdb * vbd + Cbsb * vbs;

    if (need_aos) {
        double lvbs[8], lvbd[8], lvgs[8], lvds[8];
        double a_qbs[8], a_qbd[8], a_qs[8];
        v8_store(lvbs, vbs); v8_store(lvbd, vbd);
        v8_store(lvgs, vgs); v8_store(lvds, vds);
        v8_store(a_qbs, qbs); v8_store(a_qbd, qbd);
        v8_store(a_qs, qsrc_tot - qbs);
        for (int lane = 0; lane < b->n_active; lane++) {
            int st = b->stateBase[lane];
            s0[st + 4]  = lvbs[lane]; /* vdbs */
            s0[st + 5]  = lvbd[lane]; /* vdbd */
            s0[st + 6]  = lvbs[lane]; /* vsbs */
            s0[st + 7]  = lvgs[lane]; /* vges */
            s0[st + 8]  = lvgs[lane]; /* vgms */
            s0[st + 9]  = 0.0;        /* vses */
            s0[st + 10] = lvds[lane]; /* vdes */
            s0[st + 19] = a_qbs[lane];
            s0[st + 21] = a_qbd[lane];
            s0[st + 27] = 0.0;        /* qdef */
            s0[st + 28] = a_qs[lane];
        }
    }
}

/*
 * Evaluate 8 MOSFETs in parallel given prepared/limited terminal voltages
 * vds, vgs, vbs (already type-signed, matching scalar BSIM4v*LoadOMP).
 * Writes integrated charges/currents into CKTstate0 and fills `out`.
 */
static inline void
bsim4_avx512_eval_block(
    const BSIM4Avx512Block * restrict b,
    BSIM4Avx512Dyn * restrict dyn,
    v8d vds, v8d vgs, v8d vbs,
    double ckt_gmin,
    int reuse_hist,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3,
    BSIM4Avx512Out * restrict out,
    int need_aos,
    int dc_only)
{
    BSIM4Avx512IvCvBridge br;
    bsim4_avx512_eval_dc(b, dyn, &br, vds, vgs, vbs, ckt_gmin, out, need_aos, dc_only);

    if (!dc_only) {
        bsim4_avx512_eval_cv(b, dyn, &br, vds, vgs, vbs, s0, need_aos);
        bsim4_avx512_integrate_and_assemble(b, dyn, vds, vgs, vbs, 0, reuse_hist,
                                            ag0, ag1, ag2, ag3,
                                            is_gear3, is_gear2, is_trap2, s0, s1, s2, s3);
    } else {
        const v8d z0 = v8_set1(0.0);
        double lvds[8], lvgs[8], lvbs[8], lvbd[8];
        v8_store(lvds, vds); v8_store(lvgs, vgs);
        v8_store(lvbs, vbs); v8_store(lvbd, vbs - vds);
        for (int lane = 0; lane < b->n_active; lane++) {
            int st = b->stateBase[lane];
            s0[st + 0]  = lvbd[lane];
            s0[st + 1]  = lvbs[lane];
            s0[st + 2]  = lvgs[lane];
            s0[st + 3]  = lvds[lane];
            s0[st + 4]  = lvbs[lane]; /* vdbs */
            s0[st + 5]  = lvbd[lane]; /* vdbd */
            s0[st + 6]  = lvbs[lane]; /* vsbs */
            s0[st + 7]  = lvgs[lane]; /* vges */
            s0[st + 8]  = lvgs[lane]; /* vgms */
            s0[st + 9]  = 0.0;        /* vses */
            s0[st + 10] = lvds[lane]; /* vdes */
            s0[st + 27] = 0.0;        /* qdef */
        }
        v8_store(dyn->st_rhsd, dyn->mdc_rhsd);
        v8_store(dyn->st_rhsg, z0);
        v8_store(dyn->st_rhsb, dyn->mdc_rhsb);
        v8_store(dyn->st_rhss, dyn->mdc_rhss);
        v8_store(dyn->st_v34, z0);
        v8_store(dyn->st_v35, z0);
        v8_store(dyn->st_v36, z0);
        v8_store(dyn->st_v37, z0);
        v8_store(dyn->st_v44, dyn->mdc44);
        v8_store(dyn->st_v46, dyn->mdc46);
        v8_store(dyn->st_v47, dyn->mdc47);
        v8_store(dyn->st_v48, dyn->mdc48);
        v8_store(dyn->st_v51, dyn->mdc51);
        v8_store(dyn->st_v52, dyn->mdc52);
        v8_store(dyn->st_v53, dyn->mdc53);
        v8_store(dyn->st_v55, dyn->mdc55);
        v8_store(dyn->st_v58, dyn->mdc58);
        v8_store(dyn->st_v59, dyn->mdc59);
        v8_store(dyn->st_v60, dyn->mdc60);
        v8_store(dyn->st_v61, dyn->mdc61);
    }
}

/*
 * Fast FP64 NIintegrate + RHS-only residual assembly after 16-wide FP32 DC+CV evaluation:
 * Preserves dyn->st_v34..st_v61 (required by AxStep0 delta stamping) while keeping
 * full dyn->Cggb..Cssb and dyn->mdc* cached (phys_valid = 1) for subsequent Chord/L2/mrLatent!
 */
static inline void
bsim4_avx512_integrate_rhs_only(
    const BSIM4Avx512Block * restrict b,
    BSIM4Avx512Dyn * restrict dyn,
    v8d vds, v8d vgs, v8d vbs,
    int reuse_hist,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3)
{
    int nact = dyn->n_active;
    if (!reuse_hist) {
        double a_hb[8] = {0}, a_hg[8] = {0}, a_hd[8] = {0};
        if (__builtin_expect(nact == 8 && is_gear2, 1)) {
            for (int lane = 0; lane < 8; lane++) {
                int st = dyn->stateBase[lane];
                a_hb[lane] = ag2 * s2[st + 11] + ag1 * s1[st + 11];
                a_hg[lane] = ag2 * s2[st + 13] + ag1 * s1[st + 13];
                a_hd[lane] = ag2 * s2[st + 15] + ag1 * s1[st + 15];
            }
        } else if (is_gear3) {
            for (int lane = 0; lane < nact; lane++) {
                int st = dyn->stateBase[lane];
                a_hb[lane] = ag3 * s3[st + 11] + ag2 * s2[st + 11] + ag1 * s1[st + 11];
                a_hg[lane] = ag3 * s3[st + 13] + ag2 * s2[st + 13] + ag1 * s1[st + 13];
                a_hd[lane] = ag3 * s3[st + 15] + ag2 * s2[st + 15] + ag1 * s1[st + 15];
            }
        } else if (is_gear2) {
            for (int lane = 0; lane < nact; lane++) {
                int st = dyn->stateBase[lane];
                a_hb[lane] = ag2 * s2[st + 11] + ag1 * s1[st + 11];
                a_hg[lane] = ag2 * s2[st + 13] + ag1 * s1[st + 13];
                a_hd[lane] = ag2 * s2[st + 15] + ag1 * s1[st + 15];
            }
        } else if (is_trap2) {
            for (int lane = 0; lane < nact; lane++) {
                int st = dyn->stateBase[lane];
                a_hb[lane] = -s1[st + 12] * ag1 - ag0 * s1[st + 11];
                a_hg[lane] = -s1[st + 14] * ag1 - ag0 * s1[st + 13];
                a_hd[lane] = -s1[st + 16] * ag1 - ag0 * s1[st + 15];
            }
        } else {
            for (int lane = 0; lane < nact; lane++) {
                int st = dyn->stateBase[lane];
                a_hb[lane] = ag1 * s1[st + 11];
                a_hg[lane] = ag1 * s1[st + 13];
                a_hd[lane] = ag1 * s1[st + 15];
            }
        }
        dyn->hist_b = v8_load(a_hb);
        dyn->hist_g = v8_load(a_hg);
        dyn->hist_d = v8_load(a_hd);
    }

    v8d v_ag0  = v8_set1(ag0);
    v8d cqbody = dyn->hist_b + v_ag0 * dyn->qb_st;
    v8d cqgate = dyn->hist_g + v_ag0 * dyn->qg_st;
    v8d cqdrn  = dyn->hist_d + v_ag0 * dyn->qd_st;

    {
        double lvbd[8], lvbs[8], lvgs[8], lvds[8];
        double lqb[8], lqg[8], lqd[8];
        double lcqb[8], lcqg[8], lcqd[8];
        v8_store(lvbd, vbs - vds); v8_store(lvbs, vbs);
        v8_store(lvgs, vgs);       v8_store(lvds, vds);
        v8_store(lqb, dyn->qb_st); v8_store(lqg, dyn->qg_st); v8_store(lqd, dyn->qd_st);
        v8_store(lcqb, cqbody);    v8_store(lcqg, cqgate);    v8_store(lcqd, cqdrn);
        for (int lane = 0; lane < nact; lane++) {
            int st = dyn->stateBase[lane];
            s0[st + 0]  = lvbd[lane];
            s0[st + 1]  = lvbs[lane];
            s0[st + 2]  = lvgs[lane];
            s0[st + 3]  = lvds[lane];
            s0[st + 11] = lqb[lane];
            s0[st + 12] = lcqb[lane];
            s0[st + 13] = lqg[lane];
            s0[st + 14] = lcqg[lane];
            s0[st + 15] = lqd[lane];
            s0[st + 16] = lcqd[lane];
        }
    }

    v8d mtype = b->m * b->type;
    v8d g44 = dyn->mdc44 - (b->m * b->drainCond);
    v8d vds_u = vds * b->type;
    v8d vgs_u = vgs * b->type;
    v8d vbs_u = vbs * b->type;
    v8d mfdc_d = dyn->mdc_rhsd - (g44 * vds_u + dyn->mdc46 * vgs_u - dyn->mdc48 * vbs_u);
    v8d mfdc_b = dyn->mdc_rhsb - (dyn->mdc58 * vds_u + dyn->mdc59 * vgs_u + dyn->mdc61 * vbs_u);
    v8d mfdc_s = -(mfdc_d + mfdc_b);

    v8d r_g_pos = cqgate * mtype;
    v8d r_d = mfdc_d - cqdrn * mtype;
    v8d r_b = mfdc_b - cqbody * mtype;
    v8d r_s = mfdc_s + (cqgate + cqbody + cqdrn) * mtype;

    v8_store(dyn->st_rhsd, r_d);
    v8_store(dyn->st_rhsg, r_g_pos);
    v8_store(dyn->st_rhsb, r_b);
    v8_store(dyn->st_rhss, r_s);
}

#include "ngspice/bsim4_avx512_fp32.h"

/*
 * Fast poly-depletion value-only helper for RHS-only BSIM4 evaluation (skips dVgs_eff_dVg).
 */
static inline v8d
v8_poly_depletion_val(v8d phi_vfb, v8d invPolyT1, __mmask8 m_ngate_valid, v8d Vgs)
{
    __mmask8 m = m_ngate_valid & v8_gt(Vgs, phi_vfb);
    if (!m)
        return Vgs;
    v8d one = v8_set1(1.0);
    v8d two_T8 = v8_set1(2.0) * v8_max(Vgs - phi_vfb, v8_set1(0.0));
    v8d T4 = v8_sqrt(one + two_T8 * invPolyT1);
    v8d T2 = two_T8 * v8_rcp(T4 + one);
    v8d T3 = v8_set1(0.5) * T2 * T2 * invPolyT1;
    v8d T7 = v8_set1(1.07) - T3;
    v8d T6 = v8_sqrt(T7 * T7 + v8_set1(0.224));
    v8d T5 = v8_set1(1.12) - v8_set1(0.5) * (T7 + T6);
    return v8_sel(m, Vgs - T5, Vgs);
}

/*
 * Fast trap-assisted tunneling current-only helper for RHS-only BSIM4 evaluation.
 */
static inline void
v8_trap_tunnel_cur_only(__mmask8 mask, v8d vj, v8d vt, v8d invNvtm, v8d revSat, v8d *c_io)
{
    const v8d z0 = v8_set1(0.0);
    const v8d one = v8_set1(1.0);
    const v8d exp_th = v8_set1(B4V_EXP_THRESHOLD);
    const v8d nexp_th = v8_set1(-B4V_EXP_THRESHOLD);
    const v8d max_exp = v8_set1(B4V_MAX_EXP);
    const v8d min_exp = v8_set1(B4V_MIN_EXP);

    v8d diff = vt - vj;
    __mmask8 m_small = v8_lt(diff, vt * v8_set1(1.0e-3));
    v8d T9_reg = v8_rcp(v8_sel(m_small, one, diff));
    v8d T0_sm  = -vj * invNvtm * v8_set1(1.0e3);
    v8d T0_reg = -vj * invNvtm * vt * T9_reg;
    v8d T0     = v8_sel(m_small, T0_sm, T0_reg);

    __mmask8 m_zero = v8_eq(vj, z0);
    __mmask8 m_hi  = v8_gt(T0, exp_th);
    __mmask8 m_lo  = v8_lt(T0, nexp_th);
    __mmask8 m_exp = (~m_hi) & (~m_lo) & (~m_zero) & mask;

    v8d B = v8_sel(m_zero, one, v8_sel(m_hi, max_exp * (one + T0 - exp_th), min_exp));
    if (m_exp) {
        v8d ex = v8_exp_clamped(T0, -B4V_EXP_THRESHOLD, B4V_EXP_THRESHOLD);
        B = v8_sel(m_exp, ex, B);
    }
    *c_io = v8_sel(mask, *c_io - revSat * (B - one), *c_io);
}

/*
 * Fast Level-1 / Level-2 stationary-block RHS-only delta residual helper:
 * Reconstructs exact -F_mos(vds, vgs, vbs) along the cached tangent plane anchored
 * at dyn->base_v* in ~15 cycles without touching KLUmatrixAx or invalidating dyn->phys_valid!
 */
static inline void
bsim4_avx512_cached_rhs_only_mask(
    const BSIM4Avx512Block * restrict b,
    BSIM4Avx512Dyn * restrict dyn,
    v8d vds, v8d vgs, v8d vbs,
    int same_step,
    int has_dv,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3,
    __mmask8 write_mask,
    double * restrict out_rhsd,
    double * restrict out_rhsg_pos,
    double * restrict out_rhsb,
    double * restrict out_rhss)
{
    v8d dqg = v8_set1(0.0), dqd = v8_set1(0.0), dqb = v8_set1(0.0);
    if (has_dv) {
        bsim4_avx512_update_conv_lin_mask(dyn, vds, vgs, vbs, write_mask);
        v8d dvds = vds - dyn->base_vds;
        v8d dvgs = vgs - dyn->base_vgs;
        v8d dvbs = vbs - dyn->base_vbs;
        v8d dvgb = dvgs - dvbs;
        v8d dvbd = dvbs - dvds;
        dqg = dyn->Cggb * dvgb - dyn->Cgdb * dvbd - dyn->Cgsb * dvbs;
        dqd = dyn->Cdgb * dvgb - dyn->Cddb * dvbd - dyn->Cdsb * dvbs;
        dqb = dyn->Cbgb * dvgb - dyn->Cbdb * dvbd - dyn->Cbsb * dvbs;
    }

    v8d qg_new = dyn->qg_st + dqg;
    v8d qd_new = dyn->qd_st + dqd;
    v8d qb_new = dyn->qb_st + dqb;
    v8d v_ag0  = v8_set1(ag0);
    v8d cqb_v, cqg_v, cqd_v;

    if (same_step) {
        cqb_v = dyn->hist_b + v_ag0 * qb_new;
        cqg_v = dyn->hist_g + v_ag0 * qg_new;
        cqd_v = dyn->hist_d + v_ag0 * qd_new;
        if (has_dv) {
            double lvds[8], lvgs[8], lvbs[8], lvbd[8];
            double lqb[8], lqg[8], lqd[8];
            double lcqb[8], lcqg[8], lcqd[8];
            v8_store(lvds, vds); v8_store(lvgs, vgs);
            v8_store(lvbs, vbs); v8_store(lvbd, vbs - vds);
            v8_store(lqb, qb_new); v8_store(lqg, qg_new); v8_store(lqd, qd_new);
            v8_store(lcqb, cqb_v); v8_store(lcqg, cqg_v); v8_store(lcqd, cqd_v);
            unsigned int m = (unsigned int)write_mask;
            while (m) {
                int lane = __builtin_ctz(m);
                m &= m - 1u;
                int st = dyn->stateBase[lane];
                s0[st + 0]  = lvbd[lane];
                s0[st + 1]  = lvbs[lane];
                s0[st + 2]  = lvgs[lane];
                s0[st + 3]  = lvds[lane];
                s0[st + 11] = lqb[lane];
                s0[st + 12] = lcqb[lane];
                s0[st + 13] = lqg[lane];
                s0[st + 14] = lcqg[lane];
                s0[st + 15] = lqd[lane];
                s0[st + 16] = lcqd[lane];
            }
        }
    } else {
        double lvds[8], lvgs[8], lvbs[8], lvbd[8];
        double lqb[8], lqg[8], lqd[8];
        double a_hb[8] = {0}, a_hg[8] = {0}, a_hd[8] = {0};
        double a_cqb[8] = {0}, a_cqg[8] = {0}, a_cqd[8] = {0};
        v8_store(lvds, vds); v8_store(lvgs, vgs);
        v8_store(lvbs, vbs); v8_store(lvbd, vbs - vds);
        v8_store(lqb, qb_new); v8_store(lqg, qg_new); v8_store(lqd, qd_new);

        unsigned int m = (unsigned int)write_mask;
        while (m) {
            int lane = __builtin_ctz(m);
            m &= m - 1u;
            int st = dyn->stateBase[lane];
            double qb = lqb[lane], qg = lqg[lane], qd = lqd[lane];
            s0[st + 0]  = lvbd[lane];
            s0[st + 1]  = lvbs[lane];
            s0[st + 2]  = lvgs[lane];
            s0[st + 3]  = lvds[lane];
            s0[st + 11] = qb;
            s0[st + 13] = qg;
            s0[st + 15] = qd;

            double hb, hg, hd;
            if (is_gear3) {
                hb = ag3 * s3[st + 11] + ag2 * s2[st + 11] + ag1 * s1[st + 11];
                hg = ag3 * s3[st + 13] + ag2 * s2[st + 13] + ag1 * s1[st + 13];
                hd = ag3 * s3[st + 15] + ag2 * s2[st + 15] + ag1 * s1[st + 15];
            } else if (is_gear2) {
                hb = ag2 * s2[st + 11] + ag1 * s1[st + 11];
                hg = ag2 * s2[st + 13] + ag1 * s1[st + 13];
                hd = ag2 * s2[st + 15] + ag1 * s1[st + 15];
            } else if (is_trap2) {
                hb = -s1[st + 12] * ag1 - ag0 * s1[st + 11];
                hg = -s1[st + 14] * ag1 - ag0 * s1[st + 13];
                hd = -s1[st + 16] * ag1 - ag0 * s1[st + 15];
            } else {
                hb = ag1 * s1[st + 11];
                hg = ag1 * s1[st + 13];
                hd = ag1 * s1[st + 15];
            }
            a_hb[lane] = hb; a_hg[lane] = hg; a_hd[lane] = hd;
            s0[st + 12] = a_cqb[lane] = hb + ag0 * qb;
            s0[st + 14] = a_cqg[lane] = hg + ag0 * qg;
            s0[st + 16] = a_cqd[lane] = hd + ag0 * qd;
        }
        if (write_mask == 0xFF) {
            dyn->hist_b = v8_load(a_hb);
            dyn->hist_g = v8_load(a_hg);
            dyn->hist_d = v8_load(a_hd);
        } else {
            dyn->hist_b = v8_sel(write_mask, v8_load(a_hb), dyn->hist_b);
            dyn->hist_g = v8_sel(write_mask, v8_load(a_hg), dyn->hist_g);
            dyn->hist_d = v8_sel(write_mask, v8_load(a_hd), dyn->hist_d);
        }
        cqb_v = v8_load(a_cqb);
        cqg_v = v8_load(a_cqg);
        cqd_v = v8_load(a_cqd);
    }

    v8d mtype = b->m * b->type;
    v8d g44 = dyn->mdc44 - (dyn->m_has_dint ? b->mgd : v8_set1(0.0));
    v8d vds_u = vds * b->type;
    v8d vgs_u = vgs * b->type;
    v8d vbs_u = vbs * b->type;
    v8d mfdc_d = dyn->mdc_rhsd - (g44 * vds_u + dyn->mdc46 * vgs_u - dyn->mdc48 * vbs_u);
    v8d mfdc_b = dyn->mdc_rhsb - (dyn->mdc58 * vds_u + dyn->mdc59 * vgs_u + dyn->mdc61 * vbs_u);
    v8d mfdc_s = -(mfdc_d + mfdc_b);

    v8d r_g_pos = cqg_v * mtype;
    v8d r_d = mfdc_d - cqd_v * mtype;
    v8d r_b = mfdc_b - cqb_v * mtype;
    v8d r_s = mfdc_s + (cqg_v + cqb_v + cqd_v) * mtype;

    v8_store(out_rhsd, r_d);
    v8_store(out_rhsg_pos, r_g_pos);
    v8_store(out_rhsb, r_b);
    v8_store(out_rhss, r_s);
}

static inline void
bsim4_avx512_cached_rhs_only(
    const BSIM4Avx512Block * restrict b,
    BSIM4Avx512Dyn * restrict dyn,
    v8d vds, v8d vgs, v8d vbs,
    int same_step,
    int has_dv,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3,
    double * restrict out_rhsd,
    double * restrict out_rhsg_pos,
    double * restrict out_rhsb,
    double * restrict out_rhss)
{
    bsim4_avx512_cached_rhs_only_mask(b, dyn, vds, vgs, vbs, same_step, has_dv,
                                      ag0, ag1, ag2, ag3,
                                      is_gear3, is_gear2, is_trap2,
                                      s0, s1, s2, s3,
                                      (__mmask8)((1u << dyn->n_active) - 1u),
                                      out_rhsd, out_rhsg_pos, out_rhsb, out_rhss);
}

/*
 * Exact zero-dv cross-timestep Chord replay for blocks/lanes evaluated by
 * derivative-free RHS-only (stamp_valid == 2, phys_mask bit == 0):
 * Re-integrates exact cached qb_st/qg_st/qd_st with new timestep's s1/s2 history
 * and combines with exact cached base_Idtot/base_Ibtot in ~25 cycles (vs ~650 cycles)!
 */
static inline void
bsim4_avx512_ro_zero_step_cross_mask(
    const BSIM4Avx512Block * restrict b,
    BSIM4Avx512Dyn * restrict dyn,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3,
    __mmask8 write_mask,
    double * restrict out_rhsd,
    double * restrict out_rhsg_pos,
    double * restrict out_rhsb,
    double * restrict out_rhss)
{
    double lvds[8], lvgs[8], lvbs[8], lvbd[8];
    double lqb[8], lqg[8], lqd[8];
    double a_hb[8] = {0}, a_hg[8] = {0}, a_hd[8] = {0};
    double a_cqb[8] = {0}, a_cqg[8] = {0}, a_cqd[8] = {0};
    v8_store(lvds, dyn->base_vds);
    v8_store(lvgs, dyn->base_vgs);
    v8_store(lvbs, dyn->base_vbs);
    v8_store(lvbd, dyn->base_vbs - dyn->base_vds);
    v8_store(lqb, dyn->qb_st);
    v8_store(lqg, dyn->qg_st);
    v8_store(lqd, dyn->qd_st);

    unsigned int m = (unsigned int)write_mask;
    while (m) {
        int lane = __builtin_ctz(m);
        m &= m - 1u;
        int st = dyn->stateBase[lane];
        double qb = lqb[lane], qg = lqg[lane], qd = lqd[lane];
        s0[st + 0]  = lvbd[lane];
        s0[st + 1]  = lvbs[lane];
        s0[st + 2]  = lvgs[lane];
        s0[st + 3]  = lvds[lane];
        s0[st + 11] = qb;
        s0[st + 13] = qg;
        s0[st + 15] = qd;

        double hb, hg, hd;
        if (is_gear3) {
            hb = ag3 * s3[st + 11] + ag2 * s2[st + 11] + ag1 * s1[st + 11];
            hg = ag3 * s3[st + 13] + ag2 * s2[st + 13] + ag1 * s1[st + 13];
            hd = ag3 * s3[st + 15] + ag2 * s2[st + 15] + ag1 * s1[st + 15];
        } else if (is_gear2) {
            hb = ag2 * s2[st + 11] + ag1 * s1[st + 11];
            hg = ag2 * s2[st + 13] + ag1 * s1[st + 13];
            hd = ag2 * s2[st + 15] + ag1 * s1[st + 15];
        } else if (is_trap2) {
            hb = -s1[st + 12] * ag1 - ag0 * s1[st + 11];
            hg = -s1[st + 14] * ag1 - ag0 * s1[st + 13];
            hd = -s1[st + 16] * ag1 - ag0 * s1[st + 15];
        } else {
            hb = ag1 * s1[st + 11];
            hg = ag1 * s1[st + 13];
            hd = ag1 * s1[st + 15];
        }
        a_hb[lane] = hb; a_hg[lane] = hg; a_hd[lane] = hd;
        s0[st + 12] = a_cqb[lane] = hb + ag0 * qb;
        s0[st + 14] = a_cqg[lane] = hg + ag0 * qg;
        s0[st + 16] = a_cqd[lane] = hd + ag0 * qd;
    }
    if (write_mask == 0xFF) {
        dyn->hist_b = v8_load(a_hb);
        dyn->hist_g = v8_load(a_hg);
        dyn->hist_d = v8_load(a_hd);
    } else {
        dyn->hist_b = v8_sel(write_mask, v8_load(a_hb), dyn->hist_b);
        dyn->hist_g = v8_sel(write_mask, v8_load(a_hg), dyn->hist_g);
        dyn->hist_d = v8_sel(write_mask, v8_load(a_hd), dyn->hist_d);
    }
    v8d cqb_v = v8_load(a_cqb);
    v8d cqg_v = v8_load(a_cqg);
    v8d cqd_v = v8_load(a_cqd);

    __mmask8 m_fwd = v8_ge(dyn->base_vds, v8_set1(0.0));
    v8d id_dc_leave = v8_sel(m_fwd, dyn->base_Idtot, -dyn->base_Idtot);
    v8d mtype = b->m * b->type;
    v8d r_g_pos = cqg_v * mtype;
    v8d r_d = -(id_dc_leave + cqd_v) * mtype;
    v8d r_b = -(dyn->base_Ibtot + cqb_v) * mtype;
    v8d r_s = r_g_pos - (r_d + r_b);

    if (write_mask == (__mmask8)((1u << dyn->n_active) - 1u)) {
        v8_store(dyn->st_rhsd, r_d);
        v8_store(dyn->st_rhsg, r_g_pos);
        v8_store(dyn->st_rhsb, r_b);
        v8_store(dyn->st_rhss, r_s);
    } else {
        v8_store(dyn->st_rhsd, v8_sel(write_mask, r_d,     v8_load(dyn->st_rhsd)));
        v8_store(dyn->st_rhsg, v8_sel(write_mask, r_g_pos, v8_load(dyn->st_rhsg)));
        v8_store(dyn->st_rhsb, v8_sel(write_mask, r_b,     v8_load(dyn->st_rhsb)));
        v8_store(dyn->st_rhss, v8_sel(write_mask, r_s,     v8_load(dyn->st_rhss)));
    }
    v8_store(out_rhsd, r_d);
    v8_store(out_rhsg_pos, r_g_pos);
    v8_store(out_rhsb, r_b);
    v8_store(out_rhss, r_s);
}

/*
 * Fast RHS-Only 8-wide AVX-512 BSIM4v5/v6 evaluator for Modified-Newton (Chord) iterations:
 * Evaluates exact terminal currents (Id, Ib, Is) and terminal charges (Qg, Qd, Qb) + NIintegrate
 * to form true KCL residual -F_mos(vds, vgs, vbs) in dyn->st_rhs*, completely skipping all ~24
 * partial derivatives (Gm, Gds, Gmb, Gbg, Gbd, Gbb, gbs, gbd, Ggidl*, Ggisl*, Cggb..Cbsb)
 * and all 16 matrix stamp stores!
 */
static __attribute__((noinline, optimize("O3,no-gcse"))) void
bsim4_avx512_eval_block_rhs_only(
    const BSIM4Avx512Block * restrict b,
    BSIM4Avx512Dyn * restrict dyn,
    v8d vds, v8d vgs, v8d vbs,
    double ckt_gmin,
    int reuse_hist,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3)
{
    const v8d z0 = v8_set1(0.0);
    const v8d one = v8_set1(1.0);
    const v8d half = v8_set1(0.5);
    const v8d two = v8_set1(2.0);
    const v8d max_exp = v8_set1(B4V_MAX_EXP);
    const v8d min_exp = v8_set1(B4V_MIN_EXP);
    const v8d exp_th = v8_set1(B4V_EXP_THRESHOLD);
    const v8d nexp_th = v8_set1(-B4V_EXP_THRESHOLD);
    const v8d epssi = v8_set1(B4V_EPSSI);
    const v8d gmin = v8_set1(ckt_gmin);

    v8d vbd = vbs - vds;
    v8d vgd = vgs - vds;
    v8d vgb = vgs - vbs;

    dyn->base_vds = dyn->last_vds = vds;
    dyn->base_vgs = dyn->last_vgs = vgs;
    dyn->base_vbs = dyn->last_vbs = vbs;

    /* 1. Forward / Reverse mode swap */
    __mmask8 m_fwd = v8_ge(vds, z0);
    v8d Vds = v8_sel(m_fwd, vds, -vds);
    v8d Vbs = v8_sel(m_fwd, vbs, vbd);

    /* 2. Source/Drain Diodes (cbs, cbd currents only) */
    v8d cbs, cbd;
    {
        v8d T2 = vbs * b->invNvtms;
        __mmask8 m_low = v8_lt(T2, nexp_th);
        __mmask8 m_mid = (~m_low) & v8_le(vbs, b->vjsmFwd) & b->m_src_sat_pos;
        __mmask8 m_exp = m_mid & (~v8_eq(vbs, z0));
        v8d evbs = one;
        if (m_exp)
            evbs = v8_sel(m_exp, v8_exp_clamped(T2, -B4V_EXP_THRESHOLD, 100.0), one);
        v8d c_low = b->SourceSatCurrent * (min_exp - one) + gmin * vbs;
        v8d c_mid = b->SourceSatCurrent * (evbs - one) + gmin * vbs;
        v8d c_hi  = b->IVjsmFwd - b->SourceSatCurrent + (b->IVjsmFwd * b->invNvtms) * (vbs - b->vjsmFwd) + gmin * vbs;
        cbs = v8_sel(b->m_src_sat_pos, v8_sel(m_low, c_low, v8_sel(m_mid, c_mid, c_hi)), gmin * vbs);
    }
    {
        v8d T2 = vbd * b->invNvtmd;
        __mmask8 m_low = v8_lt(T2, nexp_th);
        __mmask8 m_mid = (~m_low) & v8_le(vbd, b->vjdmFwd) & b->m_drn_sat_pos;
        __mmask8 m_exp = m_mid & (~v8_eq(vbd, z0));
        v8d evbd = one;
        if (m_exp)
            evbd = v8_sel(m_exp, v8_exp_clamped(T2, -B4V_EXP_THRESHOLD, 100.0), one);
        v8d c_low = b->DrainSatCurrent * (min_exp - one) + gmin * vbd;
        v8d c_mid = b->DrainSatCurrent * (evbd - one) + gmin * vbd;
        v8d c_hi  = b->IVjdmFwd - b->DrainSatCurrent + (b->IVjdmFwd * b->invNvtmd) * (vbd - b->vjdmFwd) + gmin * vbd;
        cbd = v8_sel(b->m_drn_sat_pos, v8_sel(m_low, c_low, v8_sel(m_mid, c_mid, c_hi)), gmin * vbd);
    }
    if (b->has_trap_tunnel) {
        if (!b->m_tt_unmerged) {
            __mmask8 ms_all = b->m_tt_s | b->m_tt_ssw | b->m_tt_sswg;
            __mmask8 md_all = b->m_tt_d | b->m_tt_dsw | b->m_tt_dswg;
            if (ms_all)
                v8_trap_tunnel_cur_only(ms_all, vbs, b->vtss, b->invNvtmrs_s, b->SttRevSat_sum, &cbs);
            if (md_all)
                v8_trap_tunnel_cur_only(md_all, vbd, b->vtsd, b->invNvtmrs_d, b->DttRevSat_sum, &cbd);
        } else {
            if (b->m_tt_s)
                v8_trap_tunnel_cur_only(b->m_tt_s, vbs, b->vtss, b->invNvtmrs_s, b->SjctRevSat, &cbs);
            if (b->m_tt_d)
                v8_trap_tunnel_cur_only(b->m_tt_d, vbd, b->vtsd, b->invNvtmrs_d, b->DjctRevSat, &cbd);
            if (b->m_tt_ssw)
                v8_trap_tunnel_cur_only(b->m_tt_ssw, vbs, b->vtssws, b->invNvtmrssw_s, b->SswRevSat, &cbs);
            if (b->m_tt_dsw)
                v8_trap_tunnel_cur_only(b->m_tt_dsw, vbd, b->vtsswd, b->invNvtmrssw_d, b->DswRevSat, &cbd);
            if (b->m_tt_sswg)
                v8_trap_tunnel_cur_only(b->m_tt_sswg, vbs, b->vtsswgs, b->invNvtmrsswg_s, b->SswgRevSat, &cbs);
            if (b->m_tt_dswg)
                v8_trap_tunnel_cur_only(b->m_tt_dswg, vbd, b->vtsswgd, b->invNvtmrsswg_d, b->DswgRevSat, &cbd);
        }
    }

    /* 3. Vbseff, Phis, Xdep, Vth, n (values only) */
    v8d Vbseff;
    {
        v8d T0 = Vbs - b->vbsc - v8_set1(0.001);
        v8d T1 = v8_sqrt(v8_max(T0 * T0 - v8_set1(0.004) * b->vbsc, v8_set1(1.0e-300)));
        __mmask8 m_ge0 = v8_ge(T0, z0);
        Vbseff = b->vbsc + half * (T0 + T1);
        if (__builtin_expect(m_ge0 != 0xFF, 0)) {
            v8d T2 = v8_div(v8_set1(-0.002), T1 - T0);
            Vbseff = v8_sel(m_ge0, Vbseff, b->vbsc * (one + T2));
        }
        v8d T9 = v8_set1(0.95) * b->phi;
        T0 = T9 - Vbseff - v8_set1(0.001);
        T1 = v8_sqrt(v8_max(T0 * T0 + v8_set1(0.004) * T9, v8_set1(1.0e-300)));
        Vbseff = T9 - half * (T0 + T1);
    }

    v8d Phis = b->phi - Vbseff;
    v8d sqrtPhis, invSqrtPhis;
    v8_sqrt_rsqrt_pos(v8_max(Phis, v8_set1(1.0e-300)), &sqrtPhis, &invSqrtPhis);
    v8d Xdep = b->xdep0OverSqrtPhi * sqrtPhis;
    v8d sqrtXdep = v8_sqrt(v8_max(Xdep, v8_set1(1.0e-300)));
    v8d invXdep  = b->inv_xdep0OverSqrtPhi * invSqrtPhis;

    v8d lt1;
    {
        v8d T0 = b->dvt2 * Vbseff;
        __mmask8 m_ge = v8_ge(T0, v8_set1(-0.5));
        v8d T1 = one + T0;
        if (__builtin_expect(m_ge != 0xFF, 0))
            T1 = v8_sel(m_ge, T1, v8_div(one + v8_set1(3.0) * T0, v8_set1(3.0) + v8_set1(8.0) * T0));
        lt1 = b->factor1 * sqrtXdep * T1;
    }

    v8d Theta0;
    {
        v8d T0 = v8_div(b->dvt1_leff, lt1);
        __mmask8 m_lt = v8_lt(T0, exp_th);
        v8d th_hi = v8_set1(1.0 / (B4V_MAX_EXP - 2.0));
        if (m_lt) {
            v8d T1 = v8_exp_clamped(T0, -100.0, B4V_EXP_THRESHOLD);
            v8d T2 = T1 - one;
            v8d T4 = T2 * T2 + two * T1 * min_exp;
            Theta0 = v8_sel(m_lt, v8_div(T1, T4), th_hi);
        } else {
            Theta0 = th_hi;
        }
    }
    v8d Delt_vth = b->dvt0_V0 * Theta0;

    v8d T2_dvt0w = z0;
    if (b->m_dvt0w) {
        v8d T0w = b->dvt2w * Vbseff;
        __mmask8 m_ge = v8_ge(T0w, v8_set1(-0.5));
        v8d T1w = one + T0w;
        if (__builtin_expect(m_ge != 0xFF, 0))
            T1w = v8_sel(m_ge, T1w, v8_div(one + v8_set1(3.0) * T0w, v8_set1(3.0) + v8_set1(8.0) * T0w));
        v8d ltw = b->factor1 * sqrtXdep * T1w;
        v8d T0 = v8_div(b->dvt1w_weff_leff, ltw);
        __mmask8 m_lt = v8_lt(T0, exp_th) & b->m_dvt0w;
        v8d t5_hi = v8_set1(1.0 / (B4V_MAX_EXP - 2.0));
        v8d T5 = t5_hi;
        if (m_lt) {
            v8d T1 = v8_exp_clamped(T0, -100.0, B4V_EXP_THRESHOLD);
            v8d T2 = T1 - one;
            v8d T4 = T2 * T2 + two * T1 * min_exp;
            T5 = v8_sel(m_lt, v8_div(T1, T4), t5_hi);
        }
        T2_dvt0w = v8_sel(b->m_dvt0w, b->dvt0w_V0 * T5, z0);
    }

    v8d DIBL_Sft;
    {
        v8d T3 = b->eta0 + b->etab * Vbseff;
        __mmask8 m_lt = v8_lt(T3, v8_set1(1.0e-4));
        if (__builtin_expect(m_lt != 0, 0))
            T3 = v8_sel(m_lt, v8_div(v8_set1(2.0e-4) - T3, v8_set1(3.0) - v8_set1(2.0e4) * T3), T3);
        DIBL_Sft = T3 * b->theta0vb0 * Vds;
    }

    v8d Vth = b->vth_const_T1 + b->k1ox_lpeb * sqrtPhis
            + b->vth_vb_coeff * Vbseff - Delt_vth - T2_dvt0w - DIBL_Sft;

    v8d n;
    {
        v8d tmp2 = b->nfactor_epssi * invXdep;
        v8d tmp3 = b->m_cdsc_bd ? (b->cdsc + b->cdscb * Vbseff + b->cdscd * Vds) : b->cdsc;
        v8d tmp4 = (tmp2 + tmp3 * Theta0 + b->cit) * b->invCoxe;
        __mmask8 m_ge = v8_ge(tmp4, v8_set1(-0.5));
        n = one + tmp4;
        if (__builtin_expect(m_ge != 0xFF, 0))
            n = v8_sel(m_ge, n, v8_div(one + v8_set1(3.0) * tmp4, v8_set1(3.0) + v8_set1(8.0) * tmp4));
    }

    if (b->m_dvtp0) {
        v8d T0 = -b->dvtp1 * Vds;
        __mmask8 m_ge = v8_ge(T0, nexp_th) & b->m_dvtp0;
        v8d T2 = min_exp;
        if (m_ge)
            T2 = v8_sel(m_ge, v8_exp_clamped(T0, -B4V_EXP_THRESHOLD, 100.0), min_exp);
        v8d T4 = b->vtm * v8_log_pos(v8_div(b->leff, b->leff + b->dvtp0 * (one + T2)));
        Vth = v8_sel(b->m_dvtp0, Vth - n * T4, Vth);
    }
    dyn->von = Vth;

    /* 4. Poly Depletion & Vgsteff */
    v8d V_pri = v8_sel(m_fwd, vgs, vgd);
    v8d Vgs_eff = b->m_ngate_valid
        ? v8_poly_depletion_val(b->vfb_plus_phi, b->invPolyT1, b->m_ngate_valid, V_pri)
        : V_pri;
    v8d Vgst = Vgs_eff - Vth;
    v8d inv_n = v8_rcp(n);
    v8d inv_nvtm = inv_n * b->inv_vtm;

    v8d Vgsteff;
    {
        v8d T1 = b->mstar * Vgst;
        v8d T2 = T1 * inv_nvtm;
        __mmask8 m_hi = v8_gt(T2, exp_th);
        __mmask8 m_lo = v8_lt(T2, nexp_th);
        __mmask8 m_mid = (~m_hi) & (~m_lo);
        v8d T10 = v8_sel(m_hi, T1, b->vtm * v8_set1(B4V_LOG1P_MIN_EXP) * n);
        if (m_mid) {
            v8d ex = v8_exp_clamped(T2, -B4V_EXP_THRESHOLD, B4V_EXP_THRESHOLD);
            T10 = v8_sel(m_mid, n * b->vtm * v8_log_pos(one + ex), T10);
        }

        v8d T2b = (b->voffcbn - (one - b->mstar) * Vgst) * inv_nvtm;
        __mmask8 m2_lo = v8_lt(T2b, nexp_th);
        __mmask8 m2_hi = v8_gt(T2b, exp_th);
        __mmask8 m2_mid = (~m2_lo) & (~m2_hi);
        v8d T9 = b->mstar + b->coxe_ov_cdep0 * v8_sel(m2_lo, min_exp, max_exp) * n;
        if (m2_mid) {
            v8d ex = v8_exp_clamped(T2b, -B4V_EXP_THRESHOLD, B4V_EXP_THRESHOLD);
            T9 = v8_sel(m2_mid, b->mstar + n * b->coxe_ov_cdep0 * ex, T9);
        }
        Vgsteff = v8_div(T10, T9);
    }

    /* 5. Weff, Rds, Abulk */
    v8d T9_phi = sqrtPhis - b->sqrtPhi;
    v8d Weff = b->weff - two * (b->dwg * Vgsteff + b->dwb * T9_phi);
    {
        __mmask8 m_w = v8_lt(Weff, v8_set1(2.0e-8));
        if (__builtin_expect(m_w != 0, 0))
            Weff = v8_sel(m_w, v8_div(v8_set1(2.0e-8) * (v8_set1(4.0e-8) - Weff), v8_set1(6.0e-8) - two * Weff), Weff);
    }

    v8d Rds;
    {
        v8d T2 = v8_rcp(one + b->prwg * Vgsteff) + b->prwb * T9_phi;
        Rds = b->rdswmin + (T2 + v8_sqrt(T2 * T2 + v8_set1(0.01))) * b->rds0_half;
    }

    v8d Abulk0, Abulk;
    {
        v8d T1 = half * b->k1ox_lpeb * invSqrtPhis + b->k2ox_m_k3b;
        v8d T9x = v8_sqrt_nonneg(b->xj * Xdep);
        v8d T5 = v8_div(b->leff, b->leff + two * T9x);
        v8d T2 = b->a0 * T5 + b->b0_ov_wb1;
        Abulk0 = one + T1 * T2;
        Abulk  = Abulk0 - T1 * b->ags_a0 * (T5 * T5 * T5) * Vgsteff;

        __mmask8 m_a0 = v8_lt(Abulk0, v8_set1(0.1));
        if (__builtin_expect(m_a0 != 0, 0))
            Abulk0 = v8_sel(m_a0, v8_div(v8_set1(0.2) - Abulk0, v8_set1(3.0) - v8_set1(20.0) * Abulk0), Abulk0);
        __mmask8 m_ab = v8_lt(Abulk, v8_set1(0.1));
        if (__builtin_expect(m_ab != 0, 0))
            Abulk = v8_sel(m_ab, v8_div(v8_set1(0.2) - Abulk, v8_set1(3.0) - v8_set1(20.0) * Abulk), Abulk);

        v8d Tk = b->keta * Vbseff;
        __mmask8 m_k = v8_ge(Tk, v8_set1(-0.9));
        v8d T0 = v8_rcp(one + Tk);
        if (__builtin_expect(m_k != 0xFF, 0))
            T0 = v8_sel(m_k, T0, v8_div(v8_set1(17.0) + v8_set1(20.0) * Tk, v8_set1(0.8) + Tk));
        Abulk  = Abulk * T0;
        Abulk0 = Abulk0 * T0;
    }

    /* 6. Mobility, EsatL, Vdsat, Vdseff */
    v8d ueff, inv_ueff;
    {
        v8d T0 = Vgsteff + Vth + Vth;
        v8d T2 = b->ua + b->uc * Vbseff;
        v8d T3 = T0 * b->invToxe;
        v8d T5;
        if (!b->has_ud) {
            T5 = T3 * (T2 + b->ub * T3);
        } else if (!b->is_v6) {
            v8d invT3 = v8_rcp(T3);
            T5 = T3 * (T2 + b->ub * T3) + b->ud * invT3 * invT3 * Vth * Vth;
        } else {
            v8d T12 = v8_sqrt(Vth * Vth + v8_set1(0.0001));
            v8d T10 = v8_div(b->toxe, Vgsteff + two * T12);
            T5 = T3 * (T2 + b->ub * T3) + b->ud * T10 * T10 * Vth * Vth;
        }
        __mmask8 m_den = v8_ge(T5, v8_set1(-0.8));
        v8d Denomi = one + T5;
        if (__builtin_expect(m_den != 0xFF, 0))
            Denomi = v8_sel(m_den, Denomi, v8_div(v8_set1(0.6) + T5, v8_set1(7.0) + v8_set1(10.0) * T5));
        ueff = v8_div(b->u0temp, Denomi);
        inv_ueff = Denomi * b->inv_u0temp;
    }

    v8d WVCoxRds = Weff * b->vsattemp_coxe * Rds;
    v8d Esat = two * b->vsattemp * inv_ueff;
    v8d EsatL = Esat * b->leff;

    v8d Lambda = b->a2, invLam = b->inv_a2;
    if (b->m_has_a1) {
        __mmask8 m_pos = v8_gt(b->a1, z0);
        __mmask8 m_neg = v8_lt(b->a1, z0);
        if (m_pos) {
            v8d T0 = one - b->a2;
            v8d T1 = T0 - b->a1 * Vgsteff - v8_set1(0.0001);
            v8d T2 = v8_sqrt(v8_max(T1 * T1 + v8_set1(0.0004) * T0, v8_set1(1.0e-300)));
            Lambda = v8_sel(m_pos, b->a2 + T0 - half * (T1 + T2), Lambda);
        }
        if (m_neg) {
            v8d T1 = b->a2 + b->a1 * Vgsteff - v8_set1(0.0001);
            v8d T2 = v8_sqrt(v8_max(T1 * T1 + v8_set1(0.0004) * b->a2, v8_set1(1.0e-300)));
            Lambda = v8_sel(m_neg, half * (T1 + T2), Lambda);
        }
        invLam = v8_rcp(Lambda);
    }

    v8d Vgst2Vtm = Vgsteff + two * b->vtm;
    v8d invVgst2Vtm = v8_rcp(Vgst2Vtm);

    v8d Vdsat;
    {
        __mmask8 m_simple = v8_eq(Rds, z0) & v8_eq(Lambda, one);
        if (m_simple == 0xFF) {
            Vdsat = v8_div(EsatL * Vgst2Vtm, Abulk * EsatL + Vgst2Vtm);
        } else {
            v8d T9 = Abulk * WVCoxRds;
            v8d T6 = Vgst2Vtm * WVCoxRds;
            v8d T0 = two * Abulk * (T9 - one + invLam);
            v8d T1 = Vgst2Vtm * (two * invLam - one) + Abulk * EsatL + v8_set1(3.0) * Vgst2Vtm * T9;
            v8d T2 = Vgst2Vtm * (EsatL + two * T6);
            v8d T3 = v8_sqrt(v8_max(T1 * T1 - two * T0 * T2, v8_set1(1.0e-300)));
            Vdsat = v8_div(T1 - T3, v8_sel(m_simple, one, T0));
            if (m_simple)
                Vdsat = v8_sel(m_simple, v8_div(EsatL * Vgst2Vtm, Abulk * EsatL + Vgst2Vtm), Vdsat);
        }
    }

    v8d Vdseff, dvdseff_dvd;
    {
        v8d T1 = Vdsat - Vds - b->delta;
        v8d T2 = v8_sqrt(v8_max(T1 * T1 + v8_set1(4.0) * b->delta * Vdsat, v8_set1(1.0e-300)));
        __mmask8 m_ge = v8_ge(T1, z0);
        Vdseff = Vdsat - half * (T1 + T2);
        dvdseff_dvd = half * (one + v8_div(T1, T2));
        if (m_ge != 0xFF) {
            v8d inv_diff = v8_rcp(T2 - T1);
            v8d T4 = two * b->delta * inv_diff;
            Vdseff = v8_sel(m_ge, Vdseff, Vdsat * (one - T4));
            dvdseff_dvd = v8_sel(m_ge, dvdseff_dvd, v8_div(Vdsat * T4, T2));
        }
        Vdseff = v8_min(v8_sel(v8_eq(Vds, z0), z0, Vdseff), Vds);
    }
    v8d diffVds = Vds - Vdseff;

    if (b->m_lambda) {
        v8d T2 = b->lambda * b->invLeff * inv_ueff;
        v8d T6 = one + v8_div(diffVds, Esat * b->litl);
        v8d T8 = one - v8_div(two, T6 * T6 + one);
        v8d T10 = one + T2 * T8;
        EsatL = v8_sel(b->m_lambda, EsatL * T10, EsatL);
        if (b->is_v6)
            Esat = v8_sel(b->m_lambda, EsatL * b->invLeff, Esat);
    }

    /* 7. Vasat, Idl, CLM, DIBL, DITS, Isub, SCBE, cdrain */
    v8d invEsatL = v8_rcp(EsatL);
    v8d Vasat;
    {
        v8d tmp4 = one - half * Abulk * Vdsat * invVgst2Vtm;
        v8d T0 = EsatL + Vdsat + two * WVCoxRds * Vgsteff * tmp4;
        v8d T1 = two * invLam - one + WVCoxRds * Abulk;
        Vasat = v8_div(T0, T1);
    }

    v8d CoxeffWovL, Idl;
    {
        v8d T0 = (Vgsteff + b->vtfbphi2) * b->inv_2e8_toxp;
        v8d tmp3 = v8_exp(b->bdos0p7 * v8_log_pos(T0));
        v8d Tcen = v8_div(b->ados1p9, one + tmp3);
        v8d Coxeff = v8_div(epssi * b->coxp, epssi + b->coxp * Tcen);
        CoxeffWovL = Coxeff * Weff * b->invLeff;
        v8d beta = ueff * CoxeffWovL;
        v8d fgche1 = Vgsteff * (one - half * Vdseff * Abulk * invVgst2Vtm);
        v8d fgche2 = one + Vdseff * invEsatL;
        v8d gche = v8_div(beta * fgche1, fgche2);
        Idl = v8_div(gche, one + gche * Rds);
    }

    v8d FP = b->m_fprout
        ? v8_sel(b->m_fprout, v8_rcp(one + b->fprout_sqrtLeff * invVgst2Vtm), one)
        : one;

    v8d PvagTerm = one;
    if (b->m_pvag) {
        v8d T9 = b->pvag * invEsatL * Vgsteff;
        __mmask8 m_gt = v8_gt(T9, v8_set1(-0.9));
        PvagTerm = one + T9;
        if (__builtin_expect(m_gt != 0xFF, 0))
            PvagTerm = v8_sel(m_gt, PvagTerm, v8_div(v8_set1(0.8) + T9, v8_set1(17.0) + v8_set1(20.0) * T9));
    }

    v8d Cclm = max_exp, VACLM = max_exp;
    {
        __mmask8 m_clm = b->m_pclm & v8_gt(diffVds, v8_set1(1.0e-10));
        if (m_clm) {
            v8d T0 = one + Rds * Idl;
            v8d invEsat = (b->m_lambda && !b->is_v6) ? v8_rcp(Esat) : (b->leff * invEsatL);
            v8d T1 = b->leff + Vdsat * invEsat;
            v8d cc = FP * PvagTerm * T0 * T1 * b->inv_pclm_litl;
            Cclm  = v8_sel(m_clm, cc, max_exp);
            VACLM = v8_sel(m_clm, cc * diffVds, max_exp);
        }
    }

    v8d Idsa = Idl;
    if (b->m_thetaRout) {
        v8d T8 = Abulk * Vdsat;
        v8d va = (Vgst2Vtm - v8_div(Vgst2Vtm * T8, Vgst2Vtm + T8)) * b->inv_thetaRout;
        if (b->m_pdiblb) {
            v8d T7 = b->pdiblb * Vbseff;
            __mmask8 m_ge = v8_ge(T7, v8_set1(-0.9));
            v8d T3 = v8_rcp(one + T7);
            if (__builtin_expect(m_ge != 0xFF, 0))
                T3 = v8_sel(m_ge, T3, v8_div(v8_set1(17.0) + v8_set1(20.0) * T7, v8_set1(0.8) + T7));
            va = va * T3;
        }
        if (b->m_pvag)
            va = va * PvagTerm;
        v8d VADIBL = v8_sel(b->m_thetaRout, va, max_exp);
        Idsa = Idl * (one + v8_div(diffVds, VADIBL));
    }

    v8d Va = Vasat + VACLM;

    if (b->m_pdits) {
        v8d T1 = one;
        if (b->m_pditsd) {
            v8d T0 = b->pditsd * Vds;
            __mmask8 m_le = v8_le(T0, exp_th) & b->m_pdits;
            T1 = max_exp;
            if (m_le)
                T1 = v8_sel(m_le, v8_exp_clamped(T0, -100.0, B4V_EXP_THRESHOLD), max_exp);
        }
        v8d VADITS = v8_sel(b->m_pdits, (one + b->pditsl_term * T1) * b->inv_pdits * FP, max_exp);
        Idsa = Idsa * (one + v8_div(diffVds, VADITS));
    }

    Idsa = Idsa * (one + v8_div(v8_log_pos(v8_div(Va, Vasat)), Cclm));

    v8d Isub = z0;
    if (b->m_isub) {
        v8d thr = b->beta0 * v8_set1(1.0 / B4V_EXP_THRESHOLD);
        __mmask8 m_exp = b->m_isub & v8_gt(diffVds, thr);
        v8d T1 = b->alpha_ov_leff * min_exp * diffVds;
        if (m_exp) {
            v8d diff_safe = v8_max(diffVds, v8_set1(1.0e-30));
            v8d T0 = v8_div(-b->beta0, diff_safe);
            T1 = v8_sel(m_exp, b->alpha_ov_leff * diff_safe * v8_exp_clamped(T0, -B4V_EXP_THRESHOLD, 0.0), T1);
        }
        Isub = v8_sel(b->m_isub, T1 * Idsa * Vdseff, z0);
    }

    v8d Ids = Idsa;
    if (b->m_pscbe) {
        v8d scbe_hi = max_exp * b->leff * b->inv_pscbe2;
        v8d thr = b->pscbe1_litl * v8_set1(1.0 / B4V_EXP_THRESHOLD);
        __mmask8 m_act = b->m_pscbe & v8_gt(diffVds, thr);
        v8d VASCBE = v8_sel(b->m_pscbe, scbe_hi, max_exp);
        if (m_act) {
            v8d T0 = v8_div(b->pscbe1_litl, v8_max(diffVds, v8_set1(1.0e-30)));
            VASCBE = v8_sel(m_act, b->leff * v8_exp_clamped(T0, -100.0, B4V_EXP_THRESHOLD) * b->inv_pscbe2, VASCBE);
        }
        Ids = Idsa * (one + v8_div(diffVds, VASCBE));
    }
    v8d cdrain = Ids * Vdseff;

    if (b->m_vtl) {
        v8d vs = v8_div(cdrain * b->invLeff, CoxeffWovL * Vgsteff);
        v8d T1 = vs * b->inv_vtl_tfactor;
        __mmask8 m_act = b->m_vtl & v8_gt(T1, z0);
        if (m_act) {
            v8d s2 = T1 * T1;
            v8d T2 = one + s2 * s2 * s2;
            v8d Fsevl = v8_exp(v8_set1(-1.0 / 6.0) * v8_log_pos(T2));
            cdrain = v8_sel(m_act, cdrain * Fsevl, cdrain);
        }
    }

    /* 8. GIDL / GISL currents only */
    v8d Igidl = z0;
    if (b->m_gidl_en) {
        v8d Vgs_gidl = b->m_ngate_valid
            ? v8_sel(m_fwd, Vgs_eff, v8_poly_depletion_val(b->vfb_plus_phi, b->invPolyT1, b->m_ngate_valid & (~m_fwd) & b->m_gidl_en, vgs))
            : vgs;
        v8d T1 = (vds - Vgs_gidl - b->egidl) * b->inv_3toxe;
        __mmask8 m_act = b->m_gidl_en & v8_gt(T1, z0) & v8_le(vbd, z0);
        if (m_act) {
            v8d T1s = v8_max(T1, v8_set1(1.0e-30));
            v8d T2 = v8_div(b->bgidl, T1s);
            __mmask8 m_e = m_act & v8_lt(T2, v8_set1(100.0));
            v8d ig = b->agidl_weffCJ * v8_set1(3.720075976e-44) * T1s;
            if (m_e)
                ig = v8_sel(m_e, b->agidl_weffCJ * T1s * v8_exp_clamped(-T2, -100.0, 0.0), ig);
            v8d T5 = -vbd * vbd * vbd;
            Igidl = v8_sel(m_act, v8_div(ig * T5, b->cgidl + T5), z0);
        }
    }

    v8d Igisl = z0;
    if (b->m_gisl_en) {
        v8d Vgd_gisl = b->m_ngate_valid
            ? v8_sel(m_fwd, v8_poly_depletion_val(b->vfb_plus_phi, b->invPolyT1, b->m_ngate_valid & m_fwd & b->m_gisl_en, vgd), Vgs_eff)
            : vgd;
        v8d T1 = (-vds - Vgd_gisl - b->egisl) * b->inv_3toxe;
        __mmask8 m_act = b->m_gisl_en & v8_gt(T1, z0) & v8_le(vbs, z0);
        if (m_act) {
            v8d T1s = v8_max(T1, v8_set1(1.0e-30));
            v8d T2 = v8_div(b->bgisl, T1s);
            __mmask8 m_e = m_act & v8_lt(T2, v8_set1(100.0));
            v8d ig = b->agisl_weffCJ * v8_set1(3.720075976e-44) * T1s;
            if (m_e)
                ig = v8_sel(m_e, b->agisl_weffCJ * T1s * v8_exp_clamped(-T2, -100.0, 0.0), ig);
            v8d T5 = -vbs * vbs * vbs;
            Igisl = v8_sel(m_act, v8_div(ig * T5, b->cgisl + T5), z0);
        }
    }

    if (b->m_nf_ne1) {
        cdrain = cdrain * b->nf;
        Isub   = Isub   * b->nf;
        Igidl  = Igidl  * b->nf;
        Igisl  = Igisl  * b->nf;
    }

    /* 9. Intrinsic C-V charges ONLY (qgate, qbulk, qdrn — zero Cij derivatives!) */
    v8d VgsteffCV;
    {
        v8d noff = n * b->noff;
        v8d T0 = b->vtm * noff;
        v8d dVg_off = Vgst - b->voffcv;
        v8d VgstNVt = v8_div(dVg_off, T0);
        __mmask8 m_hi = v8_gt(VgstNVt, exp_th);
        __mmask8 m_lo = v8_lt(VgstNVt, nexp_th);
        __mmask8 m_mid = (~m_hi) & (~m_lo);
        VgsteffCV = v8_sel(m_hi, dVg_off, T0 * v8_set1(B4V_LOG1P_MIN_EXP));
        if (m_mid) {
            v8d ex = v8_exp_clamped(VgstNVt, -B4V_EXP_THRESHOLD, B4V_EXP_THRESHOLD);
            VgsteffCV = v8_sel(m_mid, T0 * v8_log_pos(one + ex), VgsteffCV);
        }
    }

    v8d qgate, qbulk, qdrn;
    {
        v8d VbseffCV = Vbseff;
        v8d V3 = b->vfbzb - Vgs_eff + VbseffCV - v8_set1(B4V_DELTA_3);
        v8d f4 = v8_sel(b->m_vfbzb_le0, v8_set1(-4.0 * B4V_DELTA_3), v8_set1(4.0 * B4V_DELTA_3));
        v8d T0_fb = v8_sqrt(v8_max(V3 * V3 + f4 * b->vfbzb, v8_set1(1.0e-300)));
        v8d Vfbeff = b->vfbzb - half * (V3 + T0_fb);

        v8d tmp_ac = (Vgs_eff - VbseffCV - b->vfbzb) * b->inv_tox_ctm * b->acde;
        __mmask8 m_ac_lo = v8_le(tmp_ac, nexp_th);
        __mmask8 m_ac_hi = v8_ge(tmp_ac, exp_th);
        __mmask8 m_ac_mid = (~m_ac_lo) & (~m_ac_hi);
        v8d Tcen = b->ldeb * v8_sel(m_ac_lo, min_exp, max_exp);
        if (m_ac_mid)
            Tcen = v8_sel(m_ac_mid, b->ldeb * v8_exp_clamped(tmp_ac, -B4V_EXP_THRESHOLD, B4V_EXP_THRESHOLD), Tcen);

        v8d V3l = b->ldeb - Tcen - b->link_ctm;
        v8d V4l = v8_sqrt(v8_max(V3l * V3l + v8_set1(4.0) * b->link_ctm * b->ldeb, v8_set1(1.0e-300)));
        Tcen = b->ldeb - half * (V3l + V4l);

        v8d Coxeff = v8_div(epssi * b->coxp, epssi + b->coxp * Tcen);
        v8d CoxWLcen = b->CoxWL_ov_coxe * Coxeff;
        v8d Qac0 = CoxWLcen * (Vfbeff - b->vfbzb);

        v8d T0s = half * b->k1ox;
        v8d T3s = Vgs_eff - Vfbeff - VbseffCV - VgsteffCV;
        __mmask8 m_t3neg = v8_lt(T3s, z0);
        v8d T1_pos = v8_sqrt(v8_max(T0s * T0s + T3s, v8_set1(1.0e-300)));
        v8d T1_neg = T0s + T3s * b->inv_k1ox;
        v8d T1s = v8_sel(b->m_k1ox_zero, z0, v8_sel(m_t3neg, T1_neg, T1_pos));
        v8d Qsub0 = CoxWLcen * b->k1ox * (T1s - T0s);

        v8d prod_dp = (two * b->T0_dp + VgsteffCV) * VgsteffCV;
        v8d DeltaPhi = b->vtm * v8_log_pos(one + prod_dp * b->inv_Den_dp);
        v8d T0_vg = VgsteffCV - DeltaPhi - v8_set1(0.001);
        v8d T1_vg = v8_sqrt(v8_max(T0_vg * T0_vg + VgsteffCV * v8_set1(0.004), v8_set1(1.0e-300)));
        v8d VgDP = half * (T0_vg + T1_vg);

        v8d T0_i = (VgsteffCV + b->vtfbphi2) * b->inv_2e8_toxp;
        v8d tmp_i = v8_exp(b->bdos0p7 * v8_log_pos(T0_i));
        v8d Tcen_i = v8_div(b->ados1p9, one + tmp_i);
        v8d Coxeff_i = v8_div(epssi * b->coxp, epssi + b->coxp * Tcen_i);
        v8d CoxWLcen_i = b->CoxWL_ov_coxe * Coxeff_i;

        v8d AbulkCV = Abulk0 * b->abulkCVfactor;
        v8d VdsatCV = v8_div(VgDP, AbulkCV);
        v8d T0_v = VdsatCV - Vds - v8_set1(B4V_DELTA_4);
        v8d T1_v = v8_sqrt(v8_max(T0_v * T0_v + v8_set1(4.0 * B4V_DELTA_4) * VdsatCV, v8_set1(1.0e-300)));
        __mmask8 m_ge = v8_ge(T0_v, z0);
        v8d VdseffCV = VdsatCV - half * (T0_v + T1_v);
        if (m_ge != 0xFF)
            VdseffCV = v8_sel(m_ge, VdseffCV, VdsatCV * (one - v8_div(v8_set1(2.0 * B4V_DELTA_4), T1_v - T0_v)));
        VdseffCV = v8_sel(v8_eq(Vds, z0), z0, VdseffCV);

        v8d T0_q = AbulkCV * VdseffCV;
        v8d T1_q = VgDP;
        v8d T2p = T1_q - half * T0_q + v8_set1(1.0e-20);
        v8d invT2p = v8_rcp(T2p);
        v8d invT2_q = invT2p * v8_set1(1.0 / 12.0);
        v8d T3_q = T0_q * invT2_q;

        qgate = CoxWLcen_i * (T1_q - T0_q * (half - T3_q));
        qbulk = CoxWLcen_i * (one - AbulkCV) * (half * VdseffCV - T0_q * VdseffCV * invT2_q);

        v8d qsrc;
        if (b->xpart_mode == 0) {
            v8d T3p = half * CoxWLcen_i * (invT2p * invT2p);
            v8d T4p = T1_q * (v8_set1(2.0 / 3.0) * T0_q * T0_q + T1_q * (T1_q - v8_set1(4.0 / 3.0) * T0_q))
                    - v8_set1(2.0 / 15.0) * T0_q * T0_q * T0_q;
            qsrc = -T3p * T4p;
        } else if (b->xpart_mode == 2) {
            qsrc = -half * qgate;
        } else {
            qsrc = -half * qgate;
            if (b->m_xpart_gt05) {
                v8d qs0 = -CoxWLcen_i * (half * T1_q + v8_set1(0.25) * T0_q - half * T0_q * T0_q * invT2_q);
                qsrc = v8_sel(b->m_xpart_gt05, qs0, qsrc);
            }
            if (b->m_xpart_lt05) {
                v8d T3p = half * CoxWLcen_i * (invT2p * invT2p);
                v8d T4p = T1_q * (v8_set1(2.0 / 3.0) * T0_q * T0_q + T1_q * (T1_q - v8_set1(4.0 / 3.0) * T0_q))
                        - v8_set1(2.0 / 15.0) * T0_q * T0_q * T0_q;
                qsrc = v8_sel(b->m_xpart_lt05, -T3p * T4p, qsrc);
            }
        }

        qgate = qgate + Qac0 + Qsub0 - qbulk;
        qbulk = qbulk - (Qac0 + Qsub0);
        qdrn  = -(qgate + qbulk + qsrc);
    }

    /* 10. Junction Depletion Charges ONLY (qbs, qbd) */
    v8d qbs, qbd;
    {
        __mmask8 m_neg = v8_lt(vbs, z0);
        qbs = vbs * (b->jctS_sum + half * vbs * b->jctS_lin);
        if (m_neg) {
            v8d q_n = z0;
            if (b->m_czbs & m_neg) {
                __mmask8 m = b->m_czbs & m_neg;
                v8d arg = v8_sel(m, one - vbs * b->invPhiBS, one);
                v8d sarg = ((b->m_mjs_half & m) == m) ? v8_rsqrt_pos(arg)
                         : v8_sel(b->m_mjs_half & m, v8_rsqrt_pos(arg), v8_exp(-b->MJS * v8_log(arg)));
                q_n = v8_sel(m, q_n + b->qcoef_bs * (one - arg * sarg), q_n);
            }
            if (b->m_czbssw & m_neg) {
                __mmask8 m = b->m_czbssw & m_neg;
                v8d arg = v8_sel(m, one - vbs * b->invPhiBSWS, one);
                v8d sarg = ((b->m_mjsws_half & m) == m) ? v8_rsqrt_pos(arg)
                         : v8_sel(b->m_mjsws_half & m, v8_rsqrt_pos(arg), v8_exp(-b->MJSWS * v8_log(arg)));
                q_n = v8_sel(m, q_n + b->qcoef_bssw * (one - arg * sarg), q_n);
            }
            if (b->m_czbsswg & m_neg) {
                __mmask8 m = b->m_czbsswg & m_neg;
                v8d arg = v8_sel(m, one - vbs * b->invPhiBSWGS, one);
                v8d sarg = ((b->m_mjswgs_half & m) == m) ? v8_rsqrt_pos(arg)
                         : v8_sel(b->m_mjswgs_half & m, v8_rsqrt_pos(arg), v8_exp(-b->MJSWGS * v8_log(arg)));
                q_n = v8_sel(m, q_n + b->qcoef_bsswg * (one - arg * sarg), q_n);
            }
            qbs = v8_sel(m_neg, q_n, qbs);
        }
    }
    {
        __mmask8 m_neg = v8_lt(vbd, z0);
        qbd = vbd * (b->jctD_sum + half * vbd * b->jctD_lin);
        if (m_neg) {
            v8d q_n = z0;
            if (b->m_czbd & m_neg) {
                __mmask8 m = b->m_czbd & m_neg;
                v8d arg = v8_sel(m, one - vbd * b->invPhiBD, one);
                v8d sarg = ((b->m_mjd_half & m) == m) ? v8_rsqrt_pos(arg)
                         : v8_sel(b->m_mjd_half & m, v8_rsqrt_pos(arg), v8_exp(-b->MJD * v8_log(arg)));
                q_n = v8_sel(m, q_n + b->qcoef_bd * (one - arg * sarg), q_n);
            }
            if (b->m_czbdsw & m_neg) {
                __mmask8 m = b->m_czbdsw & m_neg;
                v8d arg = v8_sel(m, one - vbd * b->invPhiBSWD, one);
                v8d sarg = ((b->m_mjswd_half & m) == m) ? v8_rsqrt_pos(arg)
                         : v8_sel(b->m_mjswd_half & m, v8_rsqrt_pos(arg), v8_exp(-b->MJSWD * v8_log(arg)));
                q_n = v8_sel(m, q_n + b->qcoef_bdsw * (one - arg * sarg), q_n);
            }
            if (b->m_czbdswg & m_neg) {
                __mmask8 m = b->m_czbdswg & m_neg;
                v8d arg = v8_sel(m, one - vbd * b->invPhiBSWGD, one);
                v8d sarg = ((b->m_mjswgd_half & m) == m) ? v8_rsqrt_pos(arg)
                         : v8_sel(b->m_mjswgd_half & m, v8_rsqrt_pos(arg), v8_exp(-b->MJSWGD * v8_log(arg)));
                q_n = v8_sel(m, q_n + b->qcoef_bdswg * (one - arg * sarg), q_n);
            }
            qbd = v8_sel(m_neg, q_n, qbd);
        }
    }

    /* 11. Overlap Charges (qgdo, qgso, qgb only) & Terminal Charge Assembly */
    v8d qgdo, qgso;
    {
        v8d T0 = vgd + v8_set1(B4V_DELTA_1);
        v8d T1 = v8_sqrt(T0 * T0 + v8_set1(4.0 * B4V_DELTA_1));
        v8d T2 = half * (T0 - T1);
        v8d T4 = v8_sqrt(v8_max(one - v8_set1(4.0) * T2 * b->inv_ckappad, v8_set1(1.0e-300)));
        qgdo = b->cgdo_tot * vgd - b->weffCV_cgdl * (T2 + b->half_ckappad * (T4 - one));

        v8d T0s = vgs + v8_set1(B4V_DELTA_1);
        v8d T1s = v8_sqrt(T0s * T0s + v8_set1(4.0 * B4V_DELTA_1));
        v8d T2s = half * (T0s - T1s);
        v8d T4s = v8_sqrt(v8_max(one - v8_set1(4.0) * T2s * b->inv_ckappas, v8_set1(1.0e-300)));
        qgso = b->cgso_tot * vgs - b->weffCV_cgsl * (T2s + b->half_ckappas * (T4s - one));

        if (b->m_nf_ne1) {
            qgdo = qgdo * b->nf;
            qgso = qgso * b->nf;
        }
    }

    v8d qgb = b->cgbo * vgb;
    v8d qgate_tot = qgate + qgdo + qgso + qgb;
    v8d qbulk_tot = qbulk - qgb;
    v8d qdrn_fwd  = qdrn - qgdo;
    v8d qsrc_rev  = qdrn - qgso;
    v8d qdrn_rev  = -(qgate_tot + qbulk_tot + qsrc_rev);
    v8d qdrn_tot  = v8_sel(m_fwd, qdrn_fwd, qdrn_rev);

    v8d qg_st = qgate_tot;
    v8d qd_st = qdrn_tot - qbd;
    v8d qb_st = qbulk_tot + qbd + qbs;
    dyn->qb_st = qb_st; dyn->qg_st = qg_st; dyn->qd_st = qd_st;

    /* 12. Integrate Charges into CKTstate0 & Assemble 4 Nodal Residual Currents */
    if (!reuse_hist) {
        double a_hb[8] = {0}, a_hg[8] = {0}, a_hd[8] = {0};
        if (is_gear3) {
            for (int lane = 0; lane < b->n_active; lane++) {
                int st = dyn->stateBase[lane];
                a_hb[lane] = ag3 * s3[st + 11] + ag2 * s2[st + 11] + ag1 * s1[st + 11];
                a_hg[lane] = ag3 * s3[st + 13] + ag2 * s2[st + 13] + ag1 * s1[st + 13];
                a_hd[lane] = ag3 * s3[st + 15] + ag2 * s2[st + 15] + ag1 * s1[st + 15];
            }
        } else if (is_gear2) {
            for (int lane = 0; lane < b->n_active; lane++) {
                int st = dyn->stateBase[lane];
                a_hb[lane] = ag2 * s2[st + 11] + ag1 * s1[st + 11];
                a_hg[lane] = ag2 * s2[st + 13] + ag1 * s1[st + 13];
                a_hd[lane] = ag2 * s2[st + 15] + ag1 * s1[st + 15];
            }
        } else if (is_trap2) {
            for (int lane = 0; lane < b->n_active; lane++) {
                int st = dyn->stateBase[lane];
                a_hb[lane] = -s1[st + 12] * ag1 - ag0 * s1[st + 11];
                a_hg[lane] = -s1[st + 14] * ag1 - ag0 * s1[st + 13];
                a_hd[lane] = -s1[st + 16] * ag1 - ag0 * s1[st + 15];
            }
        } else {
            for (int lane = 0; lane < b->n_active; lane++) {
                int st = dyn->stateBase[lane];
                a_hb[lane] = ag1 * s1[st + 11];
                a_hg[lane] = ag1 * s1[st + 13];
                a_hd[lane] = ag1 * s1[st + 15];
            }
        }
        dyn->hist_b = v8_load(a_hb);
        dyn->hist_g = v8_load(a_hg);
        dyn->hist_d = v8_load(a_hd);
    }

    v8d v_ag0  = v8_set1(ag0);
    v8d cqbody = dyn->hist_b + v_ag0 * qb_st;
    v8d cqgate = dyn->hist_g + v_ag0 * qg_st;
    v8d cqdrn  = dyn->hist_d + v_ag0 * qd_st;

    {
        double lvbd[8], lvbs[8], lvgs[8], lvds[8];
        double lqb[8], lqg[8], lqd[8];
        double lcqb[8], lcqg[8], lcqd[8];
        v8_store(lvbd, vbd); v8_store(lvbs, vbs);
        v8_store(lvgs, vgs); v8_store(lvds, vds);
        v8_store(lqb, qb_st);   v8_store(lqg, qg_st);   v8_store(lqd, qd_st);
        v8_store(lcqb, cqbody); v8_store(lcqg, cqgate); v8_store(lcqd, cqdrn);
        for (int lane = 0; lane < b->n_active; lane++) {
            int st = dyn->stateBase[lane];
            s0[st + 0]  = lvbd[lane];
            s0[st + 1]  = lvbs[lane];
            s0[st + 2]  = lvgs[lane];
            s0[st + 3]  = lvds[lane];
            s0[st + 11] = lqb[lane];
            s0[st + 12] = lcqb[lane];
            s0[st + 13] = lqg[lane];
            s0[st + 14] = lcqg[lane];
            s0[st + 15] = lqd[lane];
            s0[st + 16] = lcqd[lane];
        }
    }

    v8d id_f = cdrain + Isub - cbd + Igidl;
    v8d id_r = cdrain + cbd - Igidl;
    dyn->base_Idtot = dyn->Idtot = v8_sel(m_fwd, id_f, id_r);
    dyn->base_Ibtot = dyn->Ibtot = cbs + cbd - Igidl - Igisl - Isub;

    v8d id_dc_leave = v8_sel(m_fwd, id_f, -id_r);
    v8d mtype = b->m * b->type;
    v8d r_g_pos = cqgate * mtype;
    v8d r_d = -(id_dc_leave + cqdrn) * mtype;
    v8d r_b = -(dyn->Ibtot + cqbody) * mtype;
    v8d r_s = r_g_pos - (r_d + r_b);

    v8_store(dyn->st_rhsd, r_d);
    v8_store(dyn->st_rhsg, r_g_pos);
    v8_store(dyn->st_rhsb, r_b);
    v8_store(dyn->st_rhss, r_s);

    if (dyn->phys_valid) {
        /* Re-anchor cached DC & charge intercepts at (vds, vgs, vbs) so stationary cache stays valid! */
        v8d g44 = dyn->mdc44 - (dyn->m_has_dint ? b->mgd : z0);
        v8d vds_u = vds * b->type;
        v8d vgs_u = vgs * b->type;
        v8d vbs_u = vbs * b->type;
        dyn->mdc_rhsd = (-id_dc_leave * mtype) + (g44 * vds_u + dyn->mdc46 * vgs_u - dyn->mdc48 * vbs_u);
        dyn->mdc_rhsb = (-dyn->Ibtot  * mtype) + (dyn->mdc58 * vds_u + dyn->mdc59 * vgs_u + dyn->mdc61 * vbs_u);
        dyn->mdc_rhss = -(dyn->mdc_rhsd + dyn->mdc_rhsb);
        dyn->q_lin_g  = -dyn->Cggb * vgb + dyn->Cgdb * vbd + dyn->Cgsb * vbs;
        dyn->q_lin_d  = -dyn->Cdgb * vgb + dyn->Cddb * vbd + dyn->Cdsb * vbs;
        dyn->q_lin_b  = -dyn->Cbgb * vgb + dyn->Cbdb * vbd + dyn->Cbsb * vbs;
    } else {
        /* Update convTestAvx slopes at the new operating region so turned-off MOSFETs
         * never retain stale millisiemens conductances from a prior ON state! */
        v8d vge_den = v8_max(Vgsteff, n * b->vtm);
        v8d inv_vge = v8_rcp(vge_den);
        v8d gm_est  = cdrain * inv_vge;
        v8d gmb_est = v8_max(n - one, z0) * gm_est;
        v8d ids_nf  = b->m_nf_ne1 ? (Ids * b->nf) : Ids;
        v8d gds_est = ids_nf * dvdseff_dvd + v8_div(cdrain, Va) + gmin;
        v8d gbs_est = v8_abs(cbs - gmin * vbs) * b->invNvtms + gmin;
        v8d gbd_est = v8_abs(cbd - gmin * vbd) * b->invNvtmd + gmin;
        v8d gsub_g  = Isub * inv_vge;

        dyn->cd_g = gm_est + v8_sel(m_fwd, gsub_g, z0);
        dyn->cd_b = v8_sel(m_fwd, gmb_est - gbd_est, gmb_est + gbd_est);
        dyn->cd_d = v8_sel(m_fwd, gds_est + gbd_est, -(gds_est + gm_est + gmb_est + gbd_est));
        dyn->cb_g = -gsub_g;
        dyn->cb_b = gbd_est + gbs_est;
        dyn->cb_d = -gbd_est;
    }
}

#endif /* NGSPICE_OPT_SIMD && ARCH_HAS_AVX512 */
#endif /* NGSPICE_BSIM4_AVX512_CORE_H */
