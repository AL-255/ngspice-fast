/*
 * 16-wide Single-Precision (__m512, 16x binary32) AVX-512 BSIM4v4.5/v4.6 Fast Kernel
 * for exp_fast transient mode on AMD Zen 5.
 *
 * Architecture:
 * - Terminal voltage differences (vds, vgs, vbs) and DEVfetlim/DEVlimvds/DEVpnjlim
 *   run in exact IEEE-754 fp64.
 * - Core BSIM4 I-V and capMod=2 C-V evaluate 16 MOSFETs simultaneously in ZMM fp32
 *   registers using two 8-lane BSIM4Avx512BlockHalfF32 halves (50% L1/L2 bandwidth,
 *   2x SIMD width, 3-op 28-bit vrcp14ps/vrsqrt14ps NR, table-free <=1 ULP v16_exp/log,
 *   and algebraically rationalized log1p/expm1/sqrt-difference formulas to prevent
 *   24-bit catastrophic cancellation).
 * - Device outputs (cdrain, Gm, Gds, Gmb, diodes, Isub, GIDL/GISL, charges, C_ij)
 *   widen back to fp64 BEFORE Newton-Raphson RHS linearization (ceq = I - G*v,
 *   q_lin = -C*v), Gear-2/Trap NIintegrate, Level-1/Level-2 caching, and KLU scatter,
 *   preserving 1e-16 fp64 MNA residual consistency at convergence.
 */
#ifndef NGSPICE_BSIM4_AVX512_FP32_H
#define NGSPICE_BSIM4_AVX512_FP32_H

#if NGSPICE_OPT_SIMD && ARCH_HAS_AVX512

typedef float v16f __attribute__((vector_size(64), aligned(64)));
typedef float v8f  __attribute__((vector_size(32), aligned(32)));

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

static inline v16f v16_set1(float x) { return (v16f)_mm512_set1_ps(x); }
static inline v16f v16_abs(v16f x)   { return (v16f)_mm512_abs_ps((__m512)x); }
static inline v16f v16_min(v16f a, v16f b) { return (v16f)_mm512_min_ps((__m512)a, (__m512)b); }
static inline v16f v16_max(v16f a, v16f b) { return (v16f)_mm512_max_ps((__m512)a, (__m512)b); }

static inline __mmask16 v16_gt(v16f a, v16f b) { return _mm512_cmp_ps_mask((__m512)a, (__m512)b, _CMP_GT_OQ); }
static inline __mmask16 v16_ge(v16f a, v16f b) { return _mm512_cmp_ps_mask((__m512)a, (__m512)b, _CMP_GE_OQ); }
static inline __mmask16 v16_lt(v16f a, v16f b) { return _mm512_cmp_ps_mask((__m512)a, (__m512)b, _CMP_LT_OQ); }
static inline __mmask16 v16_le(v16f a, v16f b) { return _mm512_cmp_ps_mask((__m512)a, (__m512)b, _CMP_LE_OQ); }
static inline __mmask16 v16_eq(v16f a, v16f b) { return _mm512_cmp_ps_mask((__m512)a, (__m512)b, _CMP_EQ_OQ); }

static inline v16f v16_sel(__mmask16 m, v16f t, v16f f) {
    return (v16f)_mm512_mask_blend_ps(m, (__m512)f, (__m512)t);
}

static inline v16f v16_pair(v8f lo, v8f hi) {
    return (v16f)_mm512_insertf32x8(_mm512_castps256_ps512((__m256)lo), (__m256)hi, 1);
}

static inline v16f v16_from_v8d_pair(v8d lo, v8d hi) {
    __m256 flo = _mm512_cvtpd_ps((__m512d)lo);
    __m256 fhi = _mm512_cvtpd_ps((__m512d)hi);
    return (v16f)_mm512_insertf32x8(_mm512_castps256_ps512(flo), fhi, 1);
}

static inline void v16_split_v8d(v16f v, v8d * restrict lo_out, v8d * restrict hi_out) {
    __m512 fv = (__m512)v;
    *lo_out = (v8d)_mm512_cvtps_pd(_mm512_castps512_ps256(fv));
    *hi_out = (v8d)_mm512_cvtps_pd(_mm512_extractf32x8_ps(fv, 1));
}

/*
 * Fast 28-bit (~0.5 ULP in 24-bit fp32) reciprocal & sqrt+rsqrt on Zen 5:
 * vrcp14ps gives 14 bits, so 1 NR FMA step yields 28 bits (> 24-bit IEEE binary32!)
 * at 16 lanes per cycle without occupying the divider pipe.
 */
static inline v16f v16_rcp(v16f vd) {
    __m512 d = (__m512)vd;
    __m512 r = _mm512_rcp14_ps(d);
    __m512 e = _mm512_fnmadd_ps(d, r, _mm512_set1_ps(1.0f));
    return (v16f)_mm512_fmadd_ps(r, e, r);
}

static inline v16f v16_div(v16f va, v16f vd) {
    return va * v16_rcp(vd);
}

static inline v16f v16_sqrt(v16f vx) {
    return (v16f)_mm512_sqrt_ps((__m512)vx);
}

static inline v16f v16_sqrt_nonneg(v16f vx) {
    return v16_sqrt(v16_max(vx, v16_set1(0.0f)));
}

static inline v16f v16_rsqrt_pos(v16f vx) {
    __m512 x  = (__m512)vx;
    __m512 y  = _mm512_rsqrt14_ps(x);
    __m512 xy = _mm512_mul_ps(x, y);
    __m512 e  = _mm512_fnmadd_ps(xy, y, _mm512_set1_ps(1.0f));
    __m512 yh = _mm512_mul_ps(y, _mm512_set1_ps(0.5f));
    return (v16f)_mm512_fmadd_ps(yh, e, y);
}

static inline void v16_sqrt_rsqrt_pos(v16f vx, v16f * restrict sq_out, v16f * restrict rsq_out) {
    v16f rsq = v16_rsqrt_pos(vx);
    *rsq_out = rsq;
    *sq_out  = vx * rsq;
}

/*
 * Table-free 16-wide fp32 exp(x), <= 1 ULP across [-87.0f, +88.0f].
 * Uses exact 16-bit Cody-Waite ln2_hi + ln2_lo + degree-6 Estrin FMA + vscalefps.
 */
static inline v16f v16_exp(v16f vx) {
    __m512 x = _mm512_min_ps(_mm512_set1_ps(88.0f),
                             _mm512_max_ps(_mm512_set1_ps(-87.0f), (__m512)vx));
    const __m512 inv_ln2 = _mm512_set1_ps(1.4426950408889634f);
    const __m512 ln2_hi  = _mm512_set1_ps(0.693145751953125f);
    const __m512 ln2_lo  = _mm512_set1_ps(1.4286067653301870e-06f);

    __m512 n  = _mm512_roundscale_ps(_mm512_mul_ps(x, inv_ln2),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r  = _mm512_fnmadd_ps(n, ln2_hi, x);
    r         = _mm512_fnmadd_ps(n, ln2_lo, r);
    __m512 r2 = _mm512_mul_ps(r, r);
    __m512 r4 = _mm512_mul_ps(r2, r2);

    __m512 p01 = _mm512_add_ps(_mm512_set1_ps(1.0f), r);
    __m512 p23 = _mm512_fmadd_ps(r, _mm512_set1_ps(1.0f / 6.0f),   _mm512_set1_ps(0.5f));
    __m512 p45 = _mm512_fmadd_ps(r, _mm512_set1_ps(1.0f / 120.0f), _mm512_set1_ps(1.0f / 24.0f));
    __m512 p46 = _mm512_fmadd_ps(r2, _mm512_set1_ps(1.0f / 720.0f), p45);
    __m512 poly = _mm512_fmadd_ps(r4, p46, _mm512_fmadd_ps(r2, p23, p01));
    return (v16f)_mm512_scalef_ps(poly, n);
}

static inline v16f v16_exp_clamped(v16f x, float lo, float hi) {
    return v16_exp(v16_min(v16_max(x, v16_set1(lo)), v16_set1(hi)));
}

/* Cancellation-free exp(clamp(x, lo, hi)) - 1 for diode/tunneling currents */
static inline v16f v16_expm1_clamped(v16f vx, float lo, float hi) {
    v16f x = v16_min(v16_max(vx, v16_set1(lo)), v16_set1(hi));
    __mmask16 m_sm = v16_lt(v16_abs(x), v16_set1(1.0e-2f));
    v16f sm = x * (v16_set1(1.0f) + x * (v16_set1(0.5f) + x * v16_set1(1.0f / 6.0f)));
    if (m_sm == 0xFFFFu)
        return sm;
    return v16_sel(m_sm, sm, v16_exp(x) - v16_set1(1.0f));
}

/*
 * Table-free 16-wide fp32 log(x), <= 1 ULP for x in [1e-37f, 3e38f].
 * Uses vgetexpps + vgetmantps([0.75, 1.5)) + Padé/atanh u = (m-1)/(m+1) (|u| <= 0.2).
 */
static inline v16f v16_log(v16f vx) {
    __m512 x = (__m512)vx;
    __m512 e = _mm512_getexp_ps(x);
    __m512 m = _mm512_getmant_ps(x, _MM_MANT_NORM_p75_1p5, _MM_MANT_SIGN_zero);
    __mmask16 m_lt1 = _mm512_cmp_ps_mask(m, _mm512_set1_ps(1.0f), _CMP_LT_OQ);
    e = _mm512_mask_add_ps(e, m_lt1, e, _mm512_set1_ps(1.0f));

    __m512 u  = (__m512)v16_div((v16f)_mm512_sub_ps(m, _mm512_set1_ps(1.0f)),
                                (v16f)_mm512_add_ps(m, _mm512_set1_ps(1.0f)));
    __m512 u2 = _mm512_mul_ps(u, u);
    __m512 u4 = _mm512_mul_ps(u2, u2);
    __m512 p79  = _mm512_fmadd_ps(u2, _mm512_set1_ps(2.0f / 9.0f), _mm512_set1_ps(2.0f / 7.0f));
    __m512 p35  = _mm512_fmadd_ps(u2, _mm512_set1_ps(2.0f / 5.0f), _mm512_set1_ps(2.0f / 3.0f));
    __m512 poly = _mm512_fmadd_ps(u4, p79, p35);
    __m512 ln_m = _mm512_fmadd_ps(_mm512_mul_ps(u, u2), poly, _mm512_add_ps(u, u));

    const __m512 ln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 ln2_lo = _mm512_set1_ps(1.4286067653301870e-06f);
    return (v16f)_mm512_add_ps(_mm512_fmadd_ps(e, ln2_hi, ln_m), _mm512_mul_ps(e, ln2_lo));
}

static inline v16f v16_log_pos(v16f x) {
    return v16_log(v16_max(x, v16_set1(B4F_POS_FLOOR)));
}

/*
 * Cancellation-free log(1 + ex) for ex >= 0 in fp32:
 * preserves full 24-bit relative accuracy across subthreshold (1e-16 <= ex <= 1e-2)
 * where 1.0f + ex would otherwise lose mantissa bits or round to 1.0f!
 */
static inline v16f v16_log1p_pos(v16f ex) {
    __mmask16 m_sm = v16_lt(ex, v16_set1(4.0e-3f));
    v16f sm = ex * (v16_set1(1.0f) - ex * (v16_set1(0.5f) - ex * v16_set1(1.0f / 3.0f)));
    if (m_sm == 0xFFFFu)
        return sm;
    v16f u = v16_set1(1.0f) + ex;
    v16f lg = v16_log_pos(u) - v16_div((u - v16_set1(1.0f)) - ex, u);
    return v16_sel(m_sm, sm, lg);
}

static inline void
v16_trap_tunnel_term(__mmask16 mask, v16f vj, v16f vt, v16f invNvtm, v16f revSat,
                     v16f *g_io, v16f *c_io)
{
    const v16f z0 = v16_set1(0.0f);
    const v16f one = v16_set1(1.0f);
    const v16f exp_th = v16_set1(B4F_EXP_THRESHOLD);
    const v16f nexp_th = v16_set1(-B4F_EXP_THRESHOLD);
    const v16f max_exp = v16_set1(B4F_MAX_EXP);
    const v16f min_exp = v16_set1(B4F_MIN_EXP);

    v16f diff = vt - vj;
    __mmask16 m_small = v16_lt(diff, vt * v16_set1(1.0e-3f));
    v16f T9_reg = v16_rcp(v16_sel(m_small, one, diff));
    v16f T0_sm  = -vj * invNvtm * v16_set1(1.0e3f);
    v16f T0_reg = -vj * invNvtm * vt * T9_reg;
    v16f T0     = v16_sel(m_small, T0_sm, T0_reg);

    __mmask16 m_zero = v16_eq(vj, z0);
    __mmask16 m_hi   = v16_gt(T0, exp_th);
    __mmask16 m_lo   = v16_lt(T0, nexp_th);
    __mmask16 m_mid  = (~m_hi) & (~m_lo) & mask;
    __mmask16 m_exp  = m_mid & (~m_zero);

    v16f Bm1 = v16_sel(m_zero, z0, v16_sel(m_hi, max_exp * (one + T0 - exp_th) - one, min_exp - one));
    v16f C   = v16_sel(m_zero, one, v16_sel(m_hi, max_exp, z0));
    if (m_exp) {
        v16f em1 = v16_expm1_clamped(T0, -B4F_EXP_THRESHOLD, B4F_EXP_THRESHOLD);
        Bm1 = v16_sel(m_exp, em1, Bm1);
        C   = v16_sel(m_exp, em1 + one, C);
    }

    v16f dT0_sm  = invNvtm * v16_set1(1.0e3f);
    v16f dT0_reg = vt * invNvtm * (T9_reg + vj * T9_reg * T9_reg);
    v16f dB_dVb  = C * v16_sel(m_small, dT0_sm, dT0_reg);

    *g_io = v16_sel(mask, *g_io + revSat * dB_dVb, *g_io);
    *c_io = v16_sel(mask, *c_io - revSat * Bm1, *c_io);
}

static inline void
v16_poly_depletion(v16f phi_vfb, v16f invPolyT1, __mmask16 m_ngate_valid,
                   v16f Vgs, v16f *Vgs_eff, v16f *dVgs_eff_dVg)
{
    __mmask16 m = m_ngate_valid & v16_gt(Vgs, phi_vfb);
    if (!m) {
        *Vgs_eff = Vgs;
        *dVgs_eff_dVg = v16_set1(1.0f);
        return;
    }
    const v16f one = v16_set1(1.0f);
    v16f two_T8 = v16_set1(2.0f) * v16_max(Vgs - phi_vfb, v16_set1(0.0f));
    v16f T4 = v16_sqrt(one + two_T8 * invPolyT1);
    v16f T4_p1 = T4 + one;
    v16f inv_T4_p1 = v16_rcp(T4 * T4_p1);
    v16f invT4 = T4_p1 * inv_T4_p1;
    v16f T2 = (two_T8 * T4) * inv_T4_p1;
    v16f T3 = v16_set1(0.5f) * T2 * T2 * invPolyT1;
    v16f T7 = v16_set1(1.07f) - T3;
    v16f T6, invT6;
    v16_sqrt_rsqrt_pos(T7 * T7 + v16_set1(0.224f), &T6, &invT6);
    v16f T5 = v16_set1(1.12f) - v16_set1(0.5f) * (T7 + T6);
    v16f eff = Vgs - T5;
    v16f deff = one - v16_set1(0.5f) * (one - invT4) * (one + T7 * invT6);
    *Vgs_eff = v16_sel(m, eff, Vgs);
    *dVgs_eff_dVg = v16_sel(m, deff, one);
}

/*
 * 64B-aligned 8-lane fp32 parameter block half (exact field-for-field v8f mirror
 * of BSIM4Avx512Block's B4_NUM_PARAM_V8 vectors + 47 masks + 5 summary flags).
 * Any two 8-lane blocks (hf0, hf1) pair dynamically into 16-lane __m512 vectors!
 */
typedef struct __attribute__((aligned(64))) {
    v8f type;
    v8f m;
    v8f vfb_plus_phi;
    v8f vfbzb;
    v8f vbsc;
    v8f phi;
    v8f sqrtPhi;
    v8f vtm;
    v8f inv_vtm;
    v8f invCoxe;
    v8f coxp;
    v8f invToxe;
    v8f inv_tox_ctm;
    v8f inv_2e8_toxp;
    v8f link_ctm;
    v8f leff;
    v8f invLeff;
    v8f weff;
    v8f CoxWL_ov_coxe;
    v8f drainCond;
    v8f sourceCond;
    v8f ados1p9;
    v8f bdos0p7;

    /* Diode */
    v8f invNvtms;
    v8f invNvtmd;
    v8f SourceSatCurrent;
    v8f DrainSatCurrent;
    v8f vjsmFwd;
    v8f vjdmFwd;
    v8f IVjsmFwd;
    v8f IVjdmFwd;

    /* Vth / SCE / DIBL / n / Pocket */
    v8f xdep0OverSqrtPhi;
    v8f inv_xdep0OverSqrtPhi;
    v8f factor1;
    v8f dvt0_V0;
    v8f dvt1_leff;
    v8f dvt2;
    v8f dvt0w_V0;
    v8f dvt1w_weff_leff;
    v8f dvt2w;
    v8f k1ox;
    v8f inv_k1ox;
    v8f k1ox_lpeb;
    v8f k2ox_m_k3b;
    v8f vth_const_T1;
    v8f vth_vb_coeff;
    v8f eta0;
    v8f etab;
    v8f theta0vb0;
    v8f nfactor_epssi;
    v8f cit;
    v8f cdsc;
    v8f dvtp0;
    v8f dvtp1;

    /* Poly depletion / Vgsteff */
    v8f invPolyT1;
    v8f mstar;
    v8f voffcbn;
    v8f coxe_ov_cdep0;

    /* Weff / Rds / Abulk */
    v8f dwg;
    v8f dwb;
    v8f prwg;
    v8f prwb;
    v8f rds0_half;
    v8f rdswmin;
    v8f xj;
    v8f a0;
    v8f b0_ov_wb1;
    v8f ags_a0;
    v8f keta;
    v8f abulkCVfactor;

    /* Mobility / Saturation / CLM / DIBL / DITS / SCBE / Isub */
    v8f ua;
    v8f ub;
    v8f uc;
    v8f u0temp;
    v8f inv_u0temp;
    v8f vsattemp;
    v8f vsattemp_coxe;
    v8f a2;
    v8f inv_a2;
    v8f delta;
    v8f fprout_sqrtLeff;
    v8f pvag;
    v8f inv_pclm_litl;
    v8f inv_thetaRout;
    v8f inv_pdits;
    v8f pditsl_term;
    v8f pscbe1_litl;
    v8f inv_pscbe2;
    v8f alpha_ov_leff;
    v8f beta0;
    v8f vtfbphi2;

    /* GIDL / GISL */
    v8f inv_3toxe;
    v8f agidl_weffCJ;
    v8f bgidl;
    v8f cgidl;
    v8f egidl;
    v8f agisl_weffCJ;
    v8f bgisl;
    v8f cgisl;
    v8f egisl;

    /* C-V (capMod == 2) & Overlap */
    v8f noff;
    v8f voffcv;
    v8f acde;
    v8f ldeb;
    v8f Den_dp;
    v8f inv_Den_dp;
    v8f T0_dp;
    v8f cgdo_tot;
    v8f cgso_tot;
    v8f cgbo;
    v8f weffCV_cgdl;
    v8f half_ckappad;
    v8f inv_ckappad;
    v8f weffCV_cgsl;
    v8f half_ckappas;
    v8f inv_ckappas;

    /* Junction C-V */
    v8f czbs, czbssw, czbsswg;
    v8f czbd, czbdsw, czbdswg;
    v8f qcoef_bs, qcoef_bssw, qcoef_bsswg;
    v8f qcoef_bd, qcoef_bdsw, qcoef_bdswg;
    v8f invPhiBS, invPhiBSWS, invPhiBSWGS;
    v8f invPhiBD, invPhiBSWD, invPhiBSWGD;
    v8f MJS, MJSWS, MJSWGS;
    v8f MJD, MJSWD, MJSWGD;
    v8f jctS_sum;
    v8f jctD_sum;
    v8f jctS_lin;
    v8f jctD_lin;

    /* Optional non-standard BSIM4 DC parameters */
    v8f nf;
    v8f cdscb;
    v8f cdscd;
    v8f a1;
    v8f lambda;
    v8f litl;
    v8f pdiblb;
    v8f pditsd;
    v8f inv_vtl_tfactor;
    v8f ud;
    v8f toxe;

    /* Merged Trap-Assisted Tunneling */
    v8f invNvtmrs_s, invNvtmrs_d;
    v8f vtss, vtsd;
    v8f SttRevSat_sum, DttRevSat_sum;

    /* Unmerged Trap-Assisted Tunneling tail */
    v8f invNvtmrssw_s, invNvtmrssw_d;
    v8f invNvtmrsswg_s, invNvtmrsswg_d;
    v8f vtssws, vtsswd, vtsswgs, vtsswgd;
    v8f SjctRevSat, DjctRevSat, SswRevSat, DswRevSat, SswgRevSat, DswgRevSat;

    /* 47 contiguous __mmask8 fields */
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
    uint8_t n_active;
    uint8_t is_v6;
    uint8_t has_ud;
    uint8_t xpart_mode;
    uint8_t has_trap_tunnel;
} BSIM4Avx512BlockHalfF32;

typedef struct __attribute__((aligned(64))) {
    float    p[B4_PARAM_PADDED];
    uint64_t mask_bits;
} BSIM4Avx512InstF32;

_Static_assert(offsetof(BSIM4Avx512BlockHalfF32, nf) / sizeof(v8f) == B4_NUM_PARAM_FAST,
               "BSIM4Avx512BlockHalfF32 FAST prefix mismatch");
_Static_assert(offsetof(BSIM4Avx512BlockHalfF32, invNvtmrs_s) / sizeof(v8f) == B4_NUM_PARAM_NO_TT,
               "BSIM4Avx512BlockHalfF32 NO_TT prefix mismatch");
_Static_assert(offsetof(BSIM4Avx512BlockHalfF32, invNvtmrssw_s) / sizeof(v8f) == B4_NUM_PARAM_TT_MERGED,
               "BSIM4Avx512BlockHalfF32 TT_MERGED prefix mismatch");
_Static_assert(offsetof(BSIM4Avx512BlockHalfF32, m_ngate_valid) / sizeof(v8f) == B4_NUM_PARAM_V8,
               "BSIM4Avx512BlockHalfF32 V8 count mismatch");
_Static_assert(offsetof(BSIM4Avx512BlockHalfF32, m_tt_unmerged) -
               offsetof(BSIM4Avx512BlockHalfF32, m_ngate_valid) + 1 == B4_NUM_MASKS,
               "BSIM4Avx512BlockHalfF32 masks mismatch");
_Static_assert(sizeof(BSIM4Avx512BlockHalfF32) % 64 == 0,
               "BSIM4Avx512BlockHalfF32 must be 64B aligned");

static inline void
bsim4_avx512_pack_half_f32(const BSIM4Avx512Block * restrict src,
                           BSIM4Avx512BlockHalfF32 * restrict dst)
{
    const __m512d v_hi = _mm512_set1_pd(1.0e35);
    const __m512d v_lo = _mm512_set1_pd(-1.0e35);
    const v8d *sv = (const v8d *)src;
    v8f *dv = (v8f *)dst;
    for (size_t k = 0; k < B4_NUM_PARAM_V8; k++) {
        __m512d cl = _mm512_min_pd(_mm512_max_pd((__m512d)sv[k], v_lo), v_hi);
        dv[k] = (v8f)_mm512_cvtpd_ps(cl);
    }
    memcpy(&dst->m_ngate_valid, &src->m_ngate_valid, B4_NUM_MASKS + 5u);
}

static inline void
bsim4_avx512_pack_inst_f32(const BSIM4Avx512Inst * restrict src,
                           BSIM4Avx512InstF32 * restrict dst)
{
    const __m512d v_hi = _mm512_set1_pd(1.0e35);
    const __m512d v_lo = _mm512_set1_pd(-1.0e35);
    for (size_t k = 0; k < B4_PARAM_PADDED; k += 8) {
        __m512d cl = _mm512_min_pd(_mm512_max_pd(_mm512_load_pd(&src->p[k]), v_lo), v_hi);
        _mm256_store_ps(&dst->p[k], _mm512_cvtpd_ps(cl));
    }
    dst->mask_bits = src->mask_bits;
}

/* Fast 8x8 fp32 AVX2 transpose: 8 AoS float rows -> 8 SoA v8f columns */
static inline void
b4_transpose_8x8_f32(
    const float * restrict r0, const float * restrict r1,
    const float * restrict r2, const float * restrict r3,
    const float * restrict r4, const float * restrict r5,
    const float * restrict r6, const float * restrict r7,
    v8f * restrict dst)
{
    __m256 a0 = _mm256_load_ps(r0);
    __m256 a1 = _mm256_load_ps(r1);
    __m256 a2 = _mm256_load_ps(r2);
    __m256 a3 = _mm256_load_ps(r3);
    __m256 a4 = _mm256_load_ps(r4);
    __m256 a5 = _mm256_load_ps(r5);
    __m256 a6 = _mm256_load_ps(r6);
    __m256 a7 = _mm256_load_ps(r7);

    __m256 t0 = _mm256_unpacklo_ps(a0, a1);
    __m256 t1 = _mm256_unpackhi_ps(a0, a1);
    __m256 t2 = _mm256_unpacklo_ps(a2, a3);
    __m256 t3 = _mm256_unpackhi_ps(a2, a3);
    __m256 t4 = _mm256_unpacklo_ps(a4, a5);
    __m256 t5 = _mm256_unpackhi_ps(a4, a5);
    __m256 t6 = _mm256_unpacklo_ps(a6, a7);
    __m256 t7 = _mm256_unpackhi_ps(a6, a7);

    __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44);
    __m256 s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44);
    __m256 s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44);
    __m256 s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
    __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44);
    __m256 s7 = _mm256_shuffle_ps(t5, t7, 0xEE);

    dst[0] = (v8f)_mm256_permute2f128_ps(s0, s4, 0x20);
    dst[1] = (v8f)_mm256_permute2f128_ps(s1, s5, 0x20);
    dst[2] = (v8f)_mm256_permute2f128_ps(s2, s6, 0x20);
    dst[3] = (v8f)_mm256_permute2f128_ps(s3, s7, 0x20);
    dst[4] = (v8f)_mm256_permute2f128_ps(s0, s4, 0x31);
    dst[5] = (v8f)_mm256_permute2f128_ps(s1, s5, 0x31);
    dst[6] = (v8f)_mm256_permute2f128_ps(s2, s6, 0x31);
    dst[7] = (v8f)_mm256_permute2f128_ps(s3, s7, 0x31);
}

/* L1D bridge between 16-wide fp32 eval_dc_f32 and eval_cv_f32 (12 ZMMs = 768 B) */
typedef struct __attribute__((aligned(64))) {
    v16f Vbseff;
    v16f dVbseff_dVb;
    v16f dVth_dVd;
    v16f dVth_dVb;
    v16f n;
    v16f dn_dVd;
    v16f dn_dVb;
    v16f Vgs_eff;
    v16f dVgs_eff_dVg;
    v16f Vgst;
    v16f Abulk0;
    v16f dAbulk0_dVb;
    v16f gidl_vgs_eff;
    v16f gidl_dvgs_dvg;
    v16f gisl_vgd_eff;
    v16f gisl_dvgd_dvg;
} BSIM4Avx512IvCvBridge16F32;

#define B16P(field) v16_pair((hf0)->field, (hf1)->field)
#define B16M(field) ((__mmask16)((unsigned int)(hf0)->field | ((unsigned int)(hf1)->field << 8)))

/* Helper: assemble DC matrix/RHS & convTest terms for one 8-lane block in exact fp64 */
static inline void
bsim4_avx512_assemble_dc_half_fp64(
    v8d v_type, v8d vm, v8d v_dcond, v8d v_scond,
    BSIM4Avx512Dyn * restrict dyn,
    v8d vds, v8d vgs, v8d vbs,
    __mmask8 m_fwd,
    v8d cdrain, v8d Gds, v8d Gm, v8d Gmb,
    v8d gbs, v8d cbs, v8d gbd, v8d cbd,
    int has_sub_gidl,
    v8d Isub, v8d Gbg, v8d Gbd, v8d Gbb,
    v8d Igidl, v8d Ggidld, v8d Ggidlg, v8d Ggidlb,
    v8d Igisl, v8d Ggisls, v8d Ggislg, v8d Ggislb)
{
    const v8d z0 = v8_set1(0.0);
    dyn->base_vds = dyn->last_vds = vds;
    dyn->base_vgs = dyn->last_vgs = vgs;
    dyn->base_vbs = dyn->last_vbs = vbs;
    v8d vbd = vbs - vds;
    v8d vgd = vgs - vds;

    v8d ceqjs = (cbs - gbs * vbs) * v_type;
    v8d ceqjd = (cbd - gbd * vbd) * v_type;

    v8d Gm_st   = v8_sel(m_fwd, Gm, -Gm);
    v8d Gmbs_st = v8_sel(m_fwd, Gmb, -Gmb);
    v8d FwdSum  = v8_sel(m_fwd, Gm + Gmb, z0);
    v8d RevSum  = v8_sel(m_fwd, z0, -(Gm_st + Gmbs_st));

    v8d ceqdrn_f = v_type * (cdrain - Gds * vds - Gm * vgs - Gmb * vbs);
    v8d ceqdrn_r = -v_type * (cdrain + Gds * vds - Gm * vgd - Gmb * vbd);
    v8d ceqdrn   = v8_sel(m_fwd, ceqdrn_f, ceqdrn_r);

    if (!has_sub_gidl) {
        dyn->mdc44 = vm * (v_dcond + Gds + gbd + RevSum);
        dyn->mdc46 = vm * Gm_st;
        dyn->mdc47 = vm * (Gds + FwdSum);
        dyn->mdc48 = vm * (gbd - Gmbs_st);
        dyn->mdc51 = vm * (Gds + RevSum);
        dyn->mdc52 = vm * (-Gm_st);
        dyn->mdc53 = vm * (v_scond + Gds + gbs + FwdSum);
        dyn->mdc55 = vm * (gbs + Gmbs_st);
        dyn->mdc58 = vm * (-gbd);
        dyn->mdc59 = z0;
        dyn->mdc60 = vm * (-gbs);
        dyn->mdc61 = vm * (gbd + gbs);

        dyn->mdc_rhsd = vm * (ceqjd - ceqdrn);
        dyn->mdc_rhsb = vm * (-ceqjd - ceqjs);
        dyn->mdc_rhss = vm * (ceqdrn + ceqjs);

        dyn->base_Idtot = dyn->Idtot = v8_sel(m_fwd, cdrain - cbd, cdrain + cbd);
        dyn->cd_g  = Gm;
        dyn->cd_b  = v8_sel(m_fwd, Gmb - gbd, gbd + Gmb);
        dyn->cd_d  = v8_sel(m_fwd, Gds + gbd, -(gbd + Gmb + Gm + Gds));

        dyn->base_Ibtot = dyn->Ibtot = cbs + cbd;
        dyn->cb_g  = z0;
        dyn->cb_b  = gbd + gbs;
        dyn->cb_d  = -gbd;
    } else {
        v8d ceqbd_f = v_type * (Isub + Igidl - (Gbd + Ggidld) * vds - (Gbg + Ggidlg) * vgs - (Gbb + Ggidlb) * vbs);
        v8d ceqbs_f = v_type * (Igisl + Ggisls * vds - Ggislg * vgd - Ggislb * vbd);
        v8d ceqbd_r = v_type * (Igidl - Ggidld * vds - Ggidlg * vgs - Ggidlb * vbs);
        v8d ceqbs_r = v_type * (Isub + Igisl + (Gbd + Ggisls) * vds - (Gbg + Ggislg) * vgd - (Gbb + Ggislb) * vbd);
        v8d ceqbd   = v8_sel(m_fwd, ceqbd_f, ceqbd_r);
        v8d ceqbs   = v8_sel(m_fwd, ceqbs_f, ceqbs_r);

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

        dyn->mdc44 = vm * (v_dcond + Gds + gbd + RevSum + gbdpdp + Ggidld);
        dyn->mdc46 = vm * (Gm_st + gbdpg + Ggidlg);
        dyn->mdc47 = vm * (Gds + FwdSum - gbdpsp + ggidl_sum);
        dyn->mdc48 = vm * (gbd - Gmbs_st - gbdpb - Ggidlb);
        dyn->mdc51 = vm * (Gds + RevSum - gbspdp + ggisl_sum);
        dyn->mdc52 = vm * (-Gm_st + gbspg + Ggislg);
        dyn->mdc53 = vm * (v_scond + Gds + gbs + FwdSum + gbspsp + Ggisls);
        dyn->mdc55 = vm * (gbs + Gmbs_st - gbspb - Ggislb);
        dyn->mdc58 = vm * (-gbd + gbbdp - Ggidld + ggisl_sum);
        dyn->mdc59 = vm * (-Gbg - Ggidlg - Ggislg);
        dyn->mdc60 = vm * (-gbs + gbbsp + ggidl_sum - Ggisls);
        dyn->mdc61 = vm * (gbd + gbs - Gbb - Ggidlb - Ggislb);

        dyn->mdc_rhsd = vm * (ceqjd - ceqbd - ceqdrn);
        dyn->mdc_rhsb = vm * (ceqbd + ceqbs - ceqjd - ceqjs);
        dyn->mdc_rhss = vm * (ceqdrn - ceqbs + ceqjs);

        v8d Ggidls = -ggidl_sum;
        v8d Ggisld = -ggisl_sum;

        v8d id_f = cdrain + Isub - cbd + Igidl;
        v8d id_r = cdrain + cbd - Igidl;
        dyn->base_Idtot = dyn->Idtot = v8_sel(m_fwd, id_f, id_r);
        dyn->cd_g  = v8_sel(m_fwd, Gm + Gbg + Ggidlg, Gm - Ggidlg);
        dyn->cd_b  = v8_sel(m_fwd, Gmb + Gbb + Ggidlb - gbd, gbd + Gmb - Ggidlb);
        dyn->cd_d  = v8_sel(m_fwd, Gds + Gbd + Ggidld + gbd, -(gbd + Gmb + Gm + Gds + Ggidls));

        dyn->base_Ibtot = dyn->Ibtot = cbs + cbd - Igidl - Igisl - Isub;
        dyn->cb_g  = -(Gbg + Ggidlg + Ggislg);
        dyn->cb_b  = gbd + gbs - (Gbb + Ggidlb + Ggislb);
        v8d cbd_f  = -gbd - (Gbd + Ggidld) + Ggislg + Ggislb + Ggisls;
        v8d cbd_r  = -gbd + (Gbb + Ggislb) + (Gbg + Ggislg) + (Gbd + Ggisld - Ggidls);
        dyn->cb_d  = v8_sel(m_fwd, cbd_f, cbd_r);
    }
}

static __attribute__((noinline, optimize("O3,no-gcse"))) void
bsim4_avx512_eval_dc_f32(
    const BSIM4Avx512BlockHalfF32 * restrict hf0,
    const BSIM4Avx512BlockHalfF32 * restrict hf1,
    v8d type0, v8d m0, v8d dcond0, v8d scond0,
    v8d type1, v8d m1, v8d dcond1, v8d scond1,
    BSIM4Avx512Dyn * restrict dyn0,
    BSIM4Avx512Dyn * restrict dyn1,
    BSIM4Avx512IvCvBridge16F32 * restrict br,
    v16f vds, v16f vgs, v16f vbs,
    v8d vds0_d, v8d vgs0_d, v8d vbs0_d,
    v8d vds1_d, v8d vgs1_d, v8d vbs1_d,
    float ckt_gmin_f)
{
    const v16f z0 = v16_set1(0.0f);
    const v16f one = v16_set1(1.0f);
    const v16f half = v16_set1(0.5f);
    const v16f two = v16_set1(2.0f);
    const v16f max_exp = v16_set1(B4F_MAX_EXP);
    const v16f min_exp = v16_set1(B4F_MIN_EXP);
    const v16f exp_th  = v16_set1(B4F_EXP_THRESHOLD);
    const v16f nexp_th = v16_set1(-B4F_EXP_THRESHOLD);
    const v16f epssi   = v16_set1(B4F_EPSSI);

    v16f vbd = vbs - vds;
    v16f vgd = vgs - vds;

    __mmask8 m_fwd0 = v8_ge(vds0_d, v8_set1(0.0));
    __mmask8 m_fwd1 = v8_ge(vds1_d, v8_set1(0.0));
    __mmask16 m_fwd = (__mmask16)((unsigned int)m_fwd0 | ((unsigned int)m_fwd1 << 8));
    v16f Vds = v16_sel(m_fwd, vds, -vds);
    v16f Vbs = v16_sel(m_fwd, vbs, vbd);

    /* 3. Vbseff, Phis, Xdep, Vth */
    v16f b_vbsc = B16P(vbsc);
    v16f b_phi  = B16P(phi);
    v16f Vbseff, dVbseff_dVb;
    {
        v16f T0 = Vbs - b_vbsc - v16_set1(0.001f);
        v16f T1, invT1;
        v16_sqrt_rsqrt_pos(v16_max(T0 * T0 - v16_set1(0.004f) * b_vbsc, v16_set1(B4F_POS_FLOOR)), &T1, &invT1);
        __mmask16 m_ge0 = v16_ge(T0, z0);
        Vbseff = b_vbsc + half * (T0 + T1);
        dVbseff_dVb = half * (one + T0 * invT1);
        if (__builtin_expect(m_ge0 != 0xFFFFu, 0)) {
            v16f T2 = v16_div(v16_set1(-0.002f), T1 - T0);
            Vbseff = v16_sel(m_ge0, Vbseff, b_vbsc * (one + T2));
            dVbseff_dVb = v16_sel(m_ge0, dVbseff_dVb, T2 * b_vbsc * invT1);
        }

        v16f T9 = v16_set1(0.95f) * b_phi;
        T0 = T9 - Vbseff - v16_set1(0.001f);
        v16_sqrt_rsqrt_pos(v16_max(T0 * T0 + v16_set1(0.004f) * T9, v16_set1(B4F_POS_FLOOR)), &T1, &invT1);
        __mmask16 m_ge9 = v16_ge(T0, z0);
        v16f sum9 = T0 + T1;
        if (__builtin_expect(m_ge9 != 0xFFFFu, 0))
            sum9 = v16_sel(m_ge9, sum9, v16_div(v16_set1(0.004f) * T9, T1 - T0));
        Vbseff = T9 - half * sum9;
        dVbseff_dVb = dVbseff_dVb * (half * (one + T0 * invT1));
    }

    v16f Phis = b_phi - Vbseff;
    v16f sqrtPhis, invSqrtPhis;
    v16_sqrt_rsqrt_pos(v16_max(Phis, v16_set1(B4F_POS_FLOOR)), &sqrtPhis, &invSqrtPhis);
    v16f invPhis = invSqrtPhis * invSqrtPhis;
    v16f dsqrtPhis_dVb = v16_set1(-0.5f) * invSqrtPhis;
    v16f Xdep = B16P(xdep0OverSqrtPhi) * sqrtPhis;

    v16f sqrtXdep = v16_sqrt(v16_max(Xdep, v16_set1(B4F_POS_FLOOR)));
    v16f invXdep  = B16P(inv_xdep0OverSqrtPhi) * invSqrtPhis;
    v16f qtr_sqXdep_invPhis = v16_set1(-0.25f) * sqrtXdep * invPhis;
    v16f b_factor1 = B16P(factor1);

    /* lt1 */
    v16f lt1, dlt1_dVb;
    {
        v16f b_dvt2 = B16P(dvt2);
        v16f T0 = b_dvt2 * Vbseff;
        __mmask16 m_ge = v16_ge(T0, v16_set1(-0.5f));
        v16f T1 = one + T0;
        v16f T2 = b_dvt2;
        if (__builtin_expect(m_ge != 0xFFFFu, 0)) {
            v16f T4 = v16_rcp(v16_set1(3.0f) + v16_set1(8.0f) * T0);
            T1 = v16_sel(m_ge, T1, (one + v16_set1(3.0f) * T0) * T4);
            T2 = v16_sel(m_ge, T2, b_dvt2 * T4 * T4);
        }
        lt1 = b_factor1 * sqrtXdep * T1;
        dlt1_dVb = b_factor1 * (qtr_sqXdep_invPhis * T1 + sqrtXdep * T2);
    }

    /* Theta0 (using B4F_SCE_EXP_TH = 18.0f so T4^2 never overflows fp32!) */
    v16f Theta0, dTheta0_dVb;
    {
        v16f inv_lt1 = v16_rcp(lt1);
        v16f T0 = B16P(dvt1_leff) * inv_lt1;
        __mmask16 m_lt = v16_lt(T0, v16_set1(B4F_SCE_EXP_TH));
        v16f th_hi = v16_set1(B4F_SCE_TH_HI);
        if (m_lt) {
            v16f T1 = v16_exp_clamped(T0, -80.0f, B4F_SCE_EXP_TH);
            v16f T2 = T1 - one;
            v16f T4 = T2 * T2 + two * T1 * min_exp;
            v16f invT4 = v16_rcp(T4);
            v16f th = T1 * invT4;
            v16f dT1 = -T0 * T1 * dlt1_dVb * inv_lt1;
            v16f dth = dT1 * (one - T1 * T1) * (invT4 * invT4);
            Theta0 = v16_sel(m_lt, th, th_hi);
            dTheta0_dVb = v16_sel(m_lt, dth, z0);
        } else {
            Theta0 = th_hi;
            dTheta0_dVb = z0;
        }
    }
    v16f b_dvt0_V0 = B16P(dvt0_V0);
    v16f Delt_vth = b_dvt0_V0 * Theta0;
    v16f dDelt_vth_dVb = b_dvt0_V0 * dTheta0_dVb;

    v16f T2_dvt0w = z0, dT2_dvt0w_dVb = z0;
    __mmask16 m_dvt0w = B16M(m_dvt0w);
    if (m_dvt0w) {
        v16f b_dvt2w = B16P(dvt2w);
        v16f T0w = b_dvt2w * Vbseff;
        __mmask16 m_ge = v16_ge(T0w, v16_set1(-0.5f));
        v16f T1w = one + T0w;
        v16f T2w = b_dvt2w;
        if (__builtin_expect(m_ge != 0xFFFFu, 0)) {
            v16f T4w = v16_rcp(v16_set1(3.0f) + v16_set1(8.0f) * T0w);
            T1w = v16_sel(m_ge, T1w, (one + v16_set1(3.0f) * T0w) * T4w);
            T2w = v16_sel(m_ge, T2w, b_dvt2w * T4w * T4w);
        }
        v16f ltw = b_factor1 * sqrtXdep * T1w;
        v16f inv_ltw = v16_rcp(ltw);
        v16f dltw_dVb = b_factor1 * (qtr_sqXdep_invPhis * T1w + sqrtXdep * T2w);
        v16f T0 = B16P(dvt1w_weff_leff) * inv_ltw;
        __mmask16 m_lt = v16_lt(T0, v16_set1(B4F_SCE_EXP_TH)) & m_dvt0w;
        v16f t5_hi = v16_set1(B4F_SCE_TH_HI);
        v16f T5 = t5_hi, dT5_dVb = z0;
        if (m_lt) {
            v16f T1 = v16_exp_clamped(T0, -80.0f, B4F_SCE_EXP_TH);
            v16f T2 = T1 - one;
            v16f T4 = T2 * T2 + two * T1 * min_exp;
            v16f invT4 = v16_rcp(T4);
            v16f dT1 = -T0 * T1 * dltw_dVb * inv_ltw;
            T5 = v16_sel(m_lt, T1 * invT4, t5_hi);
            dT5_dVb = v16_sel(m_lt, dT1 * (one - T1 * T1) * (invT4 * invT4), z0);
        }
        v16f b_dvt0w_V0 = B16P(dvt0w_V0);
        T2_dvt0w = v16_sel(m_dvt0w, b_dvt0w_V0 * T5, z0);
        dT2_dvt0w_dVb = v16_sel(m_dvt0w, b_dvt0w_V0 * dT5_dVb, z0);
    }

    /* DIBL shift */
    v16f b_etab = B16P(etab);
    v16f b_theta0vb0 = B16P(theta0vb0);
    v16f dDIBL_Sft_dVd, DIBL_Sft, T4_dibl;
    {
        v16f T3 = B16P(eta0) + b_etab * Vbseff;
        __mmask16 m_lt = v16_lt(T3, v16_set1(1.0e-4f));
        T4_dibl = one;
        if (__builtin_expect(m_lt != 0, 0)) {
            v16f T9 = v16_rcp(v16_set1(3.0f) - v16_set1(2.0e4f) * T3);
            T3 = v16_sel(m_lt, (v16_set1(2.0e-4f) - T3) * T9, T3);
            T4_dibl = v16_sel(m_lt, T9 * T9, one);
        }
        dDIBL_Sft_dVd = T3 * b_theta0vb0;
        DIBL_Sft = dDIBL_Sft_dVd * Vds;
    }

    v16f b_k1ox_lpeb = B16P(k1ox_lpeb);
    v16f b_vth_vb_coeff = B16P(vth_vb_coeff);
    v16f Vth = B16P(vth_const_T1) + b_k1ox_lpeb * sqrtPhis
             + b_vth_vb_coeff * Vbseff - Delt_vth - T2_dvt0w - DIBL_Sft;
    v16f dVth_dVb = b_k1ox_lpeb * dsqrtPhis_dVb + b_vth_vb_coeff
                  - dDelt_vth_dVb - dT2_dvt0w_dVb
                  - b_etab * Vds * b_theta0vb0 * T4_dibl;
    v16f dVth_dVd = -dDIBL_Sft_dVd;

    /* Subthreshold swing n */
    v16f n, dn_dVb, dn_dVd;
    {
        v16f b_invCoxe = B16P(invCoxe);
        v16f b_cdsc = B16P(cdsc);
        v16f b_cit  = B16P(cit);
        v16f tmp2 = B16P(nfactor_epssi) * invXdep;
        v16f dtmp2_dVb = half * tmp2 * invPhis;
        if (!B16M(m_cdsc_bd)) {
            v16f tmp4 = (tmp2 + b_cdsc * Theta0 + b_cit) * b_invCoxe;
            v16f base_dVb = (dtmp2_dVb + b_cdsc * dTheta0_dVb) * b_invCoxe;
            __mmask16 m_ge = v16_ge(tmp4, v16_set1(-0.5f));
            n = one + tmp4;
            dn_dVb = base_dVb;
            dn_dVd = z0;
            if (__builtin_expect(m_ge != 0xFFFFu, 0)) {
                v16f T0 = v16_rcp(v16_set1(3.0f) + v16_set1(8.0f) * tmp4);
                n = v16_sel(m_ge, n, (one + v16_set1(3.0f) * tmp4) * T0);
                dn_dVb = v16_sel(m_ge, dn_dVb, base_dVb * T0 * T0);
            }
        } else {
            v16f b_cdscb = B16P(cdscb);
            v16f b_cdscd = B16P(cdscd);
            v16f tmp3 = b_cdsc + b_cdscb * Vbseff + b_cdscd * Vds;
            v16f tmp4 = (tmp2 + tmp3 * Theta0 + b_cit) * b_invCoxe;
            v16f base_dVb = (dtmp2_dVb + tmp3 * dTheta0_dVb + b_cdscb * Theta0) * b_invCoxe;
            v16f base_dVd = b_cdscd * Theta0 * b_invCoxe;
            __mmask16 m_ge = v16_ge(tmp4, v16_set1(-0.5f));
            n = one + tmp4;
            dn_dVb = base_dVb;
            dn_dVd = base_dVd;
            if (__builtin_expect(m_ge != 0xFFFFu, 0)) {
                v16f T0 = v16_rcp(v16_set1(3.0f) + v16_set1(8.0f) * tmp4);
                v16f T0sq = T0 * T0;
                n = v16_sel(m_ge, n, (one + v16_set1(3.0f) * tmp4) * T0);
                dn_dVb = v16_sel(m_ge, dn_dVb, base_dVb * T0sq);
                dn_dVd = v16_sel(m_ge, dn_dVd, base_dVd * T0sq);
            }
        }
    }

    v16f b_leff = B16P(leff);
    v16f b_vtm  = B16P(vtm);
    __mmask16 m_dvtp0 = B16M(m_dvtp0);
    if (m_dvtp0) {
        v16f b_dvtp0 = B16P(dvtp0);
        v16f b_dvtp1 = B16P(dvtp1);
        v16f T0 = -b_dvtp1 * Vds;
        __mmask16 m_ge = v16_ge(T0, nexp_th) & m_dvtp0;
        v16f T2 = min_exp, dT2_dVd = z0;
        if (m_ge) {
            v16f ex = v16_exp_clamped(T0, -B4F_EXP_THRESHOLD, 80.0f);
            T2 = v16_sel(m_ge, ex, min_exp);
            dT2_dVd = v16_sel(m_ge, -b_dvtp1 * ex, z0);
        }
        v16f invT3 = v16_rcp(b_leff + b_dvtp0 * (one + T2));
        v16f dT3_dVd = b_dvtp0 * dT2_dVd;
        /* Cancellation-free log(leff / (leff + dvtp0*(1+T2))) = -log1p(dvtp0*(1+T2)/leff) */
        v16f T4 = -b_vtm * v16_log1p_pos(b_dvtp0 * (one + T2) * B16P(invLeff));
        v16f dT4_dVd = -b_vtm * dT3_dVd * invT3;
        v16f dDITS_dVd = dn_dVd * T4 + n * dT4_dVd;
        v16f dDITS_dVb = T4 * dn_dVb;
        Vth      = v16_sel(m_dvtp0, Vth - n * T4, Vth);
        dVth_dVd = v16_sel(m_dvtp0, dVth_dVd - dDITS_dVd, dVth_dVd);
        dVth_dVb = v16_sel(m_dvtp0, dVth_dVb - dDITS_dVb, dVth_dVb);
    }
    if (dyn1 != dyn0)
        v16_split_v8d(Vth, &dyn0->von, &dyn1->von);
    else
        dyn0->von = (v8d)_mm512_cvtps_pd(_mm512_castps512_ps256((__m512)Vth));

    /* 4. Poly Depletion & Vgsteff */
    __mmask16 m_ngate_valid = B16M(m_ngate_valid);
    __mmask16 m_gidl_en     = B16M(m_gidl_en);
    __mmask16 m_gisl_en     = B16M(m_gisl_en);
    v16f Vgs_eff, dVgs_eff_dVg;
    {
        v16f V_pri = v16_sel(m_fwd, vgs, vgd);
        if (!m_ngate_valid) {
            Vgs_eff = V_pri;
            dVgs_eff_dVg = one;
            if (m_gidl_en | m_gisl_en) {
                br->gidl_vgs_eff  = vgs;
                br->gidl_dvgs_dvg = one;
                br->gisl_vgd_eff  = vgd;
                br->gisl_dvgd_dvg = one;
            }
        } else {
            v16f b_vfb_plus_phi = B16P(vfb_plus_phi);
            v16f b_invPolyT1    = B16P(invPolyT1);
            v16_poly_depletion(b_vfb_plus_phi, b_invPolyT1, m_ngate_valid,
                               V_pri, &Vgs_eff, &dVgs_eff_dVg);
            if (m_gidl_en | m_gisl_en) {
                v16f V_sec = v16_sel(m_fwd, vgd, vgs);
                __mmask16 m_sec = m_ngate_valid &
                                  ((m_fwd & m_gisl_en) | ((~m_fwd) & m_gidl_en));
                v16f Vsec_eff, dVsec_dvg;
                v16_poly_depletion(b_vfb_plus_phi, b_invPolyT1, m_sec,
                                   V_sec, &Vsec_eff, &dVsec_dvg);
                br->gidl_vgs_eff  = v16_sel(m_fwd, Vgs_eff, Vsec_eff);
                br->gidl_dvgs_dvg = v16_sel(m_fwd, dVgs_eff_dVg, dVsec_dvg);
                br->gisl_vgd_eff  = v16_sel(m_fwd, Vsec_eff, Vgs_eff);
                br->gisl_dvgd_dvg = v16_sel(m_fwd, dVsec_dvg, dVgs_eff_dVg);
            }
        }
    }

    v16f Vgst = Vgs_eff - Vth;
    v16f inv_n = v16_rcp(n);
    v16f inv_vtm = B16P(inv_vtm);
    v16f inv_nvtm = inv_n * inv_vtm;

    v16f Vgsteff, dVgsteff_dVg, dVgsteff_dVd, dVgsteff_dVb;
    {
        v16f b_mstar = B16P(mstar);
        v16f T1 = b_mstar * Vgst;
        v16f T2 = T1 * inv_nvtm;
        __mmask16 m_hi = v16_gt(T2, exp_th);
        __mmask16 m_lo = v16_lt(T2, nexp_th);
        __mmask16 m_mid = (~m_hi) & (~m_lo);

        v16f t10_base = b_vtm * v16_set1(B4F_LOG1P_MIN_EXP);
        v16f T10   = v16_sel(m_hi, T1, t10_base * n);
        v16f dT10g = v16_sel(m_hi, b_mstar * dVgs_eff_dVg, z0);
        v16f dT10d = v16_sel(m_hi, -dVth_dVd * b_mstar, t10_base * dn_dVd);
        v16f dT10b = v16_sel(m_hi, -dVth_dVb * b_mstar, t10_base * dn_dVb);
        if (m_mid) {
            v16f ex = v16_exp_clamped(T2, -B4F_EXP_THRESHOLD, B4F_EXP_THRESHOLD);
            v16f T3 = b_vtm * v16_log1p_pos(ex);
            v16f dg0 = v16_div(b_mstar * ex, one + ex);
            T10   = v16_sel(m_mid, n * T3, T10);
            dT10b = v16_sel(m_mid, T3 * dn_dVb - dg0 * (dVth_dVb + Vgst * dn_dVb * inv_n), dT10b);
            dT10d = v16_sel(m_mid, T3 * dn_dVd - dg0 * (dVth_dVd + Vgst * dn_dVd * inv_n), dT10d);
            dT10g = v16_sel(m_mid, dg0 * dVgs_eff_dVg, dT10g);
        }

        v16f b_coxe_ov_cdep0 = B16P(coxe_ov_cdep0);
        v16f T1b = B16P(voffcbn) - (one - b_mstar) * Vgst;
        v16f T2b = T1b * inv_nvtm;
        __mmask16 m2_lo = v16_lt(T2b, nexp_th);
        __mmask16 m2_hi = v16_gt(T2b, exp_th);
        __mmask16 m2_mid = (~m2_lo) & (~m2_hi);

        v16f T3_cl = b_coxe_ov_cdep0 * v16_sel(m2_lo, min_exp, max_exp);
        v16f T9   = b_mstar + T3_cl * n;
        v16f dT9g = z0;
        v16f dT9d = dn_dVd * T3_cl;
        v16f dT9b = dn_dVb * T3_cl;
        if (m2_mid) {
            v16f ex = v16_exp_clamped(T2b, -B4F_EXP_THRESHOLD, B4F_EXP_THRESHOLD);
            v16f T4 = b_coxe_ov_cdep0 * ex;
            v16f T5 = T2b * T4;
            v16f dg0 = T4 * (b_mstar - one) * inv_vtm;
            T9   = v16_sel(m2_mid, b_mstar + n * T4, T9);
            dT9b = v16_sel(m2_mid, T4 * dn_dVb - dg0 * dVth_dVb - T5 * dn_dVb, dT9b);
            dT9d = v16_sel(m2_mid, T4 * dn_dVd - dg0 * dVth_dVd - T5 * dn_dVd, dT9d);
            dT9g = v16_sel(m2_mid, dg0 * dVgs_eff_dVg, dT9g);
        }

        v16f invT9 = v16_rcp(T9);
        v16f invT9sq = invT9 * invT9;
        Vgsteff      = T10 * invT9;
        dVgsteff_dVg = (T9 * dT10g - T10 * dT9g) * invT9sq;
        dVgsteff_dVd = (T9 * dT10d - T10 * dT9d) * invT9sq;
        dVgsteff_dVb = (T9 * dT10b - T10 * dT9b) * invT9sq;
    }

    /* 5. Weff, Rds, Abulk */
    v16f T9_phi = sqrtPhis - B16P(sqrtPhi);
    v16f b_dwg = B16P(dwg);
    v16f b_dwb = B16P(dwb);
    v16f Weff = B16P(weff) - two * (b_dwg * Vgsteff + b_dwb * T9_phi);
    v16f dWeff_dVg = -two * b_dwg;
    v16f dWeff_dVb = -two * b_dwb * dsqrtPhis_dVb;
    {
        __mmask16 m_w = v16_lt(Weff, v16_set1(2.0e-8f));
        if (__builtin_expect(m_w != 0, 0)) {
            v16f T0 = v16_rcp(v16_set1(6.0e-8f) - two * Weff);
            v16f T0s = T0 * T0 * v16_set1(4.0e-16f);
            Weff = v16_sel(m_w, v16_set1(2.0e-8f) * (v16_set1(4.0e-8f) - Weff) * T0, Weff);
            dWeff_dVg = v16_sel(m_w, dWeff_dVg * T0s, dWeff_dVg);
            dWeff_dVb = v16_sel(m_w, dWeff_dVb * T0s, dWeff_dVb);
        }
    }

    v16f Rds, dRds_dVg, dRds_dVb;
    {
        v16f b_prwg = B16P(prwg);
        v16f b_prwb = B16P(prwb);
        v16f b_rds0_half = B16P(rds0_half);
        v16f T0 = one + b_prwg * Vgsteff;
        v16f invT0 = v16_rcp(T0);
        v16f dT0_dVg = -b_prwg * invT0 * invT0;
        v16f T1 = b_prwb * T9_phi;
        v16f dT1_dVb = b_prwb * dsqrtPhis_dVb;
        v16f T2 = invT0 + T1;
        v16f sq_rds, inv_sq_rds;
        v16_sqrt_rsqrt_pos(T2 * T2 + v16_set1(0.01f), &sq_rds, &inv_sq_rds);
        v16f T3 = T2 + sq_rds;
        if (__builtin_expect(v16_lt(T2, z0) != 0, 0))
            T3 = v16_sel(v16_lt(T2, z0), v16_div(v16_set1(0.01f), sq_rds - T2), T3);
        v16f dT3_base = one + T2 * inv_sq_rds;
        Rds = B16P(rdswmin) + T3 * b_rds0_half;
        dRds_dVg = b_rds0_half * dT3_base * dT0_dVg;
        dRds_dVb = b_rds0_half * dT3_base * dT1_dVb;
    }

    v16f Abulk0, dAbulk0_dVb, Abulk, dAbulk_dVg, dAbulk_dVb;
    {
        v16f T9 = half * b_k1ox_lpeb * invSqrtPhis;
        v16f T1 = T9 + B16P(k2ox_m_k3b);
        v16f dT1_dVb = -T9 * invSqrtPhis * dsqrtPhis_dVb;

        v16f T9x = v16_sqrt_nonneg(B16P(xj) * Xdep);
        v16f inv_tmp1 = v16_rcp(b_leff + two * T9x);
        v16f T5 = b_leff * inv_tmp1;
        v16f tmp2 = B16P(a0) * T5;
        v16f T2 = tmp2 + B16P(b0_ov_wb1);
        v16f dT2_dVb = half * T9x * inv_tmp1 * invPhis;
        v16f T7 = T5 * T5 * T5;

        Abulk0 = one + T1 * T2;
        dAbulk0_dVb = T1 * tmp2 * dT2_dVb + T2 * dT1_dVb;

        v16f T8 = B16P(ags_a0) * T7;
        dAbulk_dVg = -T1 * T8;
        Abulk = Abulk0 + dAbulk_dVg * Vgsteff;
        dAbulk_dVb = dAbulk0_dVb - T8 * Vgsteff * (dT1_dVb + v16_set1(3.0f) * T1 * dT2_dVb);

        __mmask16 m_a0 = v16_lt(Abulk0, v16_set1(0.1f));
        if (__builtin_expect(m_a0 != 0, 0)) {
            v16f Ta = v16_rcp(v16_set1(3.0f) - v16_set1(20.0f) * Abulk0);
            Abulk0 = v16_sel(m_a0, (v16_set1(0.2f) - Abulk0) * Ta, Abulk0);
            dAbulk0_dVb = v16_sel(m_a0, dAbulk0_dVb * Ta * Ta, dAbulk0_dVb);
        }
        __mmask16 m_ab = v16_lt(Abulk, v16_set1(0.1f));
        if (__builtin_expect(m_ab != 0, 0)) {
            v16f Ta = v16_rcp(v16_set1(3.0f) - v16_set1(20.0f) * Abulk);
            v16f Tasq = Ta * Ta;
            Abulk = v16_sel(m_ab, (v16_set1(0.2f) - Abulk) * Ta, Abulk);
            dAbulk_dVb = v16_sel(m_ab, dAbulk_dVb * Tasq, dAbulk_dVb);
            dAbulk_dVg = v16_sel(m_ab, dAbulk_dVg * Tasq, dAbulk_dVg);
        }

        v16f b_keta = B16P(keta);
        v16f Tk = b_keta * Vbseff;
        __mmask16 m_k = v16_ge(Tk, v16_set1(-0.9f));
        v16f T0k = v16_rcp(one + Tk);
        v16f T0 = T0k;
        v16f dT0_dVb = -b_keta * T0k * T0k;
        if (__builtin_expect(m_k != 0xFFFFu, 0)) {
            v16f T1k = v16_rcp(v16_set1(0.8f) + Tk);
            T0 = v16_sel(m_k, T0, (v16_set1(17.0f) + v16_set1(20.0f) * Tk) * T1k);
            dT0_dVb = v16_sel(m_k, dT0_dVb, -b_keta * T1k * T1k);
        }
        dAbulk_dVg = dAbulk_dVg * T0;
        dAbulk_dVb = dAbulk_dVb * T0 + Abulk * dT0_dVb;
        dAbulk0_dVb = dAbulk0_dVb * T0 + Abulk0 * dT0_dVb;
        Abulk = Abulk * T0;
        Abulk0 = Abulk0 * T0;
    }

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

    /* 6. Mobility, EsatL, Vdsat, Vdseff */
    const uint8_t has_ud = (uint8_t)(hf0->has_ud | hf1->has_ud);
    const uint8_t is_v6  = hf0->is_v6;
    v16f ueff, inv_ueff, dueff_dVg, dueff_dVd, dueff_dVb;
    {
        v16f b_invToxe = B16P(invToxe);
        v16f b_ub = B16P(ub);
        v16f b_uc = B16P(uc);
        v16f T0 = Vgsteff + Vth + Vth;
        v16f T2 = B16P(ua) + b_uc * Vbseff;
        v16f T3 = T0 * b_invToxe;
        v16f T5, dDen_dVg, dDen_dVd, dDen_dVb;
        if (!has_ud) {
            T5 = T3 * (T2 + b_ub * T3);
            dDen_dVg = (T2 + two * b_ub * T3) * b_invToxe;
            dDen_dVd = dDen_dVg * two * dVth_dVd;
            dDen_dVb = dDen_dVg * two * dVth_dVb + b_uc * T3;
        } else if (!is_v6) {
            __mmask16 m_t0z = v16_eq(T0, z0);
            v16f T0_safe = v16_sel(m_t0z, one, T0);
            v16f invT3 = v16_rcp(T0_safe * b_invToxe);
            v16f T6 = v16_sel(m_t0z, z0, B16P(ud) * invT3 * invT3 * Vth * Vth);
            T5 = T3 * (T2 + b_ub * T3) + T6;
            v16f T7 = v16_div(-two * T6, T0_safe);
            dDen_dVg = (T2 + two * b_ub * T3) * b_invToxe + T7;
            dDen_dVd = dDen_dVg * two * dVth_dVd;
            dDen_dVb = dDen_dVg * two * dVth_dVb + b_uc * T3;
        } else {
            v16f T12, invT12;
            v16_sqrt_rsqrt_pos(Vth * Vth + v16_set1(0.0001f), &T12, &invT12);
            v16f T9 = v16_rcp(Vgsteff + two * T12);
            v16f T10 = T9 * B16P(toxe);
            v16f T8 = B16P(ud) * T10 * T10 * Vth;
            v16f T6 = T8 * Vth;
            T5 = T3 * (T2 + b_ub * T3) + T6;
            v16f T7 = -two * T6 * T9;
            v16f T11 = T7 * Vth * invT12;
            v16f base_g = (T2 + two * b_ub * T3) * b_invToxe;
            v16f T13 = two * (base_g + T11 + T8);
            dDen_dVd = T13 * dVth_dVd;
            dDen_dVb = T13 * dVth_dVb + b_uc * T3;
            dDen_dVg = base_g + T7;
        }

        __mmask16 m_den = v16_ge(T5, v16_set1(-0.8f));
        v16f Denomi = one + T5;
        if (__builtin_expect(m_den != 0xFFFFu, 0)) {
            v16f T9 = v16_rcp(v16_set1(7.0f) + v16_set1(10.0f) * T5);
            Denomi = v16_sel(m_den, Denomi, (v16_set1(0.6f) + T5) * T9);
            v16f T9sq = T9 * T9;
            dDen_dVg = v16_sel(m_den, dDen_dVg, dDen_dVg * T9sq);
            dDen_dVd = v16_sel(m_den, dDen_dVd, dDen_dVd * T9sq);
            dDen_dVb = v16_sel(m_den, dDen_dVb, dDen_dVb * T9sq);
        }

        v16f invDen = v16_rcp(Denomi);
        ueff = B16P(u0temp) * invDen;
        inv_ueff = Denomi * B16P(inv_u0temp);
        v16f m_u_inv = -ueff * invDen;
        dueff_dVg = m_u_inv * dDen_dVg;
        dueff_dVd = m_u_inv * dDen_dVd;
        dueff_dVb = m_u_inv * dDen_dVb;
    }

    v16f WVCox = Weff * B16P(vsattemp_coxe);
    v16f WVCoxRds = WVCox * Rds;

    v16f Esat = two * B16P(vsattemp) * inv_ueff;
    v16f EsatL = Esat * b_leff;
    v16f T0_es = -EsatL * inv_ueff;
    v16f dEsatL_dVg = T0_es * dueff_dVg;
    v16f dEsatL_dVd = T0_es * dueff_dVd;
    v16f dEsatL_dVb = T0_es * dueff_dVb;

    v16f Lambda = B16P(a2), dLambda_dVg = z0, invLam = B16P(inv_a2);
    if (B16M(m_has_a1)) {
        v16f b_a1 = B16P(a1);
        v16f b_a2 = Lambda;
        __mmask16 m_pos = v16_gt(b_a1, z0);
        __mmask16 m_neg = v16_lt(b_a1, z0);
        if (m_pos) {
            v16f T0 = one - b_a2;
            v16f T1 = T0 - b_a1 * Vgsteff - v16_set1(0.0001f);
            v16f T2, invT2;
            v16_sqrt_rsqrt_pos(v16_max(T1 * T1 + v16_set1(0.0004f) * T0, v16_set1(B4F_POS_FLOOR)), &T2, &invT2);
            Lambda = v16_sel(m_pos, b_a2 + T0 - half * (T1 + T2), Lambda);
            dLambda_dVg = v16_sel(m_pos, half * b_a1 * (one + T1 * invT2), dLambda_dVg);
        }
        if (m_neg) {
            v16f T1 = b_a2 + b_a1 * Vgsteff - v16_set1(0.0001f);
            v16f T2, invT2;
            v16_sqrt_rsqrt_pos(v16_max(T1 * T1 + v16_set1(0.0004f) * b_a2, v16_set1(B4F_POS_FLOOR)), &T2, &invT2);
            Lambda = v16_sel(m_neg, half * (T1 + T2), Lambda);
            dLambda_dVg = v16_sel(m_neg, half * b_a1 * (one + T1 * invT2), dLambda_dVg);
        }
        invLam = v16_rcp(Lambda);
    }

    v16f Vgst2Vtm = Vgsteff + two * b_vtm;
    v16f invVgst2Vtm = v16_rcp(Vgst2Vtm);
    v16f tmp2_rw = z0, tmp3_rw = z0;
    __mmask16 m_rds_pos = v16_gt(Rds, z0);
    if (m_rds_pos) {
        v16f invWeff = v16_rcp(Weff);
        v16f invRds_safe = v16_sel(m_rds_pos, v16_rcp(v16_sel(m_rds_pos, Rds, one)), z0);
        tmp2_rw = dRds_dVg * invRds_safe + dWeff_dVg * invWeff;
        tmp3_rw = dRds_dVb * invRds_safe + dWeff_dVb * invWeff;
    }

    v16f Vdsat, dVdsat_dVg, dVdsat_dVd, dVdsat_dVb, tmp1_lam;
    {
        __mmask16 m_simple = v16_eq(Rds, z0) & v16_eq(Lambda, one);
        if (m_simple == 0xFFFFu) {
            v16f T0 = v16_rcp(Abulk * EsatL + Vgst2Vtm);
            tmp1_lam = z0;
            v16f T1 = T0 * T0;
            v16f T2 = Vgst2Vtm * T0;
            v16f T3 = EsatL * Vgst2Vtm;
            Vdsat = T3 * T0;
            v16f dT0_dVg = -(Abulk * dEsatL_dVg + EsatL * dAbulk_dVg + one) * T1;
            v16f dT0_dVd = -(Abulk * dEsatL_dVd) * T1;
            v16f dT0_dVb = -(Abulk * dEsatL_dVb + dAbulk_dVb * EsatL) * T1;
            dVdsat_dVg = T3 * dT0_dVg + T2 * dEsatL_dVg + EsatL * T0;
            dVdsat_dVd = T3 * dT0_dVd + T2 * dEsatL_dVd;
            dVdsat_dVb = T3 * dT0_dVb + T2 * dEsatL_dVb;
        } else {
            v16f twoInvLamM1 = two * invLam - one;
            v16f invLamM1 = invLam - one;
            tmp1_lam = dLambda_dVg * invLam * invLam;
            v16f T9 = Abulk * WVCoxRds;
            v16f T8 = Abulk * T9;
            v16f T7 = Vgst2Vtm * T9;
            v16f T6 = Vgst2Vtm * WVCoxRds;
            v16f T0 = two * Abulk * (T9 - one + invLam);
            v16f dT0_dVg = two * (T8 * tmp2_rw - Abulk * tmp1_lam + (two * T9 + invLamM1) * dAbulk_dVg);
            v16f dT0_dVb = two * (T9 * two * dAbulk_dVb + T8 * tmp3_rw + invLamM1 * dAbulk_dVb);
            v16f T1 = Vgst2Vtm * twoInvLamM1 + Abulk * EsatL + v16_set1(3.0f) * T7;
            v16f dT1_dVg = twoInvLamM1 - two * Vgst2Vtm * tmp1_lam
                         + Abulk * dEsatL_dVg + EsatL * dAbulk_dVg
                         + v16_set1(3.0f) * (T9 + T7 * tmp2_rw + T6 * dAbulk_dVg);
            v16f dT1_dVb = Abulk * dEsatL_dVb + EsatL * dAbulk_dVb
                         + v16_set1(3.0f) * (T6 * dAbulk_dVb + T7 * tmp3_rw);
            v16f dT1_dVd = Abulk * dEsatL_dVd;
            v16f T2 = Vgst2Vtm * (EsatL + two * T6);
            v16f dT2_dVg = EsatL + Vgst2Vtm * dEsatL_dVg + T6 * (v16_set1(4.0f) + two * Vgst2Vtm * tmp2_rw);
            v16f dT2_dVb = Vgst2Vtm * (dEsatL_dVb + two * T6 * tmp3_rw);
            v16f dT2_dVd = Vgst2Vtm * dEsatL_dVd;
            v16f T3, invT3;
            v16_sqrt_rsqrt_pos(v16_max(T1 * T1 - two * T0 * T2, v16_set1(B4F_POS_FLOOR)), &T3, &invT3);
            /* Rationalized Vdsat = 2*T2 / (T1 + T3) avoids T1 - T3 cancellation in fp32! */
            Vdsat = v16_div(two * T2, T1 + T3);
            v16f invT0 = v16_rcp(v16_sel(m_simple, one, T0));
            /* Algebraically rewritten derivative avoids (dT1 - T1*dT1/T3) cancellation too:
             * dVdsat = ((dT2 * (T1 - T3) + T2 * dT1 * (-1 + ...) -> exact rationalized:
             * T3 * dVdsat = dT2 - Vdsat * dT1 + 0.5 * Vdsat^2 * dT0! */
            v16f halfVdsat2 = half * Vdsat * Vdsat;
            dVdsat_dVg = (dT2_dVg - Vdsat * dT1_dVg + halfVdsat2 * dT0_dVg) * invT3;
            dVdsat_dVb = (dT2_dVb - Vdsat * dT1_dVb + halfVdsat2 * dT0_dVb) * invT3;
            dVdsat_dVd = (dT2_dVd - Vdsat * dT1_dVd) * invT3;
            (void)invT0;
            if (m_simple) {
                v16f sT0 = v16_rcp(Abulk * EsatL + Vgst2Vtm);
                v16f sT1 = sT0 * sT0;
                v16f sT2 = Vgst2Vtm * sT0;
                v16f sT3 = EsatL * Vgst2Vtm;
                v16f sdT0g = -(Abulk * dEsatL_dVg + EsatL * dAbulk_dVg + one) * sT1;
                v16f sdT0d = -(Abulk * dEsatL_dVd) * sT1;
                v16f sdT0b = -(Abulk * dEsatL_dVb + dAbulk_dVb * EsatL) * sT1;
                Vdsat      = v16_sel(m_simple, sT3 * sT0, Vdsat);
                dVdsat_dVg = v16_sel(m_simple, sT3 * sdT0g + sT2 * dEsatL_dVg + EsatL * sT0, dVdsat_dVg);
                dVdsat_dVd = v16_sel(m_simple, sT3 * sdT0d + sT2 * dEsatL_dVd, dVdsat_dVd);
                dVdsat_dVb = v16_sel(m_simple, sT3 * sdT0b + sT2 * dEsatL_dVb, dVdsat_dVb);
                tmp1_lam   = v16_sel(m_simple, z0, tmp1_lam);
            }
        }
    }

    /* Vdseff */
    v16f Vdseff, dVdseff_dVg, dVdseff_dVd, dVdseff_dVb;
    {
        v16f b_delta = B16P(delta);
        v16f T1 = Vdsat - Vds - b_delta;
        v16f dT1_dVg = dVdsat_dVg;
        v16f dT1_dVd = dVdsat_dVd - one;
        v16f dT1_dVb = dVdsat_dVb;
        v16f T2, invT2;
        v16_sqrt_rsqrt_pos(v16_max(T1 * T1 + v16_set1(4.0f) * b_delta * Vdsat, v16_set1(B4F_POS_FLOOR)), &T2, &invT2);
        v16f T0 = T1 * invT2;
        v16f T9 = two * b_delta;
        v16f T3 = T9 * invT2;
        v16f dT2_dVg = T0 * dT1_dVg + T3 * dVdsat_dVg;
        v16f dT2_dVd = T0 * dT1_dVd + T3 * dVdsat_dVd;
        v16f dT2_dVb = T0 * dT1_dVb + T3 * dVdsat_dVb;

        __mmask16 m_ge = v16_ge(T1, z0);
        Vdseff      = Vdsat - half * (T1 + T2);
        dVdseff_dVg = dVdsat_dVg - half * (dT1_dVg + dT2_dVg);
        dVdseff_dVd = dVdsat_dVd - half * (dT1_dVd + dT2_dVd);
        dVdseff_dVb = dVdsat_dVb - half * (dT1_dVb + dT2_dVb);

        if (m_ge != 0xFFFFu) {
            v16f inv_diff = v16_rcp(T2 - T1);
            v16f T4 = T9 * inv_diff;
            v16f T5 = one - T4;
            v16f T6 = Vdsat * T4 * inv_diff;
            Vdseff      = v16_sel(m_ge, Vdseff, Vdsat * T5);
            dVdseff_dVg = v16_sel(m_ge, dVdseff_dVg, dVdsat_dVg * T5 + T6 * (dT2_dVg - dT1_dVg));
            dVdseff_dVd = v16_sel(m_ge, dVdseff_dVd, dVdsat_dVd * T5 + T6 * (dT2_dVd - dT1_dVd));
            dVdseff_dVb = v16_sel(m_ge, dVdseff_dVb, dVdsat_dVb * T5 + T6 * (dT2_dVb - dT1_dVb));
        }

        __mmask16 m_vds0 = v16_eq(Vds, z0);
        Vdseff      = v16_sel(m_vds0, z0, Vdseff);
        dVdseff_dVg = v16_sel(m_vds0, z0, dVdseff_dVg);
        dVdseff_dVb = v16_sel(m_vds0, z0, dVdseff_dVb);
        Vdseff      = v16_min(Vdseff, Vds);
    }
    v16f diffVds = Vds - Vdseff;

    v16f b_invLeff = B16P(invLeff);
    __mmask16 m_lambda = B16M(m_lambda);
    if (m_lambda) {
        v16f invT1 = b_invLeff * inv_ueff;
        v16f T2 = B16P(lambda) * invT1;
        v16f T3 = -T2 * inv_ueff;
        v16f dT2_dVd = T3 * dueff_dVd;
        v16f dT2_dVg = T3 * dueff_dVg;
        v16f dT2_dVb = T3 * dueff_dVb;
        v16f litl_safe = v16_sel(m_lambda, B16P(litl), one);
        v16f T5 = v16_rcp(Esat * litl_safe);
        v16f T4 = -T5 * v16_rcp(EsatL);
        v16f dT5_dVg = dEsatL_dVg * T4;
        v16f dT5_dVd = dEsatL_dVd * T4;
        v16f dT5_dVb = dEsatL_dVb * T4;
        v16f T6 = one + diffVds * T5;
        v16f dT6_dVg = dT5_dVg * diffVds - dVdseff_dVg * T5;
        v16f dT6_dVd = dT5_dVd * diffVds + (one - dVdseff_dVd) * T5;
        v16f dT6_dVb = dT5_dVb * diffVds - dVdseff_dVb * T5;
        v16f T7 = two * v16_rcp(T6 * T6 + one);
        v16f T8 = one - T7;
        v16f T9 = T6 * T7 * T7;
        v16f T10 = one + T2 * T8;
        __mmask16 m_eq1 = v16_eq(T10, one);
        v16f dT10_dVg = v16_sel(m_eq1, z0, dT2_dVg * T8 + T2 * T9 * dT6_dVg);
        v16f dT10_dVd = v16_sel(m_eq1, z0, dT2_dVd * T8 + T2 * T9 * dT6_dVd);
        v16f dT10_dVb = v16_sel(m_eq1, z0, dT2_dVb * T8 + T2 * T9 * dT6_dVb);
        dEsatL_dVg = v16_sel(m_lambda, dEsatL_dVg * T10 + EsatL * dT10_dVg, dEsatL_dVg);
        dEsatL_dVd = v16_sel(m_lambda, dEsatL_dVd * T10 + EsatL * dT10_dVd, dEsatL_dVd);
        dEsatL_dVb = v16_sel(m_lambda, dEsatL_dVb * T10 + EsatL * dT10_dVb, dEsatL_dVb);
        EsatL      = v16_sel(m_lambda, EsatL * T10, EsatL);
        if (is_v6)
            Esat = v16_sel(m_lambda, EsatL * b_invLeff, Esat);
    }

    /* 7. Vasat, Idl, CLM, DIBL, DITS, SCBE, Isub, Ids, Fsevl */
    v16f Vasat, dVasat_dVg, dVasat_dVb, dVasat_dVd;
    {
        v16f tmp4 = one - half * Abulk * Vdsat * invVgst2Vtm;
        v16f T9 = WVCoxRds * Vgsteff;
        v16f T8 = T9 * invVgst2Vtm;
        v16f T0 = EsatL + Vdsat + two * T9 * tmp4;
        v16f T7 = two * WVCoxRds * tmp4;
        v16f dT0_dVg = dEsatL_dVg + dVdsat_dVg + T7 * (one + tmp2_rw * Vgsteff)
                     - T8 * (Abulk * dVdsat_dVg - Abulk * Vdsat * invVgst2Vtm + Vdsat * dAbulk_dVg);
        v16f dT0_dVb = dEsatL_dVb + dVdsat_dVb + T7 * tmp3_rw * Vgsteff
                     - T8 * (dAbulk_dVb * Vdsat + Abulk * dVdsat_dVb);
        v16f dT0_dVd = dEsatL_dVd + dVdsat_dVd - T8 * Abulk * dVdsat_dVd;
        v16f T9b = WVCoxRds * Abulk;
        v16f T1 = two * invLam - one + T9b;
        v16f dT1_dVg = -two * tmp1_lam + WVCoxRds * (Abulk * tmp2_rw + dAbulk_dVg);
        v16f dT1_dVb = dAbulk_dVb * WVCoxRds + T9b * tmp3_rw;
        v16f invT1 = v16_rcp(T1);
        Vasat = T0 * invT1;
        dVasat_dVg = (dT0_dVg - Vasat * dT1_dVg) * invT1;
        dVasat_dVb = (dT0_dVb - Vasat * dT1_dVb) * invT1;
        dVasat_dVd = dT0_dVd * invT1;
    }

    v16f invEsatL = v16_rcp(EsatL);
    v16f CoxeffWovL, Idl, dIdl_dVg, dIdl_dVd, dIdl_dVb;
    {
        v16f b_inv_2e8_toxp = B16P(inv_2e8_toxp);
        v16f b_bdos0p7      = B16P(bdos0p7);
        v16f b_coxp         = B16P(coxp);
        v16f T0 = (Vgsteff + B16P(vtfbphi2)) * b_inv_2e8_toxp;
        v16f tmp3 = v16_exp(b_bdos0p7 * v16_log_pos(T0));
        v16f invT1 = v16_rcp(one + tmp3);
        v16f T2 = v16_div(b_bdos0p7 * tmp3, T0);
        v16f Tcen = B16P(ados1p9) * invT1;
        v16f dTcen_dVg = -Tcen * T2 * b_inv_2e8_toxp * invT1;
        v16f Coxeff = v16_div(epssi * b_coxp, epssi + b_coxp * Tcen);
        v16f dCoxeff_dVg = -Coxeff * Coxeff * dTcen_dVg * v16_set1(B4F_INV_EPSSI);
        CoxeffWovL = Coxeff * Weff * b_invLeff;
        v16f beta = ueff * CoxeffWovL;
        v16f T3 = ueff * b_invLeff;
        v16f dbeta_dVg = CoxeffWovL * dueff_dVg + T3 * (Weff * dCoxeff_dVg + Coxeff * dWeff_dVg);
        v16f dbeta_dVd = CoxeffWovL * dueff_dVd;
        v16f dbeta_dVb = CoxeffWovL * dueff_dVb + T3 * Coxeff * dWeff_dVb;

        v16f T0a = one - half * Vdseff * Abulk * invVgst2Vtm;
        v16f dT0a_dVg = -half * (Abulk * dVdseff_dVg - Abulk * Vdseff * invVgst2Vtm + Vdseff * dAbulk_dVg) * invVgst2Vtm;
        v16f dT0a_dVd = -half * Abulk * dVdseff_dVd * invVgst2Vtm;
        v16f dT0a_dVb = -half * (Abulk * dVdseff_dVb + dAbulk_dVb * Vdseff) * invVgst2Vtm;

        v16f fgche1 = Vgsteff * T0a;
        v16f dfgche1_dVg = Vgsteff * dT0a_dVg + T0a;
        v16f dfgche1_dVd = Vgsteff * dT0a_dVd;
        v16f dfgche1_dVb = Vgsteff * dT0a_dVb;

        v16f T9 = Vdseff * invEsatL;
        v16f fgche2 = one + T9;
        v16f invFg2 = v16_rcp(fgche2);
        v16f dfgche2_dVg = (dVdseff_dVg - T9 * dEsatL_dVg) * invEsatL;
        v16f dfgche2_dVd = (dVdseff_dVd - T9 * dEsatL_dVd) * invEsatL;
        v16f dfgche2_dVb = (dVdseff_dVb - T9 * dEsatL_dVb) * invEsatL;

        v16f gche = beta * fgche1 * invFg2;
        v16f dgche_dVg = (beta * dfgche1_dVg + fgche1 * dbeta_dVg - gche * dfgche2_dVg) * invFg2;
        v16f dgche_dVd = (beta * dfgche1_dVd + fgche1 * dbeta_dVd - gche * dfgche2_dVd) * invFg2;
        v16f dgche_dVb = (beta * dfgche1_dVb + fgche1 * dbeta_dVb - gche * dfgche2_dVb) * invFg2;

        v16f T0g = one + gche * Rds;
        v16f invT0g = v16_rcp(T0g);
        Idl = gche * invT0g;
        v16f T1g = (one - Idl * Rds) * invT0g;
        v16f T2g = Idl * Idl;
        dIdl_dVg = T1g * dgche_dVg - T2g * dRds_dVg;
        dIdl_dVd = T1g * dgche_dVd;
        dIdl_dVb = T1g * dgche_dVb - T2g * dRds_dVb;
    }

    v16f FP = one, invFP = one, dFP_dVg = z0;
    __mmask16 m_fprout = B16M(m_fprout);
    if (m_fprout) {
        v16f T9 = B16P(fprout_sqrtLeff) * invVgst2Vtm;
        v16f fp = v16_rcp(one + T9);
        FP = v16_sel(m_fprout, fp, one);
        invFP = v16_sel(m_fprout, one + T9, one);
        dFP_dVg = v16_sel(m_fprout, fp * fp * T9 * invVgst2Vtm, z0);
    }

    v16f PvagTerm = one, dPvagTerm_dVg = z0, dPvagTerm_dVb = z0, dPvagTerm_dVd = z0;
    __mmask16 m_pvag = B16M(m_pvag);
    if (m_pvag) {
        v16f T8 = B16P(pvag) * invEsatL;
        v16f T9 = T8 * Vgsteff;
        __mmask16 m_gt = v16_gt(T9, v16_set1(-0.9f));
        PvagTerm = one + T9;
        v16f scale_d = one;
        if (__builtin_expect(m_gt != 0xFFFFu, 0)) {
            v16f T4 = v16_rcp(v16_set1(17.0f) + v16_set1(20.0f) * T9);
            PvagTerm = v16_sel(m_gt, PvagTerm, (v16_set1(0.8f) + T9) * T4);
            scale_d = v16_sel(m_gt, one, T4 * T4);
        }
        dPvagTerm_dVg = T8 * (one - Vgsteff * dEsatL_dVg * invEsatL) * scale_d;
        v16f f_bd = -T9 * invEsatL * scale_d;
        dPvagTerm_dVb = f_bd * dEsatL_dVb;
        dPvagTerm_dVd = f_bd * dEsatL_dVd;
    }

    v16f Cclm = max_exp, dCclm_dVg = z0, dCclm_dVb = z0, dCclm_dVd = z0;
    v16f VACLM = max_exp, dVACLM_dVg = z0, dVACLM_dVb = z0, dVACLM_dVd = z0;
    {
        __mmask16 m_clm = B16M(m_pclm) & v16_gt(diffVds, v16_set1(1.0e-10f));
        if (m_clm) {
            v16f T0 = one + Rds * Idl;
            v16f dT0_dVg = dRds_dVg * Idl + Rds * dIdl_dVg;
            v16f dT0_dVd = Rds * dIdl_dVd;
            v16f dT0_dVb = dRds_dVb * Idl + Rds * dIdl_dVb;
            v16f invEsat = (m_lambda && !is_v6) ? v16_rcp(Esat) : (b_leff * invEsatL);
            v16f T2 = Vdsat * invEsat;
            v16f T1 = b_leff + T2;
            v16f dT1_dVg = (dVdsat_dVg - T2 * dEsatL_dVg * b_invLeff) * invEsat;
            v16f dT1_dVd = (dVdsat_dVd - T2 * dEsatL_dVd * b_invLeff) * invEsat;
            v16f dT1_dVb = (dVdsat_dVb - T2 * dEsatL_dVb * b_invLeff) * invEsat;
            v16f cc = FP * PvagTerm * (T0 * T1) * B16P(inv_pclm_litl);
            v16f invT0 = v16_rcp(T0), invT1 = v16_rcp(T1);
            v16f dcc_g, dcc_b, dcc_d;
            if (m_pvag) {
                v16f invPv = v16_rcp(PvagTerm);
                dcc_g = cc * (dFP_dVg * invFP + dPvagTerm_dVg * invPv + dT0_dVg * invT0 + dT1_dVg * invT1);
                dcc_b = cc * (dPvagTerm_dVb * invPv + dT0_dVb * invT0 + dT1_dVb * invT1);
                dcc_d = cc * (dPvagTerm_dVd * invPv + dT0_dVd * invT0 + dT1_dVd * invT1);
            } else {
                dcc_g = cc * (dFP_dVg * invFP + dT0_dVg * invT0 + dT1_dVg * invT1);
                dcc_b = cc * (dT0_dVb * invT0 + dT1_dVb * invT1);
                dcc_d = cc * (dT0_dVd * invT0 + dT1_dVd * invT1);
            }
            Cclm = v16_sel(m_clm, cc, max_exp);
            dCclm_dVg = v16_sel(m_clm, dcc_g, z0);
            dCclm_dVb = v16_sel(m_clm, dcc_b, z0);
            dCclm_dVd = v16_sel(m_clm, dcc_d, z0);
            VACLM = v16_sel(m_clm, cc * diffVds, max_exp);
            dVACLM_dVg = v16_sel(m_clm, dcc_g * diffVds - dVdseff_dVg * cc, z0);
            dVACLM_dVb = v16_sel(m_clm, dcc_b * diffVds - dVdseff_dVb * cc, z0);
            dVACLM_dVd = v16_sel(m_clm, dcc_d * diffVds + (one - dVdseff_dVd) * cc, z0);
        }
    }

    v16f Idsa = Idl, dIdsa_dVg = dIdl_dVg, dIdsa_dVd = dIdl_dVd, dIdsa_dVb = dIdl_dVb;
    __mmask16 m_thetaRout = B16M(m_thetaRout);
    if (m_thetaRout) {
        v16f b_inv_thetaRout = B16P(inv_thetaRout);
        v16f T8 = Abulk * Vdsat;
        v16f T0 = Vgst2Vtm * T8;
        v16f dT0_dVg = Vgst2Vtm * Abulk * dVdsat_dVg + T8 + Vgst2Vtm * Vdsat * dAbulk_dVg;
        v16f dT0_dVb = Vgst2Vtm * (dAbulk_dVb * Vdsat + Abulk * dVdsat_dVb);
        v16f dT0_dVd = Vgst2Vtm * Abulk * dVdsat_dVd;
        v16f T1 = Vgst2Vtm + T8;
        v16f dT1_dVg = one + Abulk * dVdsat_dVg + Vdsat * dAbulk_dVg;
        v16f dT1_dVb = Abulk * dVdsat_dVb + dAbulk_dVb * Vdsat;
        v16f dT1_dVd = Abulk * dVdsat_dVd;
        v16f invT1 = v16_rcp(T1);
        v16f invT1sq = invT1 * invT1;
        /* Cancellation-free Vgst2Vtm - Vgst2Vtm*T8/(Vgst2Vtm + T8) == Vgst2Vtm^2 / T1 */
        v16f va = (Vgst2Vtm * Vgst2Vtm * invT1) * b_inv_thetaRout;
        v16f dva_g = (one - dT0_dVg * invT1 + T0 * dT1_dVg * invT1sq) * b_inv_thetaRout;
        v16f dva_b = (-dT0_dVb * invT1 + T0 * dT1_dVb * invT1sq) * b_inv_thetaRout;
        v16f dva_d = (-dT0_dVd * invT1 + T0 * dT1_dVd * invT1sq) * b_inv_thetaRout;

        if (B16M(m_pdiblb)) {
            v16f b_pdiblb = B16P(pdiblb);
            v16f T7 = b_pdiblb * Vbseff;
            __mmask16 m_ge = v16_ge(T7, v16_set1(-0.9f));
            v16f T3_p = v16_rcp(one + T7);
            v16f T3 = T3_p;
            v16f va_p = va * T3_p;
            v16f dvab = (dva_b - va_p * b_pdiblb) * T3_p;
            if (__builtin_expect(m_ge != 0xFFFFu, 0)) {
                v16f T4_n = v16_rcp(v16_set1(0.8f) + T7);
                v16f T3_n = (v16_set1(17.0f) + v16_set1(20.0f) * T7) * T4_n;
                T3 = v16_sel(m_ge, T3_p, T3_n);
                dvab = v16_sel(m_ge, dvab, dva_b * T3_n - va * b_pdiblb * T4_n * T4_n);
            }
            va = va * T3;
            dva_g = dva_g * T3;
            dva_d = dva_d * T3;
            dva_b = dvab;
        }

        if (m_pvag) {
            dva_g = dva_g * PvagTerm + va * dPvagTerm_dVg;
            dva_b = dva_b * PvagTerm + va * dPvagTerm_dVb;
            dva_d = dva_d * PvagTerm + va * dPvagTerm_dVd;
            va = va * PvagTerm;
        }

        v16f VADIBL      = v16_sel(m_thetaRout, va, max_exp);
        v16f dVADIBL_dVg = v16_sel(m_thetaRout, dva_g, z0);
        v16f dVADIBL_dVb = v16_sel(m_thetaRout, dva_b, z0);
        v16f dVADIBL_dVd = v16_sel(m_thetaRout, dva_d, z0);

        v16f invVADIBL = v16_rcp(VADIBL);
        v16f T9_dibl = diffVds * invVADIBL;
        v16f T0_dibl = one + T9_dibl;
        Idsa = Idl * T0_dibl;
        dIdsa_dVg = T0_dibl * dIdl_dVg - Idl * (dVdseff_dVg + T9_dibl * dVADIBL_dVg) * invVADIBL;
        dIdsa_dVd = T0_dibl * dIdl_dVd + Idl * (one - dVdseff_dVd - T9_dibl * dVADIBL_dVd) * invVADIBL;
        dIdsa_dVb = T0_dibl * dIdl_dVb - Idl * (dVdseff_dVb + T9_dibl * dVADIBL_dVb) * invVADIBL;
    }

    v16f Va = Vasat + VACLM;
    v16f dVa_dVg = dVasat_dVg + dVACLM_dVg;
    v16f dVa_dVb = dVasat_dVb + dVACLM_dVb;
    v16f dVa_dVd = dVasat_dVd + dVACLM_dVd;

    __mmask16 m_pdits = B16M(m_pdits);
    if (m_pdits) {
        v16f T1 = one, dT1_dVd = z0;
        if (B16M(m_pditsd)) {
            v16f b_pditsd = B16P(pditsd);
            v16f T0 = b_pditsd * Vds;
            __mmask16 m_le = v16_le(T0, exp_th) & m_pdits;
            T1 = max_exp;
            if (m_le) {
                v16f ex = v16_exp_clamped(T0, -80.0f, B4F_EXP_THRESHOLD);
                T1 = v16_sel(m_le, ex, max_exp);
                dT1_dVd = v16_sel(m_le, ex * b_pditsd, z0);
            }
        }
        v16f b_pditsl_term = B16P(pditsl_term);
        v16f b_inv_pdits   = B16P(inv_pdits);
        v16f vd0 = (one + b_pditsl_term * T1) * b_inv_pdits;
        v16f VADITS      = v16_sel(m_pdits, vd0 * FP, max_exp);
        v16f dVADITS_dVg = v16_sel(m_pdits, vd0 * dFP_dVg, z0);
        v16f dVADITS_dVd = v16_sel(m_pdits, FP * b_pditsl_term * dT1_dVd * b_inv_pdits, z0);

        v16f invVADITS = v16_rcp(VADITS);
        v16f T9 = diffVds * invVADITS;
        v16f T0 = one + T9;
        dIdsa_dVg = T0 * dIdsa_dVg - Idsa * (dVdseff_dVg + T9 * dVADITS_dVg) * invVADITS;
        dIdsa_dVd = T0 * dIdsa_dVd + Idsa * (one - dVdseff_dVd - T9 * dVADITS_dVd) * invVADITS;
        dIdsa_dVb = T0 * dIdsa_dVb - Idsa * dVdseff_dVb * invVADITS;
        Idsa = Idsa * T0;
    }

    /* Add CLM (separate v16_rcp(Va) & v16_rcp(Cclm) + log1p(VACLM / Vasat)!) */
    {
        v16f invVasat = v16_rcp(Vasat);
        v16f T0 = v16_log1p_pos(VACLM * invVasat);
        v16f invVa   = v16_rcp(Va);
        v16f invCclm = v16_rcp(Cclm);
        v16f dT0_dVg = dVa_dVg * invVa - dVasat_dVg * invVasat;
        v16f dT0_dVb = dVa_dVb * invVa - dVasat_dVb * invVasat;
        v16f dT0_dVd = dVa_dVd * invVa - dVasat_dVd * invVasat;
        v16f T1 = T0 * invCclm;
        v16f T9 = one + T1;
        v16f dT9_dVg = (dT0_dVg - T1 * dCclm_dVg) * invCclm;
        v16f dT9_dVb = (dT0_dVb - T1 * dCclm_dVb) * invCclm;
        v16f dT9_dVd = (dT0_dVd - T1 * dCclm_dVd) * invCclm;
        dIdsa_dVg = dIdsa_dVg * T9 + Idsa * dT9_dVg;
        dIdsa_dVb = dIdsa_dVb * T9 + Idsa * dT9_dVb;
        dIdsa_dVd = dIdsa_dVd * T9 + Idsa * dT9_dVd;
        Idsa = Idsa * T9;
    }

    __mmask16 m_isub = B16M(m_isub);
    v16f Isub = z0, Gbg = z0, Gbd = z0, Gbb = z0;
    if (m_isub) {
        v16f b_beta0 = B16P(beta0);
        v16f b_alpha = B16P(alpha_ov_leff);
        v16f thr = b_beta0 * v16_set1(1.0f / B4F_EXP_THRESHOLD);
        __mmask16 m_exp = m_isub & v16_gt(diffVds, thr);
        v16f T3_lo = b_alpha * min_exp;
        v16f T1 = T3_lo * diffVds;
        v16f dT1_dVg = -T3_lo * dVdseff_dVg;
        v16f dT1_dVd = T3_lo * (one - dVdseff_dVd);
        v16f dT1_dVb = -T3_lo * dVdseff_dVb;
        if (m_exp) {
            v16f diff_safe = v16_max(diffVds, v16_set1(B4F_POS_FLOOR));
            v16f inv_diff  = v16_rcp(diff_safe);
            v16f T0 = -b_beta0 * inv_diff;
            v16f T1e = b_alpha * diff_safe * v16_exp_clamped(T0, -B4F_EXP_THRESHOLD, 0.0f);
            v16f T3e = T1e * inv_diff * (T0 - one);
            T1      = v16_sel(m_exp, T1e, T1);
            dT1_dVg = v16_sel(m_exp, T3e * dVdseff_dVg, dT1_dVg);
            dT1_dVd = v16_sel(m_exp, T3e * (dVdseff_dVd - one), dT1_dVd);
            dT1_dVb = v16_sel(m_exp, T3e * dVdseff_dVb, dT1_dVb);
        }
        v16f T4 = Idsa * Vdseff;
        v16f gbg0 = T1 * (dIdsa_dVg * Vdseff + Idsa * dVdseff_dVg) + T4 * dT1_dVg;
        v16f gbd0 = T1 * (dIdsa_dVd * Vdseff + Idsa * dVdseff_dVd) + T4 * dT1_dVd;
        v16f gbb0 = T1 * (dIdsa_dVb * Vdseff + Idsa * dVdseff_dVb) + T4 * dT1_dVb;
        gbd0 = gbd0 + gbg0 * dVgsteff_dVd;
        gbb0 = (gbb0 + gbg0 * dVgsteff_dVb) * dVbseff_dVb;
        gbg0 = gbg0 * dVgsteff_dVg;
        Isub = v16_sel(m_isub, T1 * T4, z0);
        Gbg  = v16_sel(m_isub, gbg0, z0);
        Gbd  = v16_sel(m_isub, gbd0, z0);
        Gbb  = v16_sel(m_isub, gbb0, z0);
    }

    v16f Ids, Gm, Gds, Gmb, cdrain;
    {
        v16f gm0 = dIdsa_dVg, gds0 = dIdsa_dVd, gmb0 = dIdsa_dVb;
        Ids = Idsa;
        __mmask16 m_pscbe = B16M(m_pscbe);
        if (m_pscbe) {
            v16f b_pscbe1 = B16P(pscbe1_litl);
            v16f b_inv_p2 = B16P(inv_pscbe2);
            v16f scbe_hi = max_exp * b_leff * b_inv_p2;
            v16f thr = b_pscbe1 * v16_set1(1.0f / B4F_EXP_THRESHOLD);
            __mmask16 m_act = m_pscbe & v16_gt(diffVds, thr);
            v16f VASCBE = v16_sel(m_pscbe, scbe_hi, max_exp);
            v16f dVASCBE_dVg = z0, dVASCBE_dVd = z0, dVASCBE_dVb = z0;
            if (m_act) {
                v16f inv_diff = v16_rcp(v16_max(diffVds, v16_set1(B4F_POS_FLOOR)));
                v16f T0 = b_pscbe1 * inv_diff;
                v16f vs = b_leff * v16_exp_clamped(T0, -80.0f, B4F_EXP_THRESHOLD) * b_inv_p2;
                v16f T1 = T0 * vs * inv_diff;
                VASCBE      = v16_sel(m_act, vs, VASCBE);
                dVASCBE_dVg = v16_sel(m_act, T1 * dVdseff_dVg, z0);
                dVASCBE_dVd = v16_sel(m_act, -T1 * (one - dVdseff_dVd), z0);
                dVASCBE_dVb = v16_sel(m_act, T1 * dVdseff_dVb, z0);
            }
            v16f invVASCBE = v16_rcp(VASCBE);
            v16f T9 = diffVds * invVASCBE;
            v16f T0 = one + T9;
            Ids  = Idsa * T0;
            gm0  = T0 * dIdsa_dVg - Idsa * (dVdseff_dVg + T9 * dVASCBE_dVg) * invVASCBE;
            gds0 = T0 * dIdsa_dVd + Idsa * (one - dVdseff_dVd - T9 * dVASCBE_dVd) * invVASCBE;
            gmb0 = T0 * dIdsa_dVb - Idsa * (dVdseff_dVb + T9 * dVASCBE_dVb) * invVASCBE;
        }

        v16f tmp1 = gds0 + gm0 * dVgsteff_dVd;
        v16f tmp2 = gmb0 + gm0 * dVgsteff_dVb;
        Gm  = (Ids * dVdseff_dVg + Vdseff * gm0) * dVgsteff_dVg;
        Gds = Ids * (dVdseff_dVd + dVdseff_dVg * dVgsteff_dVd) + Vdseff * tmp1;
        Gmb = (Ids * (dVdseff_dVb + dVdseff_dVg * dVgsteff_dVb) + Vdseff * tmp2) * dVbseff_dVb;
        cdrain = Ids * Vdseff;
    }

    __mmask16 m_vtl = B16M(m_vtl);
    if (m_vtl) {
        v16f T12 = v16_div(b_invLeff, CoxeffWovL);
        v16f invVgsteff = v16_rcp(v16_max(Vgsteff, v16_set1(1.0e-33f)));
        v16f vs = (cdrain * T12) * invVgsteff;
        v16f dvs_dVg = (Gm  * T12 - vs * dVgsteff_dVg) * invVgsteff;
        v16f dvs_dVd = (Gds * T12 - vs * dVgsteff_dVd) * invVgsteff;
        v16f dvs_dVb = (Gmb * T12 - vs * dVgsteff_dVb) * invVgsteff;
        v16f T1 = v16_min(vs * B16P(inv_vtl_tfactor), v16_set1(1.0e5f));
        __mmask16 m_act = m_vtl & v16_gt(T1, z0);
        if (m_act) {
            v16f s2 = T1 * T1;
            v16f s6 = s2 * s2 * s2;
            v16f T2 = one + s6;
            v16f vs_safe = v16_sel(m_act, vs, one);
            v16f T3 = v16_div(s6 * v16_set1(6.0f), vs_safe);
            v16f Fsevl = v16_exp(v16_set1(-1.0f / 6.0f) * v16_log1p_pos(s6));
            v16f T4 = v16_div(v16_set1(-1.0f / 6.0f) * Fsevl, T2);
            Gm     = v16_sel(m_act, Gm * Fsevl + cdrain * T4 * T3 * dvs_dVg, Gm);
            Gmb    = v16_sel(m_act, Gmb * Fsevl + cdrain * T4 * T3 * dvs_dVb, Gmb);
            Gds    = v16_sel(m_act, Gds * Fsevl + cdrain * T4 * T3 * dvs_dVd, Gds);
            cdrain = v16_sel(m_act, cdrain * Fsevl, cdrain);
        }
    }

    /* 8. Source/Drain Diodes, Trap-Tunneling, GIDL & GISL */
    const v16f gmin = v16_set1(ckt_gmin_f);
    v16f gbs, cbs, gbd, cbd;
    {
        v16f b_invNvtms = B16P(invNvtms);
        v16f b_srcSat   = B16P(SourceSatCurrent);
        v16f b_vjsmFwd  = B16P(vjsmFwd);
        v16f b_IVjsmFwd = B16P(IVjsmFwd);
        __mmask16 m_src_pos = B16M(m_src_sat_pos);
        v16f T2 = vbs * b_invNvtms;
        __mmask16 m_low = v16_lt(T2, nexp_th);
        __mmask16 m_mid = (~m_low) & v16_le(vbs, b_vjsmFwd) & m_src_pos;
        __mmask16 m_exp = m_mid & (~v16_eq(vbs, z0));
        v16f em1 = z0;
        if (m_exp)
            em1 = v16_sel(m_exp, v16_expm1_clamped(T2, -B4F_EXP_THRESHOLD, 80.0f), z0);
        v16f g_mid = b_srcSat * (one + em1) * b_invNvtms + gmin;
        v16f c_mid = b_srcSat * em1 + gmin * vbs;
        v16f T0h   = b_IVjsmFwd * b_invNvtms;
        v16f g_hi  = T0h + gmin;
        v16f c_hi  = b_IVjsmFwd - b_srcSat + T0h * (vbs - b_vjsmFwd) + gmin * vbs;
        v16f c_low = b_srcSat * (min_exp - one) + gmin * vbs;
        gbs = v16_sel(m_low, gmin, v16_sel(m_mid, g_mid, g_hi));
        cbs = v16_sel(m_low, c_low, v16_sel(m_mid, c_mid, c_hi));
        gbs = v16_sel(m_src_pos, gbs, gmin);
        cbs = v16_sel(m_src_pos, cbs, gmin * vbs);
    }
    {
        v16f b_invNvtmd = B16P(invNvtmd);
        v16f b_drnSat   = B16P(DrainSatCurrent);
        v16f b_vjdmFwd  = B16P(vjdmFwd);
        v16f b_IVjdmFwd = B16P(IVjdmFwd);
        __mmask16 m_drn_pos = B16M(m_drn_sat_pos);
        v16f T2 = vbd * b_invNvtmd;
        __mmask16 m_low = v16_lt(T2, nexp_th);
        __mmask16 m_mid = (~m_low) & v16_le(vbd, b_vjdmFwd) & m_drn_pos;
        __mmask16 m_exp = m_mid & (~v16_eq(vbd, z0));
        v16f em1 = z0;
        if (m_exp)
            em1 = v16_sel(m_exp, v16_expm1_clamped(T2, -B4F_EXP_THRESHOLD, 80.0f), z0);
        v16f g_mid = b_drnSat * (one + em1) * b_invNvtmd + gmin;
        v16f c_mid = b_drnSat * em1 + gmin * vbd;
        v16f T0h   = b_IVjdmFwd * b_invNvtmd;
        v16f g_hi  = T0h + gmin;
        v16f c_hi  = b_IVjdmFwd - b_drnSat + T0h * (vbd - b_vjdmFwd) + gmin * vbd;
        v16f c_low = b_drnSat * (min_exp - one) + gmin * vbd;
        gbd = v16_sel(m_low, gmin, v16_sel(m_mid, g_mid, g_hi));
        cbd = v16_sel(m_low, c_low, v16_sel(m_mid, c_mid, c_hi));
        gbd = v16_sel(m_drn_pos, gbd, gmin);
        cbd = v16_sel(m_drn_pos, cbd, gmin * vbd);
    }

    if (hf0->has_trap_tunnel | hf1->has_trap_tunnel) {
        if (!B16M(m_tt_unmerged)) {
            __mmask16 ms_all = B16M(m_tt_s) | B16M(m_tt_ssw) | B16M(m_tt_sswg);
            __mmask16 md_all = B16M(m_tt_d) | B16M(m_tt_dsw) | B16M(m_tt_dswg);
            if (ms_all)
                v16_trap_tunnel_term(ms_all, vbs, B16P(vtss), B16P(invNvtmrs_s), B16P(SttRevSat_sum), &gbs, &cbs);
            if (md_all)
                v16_trap_tunnel_term(md_all, vbd, B16P(vtsd), B16P(invNvtmrs_d), B16P(DttRevSat_sum), &gbd, &cbd);
        } else {
            if (B16M(m_tt_s))
                v16_trap_tunnel_term(B16M(m_tt_s), vbs, B16P(vtss), B16P(invNvtmrs_s), B16P(SjctRevSat), &gbs, &cbs);
            if (B16M(m_tt_d))
                v16_trap_tunnel_term(B16M(m_tt_d), vbd, B16P(vtsd), B16P(invNvtmrs_d), B16P(DjctRevSat), &gbd, &cbd);
            if (B16M(m_tt_ssw))
                v16_trap_tunnel_term(B16M(m_tt_ssw), vbs, B16P(vtssws), B16P(invNvtmrssw_s), B16P(SswRevSat), &gbs, &cbs);
            if (B16M(m_tt_dsw))
                v16_trap_tunnel_term(B16M(m_tt_dsw), vbd, B16P(vtsswd), B16P(invNvtmrssw_d), B16P(DswRevSat), &gbd, &cbd);
            if (B16M(m_tt_sswg))
                v16_trap_tunnel_term(B16M(m_tt_sswg), vbs, B16P(vtsswgs), B16P(invNvtmrsswg_s), B16P(SswgRevSat), &gbs, &cbs);
            if (B16M(m_tt_dswg))
                v16_trap_tunnel_term(B16M(m_tt_dswg), vbd, B16P(vtsswgd), B16P(invNvtmrsswg_d), B16P(DswgRevSat), &gbd, &cbd);
        }
    }

    v16f Igidl = z0, Ggidld = z0, Ggidlg = z0, Ggidlb = z0;
    if (m_gidl_en) {
        v16f b_inv3t = B16P(inv_3toxe);
        v16f T1 = (vds - br->gidl_vgs_eff - B16P(egidl)) * b_inv3t;
        __mmask16 m_act = m_gidl_en & v16_gt(T1, z0) & v16_le(vbd, z0);
        if (m_act) {
            v16f T1s = v16_max(T1, v16_set1(B4F_POS_FLOOR));
            v16f invT1s = v16_rcp(T1s);
            v16f dT1_dVd = b_inv3t;
            v16f dT1_dVg = -br->gidl_dvgs_dvg * dT1_dVd;
            v16f T2 = B16P(bgidl) * invT1s;
            __mmask16 m_e = m_act & v16_lt(T2, v16_set1(85.0f));
            v16f ig = z0, gd = z0, gg = z0;
            if (m_e) {
                v16f ige = B16P(agidl_weffCJ) * T1s * v16_exp_clamped(-T2, -85.0f, 0.0f);
                v16f T3 = ige * (one + T2) * invT1s;
                ig = v16_sel(m_e, ige, z0);
                gd = v16_sel(m_e, T3 * dT1_dVd, z0);
                gg = v16_sel(m_e, T3 * dT1_dVg, z0);
            }
            v16f b_cgidl = B16P(cgidl);
            v16f T4 = vbd * vbd;
            v16f T5 = -vbd * T4;
            v16f invT6 = v16_rcp(b_cgidl + T5);
            v16f T7 = T5 * invT6;
            v16f T8 = v16_set1(3.0f) * b_cgidl * T4 * invT6 * invT6;
            Ggidld = v16_sel(m_act, gd * T7 + ig * T8, z0);
            Ggidlg = v16_sel(m_act, gg * T7, z0);
            Ggidlb = v16_sel(m_act, -ig * T8, z0);
            Igidl  = v16_sel(m_act, ig * T7, z0);
        }
    }

    v16f Igisl = z0, Ggisls = z0, Ggislg = z0, Ggislb = z0;
    if (m_gisl_en) {
        v16f b_inv3t = B16P(inv_3toxe);
        v16f T1 = (-vds - br->gisl_vgd_eff - B16P(egisl)) * b_inv3t;
        __mmask16 m_act = m_gisl_en & v16_gt(T1, z0) & v16_le(vbs, z0);
        if (m_act) {
            v16f T1s = v16_max(T1, v16_set1(B4F_POS_FLOOR));
            v16f invT1s = v16_rcp(T1s);
            v16f dT1_dVd = b_inv3t;
            v16f dT1_dVg = -br->gisl_dvgd_dvg * dT1_dVd;
            v16f T2 = B16P(bgisl) * invT1s;
            __mmask16 m_e = m_act & v16_lt(T2, v16_set1(85.0f));
            v16f ig = z0, gs = z0, gg = z0;
            if (m_e) {
                v16f ige = B16P(agisl_weffCJ) * T1s * v16_exp_clamped(-T2, -85.0f, 0.0f);
                v16f T3 = ige * (one + T2) * invT1s;
                ig = v16_sel(m_e, ige, z0);
                gs = v16_sel(m_e, T3 * dT1_dVd, z0);
                gg = v16_sel(m_e, T3 * dT1_dVg, z0);
            }
            v16f b_cgisl = B16P(cgisl);
            v16f T4 = vbs * vbs;
            v16f T5 = -vbs * T4;
            v16f invT6 = v16_rcp(b_cgisl + T5);
            v16f T7 = T5 * invT6;
            v16f T8 = v16_set1(3.0f) * b_cgisl * T4 * invT6 * invT6;
            Ggisls = v16_sel(m_act, gs * T7 + ig * T8, z0);
            Ggislg = v16_sel(m_act, gg * T7, z0);
            Ggislb = v16_sel(m_act, -ig * T8, z0);
            Igisl  = v16_sel(m_act, ig * T7, z0);
        }
    }

    if (B16M(m_nf_ne1)) {
        v16f b_nf = B16P(nf);
        cdrain = cdrain * b_nf;
        Gds = Gds * b_nf;
        Gm  = Gm  * b_nf;
        Gmb = Gmb * b_nf;
        if (m_isub) {
            Gbb = Gbb * b_nf; Gbg = Gbg * b_nf; Gbd = Gbd * b_nf; Isub = Isub * b_nf;
        }
        if (m_gidl_en) {
            Igidl = Igidl * b_nf; Ggidld = Ggidld * b_nf; Ggidlg = Ggidlg * b_nf; Ggidlb = Ggidlb * b_nf;
        }
        if (m_gisl_en) {
            Igisl = Igisl * b_nf; Ggisls = Ggisls * b_nf; Ggislg = Ggislg * b_nf; Ggislb = Ggislb * b_nf;
        }
    }

    /* Widen DC currents/conductances to fp64 BEFORE NR RHS linearization! */
    v8d cd0, cd1, gds0_d, gds1_d, gm0_d, gm1_d, gmb0_d, gmb1_d;
    v8d gbs0_d, gbs1_d, cbs0_d, cbs1_d, gbd0_d, gbd1_d, cbd0_d, cbd1_d;
    v16_split_v8d(cdrain, &cd0,    &cd1);
    v16_split_v8d(Gds,    &gds0_d, &gds1_d);
    v16_split_v8d(Gm,     &gm0_d,  &gm1_d);
    v16_split_v8d(Gmb,    &gmb0_d, &gmb1_d);
    v16_split_v8d(gbs,    &gbs0_d, &gbs1_d);
    v16_split_v8d(cbs,    &cbs0_d, &cbs1_d);
    v16_split_v8d(gbd,    &gbd0_d, &gbd1_d);
    v16_split_v8d(cbd,    &cbd0_d, &cbd1_d);

    int has_sub_gidl = ((m_isub | m_gidl_en | m_gisl_en) != 0);
    v8d isub0 = v8_set1(0.0), isub1 = v8_set1(0.0);
    v8d gbg0  = v8_set1(0.0), gbg1  = v8_set1(0.0);
    v8d gbds0 = v8_set1(0.0), gbds1 = v8_set1(0.0);
    v8d gbb0  = v8_set1(0.0), gbb1  = v8_set1(0.0);
    v8d igidl0 = v8_set1(0.0), igidl1 = v8_set1(0.0);
    v8d ggidld0 = v8_set1(0.0), ggidld1 = v8_set1(0.0);
    v8d ggidlg0 = v8_set1(0.0), ggidlg1 = v8_set1(0.0);
    v8d ggidlb0 = v8_set1(0.0), ggidlb1 = v8_set1(0.0);
    v8d igisl0 = v8_set1(0.0), igisl1 = v8_set1(0.0);
    v8d ggisls0 = v8_set1(0.0), ggisls1 = v8_set1(0.0);
    v8d ggislg0 = v8_set1(0.0), ggislg1 = v8_set1(0.0);
    v8d ggislb0 = v8_set1(0.0), ggislb1 = v8_set1(0.0);

    if (has_sub_gidl) {
        if (m_isub) {
            v16_split_v8d(Isub, &isub0, &isub1);
            v16_split_v8d(Gbg,  &gbg0,  &gbg1);
            v16_split_v8d(Gbd,  &gbds0, &gbds1);
            v16_split_v8d(Gbb,  &gbb0,  &gbb1);
        }
        if (m_gidl_en) {
            v16_split_v8d(Igidl,  &igidl0,  &igidl1);
            v16_split_v8d(Ggidld, &ggidld0, &ggidld1);
            v16_split_v8d(Ggidlg, &ggidlg0, &ggidlg1);
            v16_split_v8d(Ggidlb, &ggidlb0, &ggidlb1);
        }
        if (m_gisl_en) {
            v16_split_v8d(Igisl,  &igisl0,  &igisl1);
            v16_split_v8d(Ggisls, &ggisls0, &ggisls1);
            v16_split_v8d(Ggislg, &ggislg0, &ggislg1);
            v16_split_v8d(Ggislb, &ggislb0, &ggislb1);
        }
    }

    bsim4_avx512_assemble_dc_half_fp64(
        type0, m0, dcond0, scond0, dyn0, vds0_d, vgs0_d, vbs0_d, m_fwd0,
        cd0, gds0_d, gm0_d, gmb0_d, gbs0_d, cbs0_d, gbd0_d, cbd0_d,
        has_sub_gidl, isub0, gbg0, gbds0, gbb0,
        igidl0, ggidld0, ggidlg0, ggidlb0, igisl0, ggisls0, ggislg0, ggislb0);

    if (dyn1 != dyn0) {
        bsim4_avx512_assemble_dc_half_fp64(
            type1, m1, dcond1, scond1, dyn1, vds1_d, vgs1_d, vbs1_d, m_fwd1,
            cd1, gds1_d, gm1_d, gmb1_d, gbs1_d, cbs1_d, gbd1_d, cbd1_d,
            has_sub_gidl, isub1, gbg1, gbds1, gbb1,
            igidl1, ggidld1, ggidlg1, ggidlb1, igisl1, ggisls1, ggislg1, ggislb1);
    }
}

static __attribute__((noinline, optimize("O3,no-gcse"))) void
bsim4_avx512_eval_cv_f32(
    const BSIM4Avx512BlockHalfF32 * restrict hf0,
    const BSIM4Avx512BlockHalfF32 * restrict hf1,
    BSIM4Avx512Dyn * restrict dyn0,
    BSIM4Avx512Dyn * restrict dyn1,
    const BSIM4Avx512IvCvBridge16F32 * restrict br,
    v16f vds, v16f vgs, v16f vbs,
    v8d vds0_d, v8d vgs0_d, v8d vbs0_d,
    v8d vds1_d, v8d vgs1_d, v8d vbs1_d)
{
    const v16f z0 = v16_set1(0.0f);
    const v16f one = v16_set1(1.0f);
    const v16f half = v16_set1(0.5f);
    const v16f two = v16_set1(2.0f);
    const v16f max_exp = v16_set1(B4F_MAX_EXP);
    const v16f min_exp = v16_set1(B4F_MIN_EXP);
    const v16f exp_th  = v16_set1(B4F_EXP_THRESHOLD);
    const v16f nexp_th = v16_set1(-B4F_EXP_THRESHOLD);
    const v16f epssi   = v16_set1(B4F_EPSSI);

    v16f vbd = vbs - vds;
    v16f vgd = vgs - vds;
    v16f vgb = vgs - vbs;
    __mmask8 m_fwd0 = v8_ge(vds0_d, v8_set1(0.0));
    __mmask8 m_fwd1 = v8_ge(vds1_d, v8_set1(0.0));
    __mmask16 m_fwd = (__mmask16)((unsigned int)m_fwd0 | ((unsigned int)m_fwd1 << 8));
    v16f Vds = v16_sel(m_fwd, vds, -vds);

    v16f VbseffCV     = br->Vbseff;
    v16f dVbseff_dVb  = br->dVbseff_dVb;
    v16f dVth_dVd     = br->dVth_dVd;
    v16f dVth_dVb     = br->dVth_dVb;
    v16f n            = br->n;
    v16f dn_dVd       = br->dn_dVd;
    v16f dn_dVb       = br->dn_dVb;
    v16f Vgs_eff      = br->Vgs_eff;
    v16f dVgs_eff_dVg = br->dVgs_eff_dVg;
    v16f Vgst         = br->Vgst;
    v16f Abulk0       = br->Abulk0;
    v16f dAbulk0_dVb  = br->dAbulk0_dVb;
    v16f b_vtm        = B16P(vtm);
    v16f inv_vtm      = B16P(inv_vtm);

    /* 9. Intrinsic C-V (capMod == 2, Charge-Thickness Model) */
    v16f VgsteffCV, dVgCV_dVg, dVgCV_dVd, dVgCV_dVb;
    {
        v16f b_noff   = B16P(noff);
        v16f noff     = n * b_noff;
        v16f dnoff_dVd = b_noff * dn_dVd;
        v16f dnoff_dVb = b_noff * dn_dVb;
        v16f T0 = b_vtm * noff;
        v16f inv_noff = v16_rcp(noff);
        v16f dVg_off  = Vgst - B16P(voffcv);
        v16f VgstNVt  = dVg_off * inv_noff * inv_vtm;
        __mmask16 m_hi = v16_gt(VgstNVt, exp_th);
        __mmask16 m_lo = v16_lt(VgstNVt, nexp_th);
        __mmask16 m_mid = (~m_hi) & (~m_lo);

        v16f vg_lo = T0 * v16_set1(B4F_LOG1P_MIN_EXP);
        v16f ratio_lo = vg_lo * inv_noff;
        VgsteffCV = v16_sel(m_hi, dVg_off, vg_lo);
        dVgCV_dVg = v16_sel(m_hi, dVgs_eff_dVg, z0);
        dVgCV_dVd = v16_sel(m_hi, -dVth_dVd, ratio_lo * dnoff_dVd);
        dVgCV_dVb = v16_sel(m_hi, -dVth_dVb, ratio_lo * dnoff_dVb);
        if (m_mid) {
            v16f ex = v16_exp_clamped(VgstNVt, -B4F_EXP_THRESHOLD, B4F_EXP_THRESHOLD);
            v16f vg = T0 * v16_log1p_pos(ex);
            v16f dg0 = v16_div(ex, one + ex);
            VgsteffCV = v16_sel(m_mid, vg, VgsteffCV);
            dVgCV_dVd = v16_sel(m_mid, -dg0 * (dVth_dVd + dVg_off * inv_noff * dnoff_dVd) + vg * inv_noff * dnoff_dVd, dVgCV_dVd);
            dVgCV_dVb = v16_sel(m_mid, -dg0 * (dVth_dVb + dVg_off * inv_noff * dnoff_dVb) + vg * inv_noff * dnoff_dVb, dVgCV_dVb);
            dVgCV_dVg = v16_sel(m_mid, dg0 * dVgs_eff_dVg, dVgCV_dVg);
        }
    }

    v16f qgate, qbulk, qdrn;
    v16f cggb, cgsb, cgdb, cdgb, cdsb, cddb, cbgb, cbsb, cbdb;
    {
        v16f b_vfbzb = B16P(vfbzb);
        v16f V3 = b_vfbzb - Vgs_eff + VbseffCV - v16_set1(B4F_DELTA_3);
        v16f f4_vfb = v16_sel(B16M(m_vfbzb_le0),
                              v16_set1(-4.0f * B4F_DELTA_3),
                              v16_set1(4.0f * B4F_DELTA_3)) * b_vfbzb;
        v16f T0_fb, invT0_fb;
        v16_sqrt_rsqrt_pos(v16_max(V3 * V3 + f4_vfb, v16_set1(B4F_POS_FLOOR)), &T0_fb, &invT0_fb);
        v16f T1_fb = half * (one + V3 * invT0_fb);
        /* Rationalized Vfbeff - vfbzb = -0.5*(V3 + T0_fb) avoids cancellation when V3 < 0! */
        __mmask16 m_v3ge = v16_ge(V3, z0);
        v16f sum_fb = V3 + T0_fb;
        if (m_v3ge != 0xFFFFu)
            sum_fb = v16_sel(m_v3ge, sum_fb, v16_div(f4_vfb, T0_fb - V3));
        v16f Vfbeff_m_vfbzb = -half * sum_fb;
        v16f Vfbeff = b_vfbzb + Vfbeff_m_vfbzb;
        v16f dVfbeff_dVg = T1_fb * dVgs_eff_dVg;
        v16f dVfbeff_dVb = -T1_fb;

        v16f b_inv_tox_ctm = B16P(inv_tox_ctm);
        v16f b_acde = B16P(acde);
        v16f b_ldeb = B16P(ldeb);
        v16f T0_ox = (Vgs_eff - VbseffCV - b_vfbzb) * b_inv_tox_ctm;
        v16f dT0_ox_dVg = dVgs_eff_dVg * b_inv_tox_ctm;
        v16f dT0_ox_dVb = -b_inv_tox_ctm;
        v16f tmp_ac = T0_ox * b_acde;
        __mmask16 m_ac_lo = v16_le(tmp_ac, nexp_th);
        __mmask16 m_ac_hi = v16_ge(tmp_ac, exp_th);
        __mmask16 m_ac_mid = (~m_ac_lo) & (~m_ac_hi);
        v16f Tcen = b_ldeb * v16_sel(m_ac_lo, min_exp, max_exp);
        v16f dTcen_dVg = z0, dTcen_dVb = z0;
        if (m_ac_mid) {
            v16f tc = b_ldeb * v16_exp_clamped(tmp_ac, -B4F_EXP_THRESHOLD, B4F_EXP_THRESHOLD);
            v16f dtc = b_acde * tc;
            Tcen = v16_sel(m_ac_mid, tc, Tcen);
            dTcen_dVb = v16_sel(m_ac_mid, dtc * dT0_ox_dVb, z0);
            dTcen_dVg = v16_sel(m_ac_mid, dtc * dT0_ox_dVg, z0);
        }

        v16f b_link_ctm = B16P(link_ctm);
        v16f V3l = b_ldeb - Tcen - b_link_ctm;
        v16f f4_l = v16_set1(4.0f) * b_link_ctm * b_ldeb;
        v16f V4l, invV4l;
        v16_sqrt_rsqrt_pos(v16_max(V3l * V3l + f4_l, v16_set1(B4F_POS_FLOOR)), &V4l, &invV4l);
        __mmask16 m_v3lge = v16_ge(V3l, z0);
        v16f sum_l = V3l + V4l;
        if (m_v3lge != 0xFFFFu)
            sum_l = v16_sel(m_v3lge, sum_l, v16_div(f4_l, V4l - V3l));
        Tcen = b_ldeb - half * sum_l;
        v16f T1l = half * (one + V3l * invV4l);
        dTcen_dVg = dTcen_dVg * T1l;
        dTcen_dVb = dTcen_dVb * T1l;

        v16f b_coxp = B16P(coxp);
        v16f b_CoxWL_ov_coxe = B16P(CoxWL_ov_coxe);
        v16f Coxeff = v16_div(epssi * b_coxp, epssi + b_coxp * Tcen);
        v16f dCox_base = -Coxeff * Coxeff * v16_set1(B4F_INV_EPSSI);
        v16f dCoxeff_dVg = dCox_base * dTcen_dVg;
        v16f dCoxeff_dVb = dCox_base * dTcen_dVb;
        v16f CoxWLcen = b_CoxWL_ov_coxe * Coxeff;

        v16f Qac0 = CoxWLcen * Vfbeff_m_vfbzb;
        v16f QovCox_ac = b_CoxWL_ov_coxe * Vfbeff_m_vfbzb;
        v16f dQac0_dVg = CoxWLcen * dVfbeff_dVg + QovCox_ac * dCoxeff_dVg;
        v16f dQac0_dVb = CoxWLcen * dVfbeff_dVb + QovCox_ac * dCoxeff_dVb;

        v16f b_k1ox = B16P(k1ox);
        v16f T0s = half * b_k1ox;
        v16f T3s = Vgs_eff - Vfbeff - VbseffCV - VgsteffCV;
        __mmask16 m_t3neg = v16_lt(T3s, z0);
        __mmask16 m_k1z   = B16M(m_k1ox_zero);
        v16f T1_pos, invT1_pos;
        v16_sqrt_rsqrt_pos(v16_max(T0s * T0s + T3s, v16_set1(B4F_POS_FLOOR)), &T1_pos, &invT1_pos);
        /* Rationalized T1s - T0s = T3s / (T1_pos + T0s) when T3s >= 0! */
        v16f diff_T1s = v16_sel(m_k1z, z0,
                        v16_sel(m_t3neg, T3s * B16P(inv_k1ox), v16_div(T3s, T1_pos + T0s)));
        v16f T2s = v16_sel(m_k1z, z0, v16_sel(m_t3neg, CoxWLcen, CoxWLcen * T0s * invT1_pos));
        v16f Qsub0 = CoxWLcen * b_k1ox * diff_T1s;
        v16f QovCox_sub = b_CoxWL_ov_coxe * b_k1ox * diff_T1s;
        v16f dQsub0_dVg = T2s * (dVgs_eff_dVg - dVfbeff_dVg - dVgCV_dVg) + QovCox_sub * dCoxeff_dVg;
        v16f dQsub0_dVd = -T2s * dVgCV_dVd;
        v16f dQsub0_dVb = -T2s * (dVfbeff_dVb + one + dVgCV_dVb) + QovCox_sub * dCoxeff_dVb;

        /* DeltaPhi & VgDP */
        v16f b_T0_dp  = B16P(T0_dp);
        v16f b_Den_dp = B16P(Den_dp);
        v16f T1_dp = two * b_T0_dp + VgsteffCV;
        v16f prod_dp = T1_dp * VgsteffCV;
        v16f DeltaPhi = b_vtm * v16_log1p_pos(prod_dp * B16P(inv_Den_dp));
        v16f dDeltaPhi_dVg = v16_div(two * b_vtm * (T1_dp - b_T0_dp), b_Den_dp + prod_dp);

        v16f T0_vg = VgsteffCV - DeltaPhi - v16_set1(0.001f);
        v16f dT0_vg = one - dDeltaPhi_dVg;
        v16f f4_vg = VgsteffCV * v16_set1(0.004f);
        v16f T1_vg, invT1_vg;
        v16_sqrt_rsqrt_pos(v16_max(T0_vg * T0_vg + f4_vg, v16_set1(B4F_POS_FLOOR)), &T1_vg, &invT1_vg);
        __mmask16 m_vgge = v16_ge(T0_vg, z0);
        v16f sum_vg = T0_vg + T1_vg;
        if (m_vgge != 0xFFFFu)
            sum_vg = v16_sel(m_vgge, sum_vg, v16_div(f4_vg, T1_vg - T0_vg));
        v16f VgDP = half * sum_vg;
        v16f dVgDP_dVg = half * (dT0_vg + (T0_vg * dT0_vg + v16_set1(0.002f)) * invT1_vg);

        /* Inversion Tcen & Coxeff */
        v16f b_inv_2e8_toxp = B16P(inv_2e8_toxp);
        v16f b_bdos0p7      = B16P(bdos0p7);
        v16f T0_i = (VgsteffCV + B16P(vtfbphi2)) * b_inv_2e8_toxp;
        v16f tmp_i = v16_exp(b_bdos0p7 * v16_log_pos(T0_i));
        v16f invT1_i = v16_rcp(one + tmp_i);
        v16f T2_i = v16_div(b_bdos0p7 * tmp_i * b_inv_2e8_toxp, T0_i);
        v16f Tcen_i = B16P(ados1p9) * invT1_i;
        v16f dTcen_i0 = -Tcen_i * T2_i * invT1_i;
        v16f dTcen_id = dTcen_i0 * dVgCV_dVd;
        v16f dTcen_ib = dTcen_i0 * dVgCV_dVb;
        v16f dTcen_ig = dTcen_i0 * dVgCV_dVg;

        v16f Coxeff_i = v16_div(epssi * b_coxp, epssi + b_coxp * Tcen_i);
        v16f dCox_i0 = -Coxeff_i * Coxeff_i * v16_set1(B4F_INV_EPSSI);
        v16f dCoxeff_id = dCox_i0 * dTcen_id;
        v16f dCoxeff_ib = dCox_i0 * dTcen_ib;
        v16f dCoxeff_ig = dCox_i0 * dTcen_ig;
        v16f CoxWLcen_i = b_CoxWL_ov_coxe * Coxeff_i;

        /* VdsatCV & VdseffCV */
        v16f b_abulkCVfactor = B16P(abulkCVfactor);
        v16f AbulkCV = Abulk0 * b_abulkCVfactor;
        v16f dAbulkCV_dVb = b_abulkCVfactor * dAbulk0_dVb;
        v16f invAbCV = v16_rcp(AbulkCV);
        v16f VdsatCV = VgDP * invAbCV;

        v16f T0_v = VdsatCV - Vds - v16_set1(B4F_DELTA_4);
        v16f dT0_vg_cv = dVgDP_dVg * invAbCV;
        v16f dT0_vb_cv = -VdsatCV * dAbulkCV_dVb * invAbCV;
        v16f T1_v, invT1_v;
        v16_sqrt_rsqrt_pos(v16_max(T0_v * T0_v + v16_set1(4.0f * B4F_DELTA_4) * VdsatCV, v16_set1(B4F_POS_FLOOR)), &T1_v, &invT1_v);
        v16f dT1_base = (T0_v + v16_set1(2.0f * B4F_DELTA_4)) * invT1_v;
        v16f dT1_vd_cv = -T0_v * invT1_v;
        v16f dT1_vb_cv = dT1_base * dT0_vb_cv;
        v16f dT1_vg_cv = dT1_base * dT0_vg_cv;

        __mmask16 m_ge = v16_ge(T0_v, z0);
        v16f VdseffCV      = VdsatCV - half * (T0_v + T1_v);
        v16f dVdseffCV_dVg = half * (dT0_vg_cv - dT1_vg_cv);
        v16f dVdseffCV_dVd = half * (one - dT1_vd_cv);
        v16f dVdseffCV_dVb = half * (dT0_vb_cv - dT1_vb_cv);
        if (m_ge != 0xFFFFu) {
            v16f inv_diff_v = v16_rcp(T1_v - T0_v);
            v16f T3_v = v16_set1(2.0f * B4F_DELTA_4) * inv_diff_v;
            v16f T4_v = one - T3_v;
            v16f T5_v = VdsatCV * T3_v * inv_diff_v;
            v16f vb_fac = hf0->is_v6 ? (T4_v - T5_v) : (one - T5_v);
            VdseffCV      = v16_sel(m_ge, VdseffCV, VdsatCV * T4_v);
            dVdseffCV_dVg = v16_sel(m_ge, dVdseffCV_dVg, dT0_vg_cv * T4_v + T5_v * (dT1_vg_cv - dT0_vg_cv));
            dVdseffCV_dVd = v16_sel(m_ge, dVdseffCV_dVd, T5_v * (dT1_vd_cv + one));
            dVdseffCV_dVb = v16_sel(m_ge, dVdseffCV_dVb, dT0_vb_cv * vb_fac + T5_v * dT1_vb_cv);
        }

        __mmask16 m_vds0 = v16_eq(Vds, z0);
        VdseffCV      = v16_sel(m_vds0, z0, VdseffCV);
        dVdseffCV_dVg = v16_sel(m_vds0, z0, dVdseffCV_dVg);
        dVdseffCV_dVb = v16_sel(m_vds0, z0, dVdseffCV_dVb);

        /* Channel charges qgate, qbulk, qsrc (1.0e-12f floor prevents (1/T2p)^2 overflow in fp32!) */
        v16f T0_q = AbulkCV * VdseffCV;
        v16f T1_q = VgDP;
        v16f T2p  = T1_q - half * T0_q + v16_set1(1.0e-12f);
        v16f invT2p = v16_rcp(T2p);
        v16f invT2_q = invT2p * v16_set1(1.0f / 12.0f);
        v16f T3_q = T0_q * invT2_q;
        v16f T4_q = one - v16_set1(12.0f) * T3_q * T3_q;
        v16f T5_q = AbulkCV * (v16_set1(6.0f) * T0_q * (v16_set1(4.0f) * T1_q - T0_q) * (invT2_q * invT2_q) - half);
        v16f T6_q = T5_q * VdseffCV * invAbCV;

        v16f QovCox_g = b_CoxWL_ov_coxe * (T1_q - T0_q * (half - T3_q));
        qgate = QovCox_g * Coxeff_i;
        v16f Cgg1_0 = CoxWLcen_i * (T4_q * dVgDP_dVg + T5_q * dVdseffCV_dVg);
        v16f Cgd1 = CoxWLcen_i * T5_q * dVdseffCV_dVd + Cgg1_0 * dVgCV_dVd + QovCox_g * dCoxeff_id;
        v16f Cgb1 = CoxWLcen_i * (T5_q * dVdseffCV_dVb + T6_q * dAbulkCV_dVb) + Cgg1_0 * dVgCV_dVb + QovCox_g * dCoxeff_ib;
        v16f Cgg1 = Cgg1_0 * dVgCV_dVg + QovCox_g * dCoxeff_ig;

        v16f T7_q = one - AbulkCV;
        v16f T9_q = v16_set1(12.0f) * T7_q * T0_q * T0_q * (invT2_q * invT2_q) * invAbCV;
        v16f T10_q = T9_q * dVgDP_dVg;
        v16f T11_q = -T7_q * T5_q * invAbCV;
        v16f T12_q = -(T9_q * T1_q * invAbCV + VdseffCV * (half - T3_q));

        v16f QovCox_b = b_CoxWL_ov_coxe * T7_q * (half * VdseffCV - T0_q * VdseffCV * invT2_q);
        qbulk = QovCox_b * Coxeff_i;
        v16f Cbg1_0 = CoxWLcen_i * (T10_q + T11_q * dVdseffCV_dVg);
        v16f Cbd1 = CoxWLcen_i * T11_q * dVdseffCV_dVd + Cbg1_0 * dVgCV_dVd + QovCox_b * dCoxeff_id;
        v16f Cbb1 = CoxWLcen_i * (T11_q * dVdseffCV_dVb + T12_q * dAbulkCV_dVb) + Cbg1_0 * dVgCV_dVb + QovCox_b * dCoxeff_ib;
        v16f Cbg1 = Cbg1_0 * dVgCV_dVg + QovCox_b * dCoxeff_ig;

        v16f qsrc, Csg, Csd, Csb;
        if (hf0->xpart_mode == 0 && hf1->xpart_mode == 0) {
            v16f T3p_ov = half * b_CoxWL_ov_coxe * (invT2p * invT2p);
            v16f T3p = T3p_ov * Coxeff_i;
            v16f T4p = T1_q * (v16_set1(2.0f / 3.0f) * T0_q * T0_q + T1_q * (T1_q - v16_set1(4.0f / 3.0f) * T0_q))
                     - v16_set1(2.0f / 15.0f) * T0_q * T0_q * T0_q;
            v16f QovCox_s = -T3p_ov * T4p;
            qsrc = QovCox_s * Coxeff_i;
            v16f T8p = v16_set1(4.0f / 3.0f) * T1_q * (T1_q - T0_q) + v16_set1(0.4f) * T0_q * T0_q;
            v16f T5p = -two * qsrc * invT2p - T3p * (T1_q * (v16_set1(3.0f) * T1_q - v16_set1(8.0f / 3.0f) * T0_q)
                     + v16_set1(2.0f / 3.0f) * T0_q * T0_q);
            v16f T6p = AbulkCV * (qsrc * invT2p + T3p * T8p);
            v16f T7p = T6p * VdseffCV * invAbCV;
            v16f Csg0 = T5p * dVgDP_dVg + T6p * dVdseffCV_dVg;
            Csd = Csg0 * dVgCV_dVd + T6p * dVdseffCV_dVd + QovCox_s * dCoxeff_id;
            Csb = Csg0 * dVgCV_dVb + T6p * dVdseffCV_dVb + T7p * dAbulkCV_dVb + QovCox_s * dCoxeff_ib;
            Csg = Csg0 * dVgCV_dVg + QovCox_s * dCoxeff_ig;
        } else if (hf0->xpart_mode == 2 && hf1->xpart_mode == 2) {
            qsrc = -half * qgate;
            Csg  = -half * Cgg1;
            Csd  = -half * Cgd1;
            Csb  = -half * Cgb1;
        } else {
            qsrc = -half * qgate;
            Csg  = -half * Cgg1;
            Csd  = -half * Cgd1;
            Csb  = -half * Cgb1;
            __mmask16 m_xp_gt = B16M(m_xpart_gt05);
            __mmask16 m_xp_lt = B16M(m_xpart_lt05);
            if (m_xp_gt) {
                v16f Qov = -b_CoxWL_ov_coxe * (half * T1_q + v16_set1(0.25f) * T0_q - half * T0_q * T0_q * invT2_q);
                v16f qs0 = Qov * Coxeff_i;
                v16f invT3d = v16_set1(0.25f) * invT2_q * invT2_q;
                v16f T7d = -(v16_set1(0.25f) - v16_set1(12.0f) * T0_q * (v16_set1(4.0f) * T1_q - T0_q) * invT3d);
                v16f T4d = -(half + v16_set1(24.0f) * T0_q * T0_q * invT3d) * dVgDP_dVg;
                v16f T5d = T7d * AbulkCV;
                v16f T6d = T7d * VdseffCV;
                v16f Csg0 = CoxWLcen_i * (T4d + T5d * dVdseffCV_dVg);
                qsrc = v16_sel(m_xp_gt, qs0, qsrc);
                Csd  = v16_sel(m_xp_gt, CoxWLcen_i * T5d * dVdseffCV_dVd + Csg0 * dVgCV_dVd + Qov * dCoxeff_id, Csd);
                Csb  = v16_sel(m_xp_gt, CoxWLcen_i * (T5d * dVdseffCV_dVb + T6d * dAbulkCV_dVb) + Csg0 * dVgCV_dVb + Qov * dCoxeff_ib, Csb);
                Csg  = v16_sel(m_xp_gt, Csg0 * dVgCV_dVg + Qov * dCoxeff_ig, Csg);
            }
            if (m_xp_lt) {
                v16f T3p_ov = half * b_CoxWL_ov_coxe * (invT2p * invT2p);
                v16f T3p = T3p_ov * Coxeff_i;
                v16f T4p = T1_q * (v16_set1(2.0f / 3.0f) * T0_q * T0_q + T1_q * (T1_q - v16_set1(4.0f / 3.0f) * T0_q))
                         - v16_set1(2.0f / 15.0f) * T0_q * T0_q * T0_q;
                v16f Qov = -T3p_ov * T4p;
                v16f qs4 = Qov * Coxeff_i;
                v16f T8p = v16_set1(4.0f / 3.0f) * T1_q * (T1_q - T0_q) + v16_set1(0.4f) * T0_q * T0_q;
                v16f T5p = -two * qs4 * invT2p - T3p * (T1_q * (v16_set1(3.0f) * T1_q - v16_set1(8.0f / 3.0f) * T0_q)
                         + v16_set1(2.0f / 3.0f) * T0_q * T0_q);
                v16f T6p = AbulkCV * (qs4 * invT2p + T3p * T8p);
                v16f T7p = T6p * VdseffCV * invAbCV;
                v16f Csg0 = T5p * dVgDP_dVg + T6p * dVdseffCV_dVg;
                qsrc = v16_sel(m_xp_lt, qs4, qsrc);
                Csd  = v16_sel(m_xp_lt, Csg0 * dVgCV_dVd + T6p * dVdseffCV_dVd + Qov * dCoxeff_id, Csd);
                Csb  = v16_sel(m_xp_lt, Csg0 * dVgCV_dVb + T6p * dVdseffCV_dVb + T7p * dAbulkCV_dVb + Qov * dCoxeff_ib, Csb);
                Csg  = v16_sel(m_xp_lt, Csg0 * dVgCV_dVg + Qov * dCoxeff_ig, Csg);
            }
        }

        qgate = qgate + Qac0 + Qsub0 - qbulk;
        qbulk = qbulk - (Qac0 + Qsub0);
        qdrn  = -(qgate + qbulk + qsrc);

        v16f Cbg = Cbg1 - dQac0_dVg - dQsub0_dVg;
        v16f Cbd = Cbd1 - dQsub0_dVd;
        v16f Cbb = (Cbb1 - dQac0_dVb - dQsub0_dVb) * dVbseff_dVb;
        v16f Cgg = Cgg1 - Cbg;
        v16f Cgd = Cgd1 - Cbd;
        v16f Cgb = (Cgb1 - (Cbb1 - dQac0_dVb - dQsub0_dVb)) * dVbseff_dVb;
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

    /* 10. Junction Depletion Capacitances (rationalized 1 - arg*sarg for small vbs/vbd!) */
    v16f qbs, capbs, qbd, capbd;
    {
        __mmask16 m_neg = v16_lt(vbs, z0);
        v16f b_jctS_sum = B16P(jctS_sum);
        v16f T1_f = vbs * B16P(jctS_lin);
        qbs   = vbs * (b_jctS_sum + half * T1_f);
        capbs = b_jctS_sum + T1_f;
        if (m_neg) {
            v16f q_n = z0, c_n = z0;
            __mmask16 m0 = B16M(m_czbs) & m_neg;
            if (m0) {
                v16f u = v16_sel(m0, -vbs * B16P(invPhiBS), z0);
                v16f arg = one + u;
                __mmask16 mh = B16M(m_mjs_half) & m0;
                if (mh == m0) {
                    v16f sq, rsq;
                    v16_sqrt_rsqrt_pos(arg, &sq, &rsq);
                    /* 1 - sqrt(1 + u) == -u / (1 + sqrt(1 + u)) -> zero cancellation! */
                    q_n = v16_sel(m0, q_n - B16P(qcoef_bs) * v16_div(u, one + sq), q_n);
                    c_n = v16_sel(m0, c_n + B16P(czbs) * rsq, c_n);
                } else {
                    v16f ln_a = v16_log1p_pos(u);
                    v16f b_mj = B16P(MJS);
                    v16f sarg = v16_exp(-b_mj * ln_a);
                    v16f om_as = -v16_expm1_clamped((one - b_mj) * ln_a, -80.0f, 80.0f);
                    if (mh) {
                        v16f sq, rsq;
                        v16_sqrt_rsqrt_pos(arg, &sq, &rsq);
                        sarg  = v16_sel(mh, rsq, sarg);
                        om_as = v16_sel(mh, -v16_div(u, one + sq), om_as);
                    }
                    q_n = v16_sel(m0, q_n + B16P(qcoef_bs) * om_as, q_n);
                    c_n = v16_sel(m0, c_n + B16P(czbs) * sarg, c_n);
                }
            }
            __mmask16 m1 = B16M(m_czbssw) & m_neg;
            if (m1) {
                v16f u = v16_sel(m1, -vbs * B16P(invPhiBSWS), z0);
                v16f arg = one + u;
                __mmask16 mh = B16M(m_mjsws_half) & m1;
                if (mh == m1) {
                    v16f sq, rsq;
                    v16_sqrt_rsqrt_pos(arg, &sq, &rsq);
                    q_n = v16_sel(m1, q_n - B16P(qcoef_bssw) * v16_div(u, one + sq), q_n);
                    c_n = v16_sel(m1, c_n + B16P(czbssw) * rsq, c_n);
                } else {
                    v16f ln_a = v16_log1p_pos(u);
                    v16f b_mj = B16P(MJSWS);
                    v16f sarg = v16_exp(-b_mj * ln_a);
                    v16f om_as = -v16_expm1_clamped((one - b_mj) * ln_a, -80.0f, 80.0f);
                    if (mh) {
                        v16f sq, rsq;
                        v16_sqrt_rsqrt_pos(arg, &sq, &rsq);
                        sarg  = v16_sel(mh, rsq, sarg);
                        om_as = v16_sel(mh, -v16_div(u, one + sq), om_as);
                    }
                    q_n = v16_sel(m1, q_n + B16P(qcoef_bssw) * om_as, q_n);
                    c_n = v16_sel(m1, c_n + B16P(czbssw) * sarg, c_n);
                }
            }
            __mmask16 m2 = B16M(m_czbsswg) & m_neg;
            if (m2) {
                v16f u = v16_sel(m2, -vbs * B16P(invPhiBSWGS), z0);
                v16f arg = one + u;
                __mmask16 mh = B16M(m_mjswgs_half) & m2;
                if (mh == m2) {
                    v16f sq, rsq;
                    v16_sqrt_rsqrt_pos(arg, &sq, &rsq);
                    q_n = v16_sel(m2, q_n - B16P(qcoef_bsswg) * v16_div(u, one + sq), q_n);
                    c_n = v16_sel(m2, c_n + B16P(czbsswg) * rsq, c_n);
                } else {
                    v16f ln_a = v16_log1p_pos(u);
                    v16f b_mj = B16P(MJSWGS);
                    v16f sarg = v16_exp(-b_mj * ln_a);
                    v16f om_as = -v16_expm1_clamped((one - b_mj) * ln_a, -80.0f, 80.0f);
                    if (mh) {
                        v16f sq, rsq;
                        v16_sqrt_rsqrt_pos(arg, &sq, &rsq);
                        sarg  = v16_sel(mh, rsq, sarg);
                        om_as = v16_sel(mh, -v16_div(u, one + sq), om_as);
                    }
                    q_n = v16_sel(m2, q_n + B16P(qcoef_bsswg) * om_as, q_n);
                    c_n = v16_sel(m2, c_n + B16P(czbsswg) * sarg, c_n);
                }
            }
            qbs   = v16_sel(m_neg, q_n, qbs);
            capbs = v16_sel(m_neg, c_n, capbs);
        }
    }
    {
        __mmask16 m_neg = v16_lt(vbd, z0);
        v16f b_jctD_sum = B16P(jctD_sum);
        v16f T1_f = vbd * B16P(jctD_lin);
        qbd   = vbd * (b_jctD_sum + half * T1_f);
        capbd = b_jctD_sum + T1_f;
        if (m_neg) {
            v16f q_n = z0, c_n = z0;
            __mmask16 m0 = B16M(m_czbd) & m_neg;
            if (m0) {
                v16f u = v16_sel(m0, -vbd * B16P(invPhiBD), z0);
                v16f arg = one + u;
                __mmask16 mh = B16M(m_mjd_half) & m0;
                if (mh == m0) {
                    v16f sq, rsq;
                    v16_sqrt_rsqrt_pos(arg, &sq, &rsq);
                    q_n = v16_sel(m0, q_n - B16P(qcoef_bd) * v16_div(u, one + sq), q_n);
                    c_n = v16_sel(m0, c_n + B16P(czbd) * rsq, c_n);
                } else {
                    v16f ln_a = v16_log1p_pos(u);
                    v16f b_mj = B16P(MJD);
                    v16f sarg = v16_exp(-b_mj * ln_a);
                    v16f om_as = -v16_expm1_clamped((one - b_mj) * ln_a, -80.0f, 80.0f);
                    if (mh) {
                        v16f sq, rsq;
                        v16_sqrt_rsqrt_pos(arg, &sq, &rsq);
                        sarg  = v16_sel(mh, rsq, sarg);
                        om_as = v16_sel(mh, -v16_div(u, one + sq), om_as);
                    }
                    q_n = v16_sel(m0, q_n + B16P(qcoef_bd) * om_as, q_n);
                    c_n = v16_sel(m0, c_n + B16P(czbd) * sarg, c_n);
                }
            }
            __mmask16 m1 = B16M(m_czbdsw) & m_neg;
            if (m1) {
                v16f u = v16_sel(m1, -vbd * B16P(invPhiBSWD), z0);
                v16f arg = one + u;
                __mmask16 mh = B16M(m_mjswd_half) & m1;
                if (mh == m1) {
                    v16f sq, rsq;
                    v16_sqrt_rsqrt_pos(arg, &sq, &rsq);
                    q_n = v16_sel(m1, q_n - B16P(qcoef_bdsw) * v16_div(u, one + sq), q_n);
                    c_n = v16_sel(m1, c_n + B16P(czbdsw) * rsq, c_n);
                } else {
                    v16f ln_a = v16_log1p_pos(u);
                    v16f b_mj = B16P(MJSWD);
                    v16f sarg = v16_exp(-b_mj * ln_a);
                    v16f om_as = -v16_expm1_clamped((one - b_mj) * ln_a, -80.0f, 80.0f);
                    if (mh) {
                        v16f sq, rsq;
                        v16_sqrt_rsqrt_pos(arg, &sq, &rsq);
                        sarg  = v16_sel(mh, rsq, sarg);
                        om_as = v16_sel(mh, -v16_div(u, one + sq), om_as);
                    }
                    q_n = v16_sel(m1, q_n + B16P(qcoef_bdsw) * om_as, q_n);
                    c_n = v16_sel(m1, c_n + B16P(czbdsw) * sarg, c_n);
                }
            }
            __mmask16 m2 = B16M(m_czbdswg) & m_neg;
            if (m2) {
                v16f u = v16_sel(m2, -vbd * B16P(invPhiBSWGD), z0);
                v16f arg = one + u;
                __mmask16 mh = B16M(m_mjswgd_half) & m2;
                if (mh == m2) {
                    v16f sq, rsq;
                    v16_sqrt_rsqrt_pos(arg, &sq, &rsq);
                    q_n = v16_sel(m2, q_n - B16P(qcoef_bdswg) * v16_div(u, one + sq), q_n);
                    c_n = v16_sel(m2, c_n + B16P(czbdswg) * rsq, c_n);
                } else {
                    v16f ln_a = v16_log1p_pos(u);
                    v16f b_mj = B16P(MJSWGD);
                    v16f sarg = v16_exp(-b_mj * ln_a);
                    v16f om_as = -v16_expm1_clamped((one - b_mj) * ln_a, -80.0f, 80.0f);
                    if (mh) {
                        v16f sq, rsq;
                        v16_sqrt_rsqrt_pos(arg, &sq, &rsq);
                        sarg  = v16_sel(mh, rsq, sarg);
                        om_as = v16_sel(mh, -v16_div(u, one + sq), om_as);
                    }
                    q_n = v16_sel(m2, q_n + B16P(qcoef_bdswg) * om_as, q_n);
                    c_n = v16_sel(m2, c_n + B16P(czbdswg) * sarg, c_n);
                }
            }
            qbd   = v16_sel(m_neg, q_n, qbd);
            capbd = v16_sel(m_neg, c_n, capbd);
        }
    }

    /* 11. Overlap Capacitances (rationalized T0 - T1 and T4 - 1 for full 24-bit fp32 precision!) */
    v16f cgdo, qgdo, cgso, qgso;
    {
        v16f b_cgdo_tot    = B16P(cgdo_tot);
        v16f b_weffCV_cgdl = B16P(weffCV_cgdl);
        v16f b_inv_ckappad = B16P(inv_ckappad);
        v16f T0 = vgd + v16_set1(B4F_DELTA_1);
        v16f T1, invT1;
        v16_sqrt_rsqrt_pos(T0 * T0 + v16_set1(4.0f * B4F_DELTA_1), &T1, &invT1);
        v16f T2 = v16_sel(v16_gt(T0, z0),
                          v16_div(v16_set1(-2.0f * B4F_DELTA_1), T0 + T1),
                          half * (T0 - T1));
        v16f u_d = -v16_set1(4.0f) * T2 * b_inv_ckappad;
        v16f T4, invT4;
        v16_sqrt_rsqrt_pos(v16_max(one + u_d, v16_set1(B4F_POS_FLOOR)), &T4, &invT4);
        v16f T4_m1 = v16_div(u_d, T4 + one);
        cgdo = b_cgdo_tot + b_weffCV_cgdl * (T4_m1 * invT4) * (T2 * invT1);
        qgdo = b_cgdo_tot * vgd - b_weffCV_cgdl * (T2 + B16P(half_ckappad) * T4_m1);

        v16f b_cgso_tot    = B16P(cgso_tot);
        v16f b_weffCV_cgsl = B16P(weffCV_cgsl);
        v16f b_inv_ckappas = B16P(inv_ckappas);
        v16f T0s = vgs + v16_set1(B4F_DELTA_1);
        v16f T1s, invT1s;
        v16_sqrt_rsqrt_pos(T0s * T0s + v16_set1(4.0f * B4F_DELTA_1), &T1s, &invT1s);
        v16f T2s = v16_sel(v16_gt(T0s, z0),
                           v16_div(v16_set1(-2.0f * B4F_DELTA_1), T0s + T1s),
                           half * (T0s - T1s));
        v16f u_s = -v16_set1(4.0f) * T2s * b_inv_ckappas;
        v16f T4s, invT4s;
        v16_sqrt_rsqrt_pos(v16_max(one + u_s, v16_set1(B4F_POS_FLOOR)), &T4s, &invT4s);
        v16f T4s_m1 = v16_div(u_s, T4s + one);
        cgso = b_cgso_tot + b_weffCV_cgsl * (T4s_m1 * invT4s) * (T2s * invT1s);
        qgso = b_cgso_tot * vgs - b_weffCV_cgsl * (T2s + B16P(half_ckappas) * T4s_m1);

        if (B16M(m_nf_ne1)) {
            v16f b_nf = B16P(nf);
            cgdo = cgdo * b_nf;
            cgso = cgso * b_nf;
            qgdo = qgdo * b_nf;
            qgso = qgso * b_nf;
        }
    }

    v16f b_cgbo = B16P(cgbo);
    v16f qgb = b_cgbo * vgb;
    v16f qgate_tot = qgate + qgdo + qgso + qgb;
    v16f qbulk_tot = qbulk - qgb;
    v16f qdrn_fwd  = qdrn - qgdo;
    v16f qsrc_rev  = qdrn - qgso;
    v16f qdrn_rev  = -(qgate_tot + qbulk_tot + qsrc_rev);
    v16f qdrn_tot  = v16_sel(m_fwd, qdrn_fwd, qdrn_rev);

    v16f Cggb = cggb + cgdo + cgso + b_cgbo;
    v16f Cgdb = v16_sel(m_fwd, cgdb, cgsb) - cgdo;
    v16f Cgsb = v16_sel(m_fwd, cgsb, cgdb) - cgso;

    v16f cgg_bg_dg = cggb + cbgb + cdgb;
    v16f Cdgb = v16_sel(m_fwd, cdgb - cgdo, -(cgg_bg_dg + cgdo));
    v16f Csgb = v16_sel(m_fwd, -(cgg_bg_dg + cgso), cdgb - cgso);
    v16f Cbgb = cbgb - b_cgbo;

    v16f c_sum_d = cgdb + cbdb + cddb;
    v16f c_sum_s = cgsb + cbsb + cdsb;
    v16f Cddb = v16_sel(m_fwd, cddb + capbd + cgdo, capbd + cgdo - c_sum_s);
    v16f Cdsb = v16_sel(m_fwd, cdsb, -c_sum_d);
    v16f Csdb = v16_sel(m_fwd, -c_sum_d, cdsb);
    v16f Cssb = v16_sel(m_fwd, capbs + cgso - c_sum_s, cddb + capbs + cgso);

    v16f Cbdb = v16_sel(m_fwd, cbdb, cbsb) - capbd;
    v16f Cbsb = v16_sel(m_fwd, cbsb, cbdb) - capbs;

    v16f qb_st = qbulk_tot + qbd + qbs;
    v16f qg_st = qgate_tot;
    v16f qd_st = qdrn_tot - qbd;

    /* Widen charges & capacitances to fp64 BEFORE q_lin & Gear-2/Trap NIintegrate! */
    if (dyn1 != dyn0) {
        v16_split_v8d(Cggb,  &dyn0->Cggb,  &dyn1->Cggb);
        v16_split_v8d(Cgdb,  &dyn0->Cgdb,  &dyn1->Cgdb);
        v16_split_v8d(Cgsb,  &dyn0->Cgsb,  &dyn1->Cgsb);
        v16_split_v8d(Cdgb,  &dyn0->Cdgb,  &dyn1->Cdgb);
        v16_split_v8d(Cddb,  &dyn0->Cddb,  &dyn1->Cddb);
        v16_split_v8d(Cdsb,  &dyn0->Cdsb,  &dyn1->Cdsb);
        v16_split_v8d(Csgb,  &dyn0->Csgb,  &dyn1->Csgb);
        v16_split_v8d(Csdb,  &dyn0->Csdb,  &dyn1->Csdb);
        v16_split_v8d(Cssb,  &dyn0->Cssb,  &dyn1->Cssb);
        v16_split_v8d(Cbgb,  &dyn0->Cbgb,  &dyn1->Cbgb);
        v16_split_v8d(Cbdb,  &dyn0->Cbdb,  &dyn1->Cbdb);
        v16_split_v8d(Cbsb,  &dyn0->Cbsb,  &dyn1->Cbsb);
        v16_split_v8d(qb_st, &dyn0->qb_st, &dyn1->qb_st);
        v16_split_v8d(qg_st, &dyn0->qg_st, &dyn1->qg_st);
        v16_split_v8d(qd_st, &dyn0->qd_st, &dyn1->qd_st);

        v8d vbd0 = vbs0_d - vds0_d, vgb0 = vgs0_d - vbs0_d;
        dyn0->q_lin_g = -dyn0->Cggb * vgb0 + dyn0->Cgdb * vbd0 + dyn0->Cgsb * vbs0_d;
        dyn0->q_lin_d = -dyn0->Cdgb * vgb0 + dyn0->Cddb * vbd0 + dyn0->Cdsb * vbs0_d;
        dyn0->q_lin_b = -dyn0->Cbgb * vgb0 + dyn0->Cbdb * vbd0 + dyn0->Cbsb * vbs0_d;

        v8d vbd1 = vbs1_d - vds1_d, vgb1 = vgs1_d - vbs1_d;
        dyn1->q_lin_g = -dyn1->Cggb * vgb1 + dyn1->Cgdb * vbd1 + dyn1->Cgsb * vbs1_d;
        dyn1->q_lin_d = -dyn1->Cdgb * vgb1 + dyn1->Cddb * vbd1 + dyn1->Cdsb * vbs1_d;
        dyn1->q_lin_b = -dyn1->Cbgb * vgb1 + dyn1->Cbdb * vbd1 + dyn1->Cbsb * vbs1_d;
    } else {
        v8d dummy;
        v16_split_v8d(Cggb,  &dyn0->Cggb,  &dummy);
        v16_split_v8d(Cgdb,  &dyn0->Cgdb,  &dummy);
        v16_split_v8d(Cgsb,  &dyn0->Cgsb,  &dummy);
        v16_split_v8d(Cdgb,  &dyn0->Cdgb,  &dummy);
        v16_split_v8d(Cddb,  &dyn0->Cddb,  &dummy);
        v16_split_v8d(Cdsb,  &dyn0->Cdsb,  &dummy);
        v16_split_v8d(Csgb,  &dyn0->Csgb,  &dummy);
        v16_split_v8d(Csdb,  &dyn0->Csdb,  &dummy);
        v16_split_v8d(Cssb,  &dyn0->Cssb,  &dummy);
        v16_split_v8d(Cbgb,  &dyn0->Cbgb,  &dummy);
        v16_split_v8d(Cbdb,  &dyn0->Cbdb,  &dummy);
        v16_split_v8d(Cbsb,  &dyn0->Cbsb,  &dummy);
        v16_split_v8d(qb_st, &dyn0->qb_st, &dummy);
        v16_split_v8d(qg_st, &dyn0->qg_st, &dummy);
        v16_split_v8d(qd_st, &dyn0->qd_st, &dummy);

        v8d vbd0 = vbs0_d - vds0_d, vgb0 = vgs0_d - vbs0_d;
        dyn0->q_lin_g = -dyn0->Cggb * vgb0 + dyn0->Cgdb * vbd0 + dyn0->Cgsb * vbs0_d;
        dyn0->q_lin_d = -dyn0->Cdgb * vgb0 + dyn0->Cddb * vbd0 + dyn0->Cdsb * vbs0_d;
        dyn0->q_lin_b = -dyn0->Cbgb * vgb0 + dyn0->Cbdb * vbd0 + dyn0->Cbsb * vbs0_d;
    }
}

#undef B16P
#undef B16M

/* Evaluate a pair of 8-lane blocks (16 MOSFETs) in 16-wide fp32 + fp64 NIintegrate */
static inline void
bsim4_avx512_eval_pair16_f32(
    const BSIM4Avx512Block * restrict b0,
    const BSIM4Avx512Block * restrict b1,
    const BSIM4Avx512BlockHalfF32 * restrict hf0,
    const BSIM4Avx512BlockHalfF32 * restrict hf1,
    BSIM4Avx512Dyn * restrict dyn0,
    BSIM4Avx512Dyn * restrict dyn1,
    v8d vds0_d, v8d vgs0_d, v8d vbs0_d,
    v8d vds1_d, v8d vgs1_d, v8d vbs1_d,
    double ckt_gmin,
    int reuse_hist0, int reuse_hist1,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3)
{
    v16f vds_f = v16_from_v8d_pair(vds0_d, vds1_d);
    v16f vgs_f = v16_from_v8d_pair(vgs0_d, vgs1_d);
    v16f vbs_f = v16_from_v8d_pair(vbs0_d, vbs1_d);

    BSIM4Avx512IvCvBridge16F32 br16;
    bsim4_avx512_eval_dc_f32(
        hf0, hf1,
        b0->type, b0->m, b0->drainCond, b0->sourceCond,
        b1->type, b1->m, b1->drainCond, b1->sourceCond,
        dyn0, dyn1, &br16,
        vds_f, vgs_f, vbs_f,
        vds0_d, vgs0_d, vbs0_d,
        vds1_d, vgs1_d, vbs1_d,
        (float)ckt_gmin);

    bsim4_avx512_eval_cv_f32(
        hf0, hf1, dyn0, dyn1, &br16,
        vds_f, vgs_f, vbs_f,
        vds0_d, vgs0_d, vbs0_d,
        vds1_d, vgs1_d, vbs1_d);

    bsim4_avx512_integrate_and_assemble(
        b0, dyn0, vds0_d, vgs0_d, vbs0_d, 0, reuse_hist0,
        ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2, s0, s1, s2, s3);

    if (dyn1 != dyn0) {
        bsim4_avx512_integrate_and_assemble(
            b1, dyn1, vds1_d, vgs1_d, vbs1_d, 0, reuse_hist1,
            ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2, s0, s1, s2, s3);
    }
}

/* Evaluate a pair of 8-lane blocks (16 MOSFETs) in 16-wide fp32 + fp64 RHS-only NIintegrate */
static inline void
bsim4_avx512_eval_pair16_f32_rhs_only(
    const BSIM4Avx512Block * restrict b0,
    const BSIM4Avx512Block * restrict b1,
    const BSIM4Avx512BlockHalfF32 * restrict hf0,
    const BSIM4Avx512BlockHalfF32 * restrict hf1,
    BSIM4Avx512Dyn * restrict dyn0,
    BSIM4Avx512Dyn * restrict dyn1,
    v8d vds0_d, v8d vgs0_d, v8d vbs0_d,
    v8d vds1_d, v8d vgs1_d, v8d vbs1_d,
    double ckt_gmin,
    int reuse_hist0, int reuse_hist1,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3)
{
    v16f vds_f = v16_from_v8d_pair(vds0_d, vds1_d);
    v16f vgs_f = v16_from_v8d_pair(vgs0_d, vgs1_d);
    v16f vbs_f = v16_from_v8d_pair(vbs0_d, vbs1_d);

    BSIM4Avx512IvCvBridge16F32 br16;
    bsim4_avx512_eval_dc_f32(
        hf0, hf1,
        b0->type, b0->m, b0->drainCond, b0->sourceCond,
        b1->type, b1->m, b1->drainCond, b1->sourceCond,
        dyn0, dyn1, &br16,
        vds_f, vgs_f, vbs_f,
        vds0_d, vgs0_d, vbs0_d,
        vds1_d, vgs1_d, vbs1_d,
        (float)ckt_gmin);

    bsim4_avx512_eval_cv_f32(
        hf0, hf1, dyn0, dyn1, &br16,
        vds_f, vgs_f, vbs_f,
        vds0_d, vgs0_d, vbs0_d,
        vds1_d, vgs1_d, vbs1_d);

    bsim4_avx512_integrate_rhs_only(
        b0, dyn0, vds0_d, vgs0_d, vbs0_d, reuse_hist0,
        ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2, s0, s1, s2, s3);

    if (dyn1 != dyn0) {
        bsim4_avx512_integrate_rhs_only(
            b1, dyn1, vds1_d, vgs1_d, vbs1_d, reuse_hist1,
            ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2, s0, s1, s2, s3);
    }
}

#endif /* NGSPICE_OPT_SIMD && ARCH_HAS_AVX512 */
#endif /* NGSPICE_BSIM4_AVX512_FP32_H */
