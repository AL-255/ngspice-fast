/*
 * Cortex-X925 / ARMv9.2-A Fissioned 6x128-bit SoA BSIM4v5 & BSIM4v6 Micro-Kernel.
 *
 * Engineered from NVIDIA N1X silicon characterization (SIMD_6x128_N1X_FINDINGS.md):
 *   - Cortex-X925 has 6 unified 128-bit FP/FMA/ASIMD pipes (12 chains saturate FMA/ADD,
 *     7-8 chains saturate fdiv.2d/fsqrt.2d at 0.50 vec/cyc), 4x128b FREE L1D loads
 *     alongside 6x FMA, and 1.62 cyc/lane inline SVE FEXPA exp() (<=1 ULP).
 *   - Monolithic B4A_W=2 (1x128b) suffers 747 static NEON Q-spills, 31.6 KiB L1I, and
 *     14% divider / 17% FMA utilization.
 *   - Fissioning BSIM4 into compact L1D-resident SoA micro-loops over B <= 24 MOSFETs
 *     (nv <= 12 float64x2_t vectors, 192B = 3 cache lines per field, ~12 KiB tile in
 *     64 KiB L1D) keeps <= 12 live NEON regs per loop (ZERO stack spills!), eliminates
 *     branches from hot loops via deferred rare-clamp masks, lets X925's 384-entry ROB
 *     stream 6-12 independent vectors across all 6x128b pipes simultaneously, and
 *     vectorizes l2_assemble across the tile.
 *   - Supports BOTH same-pParam groups (zero gather) AND fmask super-group pooling
 *     (mixed-pParam across small groups of identical feature flags, unlocking 86-99.6%
 *     full-tile utilization even on heavily-partitioned exp_fast mixed-signal decks).
 *   - Also includes a fissioned 6x128b derivative-free FP64 RHS-Only evaluator.
 *
 * Compiled ONCE in b4v6ld.c (#ifdef B4_APPLE_DEFINE_KERNEL) and linked by b4v5ld.c.
 */
#ifndef NGSPICE_BSIM4_SOA12_ARM64_H
#define NGSPICE_BSIM4_SOA12_ARM64_H

#include "ngspice/bsim4_apple_core.h"

#if NGSPICE_OPT_SIMD && ARCH_HAS_6X128_PIPES

#define B4S_MAX_V 12
#define B4S_MAX_W 24

/* Single-group (same BSIM4ApplePParam) fissioned 6x128b SoA full-load evaluator (nact in 1..24) */
extern void bsim4_soa12_eval_batch(
    const BSIM4ApplePParam * restrict pp,
    const BSIM4AppleJct * const jpts[B4S_MAX_W],
    BSIM4AppleCheck * const cpts[B4S_MAX_W],
    BSIM4AppleStamp * const spts[B4S_MAX_W],
    BSIM4AppleL2 * const l2pts[B4S_MAX_W],
    int nact,
    const double vds_in[B4S_MAX_W],
    const double vgs_in[B4S_MAX_W],
    const double vbs_in[B4S_MAX_W],
    double ckt_gmin,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3,
    int dc_only);

/* Super-group (same feature flags, mixed size-dependent pParam) fissioned 6x128b full-load evaluator */
extern void bsim4_soa12_eval_batch_sg(
    const BSIM4ApplePParam * restrict pp_ref,
    const BSIM4ApplePParam * const pp_arr[B4S_MAX_W],
    const BSIM4AppleJct * const jpts[B4S_MAX_W],
    BSIM4AppleCheck * const cpts[B4S_MAX_W],
    BSIM4AppleStamp * const spts[B4S_MAX_W],
    BSIM4AppleL2 * const l2pts[B4S_MAX_W],
    int nact,
    const double vds_in[B4S_MAX_W],
    const double vgs_in[B4S_MAX_W],
    const double vbs_in[B4S_MAX_W],
    double ckt_gmin,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3,
    int dc_only);

/* Single-group fissioned 6x128b derivative-free FP64 RHS-Only evaluator (nact in 1..24) */
extern void bsim4_soa12_eval_batch_rhs_only(
    const BSIM4ApplePParam * restrict pp,
    const BSIM4AppleJct * const jpts[B4S_MAX_W],
    BSIM4AppleCheck * const cpts[B4S_MAX_W],
    BSIM4AppleStamp * const spts[B4S_MAX_W],
    BSIM4AppleL2 * const l2pts[B4S_MAX_W],
    int nact,
    const double vds_in[B4S_MAX_W],
    const double vgs_in[B4S_MAX_W],
    const double vbs_in[B4S_MAX_W],
    double ckt_gmin,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    uint32_t same_mask,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3,
    double out_rd[B4S_MAX_W],
    double out_rg_pos[B4S_MAX_W],
    double out_rb[B4S_MAX_W],
    double out_rs[B4S_MAX_W]);

#ifdef B4_APPLE_DEFINE_KERNEL

typedef float64x2_t b4s_vd;
typedef uint64x2_t  b4s_vm;

static inline b4s_vd b4s_ld(const double *p, int k)        { return vld1q_f64(p + 2 * k); }
static inline void   b4s_st(double *p, int k, b4s_vd v)    { vst1q_f64(p + 2 * k, v); }
static inline b4s_vm b4s_ldm(const uint64_t *p, int k)     { return vld1q_u64(p + 2 * k); }
static inline void   b4s_stm(uint64_t *p, int k, b4s_vm m) { vst1q_u64(p + 2 * k, m); }
static inline b4s_vd b4s_set1(double x)                    { return vdupq_n_f64(x); }
static inline b4s_vd b4s_exp_cl(b4s_vd x, double lo, double hi) {
    return b4a_exp2(vminnmq_f64(vmaxnmq_f64(x, vdupq_n_f64(lo)), vdupq_n_f64(hi)));
}
static inline int b4s_any(b4s_vm m) { return vmaxvq_u32(vreinterpretq_u32_u64(m)) != 0u; }

#define B4S_JCT_LD(jpts, field, k) ((b4s_vd){ (jpts)[2*(k)]->field, (jpts)[2*(k)+1]->field })
static inline b4s_vm b4s_jct_mask(const BSIM4AppleJct * const *jpts, uint16_t bit, int k) {
    b4s_vm r = { (jpts[2*k]->flags & bit) ? ~0ULL : 0ULL,
                 (jpts[2*k+1]->flags & bit) ? ~0ULL : 0ULL };
    return r;
}

/* L1D-resident SoA tile for up to 24 FP64 MOSFETs (12 x float64x2_t).
 * Every array is 192B = exact 3x 64B cache lines (zero same-CL store hazard). */
typedef struct __attribute__((aligned(64))) {
    /* Terminal biases & mode mask */
    double   vds[B4S_MAX_W], vgs[B4S_MAX_W], vbs[B4S_MAX_W];
    double   vbd[B4S_MAX_W], vgd[B4S_MAX_W], vgb[B4S_MAX_W];
    uint64_t m_fwd[B4S_MAX_W];
    double   Vds[B4S_MAX_W], Vgs[B4S_MAX_W], Vbs[B4S_MAX_W];

    /* Stage 1A/1B/1C outputs */
    double Vbseff[B4S_MAX_W], dVbseff_dVb[B4S_MAX_W];
    double Phis[B4S_MAX_W], sqrtPhis[B4S_MAX_W], invSqrtPhis[B4S_MAX_W], dsqrtPhis_dVb[B4S_MAX_W];
    double Xdep[B4S_MAX_W], dXdep_dVb[B4S_MAX_W], sqrtXdep[B4S_MAX_W], invSqrtXdep[B4S_MAX_W], invXdep[B4S_MAX_W];
    double Theta0[B4S_MAX_W], dTheta0_dVb[B4S_MAX_W];
    double Vth[B4S_MAX_W], dVth_dVd[B4S_MAX_W], dVth_dVb[B4S_MAX_W];
    double n[B4S_MAX_W], dn_dVd[B4S_MAX_W], dn_dVb[B4S_MAX_W];
    double vgs_eff[B4S_MAX_W], dvgs_eff_dvg[B4S_MAX_W];
    double vgd_eff[B4S_MAX_W], dvgd_eff_dvg[B4S_MAX_W];
    double Vgs_eff[B4S_MAX_W], dVgs_eff_dVg[B4S_MAX_W];
    double Vgst[B4S_MAX_W];
    double Vgsteff[B4S_MAX_W], dVgsteff_dVg[B4S_MAX_W], dVgsteff_dVd[B4S_MAX_W], dVgsteff_dVb[B4S_MAX_W];

    /* Stage 1D/1E outputs */
    double Weff[B4S_MAX_W], dWeff_dVg[B4S_MAX_W], dWeff_dVb[B4S_MAX_W];
    double Rds[B4S_MAX_W], dRds_dVg[B4S_MAX_W], dRds_dVb[B4S_MAX_W];
    double Abulk0[B4S_MAX_W], dAbulk0_dVb[B4S_MAX_W];
    double Abulk[B4S_MAX_W], dAbulk_dVg[B4S_MAX_W], dAbulk_dVb[B4S_MAX_W];
    double ueff[B4S_MAX_W], inv_ueff[B4S_MAX_W], dueff_dVg[B4S_MAX_W], dueff_dVd[B4S_MAX_W], dueff_dVb[B4S_MAX_W];
    double Esat[B4S_MAX_W], EsatL[B4S_MAX_W], dEsatL_dVg[B4S_MAX_W], dEsatL_dVd[B4S_MAX_W], dEsatL_dVb[B4S_MAX_W];
    double WVCoxRds[B4S_MAX_W], Lambda[B4S_MAX_W], tmp1_lam[B4S_MAX_W];
    double Vgst2Vtm[B4S_MAX_W], tmp2_rw[B4S_MAX_W], tmp3_rw[B4S_MAX_W];
    double Vdsat[B4S_MAX_W], dVdsat_dVg[B4S_MAX_W], dVdsat_dVd[B4S_MAX_W], dVdsat_dVb[B4S_MAX_W];
    double Vdseff[B4S_MAX_W], dVdseff_dVg[B4S_MAX_W], dVdseff_dVd[B4S_MAX_W], dVdseff_dVb[B4S_MAX_W];
    double diffVds[B4S_MAX_W];

    /* Stage 2A/2B & Stage 3A/3B/3C shared/output arrays */
    double invVgst2Vtm[B4S_MAX_W], invEsatL[B4S_MAX_W];
    double Vasat[B4S_MAX_W], dVasat_dVg[B4S_MAX_W], dVasat_dVb[B4S_MAX_W], dVasat_dVd[B4S_MAX_W];
    double CoxeffWovL[B4S_MAX_W];
    double Idl[B4S_MAX_W], dIdl_dVg[B4S_MAX_W], dIdl_dVd[B4S_MAX_W], dIdl_dVb[B4S_MAX_W];
    double FP[B4S_MAX_W], dFP_dVg[B4S_MAX_W];
    double Pvag[B4S_MAX_W], dPvag_dVg[B4S_MAX_W], dPvag_dVb[B4S_MAX_W], dPvag_dVd[B4S_MAX_W];
    double Cclm[B4S_MAX_W], dCclm_dVg[B4S_MAX_W], dCclm_dVb[B4S_MAX_W], dCclm_dVd[B4S_MAX_W];
    double VACLM[B4S_MAX_W], dVACLM_dVg[B4S_MAX_W], dVACLM_dVb[B4S_MAX_W], dVACLM_dVd[B4S_MAX_W];
    double VADIBL[B4S_MAX_W], dVADIBL_dVg[B4S_MAX_W], dVADIBL_dVb[B4S_MAX_W], dVADIBL_dVd[B4S_MAX_W];
    double VADITS[B4S_MAX_W], dVADITS_dVg[B4S_MAX_W], dVADITS_dVd[B4S_MAX_W];
    double VASCBE[B4S_MAX_W], dVASCBE_dVg[B4S_MAX_W], dVASCBE_dVd[B4S_MAX_W], dVASCBE_dVb[B4S_MAX_W];
    double Idsa[B4S_MAX_W], dIdsa_dVg[B4S_MAX_W], dIdsa_dVd[B4S_MAX_W], dIdsa_dVb[B4S_MAX_W];
    double Isub[B4S_MAX_W], Gbg[B4S_MAX_W], Gbd[B4S_MAX_W], Gbb[B4S_MAX_W];
    double cdrain[B4S_MAX_W], Gm[B4S_MAX_W], Gds[B4S_MAX_W], Gmb[B4S_MAX_W];
    double Igidl[B4S_MAX_W], Ggidld[B4S_MAX_W], Ggidlg[B4S_MAX_W], Ggidlb[B4S_MAX_W];
    double Igisl[B4S_MAX_W], Ggisls[B4S_MAX_W], Ggislg[B4S_MAX_W], Ggislb[B4S_MAX_W];
    double gbs[B4S_MAX_W], cbs[B4S_MAX_W], gbd[B4S_MAX_W], cbd[B4S_MAX_W];

    /* C-V & charge assembly arrays (also reused as scratch in P1/P2) */
    double t0[B4S_MAX_W], t1[B4S_MAX_W], t2[B4S_MAX_W], t3[B4S_MAX_W];
    double t4[B4S_MAX_W], t5[B4S_MAX_W], t6[B4S_MAX_W], t7[B4S_MAX_W];
    double qgate[B4S_MAX_W], qbulk[B4S_MAX_W], qdrn[B4S_MAX_W];
    double cggb[B4S_MAX_W], cgsb[B4S_MAX_W], cgdb[B4S_MAX_W];
    double cdgb[B4S_MAX_W], cdsb[B4S_MAX_W], cddb[B4S_MAX_W];
    double cbgb[B4S_MAX_W], cbsb[B4S_MAX_W], cbdb[B4S_MAX_W];
    double qbs[B4S_MAX_W], capbs[B4S_MAX_W], qbd[B4S_MAX_W], capbd[B4S_MAX_W];
    double qg_st[B4S_MAX_W], qd_st[B4S_MAX_W], qb_st[B4S_MAX_W];
    double Cggb[B4S_MAX_W], Cgdb[B4S_MAX_W], Cgsb[B4S_MAX_W];
    double Cdgb[B4S_MAX_W], Cddb[B4S_MAX_W], Cdsb[B4S_MAX_W];
    double Csgb[B4S_MAX_W], Csdb[B4S_MAX_W], Cssb[B4S_MAX_W];
    double Cbgb[B4S_MAX_W], Cbdb[B4S_MAX_W], Cbsb[B4S_MAX_W];
    double qlg[B4S_MAX_W], qld[B4S_MAX_W], qlb[B4S_MAX_W];
    uint64_t mk0[B4S_MAX_W], mk1[B4S_MAX_W];
} BSIM4Soa24;

/* Shared batched log helper: noinline 2x-unrolled loop keeps 0 spills and ~400B L1I
 * while X925's 384-entry ROB streams consecutive pairs across all 6 unified FP pipes. */
__attribute__((noinline))
static void
b4s_log_arr(double * restrict dst, const double * restrict src, int nv)
{
    int k = 0;
    for (; k + 1 < nv; k += 2) {
        b4s_vd r0 = b4a_log2(b4s_ld(src, k));
        b4s_vd r1 = b4a_log2(b4s_ld(src, k + 1));
        b4s_st(dst, k,     r0);
        b4s_st(dst, k + 1, r1);
    }
    if (k < nv)
        b4s_st(dst, k, b4a_log2(b4s_ld(src, k)));
}

/* Shared batched SVE FEXPA exp helper: noinline 3x-unrolled (6 FP64 lanes/iter)
 * saturates X925's 6x128b pipes at 1.62 cyc/lane with 0 spills and prevents 12x L1I bloat. */
__attribute__((noinline))
static void
b4s_exp_arr(double * restrict dst, const double * restrict src, int nv)
{
    int k = 0;
    for (; k + 2 < nv; k += 3) {
        b4s_vd r0 = b4a_exp2(b4s_ld(src, k));
        b4s_vd r1 = b4a_exp2(b4s_ld(src, k + 1));
        b4s_vd r2 = b4a_exp2(b4s_ld(src, k + 2));
        b4s_st(dst, k,     r0);
        b4s_st(dst, k + 1, r1);
        b4s_st(dst, k + 2, r2);
    }
    for (; k < nv; k++)
        b4s_st(dst, k, b4a_exp2(b4s_ld(src, k)));
}

/* Shared batched trap-assisted tunneling helper (full DC: conductance + current) */
__attribute__((noinline))
static void
b4s_trap_tunnel_full(
    const BSIM4AppleJct * const *jpts, uint16_t bit,
    const double * restrict vj_arr,
    double vt_s, double invNvtm_s,
    int rev_field_id,
    double * restrict g_arr, double * restrict c_arr,
    int nv)
{
    const b4s_vd one = b4s_set1(1.0);
    const b4s_vd z0 = b4s_set1(0.0);
    const b4s_vd vt = b4s_set1(vt_s);
    const b4s_vd invNvtm = b4s_set1(invNvtm_s);
    const b4s_vd exp_th = b4s_set1(B4V_EXP_THRESHOLD);
    const b4s_vd nexp_th = b4s_set1(-B4V_EXP_THRESHOLD);
    const b4s_vd max_exp = b4s_set1(B4V_MAX_EXP);
    const b4s_vd min_exp = b4s_set1(B4V_MIN_EXP);

    for (int k = 0; k < nv; k++) {
        b4s_vm mask = b4s_jct_mask(jpts, bit, k);
        if (!b4s_any(mask)) continue;
        b4s_vd revSat;
        switch (rev_field_id) {
            case 0: revSat = B4S_JCT_LD(jpts, SjctRevSat, k); break;
            case 1: revSat = B4S_JCT_LD(jpts, DjctRevSat, k); break;
            case 2: revSat = B4S_JCT_LD(jpts, SswRevSat,  k); break;
            case 3: revSat = B4S_JCT_LD(jpts, DswRevSat,  k); break;
            case 4: revSat = B4S_JCT_LD(jpts, SswgRevSat, k); break;
            default: revSat = B4S_JCT_LD(jpts, DswgRevSat, k); break;
        }
        b4s_vd vj = b4s_ld(vj_arr, k);
        b4s_vd diff = vt - vj;
        b4s_vm m_small = vcltq_f64(diff, vt * b4s_set1(1.0e-3));
        b4s_vd T9_reg = one / vbslq_f64(m_small, one, diff);
        b4s_vd T0_sm  = -vj * invNvtm * b4s_set1(1.0e3);
        b4s_vd T0_reg = -vj * invNvtm * vt * T9_reg;
        b4s_vd T0     = vbslq_f64(m_small, T0_sm, T0_reg);
        b4s_vm m_hi  = vcgtq_f64(T0, exp_th);
        b4s_vm m_lo  = vcltq_f64(T0, nexp_th);
        b4s_vm m_mid = (~m_hi) & (~m_lo) & mask;
        b4s_vd B = vbslq_f64(m_hi, max_exp * (one + T0 - exp_th), min_exp);
        b4s_vd C = vbslq_f64(m_hi, max_exp, z0);
        if (b4s_any(m_mid)) {
            b4s_vd ex = b4s_exp_cl(T0, -B4V_EXP_THRESHOLD, B4V_EXP_THRESHOLD);
            B = vbslq_f64(m_mid, ex, B);
            C = vbslq_f64(m_mid, ex, C);
        }
        b4s_vd dT0_sm  = invNvtm * b4s_set1(1.0e3);
        b4s_vd dT0_reg = vt * invNvtm * (T9_reg + vj * T9_reg * T9_reg);
        b4s_vd dB_dVb  = C * vbslq_f64(m_small, dT0_sm, dT0_reg);
        b4s_vd g_old = b4s_ld(g_arr, k);
        b4s_vd c_old = b4s_ld(c_arr, k);
        b4s_st(g_arr, k, vbslq_f64(mask, g_old + revSat * dB_dVb, g_old));
        b4s_st(c_arr, k, vbslq_f64(mask, c_old - revSat * (B - one), c_old));
    }
}

/* Shared batched trap-assisted tunneling helper (RHS-only: current only) */
__attribute__((noinline))
static void
b4s_trap_tunnel_cur(
    const BSIM4AppleJct * const *jpts, uint16_t bit,
    const double * restrict vj_arr,
    double vt_s, double invNvtm_s,
    int rev_field_id,
    double * restrict c_arr,
    int nv)
{
    const b4s_vd one = b4s_set1(1.0);
    const b4s_vd vt = b4s_set1(vt_s);
    const b4s_vd invNvtm = b4s_set1(invNvtm_s);
    const b4s_vd exp_th = b4s_set1(B4V_EXP_THRESHOLD);
    const b4s_vd nexp_th = b4s_set1(-B4V_EXP_THRESHOLD);
    const b4s_vd max_exp = b4s_set1(B4V_MAX_EXP);
    const b4s_vd min_exp = b4s_set1(B4V_MIN_EXP);

    for (int k = 0; k < nv; k++) {
        b4s_vm mask = b4s_jct_mask(jpts, bit, k);
        if (!b4s_any(mask)) continue;
        b4s_vd revSat;
        switch (rev_field_id) {
            case 0: revSat = B4S_JCT_LD(jpts, SjctRevSat, k); break;
            case 1: revSat = B4S_JCT_LD(jpts, DjctRevSat, k); break;
            case 2: revSat = B4S_JCT_LD(jpts, SswRevSat,  k); break;
            case 3: revSat = B4S_JCT_LD(jpts, DswRevSat,  k); break;
            case 4: revSat = B4S_JCT_LD(jpts, SswgRevSat, k); break;
            default: revSat = B4S_JCT_LD(jpts, DswgRevSat, k); break;
        }
        b4s_vd vj = b4s_ld(vj_arr, k);
        b4s_vd diff = vt - vj;
        b4s_vm m_small = vcltq_f64(diff, vt * b4s_set1(1.0e-3));
        b4s_vd T9_reg = one / vbslq_f64(m_small, one, diff);
        b4s_vd T0     = vbslq_f64(m_small, -vj * invNvtm * b4s_set1(1.0e3), -vj * invNvtm * vt * T9_reg);
        b4s_vm m_hi  = vcgtq_f64(T0, exp_th);
        b4s_vm m_lo  = vcltq_f64(T0, nexp_th);
        b4s_vm m_mid = (~m_hi) & (~m_lo) & mask;
        b4s_vd B = vbslq_f64(m_hi, max_exp * (one + T0 - exp_th), min_exp);
        if (b4s_any(m_mid))
            B = vbslq_f64(m_mid, b4s_exp_cl(T0, -B4V_EXP_THRESHOLD, B4V_EXP_THRESHOLD), B);
        b4s_vd c_old = b4s_ld(c_arr, k);
        b4s_st(c_arr, k, vbslq_f64(mask, c_old - revSat * (B - one), c_old));
    }
}


/* ========================================================================= */
/* Instantiate fissioned stages for BOTH:                                    */
/*   1) B4S_MIXED_PP == 0: Single-group (same BSIM4ApplePParam, zero gather) */
/*   2) B4S_MIXED_PP == 1: fmask Super-Group (mixed size-dependent pParam)   */
/* ========================================================================= */
#define B4S_MIXED_PP 0
#include "ngspice/bsim4_soa12_stages.h"
#undef B4S_MIXED_PP

#define B4S_MIXED_PP 1
#include "ngspice/bsim4_soa12_stages.h"
#undef B4S_MIXED_PP

/* ========================================================================= */
/* Stage 3C: Vectorized L2 Charge Integration & 20-double Stamp Assembly     */
/* Replaces scalar bsim4_apple_l2_assemble_one (was 8.4-18.5% of FP64 load!) */
/* ========================================================================= */
__attribute__((noinline))
static void
b4s_s3c_vec_l2_assemble(
    BSIM4Soa24 * restrict s,
    BSIM4AppleCheck * const cpts[B4S_MAX_W],
    BSIM4AppleStamp * const spts[B4S_MAX_W],
    BSIM4AppleL2 * const l2pts[B4S_MAX_W],
    int nact, int nv,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3)
{
    const b4s_vd vag0 = b4s_set1(ag0);
    const b4s_vd vag1 = b4s_set1(ag1);

    /* 3C-1: Vectorized NIintegrate across nv pairs (branch hoisted outside loop) */
    if (is_gear3) {
        const b4s_vd vag2 = b4s_set1(ag2);
        const b4s_vd vag3 = b4s_set1(ag3);
        for (int k = 0; k < nv; k++) {
            int st0 = cpts[2 * k]->stateBase;
            int st1 = cpts[2 * k + 1]->stateBase;
            b4s_vd qb1 = { s1[st0 + 11], s1[st1 + 11] }, qb2 = { s2[st0 + 11], s2[st1 + 11] }, qb3 = { s3[st0 + 11], s3[st1 + 11] };
            b4s_vd qg1 = { s1[st0 + 13], s1[st1 + 13] }, qg2 = { s2[st0 + 13], s2[st1 + 13] }, qg3 = { s3[st0 + 13], s3[st1 + 13] };
            b4s_vd qd1 = { s1[st0 + 15], s1[st1 + 15] }, qd2 = { s2[st0 + 15], s2[st1 + 15] }, qd3 = { s3[st0 + 15], s3[st1 + 15] };
            b4s_st(s->t0, k, vag3 * qb3 + vag2 * qb2 + vag1 * qb1 + vag0 * b4s_ld(s->qb_st, k));
            b4s_st(s->t1, k, vag3 * qg3 + vag2 * qg2 + vag1 * qg1 + vag0 * b4s_ld(s->qg_st, k));
            b4s_st(s->t2, k, vag3 * qd3 + vag2 * qd2 + vag1 * qd1 + vag0 * b4s_ld(s->qd_st, k));
        }
    } else if (is_gear2) {
        const b4s_vd vag2 = b4s_set1(ag2);
        for (int k = 0; k < nv; k++) {
            int st0 = cpts[2 * k]->stateBase;
            int st1 = cpts[2 * k + 1]->stateBase;
            b4s_vd qb1 = { s1[st0 + 11], s1[st1 + 11] }, qb2 = { s2[st0 + 11], s2[st1 + 11] };
            b4s_vd qg1 = { s1[st0 + 13], s1[st1 + 13] }, qg2 = { s2[st0 + 13], s2[st1 + 13] };
            b4s_vd qd1 = { s1[st0 + 15], s1[st1 + 15] }, qd2 = { s2[st0 + 15], s2[st1 + 15] };
            b4s_st(s->t0, k, vag2 * qb2 + vag1 * qb1 + vag0 * b4s_ld(s->qb_st, k));
            b4s_st(s->t1, k, vag2 * qg2 + vag1 * qg1 + vag0 * b4s_ld(s->qg_st, k));
            b4s_st(s->t2, k, vag2 * qd2 + vag1 * qd1 + vag0 * b4s_ld(s->qd_st, k));
        }
    } else if (is_trap2) {
        for (int k = 0; k < nv; k++) {
            int st0 = cpts[2 * k]->stateBase;
            int st1 = cpts[2 * k + 1]->stateBase;
            b4s_vd qb1  = { s1[st0 + 11], s1[st1 + 11] }, cqb1 = { s1[st0 + 12], s1[st1 + 12] };
            b4s_vd qg1  = { s1[st0 + 13], s1[st1 + 13] }, cqg1 = { s1[st0 + 14], s1[st1 + 14] };
            b4s_vd qd1  = { s1[st0 + 15], s1[st1 + 15] }, cqd1 = { s1[st0 + 16], s1[st1 + 16] };
            b4s_st(s->t0, k, -cqb1 * vag1 + vag0 * (b4s_ld(s->qb_st, k) - qb1));
            b4s_st(s->t1, k, -cqg1 * vag1 + vag0 * (b4s_ld(s->qg_st, k) - qg1));
            b4s_st(s->t2, k, -cqd1 * vag1 + vag0 * (b4s_ld(s->qd_st, k) - qd1));
        }
    } else {
        for (int k = 0; k < nv; k++) {
            int st0 = cpts[2 * k]->stateBase;
            int st1 = cpts[2 * k + 1]->stateBase;
            b4s_vd qb1 = { s1[st0 + 11], s1[st1 + 11] };
            b4s_vd qg1 = { s1[st0 + 13], s1[st1 + 13] };
            b4s_vd qd1 = { s1[st0 + 15], s1[st1 + 15] };
            b4s_st(s->t0, k, vag0 * b4s_ld(s->qb_st, k) + vag1 * qb1);
            b4s_st(s->t1, k, vag0 * b4s_ld(s->qg_st, k) + vag1 * qg1);
            b4s_st(s->t2, k, vag0 * b4s_ld(s->qd_st, k) + vag1 * qd1);
        }
    }

    /* 3C-2: Vectorized mceqq{b,g,d} precompute across nv pairs */
    for (int k = 0; k < nv; k++) {
        b4s_vd mtype = { l2pts[2 * k]->mtype, l2pts[2 * k + 1]->mtype };
        b4s_st(s->t3, k, (b4s_ld(s->t0, k) + vag0 * b4s_ld(s->qlb, k)) * mtype); /* mceqqb */
        b4s_st(s->t4, k, (b4s_ld(s->t1, k) + vag0 * b4s_ld(s->qlg, k)) * mtype); /* mceqqg */
        b4s_st(s->t5, k, (b4s_ld(s->t2, k) + vag0 * b4s_ld(s->qld, k)) * mtype); /* mceqqd */
    }

    /* 3C-3: State0 writeback + 128-bit NEON stamp assembly for l = 0..nact-1 */
    for (int l = 0; l < nact; l++) {
        BSIM4AppleCheck * restrict c  = cpts[l];
        BSIM4AppleL2    * restrict l2 = l2pts[l];
        double          * restrict dst = spts[l]->st;
        int st = c->stateBase;

        double cqb = s->t0[l], cqg = s->t1[l], cqd = s->t2[l];
        l2->base_cqb = cqb;
        l2->base_cqg = cqg;
        l2->base_cqd = cqd;

        s0[st + 0]  = s->vbd[l];
        s0[st + 1]  = s->vbs[l];
        s0[st + 2]  = s->vgs[l];
        s0[st + 3]  = s->vds[l];
        s0[st + 11] = s->qb_st[l];
        s0[st + 12] = cqb;
        s0[st + 13] = s->qg_st[l];
        s0[st + 14] = cqg;
        s0[st + 15] = s->qd_st[l];
        s0[st + 16] = cqd;

        double mceqqb = s->t3[l], mceqqg = s->t4[l], mceqqd = s->t5[l];
        dst[0] = l2->mdc_rhsd - mceqqd;
        dst[1] = mceqqg;
        dst[2] = l2->mdc_rhsb - mceqqb;
        dst[3] = l2->mdc_rhss + mceqqg + mceqqb + mceqqd;

        b4s_vd vmag = b4s_set1(l2->m * ag0);

        /* Gate row: dst[4..7] */
        b4s_vd vg01 = vmulq_f64((b4s_vd){ s->Cggb[l], s->Cgdb[l] }, vmag);
        double v36  = s->Cgsb[l] * (l2->m * ag0);
        b4s_vd vg23 = { v36, -(vgetq_lane_f64(vg01, 0) + vgetq_lane_f64(vg01, 1) + v36) };
        vst1q_f64(&dst[4], vg01);
        vst1q_f64(&dst[6], vg23);

        /* Drain row: dst[8..11] = mdc{44,46,47,48} + {mgcddb, mgcdgb, -mgcdsb, sum} */
        double mgcdgb = s->Cdgb[l] * (l2->m * ag0);
        double mgcddb = s->Cddb[l] * (l2->m * ag0);
        double mgcdsb = s->Cdsb[l] * (l2->m * ag0);
        vst1q_f64(&dst[8],  vaddq_f64(vld1q_f64(&l2->mdc44), (b4s_vd){ mgcddb, mgcdgb }));
        vst1q_f64(&dst[10], vaddq_f64(vld1q_f64(&l2->mdc47), (b4s_vd){ -mgcdsb, mgcdgb + mgcddb + mgcdsb }));

        /* Source row: dst[12..15] = mdc{51,52,53,55} + {-mgcsdb, mgcsgb, mgcssb, sum} */
        double mgcsgb = s->Csgb[l] * (l2->m * ag0);
        double mgcsdb = s->Csdb[l] * (l2->m * ag0);
        double mgcssb = s->Cssb[l] * (l2->m * ag0);
        vst1q_f64(&dst[12], vaddq_f64(vld1q_f64(&l2->mdc51), (b4s_vd){ -mgcsdb, mgcsgb }));
        vst1q_f64(&dst[14], vaddq_f64(vld1q_f64(&l2->mdc53), (b4s_vd){ mgcssb, mgcsgb + mgcsdb + mgcssb }));

        /* Bulk row: dst[16..19] = mdc{58,59,60,61} + {mgcbdb, mgcbgb, mgcbsb, -sum} */
        double mgcbgb = s->Cbgb[l] * (l2->m * ag0);
        double mgcbdb = s->Cbdb[l] * (l2->m * ag0);
        double mgcbsb = s->Cbsb[l] * (l2->m * ag0);
        vst1q_f64(&dst[16], vaddq_f64(vld1q_f64(&l2->mdc58), (b4s_vd){ mgcbdb, mgcbgb }));
        vst1q_f64(&dst[18], vaddq_f64(vld1q_f64(&l2->mdc60), (b4s_vd){ mgcbsb, -(mgcbgb + mgcbdb + mgcbsb) }));
    }
}

/* Shared DC-only scatter helper (OP / DC sweep when !transient) */
__attribute__((noinline))
static void
b4s_dc_only_scatter(
    const BSIM4Soa24 * restrict s,
    BSIM4AppleCheck * const cpts[B4S_MAX_W],
    BSIM4AppleStamp * const spts[B4S_MAX_W],
    BSIM4AppleL2 * const l2pts[B4S_MAX_W],
    int nact,
    double * restrict s0)
{
    for (int l = 0; l < nact; l++) {
        int st = cpts[l]->stateBase;
        double vd = s->vds[l], vg = s->vgs[l], vb = s->vbs[l], vbd = s->vbd[l];
        s0[st + 0]  = vbd;
        s0[st + 1]  = vb;
        s0[st + 2]  = vg;
        s0[st + 3]  = vd;
        s0[st + 4]  = vb;
        s0[st + 5]  = vbd;
        s0[st + 6]  = vb;
        s0[st + 7]  = vg;
        s0[st + 8]  = vg;
        s0[st + 9]  = 0.0;
        s0[st + 10] = vd;
        s0[st + 27] = 0.0;
        const BSIM4AppleL2 * restrict l2 = l2pts[l];
        double * restrict dst = spts[l]->st;
        dst[0]  = l2->mdc_rhsd;
        dst[1]  = 0.0;
        dst[2]  = l2->mdc_rhsb;
        dst[3]  = l2->mdc_rhss;
        dst[4]  = 0.0; dst[5] = 0.0; dst[6] = 0.0; dst[7] = 0.0;
        dst[8]  = l2->mdc44; dst[9]  = l2->mdc46; dst[10] = l2->mdc47; dst[11] = l2->mdc48;
        dst[12] = l2->mdc51; dst[13] = l2->mdc52; dst[14] = l2->mdc53; dst[15] = l2->mdc55;
        dst[16] = l2->mdc58; dst[17] = l2->mdc59; dst[18] = l2->mdc60; dst[19] = l2->mdc61;
    }
}

/* ========================================================================= */
/* Entrypoint 1: Single-group (same BSIM4ApplePParam) Fissioned 6x128b SoA   */
/* ========================================================================= */
void
bsim4_soa12_eval_batch(
    const BSIM4ApplePParam * restrict pp,
    const BSIM4AppleJct * const jpts[B4S_MAX_W],
    BSIM4AppleCheck * const cpts[B4S_MAX_W],
    BSIM4AppleStamp * const spts[B4S_MAX_W],
    BSIM4AppleL2 * const l2pts[B4S_MAX_W],
    int nact,
    const double vds_in[B4S_MAX_W],
    const double vgs_in[B4S_MAX_W],
    const double vbs_in[B4S_MAX_W],
    double ckt_gmin,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3,
    int dc_only)
{
    BSIM4Soa24 tile;
    const int nv = (nact + 1) >> 1;
    const int npad = nv << 1;

    for (int l = 0; l < nact; l++) {
        double vd = vds_in[l], vg = vgs_in[l], vb = vbs_in[l];
        cpts[l]->last_vds = vd;
        cpts[l]->last_vgs = vg;
        cpts[l]->last_vbs = vb;
        tile.vds[l] = vd;
        tile.vgs[l] = vg;
        tile.vbs[l] = vb;
    }
    if (nact < npad) {
        tile.vds[nact] = tile.vds[nact - 1];
        tile.vgs[nact] = tile.vgs[nact - 1];
        tile.vbs[nact] = tile.vbs[nact - 1];
    }

    /* Phase 1: Fissioned Vth, Vgsteff, Weff/Rds/Abulk, Mobility, Vdsat/Vdseff */
    b4s_s1a_vbseff_xdep_same(pp, &tile, nv);
    b4s_s1b_sce_vth_n_same(pp, &tile, nv);
    for (int l = 0; l < nact; l++) spts[l]->von = tile.Vth[l];
    b4s_s1c_poly_vgsteff_same(pp, &tile, nv);
    b4s_s1d_weff_rds_abulk_same(pp, &tile, nv);
    b4s_s1e_mob_vdseff_same(pp, &tile, nv);

    /* Phase 2: Fissioned Vasat/Idl/CLM/DIBL/DITS + Ids/GIDL/Diodes/DC scatter */
    b4s_s2a_vasat_idl_va_same(pp, &tile, nv);
    b4s_s2b_ids_diode_dc_same(pp, &tile, jpts, cpts, spts, l2pts, nact, nv, ckt_gmin);

    /* Phase 3: Fissioned Intrinsic C-V + Junction/Overlap C + Vector L2 Assemble */
    if (!dc_only) {
        b4s_s3a_capmod2_cv_same(pp, &tile, nv);
        b4s_s3b_jct_ov_cap_same(pp, &tile, jpts, l2pts, nact, nv);
        b4s_s3c_vec_l2_assemble(&tile, cpts, spts, l2pts, nact, nv,
                                ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2,
                                s0, s1, s2, s3);
    } else {
        b4s_dc_only_scatter(&tile, cpts, spts, l2pts, nact, s0);
    }
}

/* ========================================================================= */
/* Entrypoint 2: fmask Super-Group (mixed size-dependent pParam) 6x128b SoA  */
/* ========================================================================= */
void
bsim4_soa12_eval_batch_sg(
    const BSIM4ApplePParam * restrict pp_ref,
    const BSIM4ApplePParam * const pp_arr[B4S_MAX_W],
    const BSIM4AppleJct * const jpts[B4S_MAX_W],
    BSIM4AppleCheck * const cpts[B4S_MAX_W],
    BSIM4AppleStamp * const spts[B4S_MAX_W],
    BSIM4AppleL2 * const l2pts[B4S_MAX_W],
    int nact,
    const double vds_in[B4S_MAX_W],
    const double vgs_in[B4S_MAX_W],
    const double vbs_in[B4S_MAX_W],
    double ckt_gmin,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3,
    int dc_only)
{
    BSIM4Soa24 tile;
    const int nv = (nact + 1) >> 1;
    const int npad = nv << 1;

    for (int l = 0; l < nact; l++) {
        double vd = vds_in[l], vg = vgs_in[l], vb = vbs_in[l];
        cpts[l]->last_vds = vd;
        cpts[l]->last_vgs = vg;
        cpts[l]->last_vbs = vb;
        tile.vds[l] = vd;
        tile.vgs[l] = vg;
        tile.vbs[l] = vb;
    }
    if (nact < npad) {
        tile.vds[nact] = tile.vds[nact - 1];
        tile.vgs[nact] = tile.vgs[nact - 1];
        tile.vbs[nact] = tile.vbs[nact - 1];
    }

    b4s_s1a_vbseff_xdep_sg(pp_ref, pp_arr, &tile, nv);
    b4s_s1b_sce_vth_n_sg(pp_ref, pp_arr, &tile, nv);
    for (int l = 0; l < nact; l++) spts[l]->von = tile.Vth[l];
    b4s_s1c_poly_vgsteff_sg(pp_ref, pp_arr, &tile, nv);
    b4s_s1d_weff_rds_abulk_sg(pp_ref, pp_arr, &tile, nv);
    b4s_s1e_mob_vdseff_sg(pp_ref, pp_arr, &tile, nv);

    b4s_s2a_vasat_idl_va_sg(pp_ref, pp_arr, &tile, nv);
    b4s_s2b_ids_diode_dc_sg(pp_ref, pp_arr, &tile, jpts, cpts, spts, l2pts, nact, nv, ckt_gmin);

    if (!dc_only) {
        b4s_s3a_capmod2_cv_sg(pp_ref, pp_arr, &tile, nv);
        b4s_s3b_jct_ov_cap_sg(pp_ref, pp_arr, &tile, jpts, l2pts, nact, nv);
        b4s_s3c_vec_l2_assemble(&tile, cpts, spts, l2pts, nact, nv,
                                ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2,
                                s0, s1, s2, s3);
    } else {
        b4s_dc_only_scatter(&tile, cpts, spts, l2pts, nact, s0);
    }
}

/* ========================================================================= */
/* Wave B4: Fissioned 6x128b Derivative-Free FP64 RHS-Only Kernel            */
/* Split into 4 zero-spill stages over BSIM4Soa24 (B <= 24, nv <= 12).       */
/* ========================================================================= */

__attribute__((noinline))
static void
b4s_rhs_s1_vth_vgsteff(const BSIM4ApplePParam * restrict pp, BSIM4Soa24 * restrict s, int nv)
{
    const b4s_vd z0 = b4s_set1(0.0);
    const b4s_vd one = b4s_set1(1.0);
    const b4s_vd half = b4s_set1(0.5);
    const b4s_vd two = b4s_set1(2.0);
    const b4s_vd exp_th = b4s_set1(B4V_EXP_THRESHOLD);
    const b4s_vd nexp_th = b4s_set1(-B4V_EXP_THRESHOLD);
    const b4s_vd max_exp = b4s_set1(B4V_MAX_EXP);
    const b4s_vd min_exp = b4s_set1(B4V_MIN_EXP);

    /* R1-1: Mode swap, Vbseff, Phis, sqrtPhis, Xdep, sqrtXdep, invXdep */
    b4s_vm any_vbsc_lt = vdupq_n_u64(0ULL);
    for (int k = 0; k < nv; k++) {
        b4s_vd vds = b4s_ld(s->vds, k), vgs = b4s_ld(s->vgs, k), vbs = b4s_ld(s->vbs, k);
        b4s_vd vbd = vbs - vds, vgd = vgs - vds, vgb = vgs - vbs;
        b4s_vm m_fwd = vcgeq_f64(vds, z0);
        b4s_vd Vds = vbslq_f64(m_fwd, vds, -vds);
        b4s_vd Vbs = vbslq_f64(m_fwd, vbs, vbd);
        b4s_st(s->vbd, k, vbd); b4s_st(s->vgd, k, vgd); b4s_st(s->vgb, k, vgb);
        b4s_stm(s->m_fwd, k, m_fwd);
        b4s_st(s->Vds, k, Vds); b4s_st(s->Vbs, k, Vbs);

        b4s_vd T0 = Vbs - b4s_set1(pp->vbsc + 0.001);
        b4s_vd T1 = vsqrtq_f64(vmaxnmq_f64(T0 * T0 - b4s_set1(0.004 * pp->vbsc), b4s_set1(1.0e-300)));
        any_vbsc_lt = vorrq_u64(any_vbsc_lt, vcltq_f64(T0, z0));
        b4s_st(s->t0, k, T0);
        b4s_st(s->t1, k, T1);
        b4s_st(s->Vbseff, k, b4s_set1(pp->vbsc) + half * (T0 + T1));
    }
    if (__builtin_expect(b4s_any(any_vbsc_lt), 0)) {
        for (int k = 0; k < nv; k++) {
            b4s_vd T0 = b4s_ld(s->t0, k), T1 = b4s_ld(s->t1, k);
            b4s_vm m_ge = vcgeq_f64(T0, z0);
            b4s_vd T2 = b4s_set1(-0.002) / (T1 - T0);
            b4s_st(s->Vbseff, k, vbslq_f64(m_ge, b4s_ld(s->Vbseff, k), b4s_set1(pp->vbsc) * (one + T2)));
        }
    }
    for (int k = 0; k < nv; k++) {
        b4s_vd Vbseff = b4s_ld(s->Vbseff, k);
        b4s_vd T0 = b4s_set1(pp->phi_095 - 0.001) - Vbseff;
        b4s_vd T1 = vsqrtq_f64(vmaxnmq_f64(T0 * T0 + b4s_set1(0.004 * pp->phi_095), b4s_set1(1.0e-300)));
        Vbseff = b4s_set1(pp->phi_095) - half * (T0 + T1);
        b4s_vd Phis = b4s_set1(pp->phi) - Vbseff;
        b4s_vd sqrtPhis = vsqrtq_f64(vmaxnmq_f64(Phis, b4s_set1(1.0e-300)));
        b4s_vd invSqrtPhis = one / sqrtPhis;
        b4s_vd Xdep = b4s_set1(pp->xdep0OverSqrtPhi) * sqrtPhis;
        b4s_vd sqrtXdep = vsqrtq_f64(vmaxnmq_f64(Xdep, b4s_set1(1.0e-300)));
        b4s_st(s->Vbseff, k, Vbseff);
        b4s_st(s->sqrtPhis, k, sqrtPhis);
        b4s_st(s->invSqrtPhis, k, invSqrtPhis);
        b4s_st(s->Xdep, k, Xdep);
        b4s_st(s->sqrtXdep, k, sqrtXdep);
        b4s_st(s->invXdep, k, b4s_set1(1.0 / pp->xdep0OverSqrtPhi) * invSqrtPhis);
    }

    /* R1-2: lt1, Theta0, optional dvt0w, DIBL, Vth, n, optional dvtp0 */
    b4s_vm any_th = vdupq_n_u64(0ULL);
    for (int k = 0; k < nv; k++) {
        b4s_vd T0 = b4s_set1(pp->dvt2) * b4s_ld(s->Vbseff, k);
        b4s_vm m_ge = vcgeq_f64(T0, b4s_set1(-0.5));
        b4s_vd T1 = one + T0;
        if (__builtin_expect(!b4s_any(~m_ge), 1)) {
            /* fast path */
        } else {
            T1 = vbslq_f64(m_ge, T1, (one + b4s_set1(3.0) * T0) / (b4s_set1(3.0) + b4s_set1(8.0) * T0));
        }
        b4s_vd arg = b4s_set1(pp->dvt1_leff) / (b4s_set1(pp->factor1) * b4s_ld(s->sqrtXdep, k) * T1);
        b4s_vm m_lt = vcltq_f64(arg, exp_th);
        any_th = vorrq_u64(any_th, m_lt);
        b4s_stm(s->mk0, k, m_lt);
        b4s_st(s->t0, k, vminnmq_f64(vmaxnmq_f64(arg, b4s_set1(-100.0)), exp_th));
        b4s_st(s->Theta0, k, b4s_set1(1.0 / (B4V_MAX_EXP - 2.0)));
    }
    if (b4s_any(any_th)) {
        b4s_exp_arr(s->t1, s->t0, nv);
        for (int k = 0; k < nv; k++) {
            b4s_vm m_lt = b4s_ldm(s->mk0, k);
            b4s_vd T1 = b4s_ld(s->t1, k);
            b4s_vd T2 = T1 - one;
            b4s_vd T4 = T2 * T2 + two * T1 * min_exp;
            b4s_st(s->Theta0, k, vbslq_f64(m_lt, T1 / T4, b4s_ld(s->Theta0, k)));
        }
    }

    /* Optional dvt0w (store in s->t2) */
    for (int k = 0; k < nv; k++) b4s_st(s->t2, k, z0);
    if (pp->f_dvt0w) {
        b4s_vm any_w = vdupq_n_u64(0ULL);
        for (int k = 0; k < nv; k++) {
            b4s_vd T0w = b4s_set1(pp->dvt2w) * b4s_ld(s->Vbseff, k);
            b4s_vm m_ge = vcgeq_f64(T0w, b4s_set1(-0.5));
            b4s_vd T1w = one + T0w;
            if (__builtin_expect(b4s_any(~m_ge), 0))
                T1w = vbslq_f64(m_ge, T1w, (one + b4s_set1(3.0) * T0w) / (b4s_set1(3.0) + b4s_set1(8.0) * T0w));
            b4s_vd arg = b4s_set1(pp->dvt1w_weff_leff) / (b4s_set1(pp->factor1) * b4s_ld(s->sqrtXdep, k) * T1w);
            b4s_vm m_lt = vcltq_f64(arg, exp_th);
            any_w = vorrq_u64(any_w, m_lt);
            b4s_stm(s->mk0, k, m_lt);
            b4s_st(s->t0, k, vminnmq_f64(vmaxnmq_f64(arg, b4s_set1(-100.0)), exp_th));
            b4s_st(s->t2, k, b4s_set1(pp->dvt0w * pp->V0 / (B4V_MAX_EXP - 2.0)));
        }
        if (b4s_any(any_w)) {
            b4s_exp_arr(s->t1, s->t0, nv);
            for (int k = 0; k < nv; k++) {
                b4s_vm m_lt = b4s_ldm(s->mk0, k);
                b4s_vd T1 = b4s_ld(s->t1, k);
                b4s_vd T2 = T1 - one;
                b4s_vd T4 = T2 * T2 + two * T1 * min_exp;
                b4s_st(s->t2, k, vbslq_f64(m_lt, b4s_set1(pp->dvt0w * pp->V0) * (T1 / T4), b4s_ld(s->t2, k)));
            }
        }
    }

    /* DIBL + Vth + n */
    const double vth_vb_coeff = -pp->k2ox + pp->k3b * pp->vthNarrowW + pp->kt2_TempRatio;
    for (int k = 0; k < nv; k++) {
        b4s_vd Vbseff = b4s_ld(s->Vbseff, k), Vds = b4s_ld(s->Vds, k), Theta0 = b4s_ld(s->Theta0, k);
        b4s_vd T3 = b4s_set1(pp->eta0) + b4s_set1(pp->etab) * Vbseff;
        b4s_vm m_lt = vcltq_f64(T3, b4s_set1(1.0e-4));
        if (__builtin_expect(b4s_any(m_lt), 0))
            T3 = vbslq_f64(m_lt, (b4s_set1(2.0e-4) - T3) / (b4s_set1(3.0) - b4s_set1(2.0e4) * T3), T3);
        b4s_vd DIBL_Sft = T3 * b4s_set1(pp->theta0vb0) * Vds;
        b4s_vd Vth = b4s_set1(pp->vth_const_T1) + b4s_set1(pp->k1ox * pp->lpebFactor) * b4s_ld(s->sqrtPhis, k)
                   + b4s_set1(vth_vb_coeff) * Vbseff
                   - b4s_set1(pp->dvt0 * pp->V0) * Theta0 - b4s_ld(s->t2, k) - DIBL_Sft;
        b4s_st(s->Vth, k, Vth);

        b4s_vd tmp2 = b4s_set1(pp->nfactor * B4V_EPSSI) * b4s_ld(s->invXdep, k);
        b4s_vd tmp3 = b4s_set1(pp->cdsc) + b4s_set1(pp->cdscb) * Vbseff + b4s_set1(pp->cdscd) * Vds;
        b4s_vd tmp4 = (tmp2 + tmp3 * Theta0 + b4s_set1(pp->cit)) * b4s_set1(pp->invCoxe);
        b4s_vm m_ge = vcgeq_f64(tmp4, b4s_set1(-0.5));
        b4s_vd n = one + tmp4;
        if (__builtin_expect(b4s_any(~m_ge), 0))
            n = vbslq_f64(m_ge, n, (one + b4s_set1(3.0) * tmp4) / (b4s_set1(3.0) + b4s_set1(8.0) * tmp4));
        b4s_st(s->n, k, n);
    }

    if (pp->f_dvtp0) {
        b4s_vm any_ge = vdupq_n_u64(0ULL);
        for (int k = 0; k < nv; k++) {
            b4s_vd T0 = -b4s_set1(pp->dvtp1) * b4s_ld(s->Vds, k);
            b4s_vm m_ge = vcgeq_f64(T0, nexp_th);
            any_ge = vorrq_u64(any_ge, m_ge);
            b4s_stm(s->mk0, k, m_ge);
            b4s_st(s->t0, k, vminnmq_f64(vmaxnmq_f64(T0, nexp_th), b4s_set1(100.0)));
            b4s_st(s->t1, k, min_exp);
        }
        if (b4s_any(any_ge)) {
            b4s_exp_arr(s->t2, s->t0, nv);
            for (int k = 0; k < nv; k++)
                b4s_st(s->t1, k, vbslq_f64(b4s_ldm(s->mk0, k), b4s_ld(s->t2, k), min_exp));
        }
        for (int k = 0; k < nv; k++) {
            b4s_vd T3 = b4s_set1(pp->leff) + b4s_set1(pp->dvtp0) * (one + b4s_ld(s->t1, k));
            b4s_st(s->t0, k, b4s_set1(pp->leff) / T3);
        }
        b4s_log_arr(s->t1, s->t0, nv);
        for (int k = 0; k < nv; k++)
            b4s_st(s->Vth, k, b4s_ld(s->Vth, k) - b4s_ld(s->n, k) * b4s_set1(pp->vtm) * b4s_ld(s->t1, k));
    }

    /* R1-3: Poly Depletion (val only) + Vgst + Vgsteff */
    b4s_vm any_mid1 = vdupq_n_u64(0ULL), any_mid2 = vdupq_n_u64(0ULL);
    for (int k = 0; k < nv; k++) {
        b4s_vm m_fwd = b4s_ldm(s->m_fwd, k);
        b4s_vd V_pri = vbslq_f64(m_fwd, b4s_ld(s->vgs, k), b4s_ld(s->vgd, k));
        b4s_vd Vgs_eff = pp->f_ngate_valid ? va_poly_depletion_val(pp->vfb_plus_phi, pp->polyT1, V_pri) : V_pri;
        b4s_vd Vgst = Vgs_eff - b4s_ld(s->Vth, k);
        b4s_vd n = b4s_ld(s->n, k);
        b4s_vd inv_nvtm = (one / n) * b4s_set1(1.0 / pp->vtm);

        b4s_vd T1 = b4s_set1(pp->mstar) * Vgst;
        b4s_vd T2 = T1 * inv_nvtm;
        b4s_vm m_hi = vcgtq_f64(T2, exp_th), m_lo = vcltq_f64(T2, nexp_th);
        b4s_vm m_mid = (~m_hi) & (~m_lo);
        any_mid1 = vorrq_u64(any_mid1, m_mid);
        b4s_st(s->Vgs_eff, k, Vgs_eff);
        b4s_st(s->Vgst, k, Vgst);
        b4s_stm(s->mk0, k, m_mid);
        b4s_st(s->t0, k, vminnmq_f64(vmaxnmq_f64(T2, nexp_th), exp_th));
        b4s_st(s->t1, k, vbslq_f64(m_hi, T1, b4s_set1(pp->vtm * B4V_LOG1P_MIN_EXP) * n));

        b4s_vd T2b = (b4s_set1(pp->voffcbn) - b4s_set1(1.0 - pp->mstar) * Vgst) * inv_nvtm;
        b4s_vm m2_lo = vcltq_f64(T2b, nexp_th), m2_hi = vcgtq_f64(T2b, exp_th);
        b4s_vm m2_mid = (~m2_lo) & (~m2_hi);
        any_mid2 = vorrq_u64(any_mid2, m2_mid);
        b4s_stm(s->mk1, k, m2_mid);
        b4s_st(s->t2, k, vminnmq_f64(vmaxnmq_f64(T2b, nexp_th), exp_th));
        b4s_st(s->t3, k, b4s_set1(pp->mstar) + b4s_set1(pp->coxe_ov_cdep0) * vbslq_f64(m2_lo, min_exp, max_exp) * n);
    }
    if (b4s_any(any_mid1)) {
        b4s_exp_arr(s->t4, s->t0, nv);
        for (int k = 0; k < nv; k++) b4s_st(s->t4, k, one + b4s_ld(s->t4, k));
        b4s_log_arr(s->t5, s->t4, nv);
        for (int k = 0; k < nv; k++)
            b4s_st(s->t1, k, vbslq_f64(b4s_ldm(s->mk0, k), b4s_ld(s->n, k) * b4s_set1(pp->vtm) * b4s_ld(s->t5, k), b4s_ld(s->t1, k)));
    }
    if (b4s_any(any_mid2)) {
        b4s_exp_arr(s->t4, s->t2, nv);
        for (int k = 0; k < nv; k++)
            b4s_st(s->t3, k, vbslq_f64(b4s_ldm(s->mk1, k), b4s_set1(pp->mstar) + b4s_ld(s->n, k) * b4s_set1(pp->coxe_ov_cdep0) * b4s_ld(s->t4, k), b4s_ld(s->t3, k)));
    }
    for (int k = 0; k < nv; k++)
        b4s_st(s->Vgsteff, k, b4s_ld(s->t1, k) / b4s_ld(s->t3, k));
}

__attribute__((noinline))
static void
b4s_rhs_s2_mob_ids(const BSIM4ApplePParam * restrict pp, BSIM4Soa24 * restrict s, int nv)
{
    const b4s_vd z0 = b4s_set1(0.0);
    const b4s_vd one = b4s_set1(1.0);
    const b4s_vd half = b4s_set1(0.5);
    const b4s_vd two = b4s_set1(2.0);
    const b4s_vd exp_th = b4s_set1(B4V_EXP_THRESHOLD);
    const b4s_vd max_exp = b4s_set1(B4V_MAX_EXP);
    const b4s_vd epssi = b4s_set1(B4V_EPSSI);

    /* R2-1: Weff, Rds, Abulk0, Abulk, ueff, inv_ueff, Esat, EsatL, Lambda */
    for (int k = 0; k < nv; k++) {
        b4s_vd Vgsteff = b4s_ld(s->Vgsteff, k);
        b4s_vd Vbseff  = b4s_ld(s->Vbseff, k);
        b4s_vd T9_phi  = b4s_ld(s->sqrtPhis, k) - b4s_set1(pp->sqrtPhi);

        b4s_vd Weff = b4s_set1(pp->weff) - two * (b4s_set1(pp->dwg) * Vgsteff + b4s_set1(pp->dwb) * T9_phi);
        b4s_vm m_w = vcltq_f64(Weff, b4s_set1(2.0e-8));
        if (__builtin_expect(b4s_any(m_w), 0))
            Weff = vbslq_f64(m_w, b4s_set1(2.0e-8) * (b4s_set1(4.0e-8) - Weff) / (b4s_set1(6.0e-8) - two * Weff), Weff);
        b4s_st(s->Weff, k, Weff);

        b4s_vd T2r = one / (one + b4s_set1(pp->prwg) * Vgsteff) + b4s_set1(pp->prwb) * T9_phi;
        b4s_vd Rds = b4s_set1(pp->rdswmin) + (T2r + vsqrtq_f64(T2r * T2r + b4s_set1(0.01))) * b4s_set1(pp->rds0_half);
        b4s_st(s->Rds, k, Rds);
        b4s_st(s->WVCoxRds, k, Weff * b4s_set1(pp->vsattemp * pp->coxe) * Rds);

        b4s_vd T1a = b4s_set1(0.5 * pp->k1ox * pp->lpebFactor) * b4s_ld(s->invSqrtPhis, k)
                   + b4s_set1(pp->k2ox - pp->k3b * pp->vthNarrowW);
        b4s_vd T9x = vsqrtq_f64(vmaxnmq_f64(b4s_set1(pp->xj) * b4s_ld(s->Xdep, k), z0));
        b4s_vd T5a = b4s_set1(pp->leff) / (b4s_set1(pp->leff) + two * T9x);
        b4s_vd Ab0 = one + T1a * (b4s_set1(pp->a0) * T5a + b4s_set1(pp->b0_ov_wb1));
        b4s_vd Ab  = Ab0 - T1a * b4s_set1(pp->ags_a0) * (T5a * T5a * T5a) * Vgsteff;
        b4s_vm m_a0 = vcltq_f64(Ab0, b4s_set1(0.1));
        if (__builtin_expect(b4s_any(m_a0), 0))
            Ab0 = vbslq_f64(m_a0, (b4s_set1(0.2) - Ab0) / (b4s_set1(3.0) - b4s_set1(20.0) * Ab0), Ab0);
        b4s_vm m_ab = vcltq_f64(Ab, b4s_set1(0.1));
        if (__builtin_expect(b4s_any(m_ab), 0))
            Ab = vbslq_f64(m_ab, (b4s_set1(0.2) - Ab) / (b4s_set1(3.0) - b4s_set1(20.0) * Ab), Ab);
        b4s_vd Tk = b4s_set1(pp->keta) * Vbseff;
        b4s_vm m_k = vcgeq_f64(Tk, b4s_set1(-0.9));
        b4s_vd T0k = one / (one + Tk);
        if (__builtin_expect(b4s_any(~m_k), 0))
            T0k = vbslq_f64(m_k, T0k, (b4s_set1(17.0) + b4s_set1(20.0) * Tk) / (b4s_set1(0.8) + Tk));
        b4s_st(s->Abulk0, k, Ab0 * T0k);
        b4s_st(s->Abulk,  k, Ab * T0k);

        /* Mobility */
        b4s_vd Vth = b4s_ld(s->Vth, k);
        b4s_vd T0m = Vgsteff + Vth + Vth;
        b4s_vd T2m = b4s_set1(pp->ua) + b4s_set1(pp->uc) * Vbseff;
        b4s_vd T3m = T0m * b4s_set1(pp->invToxe);
        b4s_vd T5m;
        if (!pp->has_ud) {
            T5m = T3m * (T2m + b4s_set1(pp->ub) * T3m);
        } else if (!pp->is_v6) {
            b4s_vd invT3 = one / T3m;
            T5m = T3m * (T2m + b4s_set1(pp->ub) * T3m) + b4s_set1(pp->ud) * invT3 * invT3 * Vth * Vth;
        } else {
            b4s_vd T12 = vsqrtq_f64(Vth * Vth + b4s_set1(0.0001));
            b4s_vd T10 = b4s_set1(pp->toxe) / (Vgsteff + two * T12);
            T5m = T3m * (T2m + b4s_set1(pp->ub) * T3m) + b4s_set1(pp->ud) * T10 * T10 * Vth * Vth;
        }
        b4s_vm m_den = vcgeq_f64(T5m, b4s_set1(-0.8));
        b4s_vd Den = one + T5m;
        if (__builtin_expect(b4s_any(~m_den), 0))
            Den = vbslq_f64(m_den, Den, (b4s_set1(0.6) + T5m) / (b4s_set1(7.0) + b4s_set1(10.0) * T5m));
        b4s_vd ueff = b4s_set1(pp->u0temp) / Den;
        b4s_vd inv_ueff = Den * b4s_set1(1.0 / pp->u0temp);
        b4s_vd Esat = b4s_set1(2.0 * pp->vsattemp) * inv_ueff;
        b4s_st(s->ueff, k, ueff);
        b4s_st(s->inv_ueff, k, inv_ueff);
        b4s_st(s->Esat, k, Esat);
        b4s_st(s->EsatL, k, Esat * b4s_set1(pp->leff));

        b4s_vd Vgst2Vtm = Vgsteff + b4s_set1(2.0 * pp->vtm);
        b4s_st(s->Vgst2Vtm, k, Vgst2Vtm);
        b4s_st(s->invVgst2Vtm, k, one / Vgst2Vtm);
    }

    /* R2-2: Lambda, Vdsat, Vdseff, dvdseff_dvd, diffVds, optional f_lambda, Vasat */
    for (int k = 0; k < nv; k++) {
        b4s_vd Vgsteff = b4s_ld(s->Vgsteff, k);
        b4s_vd Lambda = b4s_set1(pp->a2), invLam = b4s_set1(1.0 / pp->a2);
        if (pp->f_has_a1) {
            if (pp->a1 > 0.0) {
                double T0_s = 1.0 - pp->a2;
                b4s_vd T1 = b4s_set1(T0_s - 0.0001) - b4s_set1(pp->a1) * Vgsteff;
                b4s_vd T2 = vsqrtq_f64(vmaxnmq_f64(T1 * T1 + b4s_set1(0.0004 * T0_s), b4s_set1(1.0e-300)));
                Lambda = one - half * (T1 + T2);
            } else if (pp->a1 < 0.0) {
                b4s_vd T1 = b4s_set1(pp->a2 - 0.0001) + b4s_set1(pp->a1) * Vgsteff;
                b4s_vd T2 = vsqrtq_f64(vmaxnmq_f64(T1 * T1 + b4s_set1(0.0004 * pp->a2), b4s_set1(1.0e-300)));
                Lambda = half * (T1 + T2);
            }
            invLam = one / Lambda;
        }
        b4s_vd Ab = b4s_ld(s->Abulk, k), EL = b4s_ld(s->EsatL, k);
        b4s_vd V2 = b4s_ld(s->Vgst2Vtm, k), WVR = b4s_ld(s->WVCoxRds, k);
        b4s_vm m_simple = vceqq_f64(b4s_ld(s->Rds, k), z0) & vceqq_f64(Lambda, one);
        b4s_vd Vdsat;
        if (!b4s_any(~m_simple)) {
            Vdsat = (EL * V2) / (Ab * EL + V2);
        } else {
            b4s_vd T9 = Ab * WVR, T6 = V2 * WVR;
            b4s_vd T0 = two * Ab * (T9 - one + invLam);
            b4s_vd T1 = V2 * (two * invLam - one) + Ab * EL + b4s_set1(3.0) * V2 * T9;
            b4s_vd T2 = V2 * (EL + two * T6);
            b4s_vd T3 = vsqrtq_f64(vmaxnmq_f64(T1 * T1 - two * T0 * T2, b4s_set1(1.0e-300)));
            Vdsat = (T1 - T3) / vbslq_f64(m_simple, one, T0);
            if (__builtin_expect(b4s_any(m_simple), 0))
                Vdsat = vbslq_f64(m_simple, (EL * V2) / (Ab * EL + V2), Vdsat);
        }

        b4s_vd Vds = b4s_ld(s->Vds, k);
        b4s_vd T1v = Vdsat - Vds - b4s_set1(pp->delta);
        b4s_vd T2v = vsqrtq_f64(vmaxnmq_f64(T1v * T1v + b4s_set1(4.0 * pp->delta) * Vdsat, b4s_set1(1.0e-300)));
        b4s_vd invT2v = one / T2v;
        b4s_vm m_ge = vcgeq_f64(T1v, z0);
        b4s_vd Vdseff = Vdsat - half * (T1v + T2v);
        b4s_vd dvd_dvd = half * (one + T1v * invT2v);
        if (__builtin_expect(b4s_any(~m_ge), 0)) {
            b4s_vd T4 = b4s_set1(2.0 * pp->delta) / (T2v - T1v);
            Vdseff = vbslq_f64(m_ge, Vdseff, Vdsat * (one - T4));
            dvd_dvd = vbslq_f64(m_ge, dvd_dvd, Vdsat * T4 * invT2v);
        }
        Vdseff = vminnmq_f64(vbslq_f64(vceqq_f64(Vds, z0), z0, Vdseff), Vds);
        b4s_vd diffVds = Vds - Vdseff;

        if (pp->f_lambda) {
            b4s_vd T2 = b4s_set1(pp->lambda * pp->invLeff) * b4s_ld(s->inv_ueff, k);
            b4s_vd T6 = one + diffVds / (b4s_ld(s->Esat, k) * b4s_set1(pp->litl));
            b4s_vd T8 = one - two / (T6 * T6 + one);
            EL = EL * (one + T2 * T8);
            b4s_st(s->EsatL, k, EL);
            if (pp->is_v6) b4s_st(s->Esat, k, EL * b4s_set1(pp->invLeff));
        }

        b4s_vd invEL = one / EL;
        b4s_vd tmp4 = one - half * Ab * Vdsat * b4s_ld(s->invVgst2Vtm, k);
        b4s_vd Vasat = (EL + Vdsat + two * WVR * Vgsteff * tmp4) / (two * invLam - one + WVR * Ab);
        b4s_st(s->Vdsat, k, Vdsat);
        b4s_st(s->Vdseff, k, Vdseff);
        b4s_st(s->dVdseff_dVd, k, dvd_dvd);
        b4s_st(s->diffVds, k, diffVds);
        b4s_st(s->invEsatL, k, invEL);
        b4s_st(s->Vasat, k, Vasat);
    }

    /* R2-3: CoxeffWovL (batched log+exp), Idl, FP, Pvag, CLM, DIBL, DITS, Isub, SCBE, cdrain, vtl */
    for (int k = 0; k < nv; k++)
        b4s_st(s->t0, k, (b4s_ld(s->Vgsteff, k) + b4s_set1(pp->vtfbphi2)) * b4s_set1(pp->inv_2e8_toxp));
    b4s_log_arr(s->t1, s->t0, nv);
    for (int k = 0; k < nv; k++) b4s_st(s->t1, k, b4s_set1(pp->bdos0p7) * b4s_ld(s->t1, k));
    b4s_exp_arr(s->t2, s->t1, nv);

    for (int k = 0; k < nv; k++) {
        b4s_vd Vgsteff = b4s_ld(s->Vgsteff, k), Vdseff = b4s_ld(s->Vdseff, k);
        b4s_vd Ab = b4s_ld(s->Abulk, k), invEL = b4s_ld(s->invEsatL, k), invV2 = b4s_ld(s->invVgst2Vtm, k);
        b4s_vd Tcen = b4s_set1(pp->ados1p9) / (one + b4s_ld(s->t2, k));
        b4s_vd Coxeff = b4s_set1(B4V_EPSSI * pp->coxp) / (epssi + b4s_set1(pp->coxp) * Tcen);
        b4s_vd CWL = Coxeff * b4s_ld(s->Weff, k) * b4s_set1(pp->invLeff);
        b4s_vd gche = (b4s_ld(s->ueff, k) * CWL * Vgsteff * (one - half * Vdseff * Ab * invV2)) / (one + Vdseff * invEL);
        b4s_vd Idl = gche / (one + gche * b4s_ld(s->Rds, k));
        b4s_st(s->CoxeffWovL, k, CWL);
        b4s_st(s->Idl, k, Idl);

        b4s_vd FP = pp->f_fprout ? (one / (one + b4s_set1(pp->fprout * pp->sqrtLeff) * invV2)) : one;
        b4s_vd Pvag = one;
        if (pp->pvag != 0.0) {
            b4s_vd T9 = b4s_set1(pp->pvag) * invEL * Vgsteff;
            b4s_vm m_gt = vcgtq_f64(T9, b4s_set1(-0.9));
            Pvag = one + T9;
            if (__builtin_expect(b4s_any(~m_gt), 0))
                Pvag = vbslq_f64(m_gt, Pvag, (b4s_set1(0.8) + T9) / (b4s_set1(17.0) + b4s_set1(20.0) * T9));
        }

        b4s_vd diffVds = b4s_ld(s->diffVds, k), Vdsat = b4s_ld(s->Vdsat, k);
        b4s_vd Cclm = max_exp, VACLM = max_exp;
        if (pp->f_pclm) {
            b4s_vm m_clm = vcgtq_f64(diffVds, b4s_set1(1.0e-10));
            if (b4s_any(m_clm)) {
                b4s_vd T0 = one + b4s_ld(s->Rds, k) * Idl;
                b4s_vd invEsat = (pp->f_lambda && !pp->is_v6) ? (one / b4s_ld(s->Esat, k)) : (b4s_set1(pp->leff) * invEL);
                b4s_vd cc = FP * Pvag * T0 * (b4s_set1(pp->leff) + Vdsat * invEsat) * b4s_set1(pp->inv_pclm_litl);
                Cclm  = vbslq_f64(m_clm, cc, max_exp);
                VACLM = vbslq_f64(m_clm, cc * diffVds, max_exp);
            }
        }

        b4s_vd Idsa = Idl;
        if (pp->f_thetaRout) {
            b4s_vd V2 = b4s_ld(s->Vgst2Vtm, k), T8 = Ab * Vdsat;
            b4s_vd va = (V2 - (V2 * T8) / (V2 + T8)) * b4s_set1(pp->inv_thetaRout);
            if (pp->pdiblb != 0.0) {
                b4s_vd T7 = b4s_set1(pp->pdiblb) * b4s_ld(s->Vbseff, k);
                b4s_vm m_ge = vcgeq_f64(T7, b4s_set1(-0.9));
                b4s_vd T3 = one / (one + T7);
                if (__builtin_expect(b4s_any(~m_ge), 0))
                    T3 = vbslq_f64(m_ge, T3, (b4s_set1(17.0) + b4s_set1(20.0) * T7) / (b4s_set1(0.8) + T7));
                va = va * T3;
            }
            if (pp->pvag != 0.0) va = va * Pvag;
            Idsa = Idl * (one + diffVds / va);
        }
        b4s_vd Va = b4s_ld(s->Vasat, k) + VACLM;
        b4s_st(s->FP, k, FP);
        b4s_st(s->Cclm, k, Cclm);
        b4s_st(s->VACLM, k, Va); /* Va saved in VACLM for gds_est */
        b4s_st(s->Idsa, k, Idsa);
        b4s_st(s->t0, k, Va / b4s_ld(s->Vasat, k));
    }

    if (pp->f_pdits) {
        if (pp->pditsd != 0.0) {
            b4s_vm any_le = vdupq_n_u64(0ULL);
            for (int k = 0; k < nv; k++) {
                b4s_vd T0 = b4s_set1(pp->pditsd) * b4s_ld(s->Vds, k);
                b4s_vm m_le = vcleq_f64(T0, exp_th);
                any_le = vorrq_u64(any_le, m_le);
                b4s_stm(s->mk0, k, m_le);
                b4s_st(s->t1, k, vminnmq_f64(vmaxnmq_f64(T0, b4s_set1(-100.0)), exp_th));
            }
            if (b4s_any(any_le)) b4s_exp_arr(s->t2, s->t1, nv);
            for (int k = 0; k < nv; k++) {
                b4s_vd T1 = b4s_any(any_le) ? vbslq_f64(b4s_ldm(s->mk0, k), b4s_ld(s->t2, k), max_exp) : max_exp;
                b4s_vd VADITS = (one + b4s_set1(pp->pditsl_term) * T1) * b4s_set1(pp->inv_pdits) * b4s_ld(s->FP, k);
                b4s_st(s->Idsa, k, b4s_ld(s->Idsa, k) * (one + b4s_ld(s->diffVds, k) / VADITS));
            }
        } else {
            for (int k = 0; k < nv; k++) {
                b4s_vd VADITS = b4s_set1((1.0 + pp->pditsl_term) * pp->inv_pdits) * b4s_ld(s->FP, k);
                b4s_st(s->Idsa, k, b4s_ld(s->Idsa, k) * (one + b4s_ld(s->diffVds, k) / VADITS));
            }
        }
    }

    /* log(Va/Vasat) batched */
    b4s_log_arr(s->t1, s->t0, nv);
    for (int k = 0; k < nv; k++) {
        b4s_vd Idsa = b4s_ld(s->Idsa, k) * (one + b4s_ld(s->t1, k) / b4s_ld(s->Cclm, k));
        b4s_st(s->Idsa, k, Idsa);
        b4s_st(s->Isub, k, z0);
    }

    if (pp->f_isub) {
        b4s_vm any_e = vdupq_n_u64(0ULL);
        for (int k = 0; k < nv; k++) {
            b4s_vd dv = b4s_ld(s->diffVds, k);
            b4s_vm m_e = vcgtq_f64(dv, b4s_set1(pp->beta0 / B4V_EXP_THRESHOLD));
            any_e = vorrq_u64(any_e, m_e);
            b4s_stm(s->mk0, k, m_e);
            b4s_vd dv_s = vmaxnmq_f64(dv, b4s_set1(1.0e-30));
            b4s_st(s->t0, k, vminnmq_f64(vmaxnmq_f64(b4s_set1(-pp->beta0) / dv_s, b4s_set1(-B4V_EXP_THRESHOLD)), z0));
            b4s_st(s->t1, k, dv_s);
        }
        if (b4s_any(any_e)) b4s_exp_arr(s->t2, s->t0, nv);
        for (int k = 0; k < nv; k++) {
            b4s_vd T1 = b4s_set1(pp->alpha_ov_leff * B4V_MIN_EXP) * b4s_ld(s->diffVds, k);
            if (b4s_any(any_e))
                T1 = vbslq_f64(b4s_ldm(s->mk0, k), b4s_set1(pp->alpha_ov_leff) * b4s_ld(s->t1, k) * b4s_ld(s->t2, k), T1);
            b4s_st(s->Isub, k, T1 * b4s_ld(s->Idsa, k) * b4s_ld(s->Vdseff, k));
        }
    }

    if (pp->f_pscbe) {
        b4s_vm any_a = vdupq_n_u64(0ULL);
        for (int k = 0; k < nv; k++) {
            b4s_vd dv = b4s_ld(s->diffVds, k);
            b4s_vm m_a = vcgtq_f64(dv, b4s_set1(pp->pscbe1_litl / B4V_EXP_THRESHOLD));
            any_a = vorrq_u64(any_a, m_a);
            b4s_stm(s->mk0, k, m_a);
            b4s_st(s->t0, k, vminnmq_f64(vmaxnmq_f64(b4s_set1(pp->pscbe1_litl) / vmaxnmq_f64(dv, b4s_set1(1.0e-30)), b4s_set1(-100.0)), exp_th));
        }
        if (b4s_any(any_a)) b4s_exp_arr(s->t1, s->t0, nv);
        b4s_vd scbe_hi = b4s_set1(B4V_MAX_EXP * pp->leff * pp->inv_pscbe2);
        for (int k = 0; k < nv; k++) {
            b4s_vd VASCBE = b4s_any(any_a)
                ? vbslq_f64(b4s_ldm(s->mk0, k), b4s_set1(pp->leff * pp->inv_pscbe2) * b4s_ld(s->t1, k), scbe_hi)
                : scbe_hi;
            b4s_vd Ids = b4s_ld(s->Idsa, k) * (one + b4s_ld(s->diffVds, k) / VASCBE);
            b4s_st(s->Idl, k, Ids); /* save Ids in Idl for gds_est */
            b4s_st(s->cdrain, k, Ids * b4s_ld(s->Vdseff, k));
        }
    } else {
        for (int k = 0; k < nv; k++) {
            b4s_vd Ids = b4s_ld(s->Idsa, k);
            b4s_st(s->Idl, k, Ids);
            b4s_st(s->cdrain, k, Ids * b4s_ld(s->Vdseff, k));
        }
    }

    if (pp->f_vtl) {
        b4s_vm any_a = vdupq_n_u64(0ULL);
        for (int k = 0; k < nv; k++) {
            b4s_vd vs = (b4s_ld(s->cdrain, k) * b4s_set1(pp->invLeff)) / (b4s_ld(s->CoxeffWovL, k) * b4s_ld(s->Vgsteff, k));
            b4s_vd T1 = vs * b4s_set1(pp->inv_vtl_tfactor);
            b4s_vm m_a = vcgtq_f64(T1, z0);
            any_a = vorrq_u64(any_a, m_a);
            b4s_stm(s->mk0, k, m_a);
            b4s_vd s2 = T1 * T1;
            b4s_st(s->t0, k, vbslq_f64(m_a, one + s2 * s2 * s2, one));
        }
        if (b4s_any(any_a)) {
            b4s_log_arr(s->t1, s->t0, nv);
            for (int k = 0; k < nv; k++) b4s_st(s->t1, k, b4s_set1(-1.0 / 6.0) * b4s_ld(s->t1, k));
            b4s_exp_arr(s->t2, s->t1, nv);
            for (int k = 0; k < nv; k++)
                b4s_st(s->cdrain, k, vbslq_f64(b4s_ldm(s->mk0, k), b4s_ld(s->cdrain, k) * b4s_ld(s->t2, k), b4s_ld(s->cdrain, k)));
        }
    }
}

__attribute__((noinline))
static void
b4s_rhs_s3_gidl_diode_cv(
    const BSIM4ApplePParam * restrict pp,
    const BSIM4AppleJct * const jpts[B4S_MAX_W],
    uint16_t jct_any_flags,
    BSIM4Soa24 * restrict s,
    double ckt_gmin,
    int nv)
{
    const b4s_vd z0 = b4s_set1(0.0);
    const b4s_vd one = b4s_set1(1.0);
    const b4s_vd half = b4s_set1(0.5);
    const b4s_vd exp_th = b4s_set1(B4V_EXP_THRESHOLD);
    const b4s_vd nexp_th = b4s_set1(-B4V_EXP_THRESHOLD);
    const b4s_vd max_exp = b4s_set1(B4V_MAX_EXP);
    const b4s_vd min_exp = b4s_set1(B4V_MIN_EXP);
    const b4s_vd epssi = b4s_set1(B4V_EPSSI);
    const b4s_vd gmin = b4s_set1(ckt_gmin);

    /* R3-1: GIDL / GISL currents only */
    for (int k = 0; k < nv; k++) { b4s_st(s->Igidl, k, z0); b4s_st(s->Igisl, k, z0); }
    if (pp->f_gidl_en) {
        b4s_vm any_a = vdupq_n_u64(0ULL), any_e = vdupq_n_u64(0ULL);
        for (int k = 0; k < nv; k++) {
            b4s_vd vgs = b4s_ld(s->vgs, k), vds = b4s_ld(s->vds, k), vbd = b4s_ld(s->vbd, k);
            b4s_vd Vgs_g = pp->f_ngate_valid
                ? vbslq_f64(b4s_ldm(s->m_fwd, k), b4s_ld(s->Vgs_eff, k), va_poly_depletion_val(pp->vfb_plus_phi, pp->polyT1, vgs))
                : vgs;
            b4s_vd T1 = (vds - Vgs_g - b4s_set1(pp->egidl)) * b4s_set1(pp->inv_3toxe);
            b4s_vm m_a = vcgtq_f64(T1, z0) & vcleq_f64(vbd, z0);
            b4s_vd T1s = vmaxnmq_f64(T1, b4s_set1(1.0e-30));
            b4s_vd T2 = b4s_set1(pp->bgidl) / T1s;
            b4s_vm m_e = m_a & vcltq_f64(T2, b4s_set1(100.0));
            any_a = vorrq_u64(any_a, m_a);
            any_e = vorrq_u64(any_e, m_e);
            b4s_stm(s->mk0, k, m_a); b4s_stm(s->mk1, k, m_e);
            b4s_st(s->t0, k, T1s);
            b4s_st(s->t1, k, vminnmq_f64(vmaxnmq_f64(-T2, b4s_set1(-100.0)), z0));
        }
        if (b4s_any(any_a)) {
            if (b4s_any(any_e)) b4s_exp_arr(s->t2, s->t1, nv);
            for (int k = 0; k < nv; k++) {
                b4s_vd T1s = b4s_ld(s->t0, k), vbd = b4s_ld(s->vbd, k);
                b4s_vd ig = b4s_set1(pp->agidl_weffCJ * 3.720075976e-44) * T1s;
                if (b4s_any(any_e))
                    ig = vbslq_f64(b4s_ldm(s->mk1, k), b4s_set1(pp->agidl_weffCJ) * T1s * b4s_ld(s->t2, k), ig);
                b4s_vd T5 = -vbd * vbd * vbd;
                b4s_st(s->Igidl, k, vbslq_f64(b4s_ldm(s->mk0, k), (ig * T5) / (b4s_set1(pp->cgidl) + T5), z0));
            }
        }
    }
    if (pp->f_gisl_en) {
        b4s_vm any_a = vdupq_n_u64(0ULL), any_e = vdupq_n_u64(0ULL);
        for (int k = 0; k < nv; k++) {
            b4s_vd vgd = b4s_ld(s->vgd, k), vds = b4s_ld(s->vds, k), vbs = b4s_ld(s->vbs, k);
            b4s_vd Vgd_g = pp->f_ngate_valid
                ? vbslq_f64(b4s_ldm(s->m_fwd, k), va_poly_depletion_val(pp->vfb_plus_phi, pp->polyT1, vgd), b4s_ld(s->Vgs_eff, k))
                : vgd;
            b4s_vd T1 = (-vds - Vgd_g - b4s_set1(pp->egisl)) * b4s_set1(pp->inv_3toxe);
            b4s_vm m_a = vcgtq_f64(T1, z0) & vcleq_f64(vbs, z0);
            b4s_vd T1s = vmaxnmq_f64(T1, b4s_set1(1.0e-30));
            b4s_vd T2 = b4s_set1(pp->bgisl) / T1s;
            b4s_vm m_e = m_a & vcltq_f64(T2, b4s_set1(100.0));
            any_a = vorrq_u64(any_a, m_a);
            any_e = vorrq_u64(any_e, m_e);
            b4s_stm(s->mk0, k, m_a); b4s_stm(s->mk1, k, m_e);
            b4s_st(s->t0, k, T1s);
            b4s_st(s->t1, k, vminnmq_f64(vmaxnmq_f64(-T2, b4s_set1(-100.0)), z0));
        }
        if (b4s_any(any_a)) {
            if (b4s_any(any_e)) b4s_exp_arr(s->t2, s->t1, nv);
            for (int k = 0; k < nv; k++) {
                b4s_vd T1s = b4s_ld(s->t0, k), vbs = b4s_ld(s->vbs, k);
                b4s_vd ig = b4s_set1(pp->agisl_weffCJ * 3.720075976e-44) * T1s;
                if (b4s_any(any_e))
                    ig = vbslq_f64(b4s_ldm(s->mk1, k), b4s_set1(pp->agisl_weffCJ) * T1s * b4s_ld(s->t2, k), ig);
                b4s_vd T5 = -vbs * vbs * vbs;
                b4s_st(s->Igisl, k, vbslq_f64(b4s_ldm(s->mk0, k), (ig * T5) / (b4s_set1(pp->cgisl) + T5), z0));
            }
        }
    }
    if (pp->f_nf_ne1) {
        b4s_vd vnf = b4s_set1(pp->nf);
        for (int k = 0; k < nv; k++) {
            b4s_st(s->cdrain, k, b4s_ld(s->cdrain, k) * vnf);
            b4s_st(s->Isub,   k, b4s_ld(s->Isub, k) * vnf);
            b4s_st(s->Igidl,  k, b4s_ld(s->Igidl, k) * vnf);
            b4s_st(s->Igisl,  k, b4s_ld(s->Igisl, k) * vnf);
        }
    }

    /* R3-2: Source/Drain Diode currents (cbs, cbd) + optional trap tunneling */
    for (int k = 0; k < nv; k++) {
        b4s_st(s->cbs, k, gmin * b4s_ld(s->vbs, k));
        b4s_st(s->cbd, k, gmin * b4s_ld(s->vbd, k));
    }
    if (jct_any_flags & B4A_JF_SRC_SAT) {
        b4s_vm any_e = vdupq_n_u64(0ULL);
        for (int k = 0; k < nv; k++) {
            b4s_vd vbs = b4s_ld(s->vbs, k);
            b4s_vd T2 = vbs * b4s_set1(pp->invNvtms);
            b4s_vm m_sat = b4s_jct_mask(jpts, B4A_JF_SRC_SAT, k);
            b4s_vm m_low = vcltq_f64(T2, nexp_th);
            b4s_vm m_mid = (~m_low) & vcleq_f64(vbs, B4S_JCT_LD(jpts, vjsmFwd, k)) & m_sat;
            b4s_vm m_exp = m_mid & (~vceqq_f64(vbs, z0));
            any_e = vorrq_u64(any_e, m_exp);
            b4s_stm(s->mk0, k, m_low); b4s_stm(s->mk1, k, m_mid);
            b4s_st(s->t0, k, vminnmq_f64(vmaxnmq_f64(T2, nexp_th), b4s_set1(100.0)));
            b4s_st(s->t1, k, one);
        }
        if (b4s_any(any_e)) {
            b4s_exp_arr(s->t2, s->t0, nv);
            for (int k = 0; k < nv; k++) {
                b4s_vm m_exp = b4s_ldm(s->mk1, k) & (~vceqq_f64(b4s_ld(s->vbs, k), z0));
                b4s_st(s->t1, k, vbslq_f64(m_exp, b4s_ld(s->t2, k), one));
            }
        }
        for (int k = 0; k < nv; k++) {
            b4s_vd vbs = b4s_ld(s->vbs, k), c0 = b4s_ld(s->cbs, k);
            b4s_vd ssat = B4S_JCT_LD(jpts, SourceSatCurrent, k);
            b4s_vd vjsm = B4S_JCT_LD(jpts, vjsmFwd, k), ivjsm = B4S_JCT_LD(jpts, IVjsmFwd, k);
            b4s_vd c_low = ssat * (min_exp - one) + c0;
            b4s_vd c_mid = ssat * (b4s_ld(s->t1, k) - one) + c0;
            b4s_vd c_hi  = ivjsm - ssat + (ivjsm * b4s_set1(pp->invNvtms)) * (vbs - vjsm) + c0;
            b4s_vm m_sat = b4s_jct_mask(jpts, B4A_JF_SRC_SAT, k);
            b4s_st(s->cbs, k, vbslq_f64(m_sat, vbslq_f64(b4s_ldm(s->mk0, k), c_low, vbslq_f64(b4s_ldm(s->mk1, k), c_mid, c_hi)), c0));
        }
    }
    if (jct_any_flags & B4A_JF_DRN_SAT) {
        b4s_vm any_e = vdupq_n_u64(0ULL);
        for (int k = 0; k < nv; k++) {
            b4s_vd vbd = b4s_ld(s->vbd, k);
            b4s_vd T2 = vbd * b4s_set1(pp->invNvtmd);
            b4s_vm m_sat = b4s_jct_mask(jpts, B4A_JF_DRN_SAT, k);
            b4s_vm m_low = vcltq_f64(T2, nexp_th);
            b4s_vm m_mid = (~m_low) & vcleq_f64(vbd, B4S_JCT_LD(jpts, vjdmFwd, k)) & m_sat;
            b4s_vm m_exp = m_mid & (~vceqq_f64(vbd, z0));
            any_e = vorrq_u64(any_e, m_exp);
            b4s_stm(s->mk0, k, m_low); b4s_stm(s->mk1, k, m_mid);
            b4s_st(s->t0, k, vminnmq_f64(vmaxnmq_f64(T2, nexp_th), b4s_set1(100.0)));
            b4s_st(s->t1, k, one);
        }
        if (b4s_any(any_e)) {
            b4s_exp_arr(s->t2, s->t0, nv);
            for (int k = 0; k < nv; k++) {
                b4s_vm m_exp = b4s_ldm(s->mk1, k) & (~vceqq_f64(b4s_ld(s->vbd, k), z0));
                b4s_st(s->t1, k, vbslq_f64(m_exp, b4s_ld(s->t2, k), one));
            }
        }
        for (int k = 0; k < nv; k++) {
            b4s_vd vbd = b4s_ld(s->vbd, k), c0 = b4s_ld(s->cbd, k);
            b4s_vd dsat = B4S_JCT_LD(jpts, DrainSatCurrent, k);
            b4s_vd vjdm = B4S_JCT_LD(jpts, vjdmFwd, k), ivjdm = B4S_JCT_LD(jpts, IVjdmFwd, k);
            b4s_vd c_low = dsat * (min_exp - one) + c0;
            b4s_vd c_mid = dsat * (b4s_ld(s->t1, k) - one) + c0;
            b4s_vd c_hi  = ivjdm - dsat + (ivjdm * b4s_set1(pp->invNvtmd)) * (vbd - vjdm) + c0;
            b4s_vm m_sat = b4s_jct_mask(jpts, B4A_JF_DRN_SAT, k);
            b4s_st(s->cbd, k, vbslq_f64(m_sat, vbslq_f64(b4s_ldm(s->mk0, k), c_low, vbslq_f64(b4s_ldm(s->mk1, k), c_mid, c_hi)), c0));
        }
    }
    if (pp->has_trap_tunnel) {
        if (jct_any_flags & B4A_JF_TT_S)    b4s_trap_tunnel_cur(jpts, B4A_JF_TT_S,    s->vbs, pp->vtss,    pp->invNvtmrs_s,    0, s->cbs, nv);
        if (jct_any_flags & B4A_JF_TT_D)    b4s_trap_tunnel_cur(jpts, B4A_JF_TT_D,    s->vbd, pp->vtsd,    pp->invNvtmrs_d,    1, s->cbd, nv);
        if (jct_any_flags & B4A_JF_TT_SSW)  b4s_trap_tunnel_cur(jpts, B4A_JF_TT_SSW,  s->vbs, pp->vtssws,  pp->invNvtmrssw_s,  2, s->cbs, nv);
        if (jct_any_flags & B4A_JF_TT_DSW)  b4s_trap_tunnel_cur(jpts, B4A_JF_TT_DSW,  s->vbd, pp->vtsswd,  pp->invNvtmrssw_d,  3, s->cbd, nv);
        if (jct_any_flags & B4A_JF_TT_SSWG) b4s_trap_tunnel_cur(jpts, B4A_JF_TT_SSWG, s->vbs, pp->vtsswgs, pp->invNvtmrsswg_s, 4, s->cbs, nv);
        if (jct_any_flags & B4A_JF_TT_DSWG) b4s_trap_tunnel_cur(jpts, B4A_JF_TT_DSWG, s->vbd, pp->vtsswgd, pp->invNvtmrsswg_d, 5, s->cbd, nv);
    }

    /* R3-3: Intrinsic C-V charges ONLY (qgate, qbulk, qdrn) */
    b4s_vm any_cv = vdupq_n_u64(0ULL), any_ac = vdupq_n_u64(0ULL);
    const double f4_s = pp->f_vfbzb_le0 ? (-4.0 * B4V_DELTA_3 * pp->vfbzb) : (4.0 * B4V_DELTA_3 * pp->vfbzb);
    for (int k = 0; k < nv; k++) {
        b4s_vd T0 = b4s_set1(pp->vtm * pp->noff) * b4s_ld(s->n, k);
        b4s_vd dVg_off = b4s_ld(s->Vgst, k) - b4s_set1(pp->voffcv);
        b4s_vd VgstNVt = dVg_off / T0;
        b4s_vm m_hi = vcgtq_f64(VgstNVt, exp_th), m_lo = vcltq_f64(VgstNVt, nexp_th);
        b4s_vm m_mid = (~m_hi) & (~m_lo);
        any_cv = vorrq_u64(any_cv, m_mid);
        b4s_stm(s->mk0, k, m_mid);
        b4s_st(s->t0, k, T0);
        b4s_st(s->t1, k, vminnmq_f64(vmaxnmq_f64(VgstNVt, nexp_th), exp_th));
        b4s_st(s->t2, k, vbslq_f64(m_hi, dVg_off, T0 * b4s_set1(B4V_LOG1P_MIN_EXP)));

        b4s_vd Vgs_eff = b4s_ld(s->Vgs_eff, k), Vbseff = b4s_ld(s->Vbseff, k);
        b4s_vd tmp_ac = (Vgs_eff - Vbseff - b4s_set1(pp->vfbzb)) * b4s_set1(pp->inv_tox_ctm * pp->acde);
        b4s_vm m_ac_lo = vcleq_f64(tmp_ac, nexp_th), m_ac_hi = vcgeq_f64(tmp_ac, exp_th);
        b4s_vm m_ac_mid = (~m_ac_lo) & (~m_ac_hi);
        any_ac = vorrq_u64(any_ac, m_ac_mid);
        b4s_stm(s->mk1, k, m_ac_mid);
        b4s_st(s->t3, k, vminnmq_f64(vmaxnmq_f64(tmp_ac, nexp_th), exp_th));
        b4s_st(s->t4, k, b4s_set1(pp->ldeb) * vbslq_f64(m_ac_lo, min_exp, max_exp));
    }
    if (b4s_any(any_cv)) {
        b4s_exp_arr(s->t5, s->t1, nv);
        for (int k = 0; k < nv; k++) b4s_st(s->t5, k, one + b4s_ld(s->t5, k));
        b4s_log_arr(s->t6, s->t5, nv);
        for (int k = 0; k < nv; k++)
            b4s_st(s->t2, k, vbslq_f64(b4s_ldm(s->mk0, k), b4s_ld(s->t0, k) * b4s_ld(s->t6, k), b4s_ld(s->t2, k)));
    }
    if (b4s_any(any_ac)) {
        b4s_exp_arr(s->t5, s->t3, nv);
        for (int k = 0; k < nv; k++)
            b4s_st(s->t4, k, vbslq_f64(b4s_ldm(s->mk1, k), b4s_set1(pp->ldeb) * b4s_ld(s->t5, k), b4s_ld(s->t4, k)));
    }

    /* Qac0 + Qsub0 + DeltaPhi log prep + Tcen_i log prep */
    const double Den_dp_s = pp->f_k1ox_le0 ? (0.25 * pp->moin * pp->vtm) : (pp->moin * pp->vtm * pp->k1ox * pp->k1ox);
    const double T0_dp_s  = pp->f_k1ox_le0 ? (0.5 * pp->sqrtPhi) : (pp->k1ox * pp->sqrtPhi);
    for (int k = 0; k < nv; k++) {
        b4s_vd Vgs_eff = b4s_ld(s->Vgs_eff, k), Vbseff = b4s_ld(s->Vbseff, k);
        b4s_vd VgCV = b4s_ld(s->t2, k);
        b4s_vd V3 = b4s_set1(pp->vfbzb - B4V_DELTA_3) - Vgs_eff + Vbseff;
        b4s_vd Vfbeff = b4s_set1(pp->vfbzb) - half * (V3 + vsqrtq_f64(vmaxnmq_f64(V3 * V3 + b4s_set1(f4_s), b4s_set1(1.0e-300))));
        b4s_vd Tcen = b4s_ld(s->t4, k);
        b4s_vd V3l = b4s_set1(pp->ldeb - pp->link_ctm) - Tcen;
        Tcen = b4s_set1(pp->ldeb) - half * (V3l + vsqrtq_f64(vmaxnmq_f64(V3l * V3l + b4s_set1(4.0 * pp->link_ctm * pp->ldeb), b4s_set1(1.0e-300))));
        b4s_vd CoxWLcen = b4s_set1(pp->CoxWL_ov_coxe * B4V_EPSSI * pp->coxp) / (epssi + b4s_set1(pp->coxp) * Tcen);
        b4s_vd Qac0 = CoxWLcen * (Vfbeff - b4s_set1(pp->vfbzb));
        b4s_vd Qsub0 = z0;
        if (!pp->f_k1ox_zero) {
            b4s_vd T0s = b4s_set1(0.5 * pp->k1ox);
            b4s_vd T3s = Vgs_eff - Vfbeff - Vbseff - VgCV;
            b4s_vd T1s = vbslq_f64(vcltq_f64(T3s, z0), T0s + T3s * b4s_set1(1.0 / pp->k1ox),
                                   vsqrtq_f64(vmaxnmq_f64(T0s * T0s + T3s, b4s_set1(1.0e-300))));
            Qsub0 = CoxWLcen * b4s_set1(pp->k1ox) * (T1s - T0s);
        }
        b4s_st(s->t0, k, Qac0 + Qsub0); /* Qac0 + Qsub0 */
        b4s_st(s->t1, k, one + ((b4s_set1(2.0 * T0_dp_s) + VgCV) * VgCV) * b4s_set1(1.0 / Den_dp_s));
        b4s_st(s->t3, k, (VgCV + b4s_set1(pp->vtfbphi2)) * b4s_set1(pp->inv_2e8_toxp));
    }
    b4s_log_arr(s->t4, s->t1, nv); /* log(1 + prod/Den_dp) */
    b4s_log_arr(s->t5, s->t3, nv); /* log(T0_i) */
    for (int k = 0; k < nv; k++) b4s_st(s->t5, k, b4s_set1(pp->bdos0p7) * b4s_ld(s->t5, k));
    b4s_exp_arr(s->t6, s->t5, nv); /* tmp_i */

    for (int k = 0; k < nv; k++) {
        b4s_vd VgCV = b4s_ld(s->t2, k);
        b4s_vd DeltaPhi = b4s_set1(pp->vtm) * b4s_ld(s->t4, k);
        b4s_vd T0_vg = VgCV - DeltaPhi - b4s_set1(0.001);
        b4s_vd VgDP = half * (T0_vg + vsqrtq_f64(vmaxnmq_f64(T0_vg * T0_vg + VgCV * b4s_set1(0.004), b4s_set1(1.0e-300))));
        b4s_vd Tcen_i = b4s_set1(pp->ados1p9) / (one + b4s_ld(s->t6, k));
        b4s_vd CoxWLcen_i = b4s_set1(pp->CoxWL_ov_coxe * B4V_EPSSI * pp->coxp) / (epssi + b4s_set1(pp->coxp) * Tcen_i);
        b4s_vd AbCV = b4s_ld(s->Abulk0, k) * b4s_set1(pp->abulkCVfactor);
        b4s_vd VdsatCV = VgDP / AbCV;
        b4s_vd Vds = b4s_ld(s->Vds, k);
        b4s_vd T0_v = VdsatCV - Vds - b4s_set1(B4V_DELTA_4);
        b4s_vd T1_v = vsqrtq_f64(vmaxnmq_f64(T0_v * T0_v + b4s_set1(4.0 * B4V_DELTA_4) * VdsatCV, b4s_set1(1.0e-300)));
        b4s_vm m_ge = vcgeq_f64(T0_v, z0);
        b4s_vd VdseffCV = VdsatCV - half * (T0_v + T1_v);
        if (__builtin_expect(b4s_any(~m_ge), 0))
            VdseffCV = vbslq_f64(m_ge, VdseffCV, VdsatCV * (one - b4s_set1(2.0 * B4V_DELTA_4) / (T1_v - T0_v)));
        VdseffCV = vbslq_f64(vceqq_f64(Vds, z0), z0, VdseffCV);

        b4s_vd T0_q = AbCV * VdseffCV, T1_q = VgDP;
        b4s_vd T2p = T1_q - half * T0_q + b4s_set1(1.0e-20);
        b4s_vd invT2p = one / T2p, invT2_q = invT2p * b4s_set1(1.0 / 12.0);
        b4s_vd qgate = CoxWLcen_i * (T1_q - T0_q * (half - T0_q * invT2_q));
        b4s_vd qbulk = CoxWLcen_i * (one - AbCV) * (half * VdseffCV - T0_q * VdseffCV * invT2_q);
        b4s_vd qsrc;
        if (pp->xpart_mode == 0 || (pp->xpart_mode != 2 && !pp->f_xpart_gt05 && pp->f_xpart_lt05)) {
            b4s_vd T3p = half * CoxWLcen_i * (invT2p * invT2p);
            b4s_vd T4p = T1_q * (b4s_set1(2.0 / 3.0) * T0_q * T0_q + T1_q * (T1_q - b4s_set1(4.0 / 3.0) * T0_q))
                       - b4s_set1(2.0 / 15.0) * T0_q * T0_q * T0_q;
            qsrc = -T3p * T4p;
        } else if (pp->xpart_mode != 2 && pp->f_xpart_gt05) {
            qsrc = -CoxWLcen_i * (half * T1_q + b4s_set1(0.25) * T0_q - half * T0_q * T0_q * invT2_q);
        } else {
            qsrc = -half * qgate;
        }
        b4s_vd qac_sub = b4s_ld(s->t0, k);
        qgate = qgate + qac_sub - qbulk;
        qbulk = qbulk - qac_sub;
        b4s_st(s->qgate, k, qgate);
        b4s_st(s->qbulk, k, qbulk);
        b4s_st(s->qdrn,  k, -(qgate + qbulk + qsrc));
    }
}

__attribute__((noinline))
static void
b4s_rhs_s4_jct_ov_res(
    const BSIM4ApplePParam * restrict pp,
    const BSIM4AppleJct * const jpts[B4S_MAX_W],
    BSIM4AppleCheck * const cpts[B4S_MAX_W],
    BSIM4AppleStamp * const spts[B4S_MAX_W],
    BSIM4AppleL2 * const l2pts[B4S_MAX_W],
    uint16_t jct_any_flags,
    BSIM4Soa24 * restrict s,
    int nact, int nv,
    double ckt_gmin,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    uint32_t same_mask,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3,
    double out_rd[B4S_MAX_W],
    double out_rg_pos[B4S_MAX_W],
    double out_rb[B4S_MAX_W],
    double out_rs[B4S_MAX_W])
{
    const b4s_vd z0 = b4s_set1(0.0);
    const b4s_vd one = b4s_set1(1.0);
    const b4s_vd half = b4s_set1(0.5);
    const b4s_vd gmin = b4s_set1(ckt_gmin);

#define B4S_RHS_JCT(flagBit, vjArr, invPhiF, mjF, halfF, phiF, inv1mF, czF) \
    if (jct_any_flags & (flagBit)) { \
        b4s_vm _any = vdupq_n_u64(0ULL); \
        for (int k = 0; k < nv; k++) { \
            b4s_vm _m = b4s_jct_mask(jpts, (flagBit), k) & b4s_ldm(s->mk0, k); \
            _any = vorrq_u64(_any, _m); b4s_stm(s->mk1, k, _m); \
            b4s_st(s->t1, k, vbslq_f64(_m, one - b4s_ld(s->vjArr, k) * b4s_set1(pp->invPhiF), one)); \
        } \
        if (b4s_any(_any)) { \
            if (pp->halfF) { \
                for (int k = 0; k < nv; k++) b4s_st(s->t2, k, one / vsqrtq_f64(b4s_ld(s->t1, k))); \
            } else { \
                b4s_log_arr(s->t2, s->t1, nv); \
                for (int k = 0; k < nv; k++) b4s_st(s->t2, k, -b4s_set1(pp->mjF) * b4s_ld(s->t2, k)); \
                b4s_exp_arr(s->t2, s->t2, nv); \
            } \
            for (int k = 0; k < nv; k++) { \
                b4s_vm _m = b4s_ldm(s->mk1, k); \
                b4s_vd arg = b4s_ld(s->t1, k), sarg = b4s_ld(s->t2, k); \
                b4s_st(s->t0, k, vbslq_f64(_m, b4s_ld(s->t0, k) + b4s_set1(pp->phiF * pp->inv1mF) * B4S_JCT_LD(jpts, czF, k) * (one - arg * sarg), b4s_ld(s->t0, k))); \
            } \
        } \
    }

    /* R4-1: Source & Drain junction depletion charges (qbs, qbd) */
    {
        b4s_vm any_neg = vdupq_n_u64(0ULL);
        for (int k = 0; k < nv; k++) {
            b4s_vd vbs = b4s_ld(s->vbs, k);
            b4s_vm m_neg = vcltq_f64(vbs, z0);
            any_neg = vorrq_u64(any_neg, m_neg);
            b4s_stm(s->mk0, k, m_neg);
            b4s_st(s->qbs, k, vbs * (B4S_JCT_LD(jpts, jctS_sum, k) + half * vbs * B4S_JCT_LD(jpts, jctS_lin, k)));
        }
        if (b4s_any(any_neg)) {
            for (int k = 0; k < nv; k++) b4s_st(s->t0, k, z0);
            B4S_RHS_JCT(B4A_JF_CZBS,    vbs, invPhiBS,    MJS,    f_mjs_half,    PhiBS,    inv1mMJS,    czbs)
            B4S_RHS_JCT(B4A_JF_CZBSSW,  vbs, invPhiBSWS,  MJSWS,  f_mjsws_half,  PhiBSWS,  inv1mMJSWS,  czbssw)
            B4S_RHS_JCT(B4A_JF_CZBSSWG, vbs, invPhiBSWGS, MJSWGS, f_mjswgs_half, PhiBSWGS, inv1mMJSWGS, czbsswg)
            for (int k = 0; k < nv; k++)
                b4s_st(s->qbs, k, vbslq_f64(b4s_ldm(s->mk0, k), b4s_ld(s->t0, k), b4s_ld(s->qbs, k)));
        }
    }
    {
        b4s_vm any_neg = vdupq_n_u64(0ULL);
        for (int k = 0; k < nv; k++) {
            b4s_vd vbd = b4s_ld(s->vbd, k);
            b4s_vm m_neg = vcltq_f64(vbd, z0);
            any_neg = vorrq_u64(any_neg, m_neg);
            b4s_stm(s->mk0, k, m_neg);
            b4s_st(s->qbd, k, vbd * (B4S_JCT_LD(jpts, jctD_sum, k) + half * vbd * B4S_JCT_LD(jpts, jctD_lin, k)));
        }
        if (b4s_any(any_neg)) {
            for (int k = 0; k < nv; k++) b4s_st(s->t0, k, z0);
            B4S_RHS_JCT(B4A_JF_CZBD,    vbd, invPhiBD,    MJD,    f_mjd_half,    PhiBD,    inv1mMJD,    czbd)
            B4S_RHS_JCT(B4A_JF_CZBDSW,  vbd, invPhiBSWD,  MJSWD,  f_mjswd_half,  PhiBSWD,  inv1mMJSWD,  czbdsw)
            B4S_RHS_JCT(B4A_JF_CZBDSWG, vbd, invPhiBSWGD, MJSWGD, f_mjswgd_half, PhiBSWGD, inv1mMJSWGD, czbdswg)
            for (int k = 0; k < nv; k++)
                b4s_st(s->qbd, k, vbslq_f64(b4s_ldm(s->mk0, k), b4s_ld(s->t0, k), b4s_ld(s->qbd, k)));
        }
    }
#undef B4S_RHS_JCT

    /* R4-2: Overlap charges, terminal charges, nodal DC currents & convTest slope estimates */
    for (int k = 0; k < nv; k++) {
        b4s_vd vgd = b4s_ld(s->vgd, k), vgs = b4s_ld(s->vgs, k), vgb = b4s_ld(s->vgb, k);
        b4s_vd qgdo, qgso;
        if (pp->weffCV_cgdl != 0.0) {
            b4s_vd T0 = vgd + b4s_set1(B4V_DELTA_1);
            b4s_vd T2 = half * (T0 - vsqrtq_f64(T0 * T0 + b4s_set1(4.0 * B4V_DELTA_1)));
            b4s_vd T4 = vsqrtq_f64(vmaxnmq_f64(one - b4s_set1(4.0 * pp->inv_ckappad) * T2, b4s_set1(1.0e-300)));
            qgdo = b4s_set1(pp->cgdo + pp->weffCV_cgdl) * vgd - b4s_set1(pp->weffCV_cgdl) * (T2 + b4s_set1(0.5 * pp->ckappad) * (T4 - one));
        } else {
            qgdo = b4s_set1(pp->cgdo) * vgd;
        }
        if (pp->weffCV_cgsl != 0.0) {
            b4s_vd T0s = vgs + b4s_set1(B4V_DELTA_1);
            b4s_vd T2s = half * (T0s - vsqrtq_f64(T0s * T0s + b4s_set1(4.0 * B4V_DELTA_1)));
            b4s_vd T4s = vsqrtq_f64(vmaxnmq_f64(one - b4s_set1(4.0 * pp->inv_ckappas) * T2s, b4s_set1(1.0e-300)));
            qgso = b4s_set1(pp->cgso + pp->weffCV_cgsl) * vgs - b4s_set1(pp->weffCV_cgsl) * (T2s + b4s_set1(0.5 * pp->ckappas) * (T4s - one));
        } else {
            qgso = b4s_set1(pp->cgso) * vgs;
        }
        if (pp->f_nf_ne1) { qgdo = qgdo * b4s_set1(pp->nf); qgso = qgso * b4s_set1(pp->nf); }
        b4s_vd qgb = b4s_set1(pp->cgbo) * vgb;
        b4s_vd qgate_tot = b4s_ld(s->qgate, k) + qgdo + qgso + qgb;
        b4s_vd qbulk_tot = b4s_ld(s->qbulk, k) - qgb;
        b4s_vd qdrn = b4s_ld(s->qdrn, k);
        b4s_vm m_fwd = b4s_ldm(s->m_fwd, k);
        b4s_vd qdrn_tot = vbslq_f64(m_fwd, qdrn - qgdo, -(qgate_tot + qbulk_tot + (qdrn - qgso)));
        b4s_vd qbd = b4s_ld(s->qbd, k), qbs = b4s_ld(s->qbs, k);
        b4s_st(s->qg_st, k, qgate_tot);
        b4s_st(s->qd_st, k, qdrn_tot - qbd);
        b4s_st(s->qb_st, k, qbulk_tot + qbd + qbs);

        b4s_vd cd = b4s_ld(s->cdrain, k), Isub = b4s_ld(s->Isub, k);
        b4s_vd cbd = b4s_ld(s->cbd, k), cbs = b4s_ld(s->cbs, k);
        b4s_vd Igidl = b4s_ld(s->Igidl, k), Igisl = b4s_ld(s->Igisl, k);
        b4s_vd id_f = cd + Isub - cbd + Igidl;
        b4s_vd id_r = cd + cbd - Igidl;
        b4s_st(s->t0, k, vbslq_f64(m_fwd, id_f, id_r));  /* id_tot */
        b4s_st(s->t1, k, cbs + cbd - Igidl - Igisl - Isub); /* ib_tot */
        b4s_st(s->t2, k, vbslq_f64(m_fwd, id_f, -id_r)); /* id_dc_leave */

        b4s_vd n = b4s_ld(s->n, k);
        b4s_vd inv_vge = one / vmaxnmq_f64(b4s_ld(s->Vgsteff, k), n * b4s_set1(pp->vtm));
        b4s_vd gm_est  = cd * inv_vge;
        b4s_vd gmb_est = vmaxnmq_f64(n - one, z0) * gm_est;
        b4s_vd ids_nf  = pp->f_nf_ne1 ? (b4s_ld(s->Idl, k) * b4s_set1(pp->nf)) : b4s_ld(s->Idl, k);
        b4s_vd gds_est = ids_nf * b4s_ld(s->dVdseff_dVd, k) + cd / b4s_ld(s->VACLM, k) + gmin;
        b4s_vd gbs_est = vabsq_f64(cbs - gmin * b4s_ld(s->vbs, k)) * b4s_set1(pp->invNvtms) + gmin;
        b4s_vd gbd_est = vabsq_f64(cbd - gmin * b4s_ld(s->vbd, k)) * b4s_set1(pp->invNvtmd) + gmin;
        b4s_vd gsub_g  = Isub * inv_vge;

        b4s_st(s->t3, k, gm_est + vbslq_f64(m_fwd, gsub_g, z0));                                /* cd_g */
        b4s_st(s->t4, k, vbslq_f64(m_fwd, gmb_est - gbd_est, gmb_est + gbd_est));               /* cd_b */
        b4s_st(s->t5, k, vbslq_f64(m_fwd, gds_est + gbd_est, -(gds_est + gm_est + gmb_est + gbd_est))); /* cd_d */
        b4s_st(s->t6, k, -gsub_g);                                                              /* cb_g */
        b4s_st(s->t7, k, gbd_est + gbs_est);                                                    /* cb_b */
        b4s_st(s->qlb, k, -gbd_est);                                                            /* cb_d */
    }

    /* R4-3: NIintegrate + state0/L2/check scatter + nodal RHS residual outputs */
    for (int l = 0; l < nact; l++) {
        BSIM4AppleCheck * restrict c  = cpts[l];
        BSIM4AppleStamp * restrict sp = spts[l];
        BSIM4AppleL2    * restrict l2 = l2pts[l];
        int st = c->stateBase;
        double vd = s->vds[l], vg = s->vgs[l], vb = s->vbs[l], vbd_l = s->vbd[l];
        double qb_l = s->qb_st[l], qg_l = s->qg_st[l], qd_l = s->qd_st[l];

        double cqbody, cqgate, cqdrn;
        if (same_mask & (1u << l)) {
            cqbody = l2->base_cqb + ag0 * (qb_l - l2->qb_st);
            cqgate = l2->base_cqg + ag0 * (qg_l - l2->qg_st);
            cqdrn  = l2->base_cqd + ag0 * (qd_l - l2->qd_st);
        } else if (is_gear3) {
            cqbody = ag3 * s3[st + 11] + ag2 * s2[st + 11] + ag1 * s1[st + 11] + ag0 * qb_l;
            cqgate = ag3 * s3[st + 13] + ag2 * s2[st + 13] + ag1 * s1[st + 13] + ag0 * qg_l;
            cqdrn  = ag3 * s3[st + 15] + ag2 * s2[st + 15] + ag1 * s1[st + 15] + ag0 * qd_l;
        } else if (is_gear2) {
            cqbody = ag2 * s2[st + 11] + ag1 * s1[st + 11] + ag0 * qb_l;
            cqgate = ag2 * s2[st + 13] + ag1 * s1[st + 13] + ag0 * qg_l;
            cqdrn  = ag2 * s2[st + 15] + ag1 * s1[st + 15] + ag0 * qd_l;
        } else if (is_trap2) {
            cqbody = -s1[st + 12] * ag1 + ag0 * (qb_l - s1[st + 11]);
            cqgate = -s1[st + 14] * ag1 + ag0 * (qg_l - s1[st + 13]);
            cqdrn  = -s1[st + 16] * ag1 + ag0 * (qd_l - s1[st + 15]);
        } else {
            cqbody = ag0 * qb_l + ag1 * s1[st + 11];
            cqgate = ag0 * qg_l + ag1 * s1[st + 13];
            cqdrn  = ag0 * qd_l + ag1 * s1[st + 15];
        }

        s0[st + 0]  = vbd_l;
        s0[st + 1]  = vb;
        s0[st + 2]  = vg;
        s0[st + 3]  = vd;
        s0[st + 11] = qb_l;
        s0[st + 12] = cqbody;
        s0[st + 13] = qg_l;
        s0[st + 14] = cqgate;
        s0[st + 15] = qd_l;
        s0[st + 16] = cqdrn;

        sp->von       = s->Vth[l];
        l2->a_vds     = vd;
        l2->a_vgs     = vg;
        l2->a_vbs     = vb;
        l2->a_vbd     = vbd_l;
        l2->qb_st     = qb_l;
        l2->qg_st     = qg_l;
        l2->qd_st     = qd_l;
        l2->base_cqb  = cqbody;
        l2->base_cqg  = cqgate;
        l2->base_cqd  = cqdrn;
        l2->base_Idtot = s->t0[l];
        l2->base_Ibtot = s->t1[l];

        c->last_vds = vd;
        c->last_vgs = vg;
        c->last_vbs = vb;
        c->Idtot    = s->t0[l];
        c->Ibtot    = s->t1[l];
        c->cd_g     = s->t3[l];
        c->cd_b     = s->t4[l];
        c->cd_d     = s->t5[l];
        c->cb_g     = s->t6[l];
        c->cb_b     = s->t7[l];
        c->cb_d     = s->qlb[l];

        double mtype = l2->mtype;
        double r_g_pos = cqgate * mtype;
        double r_d     = -(s->t2[l] + cqdrn) * mtype;
        double r_b     = -(s->t1[l] + cqbody) * mtype;
        double r_s     = r_g_pos - (r_d + r_b);
        out_rd[l]     = r_d;
        out_rg_pos[l] = r_g_pos;
        out_rb[l]     = r_b;
        out_rs[l]     = r_s;
    }
}

void
bsim4_soa12_eval_batch_rhs_only(
    const BSIM4ApplePParam * restrict pp,
    const BSIM4AppleJct * const jpts[B4S_MAX_W],
    BSIM4AppleCheck * const cpts[B4S_MAX_W],
    BSIM4AppleStamp * const spts[B4S_MAX_W],
    BSIM4AppleL2 * const l2pts[B4S_MAX_W],
    int nact,
    const double vds_in[B4S_MAX_W],
    const double vgs_in[B4S_MAX_W],
    const double vbs_in[B4S_MAX_W],
    double ckt_gmin,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    uint32_t same_mask,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3,
    double out_rd[B4S_MAX_W],
    double out_rg_pos[B4S_MAX_W],
    double out_rb[B4S_MAX_W],
    double out_rs[B4S_MAX_W])
{
    BSIM4Soa24 tile;
    const int nv = (nact + 1) >> 1;
    const int npad = nv << 1;

    uint16_t jct_any_flags = 0;
    for (int l = 0; l < nact; l++) {
        tile.vds[l] = vds_in[l];
        tile.vgs[l] = vgs_in[l];
        tile.vbs[l] = vbs_in[l];
        jct_any_flags |= jpts[l]->flags;
    }
    if (nact < npad) {
        tile.vds[nact] = tile.vds[nact - 1];
        tile.vgs[nact] = tile.vgs[nact - 1];
        tile.vbs[nact] = tile.vbs[nact - 1];
    }

    b4s_rhs_s1_vth_vgsteff(pp, &tile, nv);
    b4s_rhs_s2_mob_ids(pp, &tile, nv);
    b4s_rhs_s3_gidl_diode_cv(pp, jpts, jct_any_flags, &tile, ckt_gmin, nv);
    b4s_rhs_s4_jct_ov_res(pp, jpts, cpts, spts, l2pts, jct_any_flags, &tile,
                          nact, nv, ckt_gmin, ag0, ag1, ag2, ag3,
                          is_gear3, is_gear2, is_trap2, same_mask,
                          s0, s1, s2, s3, out_rd, out_rg_pos, out_rb, out_rs);
}

#endif /* B4_APPLE_DEFINE_KERNEL */

#endif /* NGSPICE_OPT_SIMD && ARCH_HAS_6X128_PIPES */
#endif /* NGSPICE_BSIM4_SOA12_ARM64_H */
